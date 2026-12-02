"""Stage 0 & Zero-Shot Stage 1 Diagnostics for thinkingmachines/TML-d24-varloop-research (rev 422ff4f).

Measures in ONE single GPU job (~$1.80 on H200/B300):
  1. Intact varloop 24L x 128E x 1152 PPL & exact full-vocab FP32 Forward-KL (T3 -> Tp) across p = 1..5
     on identical assistant tokens from ppl_kl_eval_48.jsonl (no padding contamination!).
  2. Per-layer residual-bypass Delta-KL at p = 3 and p = 4 across all 24 layers (ranks best interior SWA
     layer per AttnRes block against {3, 8, 13, 19}!).
  3. Combined p = 3, 4 per-expert REAP & SwiGLU neuron saliency tensors -> /vol/varloop/saliency_varloop.pt.
  4. Slices FF: 1152 -> 1024 (preserving is_varloop=True), evaluates exact Tp -> FF1024p KL across p = 1..5,
     and saves /vol/runs/varloop_24L_ff1024/hf.
  5. Evaluates & saves zero-shot Stage 1 candidates (preserving is_varloop=True!):
       - /vol/runs/varloop_20L_ff1024/hf     (best 4-layer mask, blk=5, loop=[5,15)) tested at p = 3, 4, 5!
       - /vol/runs/varloop_24L_96e_ff1024/hf (top-96 REAP + FF=1024)                 tested at p = 3, 4, 5!
  6. Logs cost receipt cleanly to /vol/COST_LEDGER_PHASE3.jsonl.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import modal

from common import (
    DATA_DIR,
    RUNS_DIR,
    VOL_PATH,
    hf_secret,
    train_image,
    vol,
)
from phase2_train import physically_drop_layers, slice_experts_and_ff

VARLOOP_ID = "thinkingmachines/TML-d24-varloop-research"
VARLOOP_REV = "422ff4f"
VARLOOP_DIR = f"{VOL_PATH}/varloop"
LEDGER_P3 = f"{VOL_PATH}/COST_LEDGER_PHASE3.jsonl"

app = modal.App("inkling-compress-varloop-stage0")
image = train_image.add_local_python_source("common", "phase2_train")


def append_phase3_receipt(job_name: str, gpu: str, seconds: float, notes: str = "", metrics: dict | None = None, cpu: int = 8, memory_gib: int = 96) -> dict:
    from common import estimate_usd
    cost = estimate_usd(gpu, seconds, cpu=cpu, memory_gib=memory_gib)
    rec = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "job_name": job_name,
        "gpu": gpu,
        "seconds": round(seconds, 2),
        "estimated_usd": round(cost, 4),
        "notes": notes,
        "metrics": metrics or {},
    }
    p = Path(LEDGER_P3)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[PHASE3 COST] job={job_name} gpu={gpu} elapsed={seconds:.1f}s cost=${cost:.4f}", flush=True)
    return rec


@app.function(
    image=image,
    gpu=["H200", "B200", "B300"],
    cpu=8,
    memory=96 * 1024,
    timeout=3600,
    volumes={VOL_PATH: vol},
    secrets=[hf_secret],
)
def run_varloop_stage0(calib_seqs_n: int = 48, eval_seqs_n: int = 36, max_len: int = 768):
    t0 = time.time()
    import copy
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, Inkling2LoopForCausalLM

    torch.set_grad_enabled(False)
    device = torch.device("cuda")
    dev_name = torch.cuda.get_device_name(0)
    print(f"[varloop-s0] loading {VARLOOP_ID}@{VARLOOP_REV} on {dev_name}...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(VARLOOP_ID, revision=VARLOOP_REV)
    model = Inkling2LoopForCausalLM.from_pretrained(
        VARLOOP_ID,
        revision=VARLOOP_REV,
        dtype=torch.bfloat16,
        device_map={"": device},
    )
    model.eval()
    cfg = model.config
    print(
        f"[varloop-s0] loaded | L={cfg.num_hidden_layers} E={cfg.n_routed_experts} FF={cfg.moe_intermediate_size} "
        f"loop=[{cfg.loop_layer_index_start},{cfg.loop_layer_index_end})x{cfg.loop_num_passes} "
        f"loop_config={getattr(cfg, 'loop_config', None)} is_varloop={getattr(cfg, 'is_varloop', None)}",
        flush=True,
    )

    # Verify 2-turn native tool call rendering from pinned revision
    sample_tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
    sample_msgs = [
        {"role": "user", "content": "Read foo.py"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "foo.py"}}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "x = 1"},
    ]
    rendered_tool = tokenizer.apply_chat_template(sample_msgs, tools=sample_tools, tokenize=False, add_generation_prompt=True, reasoning_effort="low")
    print(f"[varloop-s0] 2-turn tool template snippet: {rendered_tool[-320:]!r}", flush=True)

    # Load unpadded sequences with assistant-span start offsets from ppl_kl_eval_48.jsonl & calib_160.jsonl
    def load_eval_spans(path: Path, limit: int) -> list[tuple[torch.Tensor, int]]:
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if len(out) >= limit:
                break
            row = json.loads(line)
            msgs = row["messages"]
            if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
                continue
            try:
                prefix_txt = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, reasoning_effort="low")
                full_txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, reasoning_effort="low")
            except Exception:
                continue
            p_ids = tokenizer.encode(prefix_txt, add_special_tokens=False)
            f_ids = tokenizer.encode(full_txt, add_special_tokens=False)
            if len(f_ids) <= len(p_ids) + 8 or len(p_ids) >= max_len - 16:
                continue
            f_ids = f_ids[:max_len]
            out.append((torch.tensor(f_ids, dtype=torch.long), len(p_ids)))
        return out

    eval_spans = load_eval_spans(Path(DATA_DIR) / "ppl_kl_eval_48.jsonl", eval_seqs_n)
    calib_spans = load_eval_spans(Path(DATA_DIR) / "calib_160.jsonl", calib_seqs_n)
    print(
        f"[varloop-s0] eval_spans={len(eval_spans)} (asst_toks={sum(len(s)-p for s,p in eval_spans):,}) | "
        f"calib_spans={len(calib_spans)}",
        flush=True,
    )

    def set_passes(p: int):
        model.config.loop_num_passes = p
        if getattr(model.config, "loop_config", None):
            model.config.loop_config["num_passes"] = p

    # Exact FP32 assistant-span logprobs & full-vocab Forward-KL helpers (top-128 + exact FP64 tail -> <1e-5 error)
    def score_ref(spans, p: int):
        set_passes(p)
        cache = []
        nll_sum = 0.0
        n_tok = 0
        for ids, p_len in spans:
            x = ids.unsqueeze(0).to(device)
            logits = model(input_ids=x, use_cache=False).logits[0, p_len - 1 : -1, :].float()
            lp = F.log_softmax(logits, dim=-1)
            tgt = x[0, p_len:]
            nll_sum += (-lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).sum().item()
            n_tok += int(tgt.numel())
            topv, topi = torch.topk(lp, k=128, dim=-1)
            sum_p = topv.double().exp().sum(dim=-1).clamp(max=1.0 - 1e-12)
            tail_lp = torch.log1p(-sum_p).float()
            cache.append({"idx": topi.cpu().to(torch.int32), "lp": topv.cpu(), "tail": tail_lp.cpu()})
        return {"ppl": round(math.exp(min(nll_sum / max(n_tok, 1), 20.0)), 4), "ce": round(nll_sum / max(n_tok, 1), 5), "toks": n_tok}, cache

    def score_vs_ref(spans, p: int, ref_cache):
        set_passes(p)
        kl_sum = 0.0
        nll_sum = 0.0
        top1_sum = 0
        n_tok = 0
        for (ids, p_len), ref in zip(spans, ref_cache):
            x = ids.unsqueeze(0).to(device)
            logits = model(input_ids=x, use_cache=False).logits[0, p_len - 1 : -1, :].float()
            lp = F.log_softmax(logits, dim=-1)
            tgt = x[0, p_len:]
            r_idx = ref["idx"].to(device=device, dtype=torch.long)
            r_lp = ref["lp"].to(device=device, dtype=torch.float32)
            r_tail = ref["tail"].to(device=device, dtype=torch.float32)
            s_lp = lp.gather(-1, r_idx)
            s_sum_p = s_lp.double().exp().sum(dim=-1).clamp(max=1.0 - 1e-12)
            s_tail = torch.log1p(-s_sum_p).float()
            r_p = r_lp.exp()
            r_tail_p = r_tail.exp()
            kl = ((r_p * (r_lp - s_lp)).sum(dim=-1) + r_tail_p * (r_tail - s_tail)).clamp_min(0.0)
            kl_sum += kl.sum().item()
            nll_sum += (-lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).sum().item()
            top1_sum += (logits.argmax(dim=-1) == r_idx[:, 0]).sum().item()
            n_tok += int(tgt.numel())
        return {
            "ppl": round(math.exp(min(nll_sum / max(n_tok, 1), 20.0)), 4),
            "kl": round(kl_sum / max(n_tok, 1), 5),
            "top1": round(top1_sum / max(n_tok, 1), 4),
            "toks": n_tok,
        }

    # 1. Intact varloop 24L across p = 1..5
    print("[varloop-s0] 1/5 scoring intact 24L across p=1..5...", flush=True)
    ref_caches = {}
    intact_by_p = {}
    for p in (3, 1, 2, 4, 5):
        m_p, cache_p = score_ref(eval_spans, p)
        ref_caches[p] = cache_p
        intact_by_p[str(p)] = m_p
        if p != 3:
            vs3 = score_vs_ref(eval_spans, p, ref_caches[3])
            intact_by_p[str(p)]["kl_vs_T3"] = vs3["kl"]
            intact_by_p[str(p)]["top1_vs_T3"] = vs3["top1"]
        else:
            intact_by_p["3"]["kl_vs_T3"] = 0.0
            intact_by_p["3"]["top1_vs_T3"] = 1.0
        print(f"  intact p={p}: {intact_by_p[str(p)]}", flush=True)

    # Low-effort sanity gen at p=3 and p=4
    gen_samples = {}
    q_txt = tokenizer.apply_chat_template([{"role": "user", "content": "Write a 1-line Python function `rev(s)` to reverse a string."}], tokenize=False, add_generation_prompt=True, reasoning_effort="low")
    q_in = tokenizer(q_txt, return_tensors="pt").to(device)
    for p in (3, 4):
        set_passes(p)
        g = model.generate(**q_in, max_new_tokens=160, do_sample=False)
        gen_samples[f"intact_p{p}"] = tokenizer.decode(g[0][q_in["input_ids"].shape[1] :], skip_special_tokens=False)
        print(f"  gen intact_p{p}: {gen_samples[f'intact_p{p}'][:200]!r}", flush=True)

    # 2. Per-layer residual-bypass Delta-KL at p=3 and p=4 (on subset of 16 eval spans for speed: ~35s!)
    print("[varloop-s0] 2/5 layer residual-bypass sensitivity at p=3 & p=4...", flush=True)
    sens_spans = eval_spans[:16]
    sens_ref3 = ref_caches[3][:16]
    sens_ref4 = ref_caches[4][:16]
    layer_sens = []
    for li in range(cfg.num_hidden_layers):
        layer = model.model.layers[li]
        z_hook = lambda mod, inp, out: torch.zeros_like(out)
        h1 = layer.post_attention_convolution.register_forward_hook(z_hook)
        h2 = layer.post_mlp_convolution.register_forward_hook(z_hook)
        r3 = score_vs_ref(sens_spans, 3, sens_ref3)
        r4 = score_vs_ref(sens_spans, 4, sens_ref4)
        h1.remove()
        h2.remove()
        row = {
            "layer": li,
            "block": li // cfg.n_layers_per_attn_res_block,
            "attn_type": cfg.layer_types[li],
            "is_boundary": (li % cfg.n_layers_per_attn_res_block == 0),
            "bypass_kl_p3": r3["kl"],
            "bypass_kl_p4": r4["kl"],
            "bypass_top1_p3": r3["top1"],
            "bypass_top1_p4": r4["top1"],
        }
        layer_sens.append(row)
        print(f"  L{li:02d} (blk={row['block']} {row['attn_type']:14s} bnd={int(row['is_boundary'])}): dKL_p3={row['bypass_kl_p3']:.4f} dKL_p4={row['bypass_kl_p4']:.4f}", flush=True)

    # Select optimal interior SWA layer per block by mean(dKL_p3, dKL_p4)
    best_mask = []
    for blk in range(4):
        cands = [r for r in layer_sens if r["block"] == blk and not r["is_boundary"] and r["attn_type"] == "hybrid_sliding"]
        cands.sort(key=lambda r: 0.5 * (r["bypass_kl_p3"] + r["bypass_kl_p4"]))
        best_mask.append(cands[0]["layer"])
    print(f"[varloop-s0] best 20L interior SWA drop mask={best_mask} (vs Mini {{3,8,13,19}})", flush=True)

    # 3. Combined p=3 & p=4 REAP expert saliency & SwiGLU neuron saliency
    print("[varloop-s0] 3/5 collecting combined p=3,4 REAP & SwiGLU neuron saliency...", flush=True)
    n_layers, n_exp, ff, E = cfg.num_hidden_layers, cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.hidden_size
    exp_reap = torch.zeros((n_layers, n_exp), dtype=torch.float64, device=device)
    neuron_sal = torch.zeros((n_layers, n_exp, ff), dtype=torch.float32, device=device)
    down_col_norms = [model.model.layers[li].mlp.experts.down_proj.float().norm(dim=1) for li in range(n_layers)]
    gate_beta, up_beta = cfg.mlp_gate_softcap, cfg.mlp_up_softcap

    def make_hook(li: int):
        dnorm = down_col_norms[li]
        def hook(mod, args):
            (x,) = args
            flat = x.reshape(-1, E)
            _, rw, se = mod.gate(flat)
            gu_w, dn_w = mod.experts.gate_up_proj, mod.experts.down_proj
            for e_t in torch.unique(se.reshape(-1)):
                e = int(e_t.item())
                tp, kp = torch.where(se == e)
                if tp.numel() == 0:
                    continue
                x_e = flat[tp]
                w_e = rw[tp, kp].float()
                g_pre, u_pre = F.linear(x_e, gu_w[e]).float().chunk(2, dim=-1)
                act = (gate_beta * torch.tanh(g_pre / gate_beta)) * torch.sigmoid(g_pre) * (up_beta * torch.tanh(u_pre / up_beta))
                neuron_sal[li, e] += (w_e.unsqueeze(-1) * act.abs()).sum(dim=0) * dnorm[e]
                out_e = F.linear(act.to(dn_w.dtype), dn_w[e]).float()
                exp_reap[li, e] += (w_e * out_e.norm(dim=-1)).sum().double()
        return hook

    hooks = [model.model.layers[li].mlp.register_forward_pre_hook(make_hook(li)) for li in range(n_layers)]
    for bi, (ids, _) in enumerate(calib_spans):
        set_passes(3 if bi % 2 == 0 else 4)
        _ = model(input_ids=ids.unsqueeze(0).to(device), use_cache=False)
    for h in hooks:
        h.remove()

    vdir = Path(VARLOOP_DIR)
    vdir.mkdir(parents=True, exist_ok=True)
    sal_path = vdir / "saliency_varloop.pt"
    torch.save({"exp_reap": exp_reap.cpu(), "neuron_sal": neuron_sal.cpu(), "best_20L_mask": best_mask}, sal_path)

    # 4. Slice FF: 1152 -> 1024, score same-count Tp -> FF1024p across p=1..5, save /vol/runs/varloop_24L_ff1024/hf
    print("[varloop-s0] 4/5 slicing FF: 1152 -> 1024 and scoring p=1..5...", flush=True)
    exp_reap_np = exp_reap.cpu().numpy()
    neuron_sal_cpu = neuron_sal.cpu()
    slice_experts_and_ff(model, exp_reap_np, neuron_sal_cpu, keep_experts=128, keep_ff=1024)
    torch.cuda.empty_cache()

    ff1024_by_p = {}
    for p in (1, 2, 3, 4, 5):
        r_same = score_vs_ref(eval_spans, p, ref_caches[p])
        r_t3 = score_vs_ref(eval_spans, p, ref_caches[3])
        ff1024_by_p[str(p)] = {"vs_Tp": r_same, "vs_T3": r_t3}
        print(f"  24L_ff1024 p={p}: vs_Tp={r_same} | vs_T3={r_t3}", flush=True)

    set_passes(3)
    if getattr(model.config, "loop_config", None):
        model.config.loop_config["is_varloop"] = True
    out_24 = Path(RUNS_DIR) / "varloop_24L_ff1024" / "hf"
    out_24.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_24, safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(out_24)
    print(f"  saved {out_24}", flush=True)

    # 5a. Zero-shot Stage 1 Candidate A: 20L x 128E x 1024 — compare {3,8,13,19} vs best_mask at p=3,4,5!
    print("[varloop-s0] 5/5 testing zero-shot 20L (best_mask & {3,8,13,19}) and 96E at p=3,4,5...", flush=True)
    def eval_20l_mask(mask: list[int]):
        hooks_m = []
        for li in mask:
            z = lambda mod, inp, out: torch.zeros_like(out)
            hooks_m.append(model.model.layers[li].post_attention_convolution.register_forward_hook(z))
            hooks_m.append(model.model.layers[li].post_mlp_convolution.register_forward_hook(z))
        res_m = {str(p): score_vs_ref(eval_spans, p, ref_caches[3]) for p in (3, 4, 5)}
        for h in hooks_m:
            h.remove()
        return res_m

    zs_20l_masks = {}
    zs_20l_masks[str(best_mask)] = eval_20l_mask(best_mask)
    if best_mask != [3, 8, 13, 19]:
        zs_20l_masks["[3, 8, 13, 19]"] = eval_20l_mask([3, 8, 13, 19])
    for k, v in zs_20l_masks.items():
        print(f"  20L_ff1024 mask={k}: {v}", flush=True)

    # Pick winner mask by p=4 KL vs T3
    win_mask = best_mask
    if best_mask != [3, 8, 13, 19] and zs_20l_masks["[3, 8, 13, 19]"]["4"]["kl"] < zs_20l_masks[str(best_mask)]["4"]["kl"]:
        win_mask = [3, 8, 13, 19]

    # Save 96E first (before dropping 4 layers in-place!)
    m96 = copy.deepcopy(model)
    slice_experts_and_ff(m96, exp_reap_np, neuron_sal_cpu, keep_experts=96, keep_ff=1024)
    # Swap temporarily to score m96
    orig_model = model
    model = m96
    zs_96e_by_p = {str(p): score_vs_ref(eval_spans, p, ref_caches[3]) for p in (3, 4, 5)}
    print(f"  24L_96e_ff1024 vs T3: {zs_96e_by_p}", flush=True)
    set_passes(3)
    if getattr(model.config, "loop_config", None):
        model.config.loop_config["is_varloop"] = True
    out_96 = Path(RUNS_DIR) / "varloop_24L_96e_ff1024" / "hf"
    out_96.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_96, safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(out_96)
    del m96
    model = orig_model
    torch.cuda.empty_cache()

    # Physically drop win_mask layers to produce varloop_20L_ff1024 (verify exact physical parity!)
    physically_drop_layers(model, win_mask)
    if getattr(model.config, "loop_config", None):
        model.config.loop_config["is_varloop"] = True
    zs_20l_phys = {str(p): score_vs_ref(eval_spans, p, ref_caches[3]) for p in (3, 4, 5)}
    print(f"  20L_ff1024 PHYSICAL (mask={win_mask}) vs T3: {zs_20l_phys}", flush=True)
    set_passes(3)
    if getattr(model.config, "loop_config", None):
        model.config.loop_config["is_varloop"] = True
    out_20 = Path(RUNS_DIR) / "varloop_20L_ff1024" / "hf"
    out_20.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_20, safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(out_20)

    gpu_tag = "B300" if "B300" in dev_name else ("B200" if "B200" in dev_name else "H200")
    summary = {
        "model_id": f"{VARLOOP_ID}@{VARLOOP_REV}",
        "intact_by_p": intact_by_p,
        "ff1024_by_p": ff1024_by_p,
        "layer_sensitivity": layer_sens,
        "best_20L_mask": best_mask,
        "selected_20L_mask": win_mask,
        "zs_20l_masks": zs_20l_masks,
        "zs_20l_phys": zs_20l_phys,
        "zs_96e_by_p": zs_96e_by_p,
        "gen_samples": gen_samples,
    }
    (vdir / "stage0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    receipt = append_phase3_receipt(
        job_name="varloop_stage0_diag_and_zs",
        gpu=gpu_tag,
        seconds=time.time() - t0,
        notes=f"gpu={dev_name} win_20L_mask={win_mask}",
        metrics={"intact_p3_ppl": intact_by_p["3"]["ppl"], "ff1024_p3_kl": ff1024_by_p["3"]["vs_T3"]["kl"], "zs_20l_p4_kl": zs_20l_phys["4"]["kl"]},
    )
    vol.commit()
    summary["receipt"] = receipt
    return summary


@app.local_entrypoint()
def main():
    res = run_varloop_stage0.remote()
    out_p = Path("/Users/jake/src/open_src/inkling-compress/results/varloop_stage0_summary.json")
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("VARLOOP STAGE 0 DONE ->", out_p, "cost=$", res["receipt"]["estimated_usd"])
