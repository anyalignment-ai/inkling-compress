"""Phase 1 Exp 1.2: Zero-shot structural compression sweep across all axes & hybrids on H200.

Evaluates Teacher-KL (top-64), CE, PPL, Top-1 agreement, and exact Q4_K / Q3_K projected footprints
on the held-out coding + tool-calling + SWE-diff eval set (`ppl_kl_eval_48.jsonl`) using cached
saliency diagnostics from Exp 1.1.

Budget: ~$0.80-$1.20 on 1x H200 (single model load, non-destructive forward hooks / temporary masks).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import modal

from common import (
    DIAG_DIR,
    MODEL_ID,
    VOL_PATH,
    append_cost_receipt,
    hf_secret,
    train_image,
    vol,
)

app = modal.App("inkling-compress-exp1-sweep")
image = train_image.add_local_python_source("common")


def estimate_gguf_gib(
    n_layers: int,
    experts_per_layer: list[int],
    ff: int,
    E: int = 2304,
    bpw_gu: float = 4.5,
    bpw_dn: float | None = None,
    dense_gib: float = 1.08,
) -> float:
    """Accurate GGUF GiB projection matching Inkling-2-Mini Q4_K_M / Q3_K layout."""
    if bpw_dn is None:
        # Q4_K requires inner dim divisible by 256; otherwise llama-quantize falls back to Q5_0/Q8_0 (avg ~7.0 bpw)
        bpw_dn = 4.5 if (ff % 256 == 0) else 5.5  # assuming Q5_0 (best erisinky supports when ff%256!=0)
    dense_scaled = dense_gib * (0.62 + 0.38 * (n_layers / 24.0))
    gu_params = sum(ne * (2 * ff * E) for ne in experts_per_layer)
    dn_params = sum(ne * (E * ff) for ne in experts_per_layer)
    total_bytes = (gu_params * bpw_gu + dn_params * bpw_dn) / 8.0
    return round(dense_scaled + total_bytes / (1 << 30), 2)


@app.function(
    image=image,
    gpu="H200",
    cpu=8,
    memory=96 * 1024,
    timeout=3600,
    volumes={VOL_PATH: vol},
    secrets=[hf_secret],
)
def run_zeroshot_sweep():
    t0 = time.time()
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, Inkling2LoopForCausalLM

    torch.set_grad_enabled(False)
    device = torch.device("cuda")
    diag_path = Path(DIAG_DIR)
    sal = torch.load(diag_path / "saliency_tensors.pt", map_location="cpu", weights_only=False)
    tcache = torch.load(diag_path / "teacher_eval_cache.pt", map_location="cpu", weights_only=False)
    diag_sum = json.loads((diag_path / "diag_summary.json").read_text(encoding="utf-8"))

    # Stratified 24 sequences: 8 SWE-diffs (0..7) + 8 xLAM tool-calling (16..23) + 8 HumanEval (32..39)
    strat_idx = list(range(0, 8)) + list(range(16, 24)) + list(range(32, 40))
    eval_seqs = [tcache["eval_seqs"][i] for i in strat_idx if i < len(tcache["eval_seqs"])]
    teacher_cache = [tcache["teacher_cache"][i] for i in strat_idx if i < len(tcache["teacher_cache"])]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = Inkling2LoopForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map={"": device},
    )
    model.eval()
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_exp = cfg.n_routed_experts
    ff = cfg.moe_intermediate_size

    exp_reap = sal["exp_reap"].numpy()      # (24, 128)
    exp_freq = sal["exp_freq"].numpy()      # (24, 128)
    neuron_sal = sal["neuron_sal"]          # (24, 128, 1152)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def eval_current(batch_size: int = 4) -> dict:
        total_nll = 0.0
        total_kl = 0.0
        total_top1 = 0
        total_toks = 0
        idx_base = 0
        for b0 in range(0, len(eval_seqs), batch_size):
            batch = eval_seqs[b0 : b0 + batch_size]
            max_l = max(len(s) for s in batch)
            inp = torch.full((len(batch), max_l), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((len(batch), max_l), dtype=torch.long, device=device)
            for i, s in enumerate(batch):
                inp[i, : len(s)] = s
                mask[i, : len(s)] = 1
            out = model(input_ids=inp, attention_mask=mask, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            for i, s in enumerate(batch):
                L = len(s) - 1
                l_i = logits[i, :L, :]
                tgt = inp[i, 1 : L + 1]
                logp = F.log_softmax(l_i, dim=-1)
                total_nll += -logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum().item()
                ref = teacher_cache[idx_base + i]
                r_idx = ref["top_idx"].to(device=device, dtype=torch.long)
                r_logp = ref["top_logp"].to(device=device, dtype=torch.float32)
                r_p = r_logp.exp()
                s_logp = logp.gather(-1, r_idx)
                s_p = s_logp.exp()
                # Exact top-64 + residual-tail bucket KL (strictly 0.0000 for identical distributions!)
                r_tail = (1.0 - r_p.sum(dim=-1)).clamp_min(1e-7)
                s_tail = (1.0 - s_p.sum(dim=-1)).clamp_min(1e-7)
                kl_top = (r_p * (r_logp - s_logp)).sum(dim=-1)
                kl_tail = r_tail * (r_tail.log() - s_tail.log())
                total_kl += (kl_top + kl_tail).clamp_min(0.0).sum().item()
                total_top1 += (l_i.argmax(dim=-1) == r_idx[:, 0]).sum().item()
                total_toks += L
            idx_base += len(batch)
        ce = total_nll / max(total_toks, 1)
        return {
            "ce": round(ce, 5),
            "ppl": round(math.exp(min(ce, 20.0)), 4),
            "kl": round(total_kl / max(total_toks, 1), 5),
            "top1": round(total_top1 / max(total_toks, 1), 4),
        }

    results = []

    def record(name: str, family: str, q4_gib: float, q3_gib: float, meta: dict):
        m = eval_current()
        row = {
            "name": name,
            "family": family,
            "q4_gib": q4_gib,
            "q3_gib": q3_gib,
            **m,
            "meta": meta,
        }
        results.append(row)
        print(
            f"[sweep] {name:36s} | Q4={q4_gib:5.2f}G Q3={q3_gib:5.2f}G | "
            f"KL={m['kl']:7.4f} PPL={m['ppl']:6.3f} top1={m['top1']:.4f}",
            flush=True,
        )

    # Baseline sanity
    record(
        "baseline_bf16",
        "baseline",
        estimate_gguf_gib(24, [128] * 24, 1152, bpw_gu=4.5, bpw_dn=7.0),
        estimate_gguf_gib(24, [128] * 24, 1152, bpw_gu=3.25, bpw_dn=3.25),
        {},
    )

    # Helper: mask out dropped experts by adding -1e9 to router correction bias (non-destructive!)
    orig_biases = [model.model.layers[li].mlp.gate.e_score_correction_bias.clone() for li in range(n_layers)]
    orig_gate_w = [model.model.layers[li].mlp.gate.weight.clone() for li in range(n_layers)]

    def apply_expert_keep_counts(keep_counts: list[int], scores_mat: np.ndarray):
        for li in range(n_layers):
            k = keep_counts[li]
            order = np.argsort(scores_mat[li])[::-1].copy()
            drop = order[k:].copy()
            b = orig_biases[li].clone()
            w = orig_gate_w[li].clone()
            if len(drop) > 0:
                drop_t = torch.tensor(drop, dtype=torch.long, device=device)
                b[drop_t] = -1e9
                # Also make logits very negative so sigmoid(logit) ~ 0
                w[drop_t] = 0.0
            model.model.layers[li].mlp.gate.e_score_correction_bias.copy_(b)
            model.model.layers[li].mlp.gate.weight.copy_(w)

    def restore_routers():
        for li in range(n_layers):
            model.model.layers[li].mlp.gate.e_score_correction_bias.copy_(orig_biases[li])
            model.model.layers[li].mlp.gate.weight.copy_(orig_gate_w[li])

    # ------------------------------------------------------------------
    # AXIS A: Expert Pruning (REAP vs Freq, Uniform vs Non-Uniform)
    # ------------------------------------------------------------------
    for k in [96, 80, 64]:
        apply_expert_keep_counts([k] * 24, exp_freq)
        record(
            f"exp_freq_u{k}",
            "expert_prune",
            estimate_gguf_gib(24, [k] * 24, 1152),
            estimate_gguf_gib(24, [k] * 24, 1152, bpw_gu=3.25, bpw_dn=3.25),
            {"criterion": "freq", "keep": k},
        )
        apply_expert_keep_counts([k] * 24, exp_reap)
        record(
            f"exp_reap_u{k}",
            "expert_prune",
            estimate_gguf_gib(24, [k] * 24, 1152),
            estimate_gguf_gib(24, [k] * 24, 1152, bpw_gu=3.25, bpw_dn=3.25),
            {"criterion": "reap", "keep": k},
        )

    # Non-uniform REAP: Prelude (1x) pruned harder, Core (3x) protected!
    # Schedule 1: avg 80 (Pre=48, Core=96, Post=80)
    nu_80 = [48] * 6 + [96] * 12 + [80] * 6
    apply_expert_keep_counts(nu_80, exp_reap)
    record(
        "exp_reap_nonunif_48_96_80",
        "expert_prune",
        estimate_gguf_gib(24, nu_80, 1152),
        estimate_gguf_gib(24, nu_80, 1152, bpw_gu=3.25, bpw_dn=3.25),
        {"keep_per_layer": nu_80},
    )
    # Schedule 2: avg 64 (Pre=32, Core=80, Post=64)
    nu_64 = [32] * 6 + [80] * 12 + [64] * 6
    apply_expert_keep_counts(nu_64, exp_reap)
    record(
        "exp_reap_nonunif_32_80_64",
        "expert_prune",
        estimate_gguf_gib(24, nu_64, 1152),
        estimate_gguf_gib(24, nu_64, 1152, bpw_gu=3.25, bpw_dn=3.25),
        {"keep_per_layer": nu_64},
    )
    # Schedule 3: sensitivity-proportional using Exp 1.1 MLP bypass KL!
    mlp_kls = np.array([x["mlp_bypass_kl"] for x in diag_sum["layer_sensitivity"]], dtype=np.float64)
    for target_avg in [80, 64]:
        # Allocate experts proportional to mlp_bypass_kl^0.35, clipped to [24, 128]
        w = np.power(np.maximum(mlp_kls, 1e-4), 0.35)
        raw = w / w.mean() * target_avg
        alloc = [int(np.clip(round(v / 8) * 8, 24, 128)) for v in raw]
        apply_expert_keep_counts(alloc, exp_reap)
        record(
            f"exp_reap_klprop_avg{sum(alloc)//24}",
            "expert_prune",
            estimate_gguf_gib(24, alloc, 1152),
            estimate_gguf_gib(24, alloc, 1152, bpw_gu=3.25, bpw_dn=3.25),
            {"keep_per_layer": alloc},
        )
    restore_routers()

    # ------------------------------------------------------------------
    # AXIS B: Layer Pruning (Full-layer drop vs MLP-only drop)
    # ------------------------------------------------------------------
    sens_list = diag_sum["layer_sensitivity"]
    # Candidate non-boundary, non-full-attention layers sorted by full_bypass_kl
    droppable_swa = sorted(
        [x for x in sens_list if (not x["is_block_boundary"]) and x["attn_type"] == "swa"],
        key=lambda x: x["full_bypass_kl"],
    )
    # Also best 1-per-block and 2-per-block SWA non-boundary layers (keeps uniform block_size!)
    per_block_best1 = []
    per_block_best2 = []
    for blk in range(4):
        cands = sorted(
            [x for x in droppable_swa if blk * 6 <= x["layer"] < (blk + 1) * 6],
            key=lambda x: x["full_bypass_kl"],
        )
        per_block_best1.append(cands[0]["layer"])
        per_block_best2.extend([cands[0]["layer"], cands[1]["layer"]])

    def eval_layer_bypass(drop_full: list[int], drop_mlp: list[int], n_passes: int = 3):
        hooks = []
        z = lambda mod, inp, out: torch.zeros_like(out)
        for li in drop_full:
            hooks.append(model.model.layers[li].post_attention_convolution.register_forward_hook(z))
            hooks.append(model.model.layers[li].post_mlp_convolution.register_forward_hook(z))
        for li in drop_mlp:
            hooks.append(model.model.layers[li].post_mlp_convolution.register_forward_hook(z))
        orig_p = cfg.loop_num_passes
        cfg.loop_num_passes = n_passes
        try:
            return eval_current()
        finally:
            cfg.loop_num_passes = orig_p
            for h in hooks:
                h.remove()

    # B1: Uniform block-preserving full-layer drops (20L = 1/blk, 16L = 2/blk @ 3 and 4 passes)
    for tag, dlist, npass in [
        ("layer_full_20L_1perblk", per_block_best1, 3),
        ("layer_full_16L_2perblk_p3", per_block_best2, 3),
        ("layer_full_16L_2perblk_p4", per_block_best2, 4),
        ("layer_full_top4_lowestKL", [x["layer"] for x in droppable_swa[:4]], 3),
        ("layer_full_top6_lowestKL", [x["layer"] for x in droppable_swa[:6]], 3),
        ("layer_full_top8_lowestKL", [x["layer"] for x in droppable_swa[:8]], 3),
    ]:
        rem = 24 - len(dlist)
        m = eval_layer_bypass(dlist, [], n_passes=npass)
        q4 = estimate_gguf_gib(rem, [128] * rem, 1152)
        q3 = estimate_gguf_gib(rem, [128] * rem, 1152, bpw_gu=3.25, bpw_dn=3.25)
        results.append({"name": tag, "family": "layer_prune", "q4_gib": q4, "q3_gib": q3, **m, "meta": {"drop_full": dlist, "passes": npass}})
        print(f"[sweep] {tag:36s} | Q4={q4:5.2f}G Q3={q3:5.2f}G | KL={m['kl']:7.4f} PPL={m['ppl']:6.3f} top1={m['top1']:.4f}", flush=True)

    # B2: MLP-only drops (keep ALL 24 attention layers, drop MoE MLP on least-sensitive layers!)
    mlp_sorted = sorted(sens_list, key=lambda x: x["mlp_bypass_kl"])
    for n_drop in [4, 6, 8, 10]:
        dlist = [x["layer"] for x in mlp_sorted[:n_drop]]
        m = eval_layer_bypass([], dlist, n_passes=3)
        exps = [0 if li in dlist else 128 for li in range(24)]
        q4 = estimate_gguf_gib(24, exps, 1152)
        q3 = estimate_gguf_gib(24, exps, 1152, bpw_gu=3.25, bpw_dn=3.25)
        tag = f"layer_mlponly_drop{n_drop}"
        results.append({"name": tag, "family": "mlp_drop", "q4_gib": q4, "q3_gib": q3, **m, "meta": {"drop_mlp": dlist}})
        print(f"[sweep] {tag:36s} | Q4={q4:5.2f}G Q3={q3:5.2f}G | KL={m['kl']:7.4f} PPL={m['ppl']:6.3f} top1={m['top1']:.4f}", flush=True)

    # ------------------------------------------------------------------
    # AXIS C: MoE Expert FFN Width Truncation (FF = 1024, 768, 512)
    # ------------------------------------------------------------------
    # Non-destructive masking via hook on Inkling2LoopExperts or temporarily zeroing pruned columns of down_proj!
    # Wait: zeroing pruned columns of down_proj gives EXACT equivalent output to physically slicing FF -> FF_new!
    # Let's save a CPU copy of down_proj before modifying, or apply a tiny mask!
    orig_down_cpu = [model.model.layers[li].mlp.experts.down_proj.detach().cpu() for li in range(n_layers)]

    def apply_ff_width(ff_keep_per_layer: list[int]):
        for li in range(n_layers):
            k_ff = ff_keep_per_layer[li]
            dp = orig_down_cpu[li].to(device)
            if k_ff < ff:
                sal_l = neuron_sal[li].to(device)  # (128, 1152)
                # Keep top k_ff neurons per expert
                _, top_idx = torch.topk(sal_l, k=k_ff, dim=-1)
                mask_n = torch.zeros((n_exp, ff), dtype=dp.dtype, device=device)
                mask_n.scatter_(1, top_idx, 1.0)
                dp = dp * mask_n.unsqueeze(1)  # (128, E, ff)
            model.model.layers[li].mlp.experts.down_proj.copy_(dp)

    def restore_down():
        for li in range(n_layers):
            model.model.layers[li].mlp.experts.down_proj.copy_(orig_down_cpu[li].to(device))

    for k_ff in [1024, 896, 768, 512]:
        apply_ff_width([k_ff] * 24)
        record(
            f"width_ff_{k_ff}",
            "width_prune",
            estimate_gguf_gib(24, [128] * 24, k_ff),
            estimate_gguf_gib(24, [128] * 24, k_ff, bpw_gu=3.25, bpw_dn=3.25),
            {"ff": k_ff},
        )

    # ------------------------------------------------------------------
    # AXIS D: Hybrids targeting <= 8.5 - 9.5 GiB in NATIVE Q4_K (and <= 8.5 GiB in Q3_K!)
    # ------------------------------------------------------------------
    # Hybrid 1: 24L x 96E x FF=768 (7.48 GiB in pure Q4_K!)
    apply_expert_keep_counts([96] * 24, exp_reap)
    apply_ff_width([768] * 24)
    record(
        "hybrid_24L_96E_ff768",
        "hybrid",
        estimate_gguf_gib(24, [96] * 24, 768),
        estimate_gguf_gib(24, [96] * 24, 768, bpw_gu=3.25, bpw_dn=3.25),
        {"layers": 24, "experts": 96, "ff": 768},
    )

    # Hybrid 2: 24L x 80E x FF=1024 (8.20 GiB in pure Q4_K!)
    apply_expert_keep_counts([80] * 24, exp_reap)
    apply_ff_width([1024] * 24)
    record(
        "hybrid_24L_80E_ff1024",
        "hybrid",
        estimate_gguf_gib(24, [80] * 24, 1024),
        estimate_gguf_gib(24, [80] * 24, 1024, bpw_gu=3.25, bpw_dn=3.25),
        {"layers": 24, "experts": 80, "ff": 1024},
    )

    # Hybrid 2b: 24L x 72E x FF=1024 (7.49 GiB in pure Q4_K!)
    apply_expert_keep_counts([72] * 24, exp_reap)
    apply_ff_width([1024] * 24)
    record(
        "hybrid_24L_72E_ff1024",
        "hybrid",
        estimate_gguf_gib(24, [72] * 24, 1024),
        estimate_gguf_gib(24, [72] * 24, 1024, bpw_gu=3.25, bpw_dn=3.25),
        {"layers": 24, "experts": 72, "ff": 1024},
    )

    # Hybrid 2c: 24L x 64E x FF=1024 (6.78 GiB in pure Q4_K!)
    apply_expert_keep_counts([64] * 24, exp_reap)
    apply_ff_width([1024] * 24)
    record(
        "hybrid_24L_64E_ff1024",
        "hybrid",
        estimate_gguf_gib(24, [64] * 24, 1024),
        estimate_gguf_gib(24, [64] * 24, 1024, bpw_gu=3.25, bpw_dn=3.25),
        {"layers": 24, "experts": 64, "ff": 1024},
    )

    # Hybrid 3: 24L x NonUnif(48/96/80) x FF=1024 (8.20 GiB in pure Q4_K!)
    apply_expert_keep_counts(nu_80, exp_reap)
    apply_ff_width([1024] * 24)
    record(
        "hybrid_24L_nu48_96_80_ff1024",
        "hybrid",
        estimate_gguf_gib(24, nu_80, 1024),
        estimate_gguf_gib(24, nu_80, 1024, bpw_gu=3.25, bpw_dn=3.25),
        {"layers": 24, "experts": nu_80, "ff": 1024},
    )

    # Hybrid 4: 24L x 96E x FF=1024 (9.62 GiB in pure Q4_K, 7.26 GiB in Q3!)
    apply_expert_keep_counts([96] * 24, exp_reap)
    apply_ff_width([1024] * 24)
    record(
        "hybrid_24L_96E_ff1024",
        "hybrid",
        estimate_gguf_gib(24, [96] * 24, 1024),
        estimate_gguf_gib(24, [96] * 24, 1024, bpw_gu=3.25, bpw_dn=3.25),
        {"layers": 24, "experts": 96, "ff": 1024},
    )

    # Hybrid 5: 20L (drop 1/blk) x 96E x FF=1024 (8.10 GiB in pure Q4_K!)
    apply_expert_keep_counts([96] * 24, exp_reap)
    apply_ff_width([1024] * 24)
    m5 = eval_layer_bypass(per_block_best1, [], n_passes=3)
    q4_5 = estimate_gguf_gib(20, [96] * 20, 1024)
    q3_5 = estimate_gguf_gib(20, [96] * 20, 1024, bpw_gu=3.25, bpw_dn=3.25)
    results.append({"name": "hybrid_20L_96E_ff1024", "family": "hybrid", "q4_gib": q4_5, "q3_gib": q3_5, **m5, "meta": {"drop_full": per_block_best1, "experts": 96, "ff": 1024}})
    print(f"[sweep] {'hybrid_20L_96E_ff1024':36s} | Q4={q4_5:5.2f}G Q3={q3_5:5.2f}G | KL={m5['kl']:7.4f} PPL={m5['ppl']:6.3f} top1={m5['top1']:.4f}", flush=True)

    # Hybrid 6: 24L (drop 4 prelude MLPs) x 96E (remaining 20) x FF=1024 (8.20 GiB Q4_K!)
    restore_routers()
    apply_expert_keep_counts([96] * 24, exp_reap)
    apply_ff_width([1024] * 24)
    d4_mlp = [x["layer"] for x in mlp_sorted[:4]]
    m6 = eval_layer_bypass([], d4_mlp, n_passes=3)
    exps6 = [0 if li in d4_mlp else 96 for li in range(24)]
    q4_6 = estimate_gguf_gib(24, exps6, 1024)
    q3_6 = estimate_gguf_gib(24, exps6, 1024, bpw_gu=3.25, bpw_dn=3.25)
    results.append({"name": "hybrid_drop4mlp_96E_ff1024", "family": "hybrid", "q4_gib": q4_6, "q3_gib": q3_6, **m6, "meta": {"drop_mlp": d4_mlp, "experts": 96, "ff": 1024}})
    print(f"[sweep] {'hybrid_drop4mlp_96E_ff1024':36s} | Q4={q4_6:5.2f}G Q3={q3_6:5.2f}G | KL={m6['kl']:7.4f} PPL={m6['ppl']:6.3f} top1={m6['top1']:.4f}", flush=True)

    restore_routers()
    restore_down()

    out = {"results": results}
    (diag_path / "zeroshot_sweep.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    receipt = append_cost_receipt(
        job_name="exp1_zeroshot_sweep",
        gpu="H200",
        seconds=time.time() - t0,
        cpu=8,
        memory_gib=96,
        notes=f"evaluated {len(results)} zero-shot configs across 5 axes",
    )
    vol.commit()
    out["receipt"] = receipt
    return out


@app.local_entrypoint()
def main():
    out_dir = Path("/Users/jake/src/open_src/inkling-compress/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_zeroshot_sweep.remote()
    (out_dir / "exp1_zeroshot_sweep.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("SWEEP DONE! Receipt:", res["receipt"])
