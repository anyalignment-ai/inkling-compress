"""Phase 1 Exp 1.1: Cache Inkling-2-Mini on Modal Volume + Full Architecture Sensitivity Diagnostics.

Budget: ~$0.05 CPU cache + ~$0.80-$1.20 H200 diagnostics (< $1.50 total).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import modal

from common import (
    DATA_DIR,
    DIAG_DIR,
    HF_CACHE_DIR,
    MODEL_ID,
    VOL_PATH,
    append_cost_receipt,
    hf_secret,
    train_image,
    vol,
)

app = modal.App("inkling-compress-exp1-diag")
image = train_image.add_local_python_source("common")


@app.function(
    image=image,
    cpu=4,
    memory=16 * 1024,
    timeout=1800,
    volumes={VOL_PATH: vol},
    secrets=[hf_secret],
)
def cache_model_and_check():
    t0 = time.time()
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, Inkling2LoopForCausalLM

    print(f"torch={torch.__version__} transformers={transformers.__version__}", flush=True)
    snap = snapshot_download(
        repo_id=MODEL_ID,
        ignore_patterns=["mtp.safetensors", "*.md"],
    )
    tok = AutoTokenizer.from_pretrained(snap)
    print(f"snapshot={snap} vocab={len(tok)} Inkling2LoopForCausalLM={Inkling2LoopForCausalLM}", flush=True)
    vol.commit()
    receipt = append_cost_receipt(
        job_name="exp1_cache_model",
        gpu="cpu",
        seconds=time.time() - t0,
        cpu=4,
        memory_gib=16,
        notes=f"cached {MODEL_ID}",
    )
    return {"snapshot": snap, "receipt": receipt}


@app.function(
    image=image,
    gpu="H200",
    cpu=8,
    memory=96 * 1024,
    timeout=3600,
    volumes={VOL_PATH: vol},
    secrets=[hf_secret],
)
def run_diagnostics(calib_max_seqs: int = 96, eval_max_seqs: int = 48, seq_len: int = 768):
    """Collect complete layer, MLP, expert (REAP/freq/similarity), neuron, and hidden-dim diagnostics."""
    t0 = time.time()
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, Inkling2LoopForCausalLM

    torch.set_grad_enabled(False)
    device = torch.device("cuda")
    print(f"[diag] loading {MODEL_ID} in bf16 on {torch.cuda.get_device_name(0)}...", flush=True)
    t_load = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = Inkling2LoopForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map={"": device},
    )
    model.eval()
    cfg = model.config
    print(
        f"[diag] loaded in {time.time() - t_load:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB | "
        f"layers={cfg.num_hidden_layers} exp={cfg.n_routed_experts} ff={cfg.moe_intermediate_size} "
        f"loop=[{cfg.loop_layer_index_start},{cfg.loop_layer_index_end})x{cfg.loop_num_passes}",
        flush=True,
    )

    def load_tokenized(path: Path, max_seqs: int, max_len: int) -> list[torch.Tensor]:
        seqs = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if len(seqs) >= max_seqs:
                break
            row = json.loads(line)
            msgs = row["messages"]
            try:
                text = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False
                )
            except Exception:
                text = "\n\n".join(f"{m['role']}: {m['content']}" for m in msgs)
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) < 64:
                continue
            ids = ids[:max_len]
            seqs.append(torch.tensor(ids, dtype=torch.long))
        return seqs

    calib_seqs = load_tokenized(Path(DATA_DIR) / "calib_160.jsonl", calib_max_seqs, seq_len)
    eval_seqs = load_tokenized(Path(DATA_DIR) / "ppl_kl_eval_48.jsonl", eval_max_seqs, seq_len)
    print(
        f"[diag] calib_seqs={len(calib_seqs)} (toks={sum(len(s) for s in calib_seqs)}), "
        f"eval_seqs={len(eval_seqs)} (toks={sum(len(s) for s in eval_seqs)})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 1. Baseline teacher eval logits (top-64 logprobs saved for fast KL)
    # ------------------------------------------------------------------
    def eval_pass(seqs: list[torch.Tensor], ref_cache: list[dict] | None = None, batch_size: int = 4):
        total_nll = 0.0
        total_toks = 0
        total_kl = 0.0
        total_top1 = 0
        out_cache = [] if ref_cache is None else None
        idx_base = 0
        for b0 in range(0, len(seqs), batch_size):
            batch = seqs[b0 : b0 + batch_size]
            max_l = max(len(s) for s in batch)
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            inp = torch.full((len(batch), max_l), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((len(batch), max_l), dtype=torch.long, device=device)
            for i, s in enumerate(batch):
                inp[i, : len(s)] = s
                mask[i, : len(s)] = 1
            out = model(input_ids=inp, attention_mask=mask, use_cache=False)
            logits = out.logits[:, :-1, :].float()  # (B, L-1, V)
            for i, s in enumerate(batch):
                L = len(s) - 1
                l_i = logits[i, :L, :]
                tgt = inp[i, 1 : L + 1]
                logp = F.log_softmax(l_i, dim=-1)
                nll = -logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum().item()
                total_nll += nll
                total_toks += L
                if ref_cache is None:
                    topv, topi = torch.topk(logp, k=64, dim=-1)
                    out_cache.append({"top_idx": topi.cpu().to(torch.int32), "top_logp": topv.cpu().to(torch.float16)})
                else:
                    ref = ref_cache[idx_base + i]
                    r_idx = ref["top_idx"].to(device=device, dtype=torch.long)
                    r_logp = ref["top_logp"].to(device=device, dtype=torch.float32)
                    r_p = r_logp.exp()
                    # Renormalize top-64 teacher mass (~99%+ of prob mass) for tight KL estimate
                    r_p = r_p / r_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                    s_logp = logp.gather(-1, r_idx)
                    kl = (r_p * (r_p.clamp_min(1e-12).log() - s_logp)).sum(dim=-1).sum().item()
                    total_kl += kl
                    top1 = (l_i.argmax(dim=-1) == r_idx[:, 0]).sum().item()
                    total_top1 += top1
            idx_base += len(batch)
        res = {
            "ce": total_nll / max(total_toks, 1),
            "ppl": math.exp(min(total_nll / max(total_toks, 1), 20.0)),
            "tokens": total_toks,
        }
        if ref_cache is not None:
            res["kl_top64"] = total_kl / max(total_toks, 1)
            res["top1_agree"] = total_top1 / max(total_toks, 1)
        return res, out_cache

    base_res, teacher_cache = eval_pass(eval_seqs, ref_cache=None, batch_size=4)
    print(f"[diag] BASELINE eval: CE={base_res['ce']:.4f} PPL={base_res['ppl']:.3f} toks={base_res['tokens']}", flush=True)

    diag_path = Path(DIAG_DIR)
    diag_path.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"eval_seqs": eval_seqs, "teacher_cache": teacher_cache, "baseline": base_res},
        diag_path / "teacher_eval_cache.pt",
    )

    # Quick sanity check: generate 40 tokens to verify BF16 dequantization is coherent!
    test_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Write a 1-line Python function to reverse a string."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    gen_in = tokenizer(test_prompt, return_tensors="pt").to(device)
    gen_out = model.generate(**gen_in, max_new_tokens=64, do_sample=False)
    sample_text = tokenizer.decode(gen_out[0][gen_in["input_ids"].shape[1] :], skip_special_tokens=False)
    print(f"[diag] SANITY GEN: {sample_text[:300]!r}", flush=True)

    # ------------------------------------------------------------------
    # 2. Loop-pass count zero-shot probe (1, 2, 3, 4 passes)
    # ------------------------------------------------------------------
    eval_probe = eval_seqs[:16]
    teacher_probe = teacher_cache[:16]
    loop_ablation = {}
    orig_passes = cfg.loop_num_passes
    for npass in [1, 2, 3, 4]:
        cfg.loop_num_passes = npass
        r, _ = eval_pass(eval_probe, ref_cache=teacher_probe, batch_size=4)
        loop_ablation[str(npass)] = r
        print(f"[diag] loop_passes={npass}: CE={r['ce']:.4f} KL={r['kl_top64']:.4f} top1={r['top1_agree']:.3f}", flush=True)
    cfg.loop_num_passes = orig_passes

    # ------------------------------------------------------------------
    # 3. Single-layer bypass sensitivity (Full layer vs MLP-only) for all 24 physical layers
    # ------------------------------------------------------------------
    # Note: for block-boundary layers (0, 6, 12, 18), full-layer bypass still appends block_residual to block_states
    # in Inkling2LoopTextModel.forward; to test removing a layer's delta cleanly we zero out attn+mlp outputs.
    layer_sens = []
    for li in range(cfg.num_hidden_layers):
        layer = model.model.layers[li]
        is_loop = cfg.loop_layer_index_start <= li < cfg.loop_layer_index_end
        is_full = cfg.layer_types[li] != "hybrid_sliding"

        # 3a. MLP-only bypass (sets mlp output to 0)
        def _zero_mlp(mod, inp, out):
            return torch.zeros_like(out)

        h_mlp = layer.post_mlp_convolution.register_forward_hook(_zero_mlp)
        r_mlp, _ = eval_pass(eval_probe, ref_cache=teacher_probe, batch_size=4)
        h_mlp.remove()

        # 3b. Full layer bypass (sets both post_attn_conv and post_mlp_conv outputs to 0)
        h_attn = layer.post_attention_convolution.register_forward_hook(_zero_mlp)
        h_mlp = layer.post_mlp_convolution.register_forward_hook(_zero_mlp)
        r_full, _ = eval_pass(eval_probe, ref_cache=teacher_probe, batch_size=4)
        h_attn.remove()
        h_mlp.remove()

        entry = {
            "layer": li,
            "region": "loop" if is_loop else ("prelude" if li < cfg.loop_layer_index_start else "postlude"),
            "attn_type": "full" if is_full else "swa",
            "is_block_boundary": (li % cfg.n_layers_per_attn_res_block == 0),
            "mlp_bypass_kl": round(r_mlp["kl_top64"], 5),
            "mlp_bypass_ce": round(r_mlp["ce"], 5),
            "mlp_bypass_top1": round(r_mlp["top1_agree"], 4),
            "full_bypass_kl": round(r_full["kl_top64"], 5),
            "full_bypass_ce": round(r_full["ce"], 5),
            "full_bypass_top1": round(r_full["top1_agree"], 4),
        }
        layer_sens.append(entry)
        print(
            f"[diag] L{li:02d} ({entry['region']:8s} {entry['attn_type']:4s} bnd={int(entry['is_block_boundary'])}): "
            f"MLP_KL={entry['mlp_bypass_kl']:.4f} FULL_KL={entry['full_bypass_kl']:.4f} "
            f"(top1 mlp={entry['mlp_bypass_top1']:.3f} full={entry['full_bypass_top1']:.3f})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 4. Collect REAP expert saliency, frequency, FFN neuron saliency, and hidden-dim saliency
    #    over calib_seqs (coding + tool-calling + SWE diffs)
    # ------------------------------------------------------------------
    n_layers = cfg.num_hidden_layers
    n_exp = cfg.n_routed_experts
    ff = cfg.moe_intermediate_size
    E = cfg.hidden_size

    exp_freq = torch.zeros((n_layers, n_exp), dtype=torch.float64, device=device)
    exp_gate_sum = torch.zeros((n_layers, n_exp), dtype=torch.float64, device=device)
    exp_reap = torch.zeros((n_layers, n_exp), dtype=torch.float64, device=device)
    # Per-pass frequency for loop layers (to see if experts specialize across passes 1/2/3!)
    loop_pass_freq = torch.zeros((3, n_layers, n_exp), dtype=torch.float64, device=device)
    # Per-expert FFN intermediate neuron saliency: E[g * |act_j| * ||W_down[:, j]||_2]
    neuron_sal = torch.zeros((n_layers, n_exp, ff), dtype=torch.float32, device=device)
    # Hidden-dim saliency across layers (RMS activation norm)
    hidden_rms = torch.zeros((n_layers, E), dtype=torch.float64, device=device)
    layer_call_count = [0] * n_layers

    # Precompute column L2 norms of down_proj: shape (n_layers, n_exp, ff)
    # Check down_proj shape: (n_exp, E, ff)
    down_col_norms = []
    for li in range(n_layers):
        dp = model.model.layers[li].mlp.experts.down_proj  # (n_exp, E, ff)
        down_col_norms.append(dp.float().norm(dim=1))  # (n_exp, ff)

    # Hook each SparseMoeBlock directly to capture exact router weights, REAP, and intermediate activations
    hooks = []
    gate_beta = cfg.mlp_gate_softcap
    up_beta = cfg.mlp_up_softcap

    def make_moe_hook(li: int):
        mlp = model.model.layers[li].mlp
        dnorm = down_col_norms[li]

        def hook(mod, args):
            (x,) = args  # (B, S, E)
            # Determine pass index (0, 1, 2) for loop layers based on call count modulo 3
            p_idx = layer_call_count[li] % 3 if (cfg.loop_layer_index_start <= li < cfg.loop_layer_index_end) else 0
            layer_call_count[li] += 1

            flat = x.reshape(-1, E)  # (T, E)
            hidden_rms[li] += (flat.float() ** 2).sum(dim=0).double()

            _, routing_weights, selected_experts = mod.gate(flat)  # (T, K), (T, K)
            # Frequency and gate mass
            flat_idx = selected_experts.reshape(-1)
            flat_w = routing_weights.reshape(-1).double()
            ones = torch.ones_like(flat_w)
            exp_freq[li].scatter_add_(0, flat_idx, ones)
            exp_gate_sum[li].scatter_add_(0, flat_idx, flat_w)
            loop_pass_freq[p_idx, li].scatter_add_(0, flat_idx, ones)

            # Compute per-expert intermediate activation & output norm for REAP + neuron saliency
            gu_w = mod.experts.gate_up_proj  # (n_exp, 2*ff, E)
            dn_w = mod.experts.down_proj  # (n_exp, E, ff)
            # Process active experts that appeared in this batch
            uniq_e = torch.unique(flat_idx)
            for e_t in uniq_e:
                e = int(e_t.item())
                mask_e = selected_experts == e  # (T, K)
                tok_pos, k_pos = torch.where(mask_e)
                if tok_pos.numel() == 0:
                    continue
                x_e = flat[tok_pos]  # (n, E)
                w_e = routing_weights[tok_pos, k_pos].float()  # (n,)
                gu = F.linear(x_e, gu_w[e]).float()  # (n, 2*ff)
                g_pre, u_pre = gu.chunk(2, dim=-1)
                # Inkling2 SiTU softcapped SwiGLU:
                # gate_act = beta * tanh(g/beta) * sigmoid(g) ; up_act = lam * tanh(u/lam)
                g_cap = gate_beta * torch.tanh(g_pre / gate_beta)
                u_cap = up_beta * torch.tanh(u_pre / up_beta)
                act = g_cap * torch.sigmoid(g_pre) * u_cap  # (n, ff)
                # Neuron saliency: sum_n w_e * |act| * ||W_down[:, j]||_2
                neuron_sal[li, e] += (w_e.unsqueeze(-1) * act.abs()).sum(dim=0) * dnorm[e]
                # Output norm for REAP: sum_n w_e * ||W_down @ act||_2
                out_e = F.linear(act.to(dn_w.dtype), dn_w[e]).float()  # (n, E)
                exp_reap[li, e] += (w_e * out_e.norm(dim=-1)).sum().double()

        return hook

    for li in range(n_layers):
        hooks.append(model.model.layers[li].mlp.register_forward_pre_hook(make_moe_hook(li)))

    t_cal = time.time()
    for bi, seq in enumerate(calib_seqs):
        inp = seq.unsqueeze(0).to(device)
        _ = model(input_ids=inp, use_cache=False)
        if (bi + 1) % 24 == 0:
            print(f"[diag] calib seq {bi + 1}/{len(calib_seqs)} ({time.time()-t_cal:.1f}s)", flush=True)

    for h in hooks:
        h.remove()

    # Save rich diagnostic tensors
    torch.save(
        {
            "exp_freq": exp_freq.cpu(),
            "exp_gate_sum": exp_gate_sum.cpu(),
            "exp_reap": exp_reap.cpu(),
            "loop_pass_freq": loop_pass_freq.cpu(),
            "neuron_sal": neuron_sal.cpu(),
            "hidden_rms": hidden_rms.cpu(),
        },
        diag_path / "saliency_tensors.pt",
    )

    # Summarize expert concentration per layer (e.g., how much REAP mass is in top 64 / 80 / 96 experts!)
    exp_summary = []
    for li in range(n_layers):
        reap_l = exp_reap[li].cpu().numpy()
        freq_l = exp_freq[li].cpu().numpy()
        reap_sorted = np.sort(reap_l)[::-1]
        tot = reap_sorted.sum() + 1e-12
        freq_sorted = np.sort(freq_l)[::-1]
        ftot = freq_sorted.sum() + 1e-12
        # Neuron concentration (fraction of saliency in top 512 / 768 / 1024 neurons per expert, averaged)
        ns = neuron_sal[li].cpu().numpy()  # (128, 1152)
        ns_sorted = np.sort(ns, axis=-1)[:, ::-1]
        ntot = ns_sorted.sum(axis=-1, keepdims=True) + 1e-12
        exp_summary.append(
            {
                "layer": li,
                "zero_freq_experts": int((freq_l == 0).sum()),
                "reap_top64_share": round(float(reap_sorted[:64].sum() / tot), 4),
                "reap_top80_share": round(float(reap_sorted[:80].sum() / tot), 4),
                "reap_top96_share": round(float(reap_sorted[:96].sum() / tot), 4),
                "freq_top64_share": round(float(freq_sorted[:64].sum() / ftot), 4),
                "reap_gini": round(
                    float(
                        np.abs(reap_l[:, None] - reap_l[None, :]).mean() / (2 * (reap_l.mean() + 1e-12))
                    ),
                    4,
                ),
                "neuron_top512_share": round(float((ns_sorted[:, :512].sum(axis=-1) / ntot[:, 0]).mean()), 4),
                "neuron_top768_share": round(float((ns_sorted[:, :768].sum(axis=-1) / ntot[:, 0]).mean()), 4),
                "neuron_top1024_share": round(float((ns_sorted[:, :1024].sum(axis=-1) / ntot[:, 0]).mean()), 4),
            }
        )

    summary = {
        "model_id": MODEL_ID,
        "baseline_eval": base_res,
        "sanity_gen": sample_text[:300],
        "loop_ablation": loop_ablation,
        "layer_sensitivity": layer_sens,
        "expert_and_neuron_summary": exp_summary,
    }
    (diag_path / "diag_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()

    receipt = append_cost_receipt(
        job_name="exp1_diagnostics",
        gpu="H200",
        seconds=time.time() - t0,
        cpu=8,
        memory_gib=96,
        notes=f"calib={len(calib_seqs)} eval={len(eval_seqs)} seq_len={seq_len}",
        metrics={"baseline_ppl": round(base_res["ppl"], 3)},
    )
    vol.commit()
    summary["receipt"] = receipt
    return summary


@app.local_entrypoint()
def main(stage: str = "all"):
    out_dir = Path("/Users/jake/src/open_src/inkling-compress/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    if stage in ("all", "cache"):
        r = cache_model_and_check.remote()
        print("CACHE RESULT:", r)
    if stage in ("all", "diag"):
        s = run_diagnostics.remote()
        (out_dir / "exp1_diag_summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
        print("DIAG DONE! Receipt:", s["receipt"])
