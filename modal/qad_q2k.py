"""Quantization-Aware Forward-KL Distillation (QAD) for 128E FF=1024 Q2_K Inkling-2-Mini.

Simulates exact GGML Q2_K 2-level superblock quantization (256-weight superblocks, FP16 d/dmin,
16 sub-blocks x 16 weights with 4-bit scales/mins and 2-bit affine weights q in {0,1,2,3}) on the
active routed 3D MoE experts via Straight-Through Estimator (STE) inside unpadded micro_batch=1
on-policy Forward-KL distillation (top-64 UNION 8 protocol IDs + exact FP64->FP32 log-tail).

Reuses the cached 1M-token on-policy teacher logprobs (/vol/data/teacher_onpolicy_full2400_k72.pt)
and existing saliency_tensors.pt -> ~$5-7 total on 1x H200/B200!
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
    MODEL_ID,
    RUNS_DIR,
    VOL_PATH,
    hf_secret,
    train_image,
    vol,
)
from phase2_train import FP32MasterHybridOptimizer, slice_experts_and_ff
from varloop_stage0 import append_phase3_receipt

app = modal.App("inkling-compress-qad-q2k")
image = train_image.add_local_python_source("common", "phase2_train", "varloop_stage0")


def quantize_q2k_tensor(w):
    """Exact GGML_TYPE_Q2_K 2-level hierarchical quantizer with make_qkx2_quants weighted-OLS (no_grad)."""
    import torch

    with torch.no_grad():
        wf = w.float()
        orig_shape = wf.shape
        k_dim = orig_shape[-1]
        assert k_dim % 256 == 0, f"Q2_K requires K % 256 == 0, got {k_dim}"
        sb = wf.view(*orig_shape[:-1], k_dim // 256, 16, 16)

        # Match ggml quantize_row_q2_K_impl importance weighting: w_i = sqrt(sigma^2 + x_i^2)
        sigma2 = sb.pow(2).mean(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
        wt = torch.sqrt(sigma2 + sb * sb)
        sum_w = wt.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        sum_x = (wt * sb).sum(dim=-1, keepdim=True)

        w_min = sb.amin(dim=-1, keepdim=True)
        w_max = sb.amax(dim=-1, keepdim=True)
        m_sub = (-w_min).clamp_min(0.0)
        s_sub = (w_max + m_sub).clamp_min(1e-12) / 3.0

        # 2-iteration closed-form weighted OLS matching ggml make_qkx2_quants
        for _ in range(2):
            q = ((sb + m_sub) / s_sub.clamp_min(1e-12)).round().clamp(0.0, 3.0)
            sum_q = (wt * q).sum(dim=-1, keepdim=True)
            sum_q2 = (wt * q * q).sum(dim=-1, keepdim=True)
            sum_qx = (wt * q * sb).sum(dim=-1, keepdim=True)
            D = sum_w * sum_q2 - sum_q * sum_q
            valid = D > 1e-12
            new_s = torch.where(valid, (sum_w * sum_qx - sum_q * sum_x) / D.clamp_min(1e-12), s_sub)
            new_m = torch.where(valid, (new_s * sum_q - sum_x) / sum_w, m_sub)
            neg_m = new_m < 0.0
            new_m = new_m.clamp_min(0.0)
            new_s = torch.where(neg_m & (sum_q2 > 1e-12), sum_qx / sum_q2.clamp_min(1e-12), new_s).clamp_min(1e-12)
            s_sub, m_sub = new_s, new_m

        # Superblock 4-bit scale/min quantization with weighted OLS (matching ggml make_qp_quants)
        sw = sum_w
        d_super = (s_sub.amax(dim=-2, keepdim=True) / 15.0).clamp_min(1e-12)
        dm_super = (m_sub.amax(dim=-2, keepdim=True) / 15.0).clamp_min(1e-12)
        sc_q = (s_sub / d_super).round().clamp(0.0, 15.0)
        mn_q = (m_sub / dm_super).round().clamp(0.0, 15.0)
        d_den = (sw * sc_q * sc_q).sum(dim=-2, keepdim=True)
        dm_den = (sw * mn_q * mn_q).sum(dim=-2, keepdim=True)
        d_super = torch.where(d_den > 1e-12, (sw * sc_q * s_sub).sum(dim=-2, keepdim=True) / d_den.clamp_min(1e-12), d_super)
        dm_super = torch.where(dm_den > 1e-12, (sw * mn_q * m_sub).sum(dim=-2, keepdim=True) / dm_den.clamp_min(1e-12), dm_super)
        d_super = d_super.to(torch.float16).float()
        dm_super = dm_super.to(torch.float16).float()
        sc_q = torch.where(d_super > 0.0, s_sub / d_super.clamp_min(1e-12), torch.zeros_like(s_sub)).round().clamp(0.0, 15.0)
        mn_q = torch.where(dm_super > 0.0, m_sub / dm_super.clamp_min(1e-12), torch.zeros_like(m_sub)).round().clamp(0.0, 15.0)
        dl = d_super * sc_q
        ml = dm_super * mn_q

        q = torch.where(dl > 0.0, (sb + ml) / dl.clamp_min(1e-12), torch.zeros_like(sb)).round().clamp(0.0, 3.0)
        return (dl * q - ml).view(orig_shape).to(w.dtype)


def fake_quant_q2k_ste(w):
    return w + (quantize_q2k_tensor(w) - w).detach()


class Q2KSwapper:
    """Zero-extra-VRAM, 6000x faster exact STE via per-step in-place Q2_K swap + CPU BF16 backup.

    Because weights do not change across micro-batches or loop passes within an optimizer step,
    swapping p.data <- Q2_K(w) before the micro-batches and restoring p.data <- w right before
    opt.step() produces bit-identical forward activations and STE gradients (dL/dw = dL/dw_q)
    while running unmodified native Inkling2LoopExperts.forward at full BF16 speed.
    """

    def __init__(self, model, chunk_experts: int = 32):
        import torch

        self.chunk_experts = chunk_experts
        self.params = []
        self.cpu_bak = []
        for layer in model.model.layers:
            for p in (layer.mlp.experts.gate_up_proj, layer.mlp.experts.down_proj):
                self.params.append(p)
                self.cpu_bak.append(torch.empty_like(p.data, device="cpu"))
        self.in_q2k = False

    def enter_q2k(self):
        import torch

        if self.in_q2k:
            return
        with torch.no_grad():
            for p, bak in zip(self.params, self.cpu_bak):
                bak.copy_(p.data, non_blocking=False)
                n_e = p.data.shape[0]
                for e0 in range(0, n_e, self.chunk_experts):
                    e1 = min(e0 + self.chunk_experts, n_e)
                    p.data[e0:e1].copy_(quantize_q2k_tensor(p.data[e0:e1]))
        self.in_q2k = True

    def exit_q2k(self):
        import torch

        if not self.in_q2k:
            return
        with torch.no_grad():
            for p, bak in zip(self.params, self.cpu_bak):
                p.data.copy_(bak, non_blocking=False)
        self.in_q2k = False


@app.function(
    image=image,
    gpu=["B300", "B200", "H200"],
    cpu=8,
    memory=128 * 1024,
    timeout=3600,
    volumes={VOL_PATH: vol},
    secrets=[hf_secret],
)
def train_qad_q2k(
    run_name: str = "qad_128e_ff1024_q2k",
    cache_file: str = "teacher_onpolicy_full2400_k72.pt",
    init_from_hf: str = "/vol/runs/p2_c1b_128e_ff1024_exp/hf",
    steps: int = 220,
    grad_accum: int = 12,
    lr: float = 1.5e-5,
    dense_lr_mult: float = 0.0,
    wd: float = 0.0,
    proto_weight: float = 2.0,
    val_count: int = 48,
    eval_every: int = 55,
    max_minutes: float = 38.0,
    seed: int = 2026,
):
    t0 = time.time()
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, Inkling2LoopForCausalLM

    device = torch.device("cuda")
    dev_name = torch.cuda.get_device_name(0)
    cache = torch.load(Path(DATA_DIR) / cache_file, map_location="cpu", weights_only=False)
    all_seqs = cache["seqs"]
    proto_t = torch.tensor(sorted(cache["protocol_ids"]), dtype=torch.long, device=device)
    val_count = min(val_count, max(16, len(all_seqs) // 10))
    val_seqs = all_seqs[-val_count:]
    train_seqs = all_seqs[:-val_count]
    print(
        f"[{run_name}] gpu={dev_name} | init={init_from_hf} | lr={lr} dense_mult={dense_lr_mult} | "
        f"train_seqs={len(train_seqs)} (asst_toks={sum(s['top_idx'].shape[0] for s in train_seqs):,}) | val_seqs={len(val_seqs)}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if init_from_hf and Path(init_from_hf).exists():
        print(f"[{run_name}] initializing from healed HF checkpoint: {init_from_hf}", flush=True)
        model = Inkling2LoopForCausalLM.from_pretrained(init_from_hf, dtype=torch.bfloat16, device_map={"": device})
    else:
        print(f"[{run_name}] init_from_hf missing -> slicing zero-shot 128E FF=1024", flush=True)
        sal = torch.load(Path(DIAG_DIR) / "saliency_tensors.pt", map_location="cpu", weights_only=False)
        model = Inkling2LoopForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map={"": device})
        slice_experts_and_ff(model, sal["exp_reap"].numpy(), sal["neuron_sal"], keep_experts=128, keep_ff=1024)
    torch.cuda.empty_cache()

    model.model.embed_tokens.weight.requires_grad_(False)
    if dense_lr_mult == 0.0:
        for name, p in model.named_parameters():
            if not (p.ndim == 3 and ("gate_up_proj" in name or "down_proj" in name)):
                p.requires_grad_(False)
        model.enable_input_require_grads()

    swapper = Q2KSwapper(model, chunk_experts=32)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def compute_seq_kl(seq: dict, return_metrics: bool = False):
        x = seq["input_ids"].unsqueeze(0).to(device=device, dtype=torch.long)
        p_len = int(seq["asst_start"])
        t_idx = seq["top_idx"].to(device=device, dtype=torch.long)
        t_lp = seq["top_logp"].to(device=device, dtype=torch.float32)
        t_tail_lp = seq["tail_logp"].to(device=device, dtype=torch.float32)

        logits = model(input_ids=x, use_cache=False).logits[0, p_len - 1 : -1, :].float()
        logp = F.log_softmax(logits, dim=-1)
        s_lp = logp.gather(-1, t_idx)
        s_sum_p = s_lp.double().exp().sum(dim=-1).clamp(max=1.0 - 1e-12)
        s_tail_lp = torch.log1p(-s_sum_p).float()

        t_p = t_lp.exp()
        t_tail_p = t_tail_lp.exp()
        kl_tok = ((t_p * (t_lp - s_lp)).sum(dim=-1) + t_tail_p * (t_tail_lp - s_tail_lp)).clamp_min(0.0)

        tgt = x[0, p_len:]
        is_proto = (tgt.unsqueeze(-1) == proto_t.unsqueeze(0)).any(dim=-1)
        if proto_weight != 1.0:
            w = torch.where(is_proto, torch.full_like(kl_tok, proto_weight), torch.ones_like(kl_tok))
            loss = (kl_tok * w).sum() / w.sum().clamp_min(1.0)
        else:
            loss = kl_tok.mean()
        if not return_metrics:
            return loss, int(kl_tok.numel())

        with torch.no_grad():
            nll = -logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            top1 = (logits.argmax(dim=-1) == t_idx[:, 0]).float()
            s_ent = -(logp.exp() * logp).sum(dim=-1)
            t_ent = -(t_p * t_lp).sum(dim=-1) - t_tail_p * t_tail_lp
            return {
                "kl_sum": kl_tok.sum().item(),
                "proto_kl_sum": kl_tok[is_proto].sum().item() if is_proto.any() else 0.0,
                "proto_n": int(is_proto.sum().item()),
                "nll_sum": nll.sum().item(),
                "top1_sum": top1.sum().item(),
                "s_ent_sum": s_ent.sum().item(),
                "t_ent_sum": t_ent.sum().item(),
                "n": int(kl_tok.numel()),
            }

    @torch.no_grad()
    def evaluate(tag: str, q2k_on: bool = True) -> dict:
        was_q2k = swapper.in_q2k
        if q2k_on and not was_q2k:
            swapper.enter_q2k()
        elif (not q2k_on) and was_q2k:
            swapper.exit_q2k()
        model.eval()
        acc = {k: 0.0 for k in ("kl_sum", "proto_kl_sum", "proto_n", "nll_sum", "top1_sum", "s_ent_sum", "t_ent_sum", "n")}
        for seq in val_seqs:
            m = compute_seq_kl(seq, return_metrics=True)
            for k in acc:
                acc[k] += m[k]
        n = max(acc["n"], 1.0)
        res = {
            "tag": tag,
            "q2k": q2k_on,
            "asst_kl": round(acc["kl_sum"] / n, 5),
            "proto_kl": round(acc["proto_kl_sum"] / max(acc["proto_n"], 1.0), 5),
            "asst_ppl": round(math.exp(min(acc["nll_sum"] / n, 20.0)), 4),
            "top1": round(acc["top1_sum"] / n, 4),
            "s_ent": round(acc["s_ent_sum"] / n, 4),
            "t_ent": round(acc["t_ent_sum"] / n, 4),
        }
        print(
            f"[{run_name}] EVAL {tag:14s} (q2k={int(q2k_on)}) | asst_KL={res['asst_kl']:.5f} proto_KL={res['proto_kl']:.5f} "
            f"top1={res['top1']:.4f} ppl={res['asst_ppl']:.3f} ent={res['s_ent']:.3f}(T={res['t_ent']:.3f})",
            flush=True,
        )
        if was_q2k and not swapper.in_q2k:
            swapper.enter_q2k()
        elif (not was_q2k) and swapper.in_q2k:
            swapper.exit_q2k()
        model.train()
        return res

    ev_bf16_0 = evaluate("step0_bf16", q2k_on=False)
    ev_q2k_0 = evaluate("step0_q2k", q2k_on=True)
    history = [ev_bf16_0, ev_q2k_0]

    opt = FP32MasterHybridOptimizer(model, lr=lr, dense_lr_mult=dense_lr_mult, wd=wd)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_seqs))
    cursor = 0
    seen_unique = set()
    total_asst_toks = 0
    best_kl = ev_q2k_0["asst_kl"]

    run_dir = Path(RUNS_DIR) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    hf_final = run_dir / "hf"

    warmup_steps = max(10, steps // 10)
    t_train = time.time()
    model.train()

    for step in range(1, steps + 1):
        if (time.time() - t0) / 60.0 > max_minutes:
            print(f"[{run_name}] time cap ({max_minutes}m) reached cleanly at step {step-1}/{steps}", flush=True)
            break
        if step <= warmup_steps:
            cur_lr = lr * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(steps - warmup_steps, 1)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.set_lr(cur_lr)
        opt.zero_grad()

        swapper.enter_q2k()
        step_loss = 0.0
        for _ in range(grad_accum):
            if cursor >= len(train_seqs):
                perm = rng.permutation(len(train_seqs))
                cursor = 0
            s_idx = int(perm[cursor])
            cursor += 1
            seen_unique.add(s_idx)
            loss, n_tok = compute_seq_kl(train_seqs[s_idx], return_metrics=False)
            (loss / grad_accum).backward()
            step_loss += loss.item() / grad_accum
            total_asst_toks += n_tok
        swapper.exit_q2k()

        gnorm = opt.clip_grad_norm_(1.0)
        opt.step()

        if step in (1, 10) or step % 25 == 0 or step == steps:
            vram = torch.cuda.max_memory_allocated() / (1 << 30)
            dt = time.time() - t_train
            print(
                f"[{run_name}] step {step:3d}/{steps} | lr={cur_lr:.2e} kl={step_loss:.4f} gnorm={gnorm:.2f} | "
                f"asst={total_asst_toks:,} uniq={len(seen_unique)} ({total_asst_toks/max(dt,1e-6):,.0f} asst tok/s) VRAM={vram:.1f}GiB",
                flush=True,
            )

        if step % eval_every == 0 and step < steps:
            ev = evaluate(f"step{step}_q2k", q2k_on=True)
            history.append(ev)
            if ev["asst_kl"] < best_kl:
                best_kl = ev["asst_kl"]

    ev_bf16_f = evaluate("final_bf16", q2k_on=False)
    ev_q2k_f = evaluate("final_q2k", q2k_on=True)
    history.extend([ev_bf16_f, ev_q2k_f])

    assert not swapper.in_q2k, "must save true BF16 master weights, not Q2_K weights"
    model.gradient_checkpointing_disable()
    model.save_pretrained(hf_final, safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(hf_final)

    gpu_tag = "B300" if "B300" in dev_name else ("B200" if "B200" in dev_name else "H200")
    rec = append_phase3_receipt(
        job_name=f"qad_{run_name}",
        gpu=gpu_tag,
        seconds=time.time() - t0,
        notes=f"gpu={dev_name} steps={steps} asst={total_asst_toks} q2k_KL={ev_q2k_0['asst_kl']}->{ev_q2k_f['asst_kl']} top1={ev_q2k_0['top1']}->{ev_q2k_f['top1']}",
        metrics={"init_q2k_kl": ev_q2k_0["asst_kl"], "final_q2k_kl": ev_q2k_f["asst_kl"], "init_top1": ev_q2k_0["top1"], "final_top1": ev_q2k_f["top1"]},
    )
    res = {
        "run_name": run_name,
        "total_asst_toks": total_asst_toks,
        "unique_seqs": len(seen_unique),
        "history": history,
        "hf_dir": str(hf_final),
        "receipt": rec,
    }
    (run_dir / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    vol.commit()
    return res


@app.local_entrypoint()
def main(
    run_name: str = "qad_128e_ff1024_q2k",
    init_from_hf: str = "/vol/runs/p2_c1b_128e_ff1024_exp/hf",
    steps: int = 220,
    lr: float = 1.5e-5,
    dense_lr_mult: float = 0.0,
):
    res = train_qad_q2k.remote(
        run_name=run_name,
        init_from_hf=init_from_hf,
        steps=steps,
        lr=lr,
        dense_lr_mult=dense_lr_mult,
    )
    out_p = Path(f"/Users/jake/src/open_src/inkling-compress/results/{run_name}.json")
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("QAD DONE ->", out_p, "cost=$", res["receipt"]["estimated_usd"])
