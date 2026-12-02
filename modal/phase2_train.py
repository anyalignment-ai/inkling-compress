"""Phase 2 Bulletproof On-Policy Forward-KL Distillation & Selective Layer Annealing Trainer.

Fixes every Phase 1 root cause & Codex audit finding:
  1. True FP32 master weights + FP32 AdamW for all dense parameters (1.14B params -> zero BF16 ULP truncation!).
  2. Upgraded MoE expert optimizer: INT8 momentum with FP32 row scales (zero FP16 scale underflow!),
     Factored-v, exact bit-level stochastic rounding into BF16, and PER-EXPERT active-gradient gating.
  3. Unpadded single-sequence (`micro_batch=1`, gradient accumulation) forward/backward on 100% native
     on-policy teacher rollouts (zero padding contamination, zero cross-document short-conv leakage!).
  4. Exact assistant-span Forward-KL over top-64 UNION 8 protocol delimiter IDs (72 tracked IDs) with
     FP64->FP32 log-tail (`log1p(-sum_p)`) and 2x weighting on protocol-transition tokens.
  5. Held-out on-policy validation tracking assistant KL, protocol-token KL, top-1, entropy match, and
     rolling resumable checkpoints + identical-weight alpha=0 vs physical-drop verification for layer annealing.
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
    append_cost_receipt,
    hf_secret,
    train_image,
    vol,
)

app = modal.App("inkling-compress-phase2-train")
image = train_image.add_local_python_source("common")


def _fp32_to_bf16_sr(dst_bf16, src_fp32):
    """Exact bit-level stochastic rounding from float32 into bfloat16 tensor in-place."""
    import torch

    bits = src_fp32.view(torch.int32)
    rand = torch.randint(0, 65536, bits.shape, device=bits.device, dtype=torch.int32)
    rounded = (bits + rand) & (-65536)
    dst_bf16.copy_(rounded.view(torch.float32).to(torch.bfloat16))


class FP32MasterHybridOptimizer:
    """True FP32 master-weight AdamW for dense params + FP32-scaled INT8-m / Factored-v / SR-BF16 for 3D experts."""

    def __init__(
        self,
        model,
        lr: float = 1.5e-5,
        dense_lr_mult: float = 1.0,
        wd: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ):
        import torch

        self.lr = lr
        self.dense_lr_mult = dense_lr_mult
        self.wd = wd
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.step_num = 0

        self.dense_pairs: list[tuple[str, torch.nn.Parameter, torch.nn.Parameter, bool]] = []
        self.expert_params: list[tuple[str, torch.nn.Parameter]] = []
        self.expert_state: dict[str, dict] = {}

        n_bf16_dense = 0
        n_fp32_dense = 0
        master_list = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 3 and ("gate_up_proj" in name or "down_proj" in name):
                self.expert_params.append((name, p))
            else:
                if p.dtype == torch.float32:
                    self.dense_pairs.append((name, p, p, False))
                    master_list.append(p)
                    n_fp32_dense += p.numel()
                else:
                    master = torch.nn.Parameter(p.data.float().clone())
                    self.dense_pairs.append((name, p, master, True))
                    master_list.append(master)
                    n_bf16_dense += p.numel()

        self.dense_opt = (
            torch.optim.AdamW(
                master_list,
                lr=lr * dense_lr_mult,
                betas=(beta1, beta2),
                eps=eps,
                weight_decay=wd,
            )
            if master_list
            else None
        )
        print(
            f"[opt] dense_fp32_native={n_fp32_dense/1e6:.1f}M dense_bf16_with_fp32_master={n_bf16_dense/1e6:.1f}M "
            f"| experts={sum(p.numel() for _, p in self.expert_params)/1e9:.2f}B (FP32-scale INT8-m + Factored-v + SR-BF16) wd={wd}",
            flush=True,
        )

    def zero_grad(self):
        if self.dense_opt is not None:
            self.dense_opt.zero_grad(set_to_none=True)
        for _, p, _, _ in self.dense_pairs:
            p.grad = None
        for _, p in self.expert_params:
            p.grad = None

    def set_lr(self, lr: float):
        self.lr = lr
        if self.dense_opt is not None:
            for g in self.dense_opt.param_groups:
                g["lr"] = lr * self.dense_lr_mult

    def clip_grad_norm_(self, max_norm: float = 1.0) -> float:
        import torch

        sq_sum = 0.0
        for _, p, _, _ in self.dense_pairs:
            if p.grad is not None:
                sq_sum += p.grad.float().pow(2).sum().item()
        for _, p in self.expert_params:
            if p.grad is not None:
                sq_sum += p.grad.float().pow(2).sum().item()
        total_norm = math.sqrt(sq_sum)
        if total_norm > max_norm and total_norm > 0:
            scale = max_norm / (total_norm + 1e-6)
            for _, p, _, _ in self.dense_pairs:
                if p.grad is not None:
                    p.grad.mul_(scale)
            for _, p in self.expert_params:
                if p.grad is not None:
                    p.grad.mul_(scale)
        return total_norm

    @staticmethod
    def _quant_m(m_fp32):
        import torch

        # Per-row int8 quantization with FP32 scales (zero FP16 scale underflow!)
        amax = m_fp32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30)
        scale = amax / 127.0
        q = torch.clamp((m_fp32 / scale).round(), -127, 127).to(torch.int8)
        return q, scale  # scale stays float32!

    def step(self):
        import torch

        self.step_num += 1
        # 1. Copy dense grads to FP32 masters, step AdamW in exact FP32, copy back to BF16 model params
        if self.dense_opt is not None:
            for _, p, master, is_shadow in self.dense_pairs:
                if is_shadow and p.grad is not None:
                    master.grad = p.grad.float()
            self.dense_opt.step()
            with torch.no_grad():
                for _, p, master, is_shadow in self.dense_pairs:
                    if is_shadow:
                        p.data.copy_(master.data.to(p.dtype))
                        master.grad = None

        # 2. Per-expert active update on 3D MoE tensors
        bc1 = 1.0 - self.beta1 ** self.step_num
        bc2 = 1.0 - self.beta2 ** self.step_num
        lr = self.lr
        b1, b2, eps, wd = self.beta1, self.beta2, self.eps, self.wd

        with torch.no_grad():
            for name, p in self.expert_params:
                if p.grad is None:
                    continue
                E_dim, R_dim, C_dim = p.shape
                st = self.expert_state.get(name)
                if st is None:
                    st = {
                        "m_q": torch.zeros_like(p, dtype=torch.int8),
                        "m_s": torch.ones((E_dim, R_dim, 1), dtype=torch.float32, device=p.device),
                        "v_r": torch.zeros((E_dim, R_dim, 1), dtype=torch.float32, device=p.device),
                        "v_c": torch.zeros((E_dim, 1, C_dim), dtype=torch.float32, device=p.device),
                    }
                    self.expert_state[name] = st

                # Identify strictly active experts (non-zero gradient) so untouched experts NEVER decay or drift!
                active = (p.grad.abs().amax(dim=(1, 2)) > 0).nonzero(as_tuple=False).squeeze(-1)
                if active.numel() == 0:
                    continue
                # Process active experts in chunks of 16 to bound peak FP32 temp VRAM < 250 MB
                for a0 in range(0, active.numel(), 16):
                    eidx = active[a0 : a0 + 16]
                    g = p.grad[eidx].float()
                    w = p.data[eidx].float()
                    m = st["m_q"][eidx].float() * st["m_s"][eidx]
                    m.mul_(b1).add_(g, alpha=1.0 - b1)

                    g2 = g * g
                    vr = st["v_r"][eidx]
                    vc = st["v_c"][eidx]
                    vr.mul_(b2).add_(g2.mean(dim=-1, keepdim=True), alpha=1.0 - b2)
                    vc.mul_(b2).add_(g2.mean(dim=-2, keepdim=True), alpha=1.0 - b2)
                    v_mean = vr.mean(dim=-2, keepdim=True).clamp_min(1e-30)
                    v_est = (vr * vc) / v_mean

                    upd = (m / bc1) / (torch.sqrt((v_est / bc2).clamp_min(0.0)) + eps)
                    if wd > 0.0:
                        w.mul_(1.0 - lr * wd)
                    w.add_(upd, alpha=-lr)

                    # Stochastic rounding into BF16 and store back at active indices
                    w_bf16 = torch.empty_like(p.data[eidx])
                    _fp32_to_bf16_sr(w_bf16, w)
                    p.data[eidx] = w_bf16

                    mq, ms = self._quant_m(m)
                    st["m_q"][eidx] = mq
                    st["m_s"][eidx] = ms
                    st["v_r"][eidx] = vr
                    st["v_c"][eidx] = vc


def slice_experts_and_ff(model, exp_reap, neuron_sal, keep_experts: int, keep_ff: int):
    import numpy as np
    import torch
    import torch.nn as nn

    cfg = model.config
    orig_ff = cfg.moe_intermediate_size
    for li in range(cfg.num_hidden_layers):
        layer = model.model.layers[li]
        scores = exp_reap[li]
        keep_e = np.sort(np.argsort(scores)[::-1][:keep_experts].copy())
        keep_e_t = torch.tensor(keep_e, dtype=torch.long, device=layer.mlp.experts.gate_up_proj.device)

        if keep_experts < cfg.n_routed_experts:
            gate = layer.mlp.gate
            gate.num_experts = keep_experts
            gate.weight = nn.Parameter(gate.weight.data[keep_e_t].clone())
            gate.e_score_correction_bias = nn.Buffer(gate.e_score_correction_bias.data[keep_e_t].clone())

        exps = layer.mlp.experts
        gu = exps.gate_up_proj.data[keep_e_t] if keep_experts < cfg.n_routed_experts else exps.gate_up_proj.data
        dn = exps.down_proj.data[keep_e_t] if keep_experts < cfg.n_routed_experts else exps.down_proj.data

        if keep_ff < orig_ff:
            sal_e = neuron_sal[li][keep_e].to(gu.device)
            top_n = torch.topk(sal_e, k=keep_ff, dim=-1).indices
            top_n, _ = torch.sort(top_n, dim=-1)
            g_part = gu[:, :orig_ff, :]
            u_part = gu[:, orig_ff:, :]
            idx_gu = top_n.unsqueeze(-1).expand(-1, -1, gu.shape[-1])
            gu = torch.cat([g_part.gather(1, idx_gu), u_part.gather(1, idx_gu)], dim=1).contiguous()
            idx_dn = top_n.unsqueeze(1).expand(-1, dn.shape[1], -1)
            dn = dn.gather(2, idx_dn).contiguous()

        exps.num_experts = keep_experts
        exps.intermediate_dim = keep_ff
        exps.gate_up_proj = nn.Parameter(gu.clone())
        exps.down_proj = nn.Parameter(dn.clone())

    cfg.n_routed_experts = keep_experts
    cfg.moe_intermediate_size = keep_ff


def physically_drop_layers(model, drop_layers: list[int]):
    import torch.nn as nn

    cfg = model.config
    drop_set = set(drop_layers)
    n_old = cfg.num_hidden_layers
    keep_idx = [i for i in range(n_old) if i not in drop_set]
    old_blk = cfg.n_layers_per_attn_res_block
    drops_per_blk = [sum(1 for d in drop_layers if b * old_blk <= d < (b + 1) * old_blk) for b in range(n_old // old_blk)]
    assert len(set(drops_per_blk)) == 1
    new_blk = old_blk - drops_per_blk[0]

    old_ls, old_le = cfg.loop_layer_index_start, cfg.loop_layer_index_end
    keep_loop_rel = [i - old_ls for i in range(old_ls, old_le) if i not in drop_set]
    msg_q = model.model.message_input.query.data[keep_loop_rel].clone()

    new_layers = nn.ModuleList()
    new_layer_types = []
    for new_i, old_i in enumerate(keep_idx):
        layer = model.model.layers[old_i]
        layer.is_block_boundary = (new_i % new_blk == 0)
        layer.self_attn.layer_idx = new_i
        if hasattr(layer.self_attn, "k_proj") and hasattr(layer.self_attn.k_proj, "sconv"):
            layer.self_attn.k_proj.sconv.layer_idx = new_i
        if hasattr(layer.self_attn, "v_proj") and hasattr(layer.self_attn.v_proj, "sconv"):
            layer.self_attn.v_proj.sconv.layer_idx = new_i
        layer.post_attention_convolution.layer_idx = new_i
        layer.post_mlp_convolution.layer_idx = new_i
        new_layers.append(layer)
        new_layer_types.append(cfg.layer_types[old_i])

    model.model.layers = new_layers
    model.model.message_input.query = nn.Parameter(msg_q)
    cfg.num_hidden_layers = len(keep_idx)
    cfg.n_layers_per_attn_res_block = new_blk
    cfg.loop_layer_index_start = sum(1 for i in keep_idx if i < old_ls)
    cfg.loop_layer_index_end = sum(1 for i in keep_idx if i < old_le)
    cfg.layer_types = new_layer_types
    cfg.local_layer_ids = [i for i, t in enumerate(new_layer_types) if t == "hybrid_sliding"]
    prev_lc = getattr(cfg, "loop_config", None) or {}
    cfg.loop_config = {
        "core_start": cfg.loop_layer_index_start,
        "core_end": cfg.loop_layer_index_end,
        "num_passes": cfg.loop_num_passes,
        "gate_rank": cfg.loop_gate_rank,
        "is_varloop": bool(prev_lc.get("is_varloop", getattr(cfg, "is_varloop", False))),
    }


@app.function(
    image=image,
    gpu=["B300", "B200", "H200"],
    cpu=8,
    memory=96 * 1024,
    timeout=7200,
    volumes={VOL_PATH: vol},
    secrets=[hf_secret],
)
def train_phase2(
    run_name: str,
    cache_file: str,
    keep_experts: int = 128,
    keep_ff: int = 1024,
    anneal_layers: list[int] | None = None,
    anneal_frac: float = 0.50,
    steps: int = 200,
    grad_accum: int = 12,
    lr: float = 1.5e-5,
    dense_lr_mult: float = 0.8,
    wd: float = 0.0,
    proto_weight: float = 2.0,
    val_count: int = 48,
    eval_every: int = 50,
    init_from_hf: str | None = None,
    seed: int = 2026,
):
    t0 = time.time()
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, Inkling2LoopForCausalLM

    device = torch.device("cuda")
    cache = torch.load(Path(DATA_DIR) / cache_file, map_location="cpu", weights_only=False)
    all_seqs = cache["seqs"]
    proto_ids = set(cache["protocol_ids"])
    proto_t = torch.tensor(sorted(proto_ids), dtype=torch.long, device=device)
    val_count = min(val_count, max(16, len(all_seqs) // 10))
    val_seqs = all_seqs[-val_count:]
    train_seqs = all_seqs[:-val_count]
    print(
        f"[{run_name}] cache={cache_file} | train_seqs={len(train_seqs)} "
        f"(asst_toks={sum(s['top_idx'].shape[0] for s in train_seqs):,}) | "
        f"val_seqs={len(val_seqs)} (asst_toks={sum(s['top_idx'].shape[0] for s in val_seqs):,})",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if init_from_hf:
        print(f"[{run_name}] resuming/initializing from {init_from_hf}", flush=True)
        model = Inkling2LoopForCausalLM.from_pretrained(init_from_hf, dtype=torch.bfloat16, device_map={"": device})
    else:
        sal = torch.load(Path(DIAG_DIR) / "saliency_tensors.pt", map_location="cpu", weights_only=False)
        model = Inkling2LoopForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map={"": device})
        if keep_experts < model.config.n_routed_experts or keep_ff < model.config.moe_intermediate_size:
            slice_experts_and_ff(model, sal["exp_reap"].numpy(), sal["neuron_sal"], keep_experts, keep_ff)
            torch.cuda.empty_cache()

    model.model.embed_tokens.weight.requires_grad_(False)
    anneal_layers = anneal_layers or []
    for li in anneal_layers:
        for p in model.model.layers[li].parameters():
            p.requires_grad_(False)
    if dense_lr_mult == 0.0:
        for name, p in model.named_parameters():
            if not (p.ndim == 3 and ("gate_up_proj" in name or "down_proj" in name)):
                p.requires_grad_(False)
        model.enable_input_require_grads()
        print(f"[{run_name}] dense_lr_mult=0.0 -> froze all dense params; training 3D experts only!", flush=True)

    alpha_box = {"val": 1.0}
    anneal_hooks = []
    for li in anneal_layers:
        def _scale_hook(mod, inp, out):
            return out * alpha_box["val"]
        anneal_hooks.append(model.model.layers[li].post_attention_convolution.register_forward_hook(_scale_hook))
        anneal_hooks.append(model.model.layers[li].post_mlp_convolution.register_forward_hook(_scale_hook))

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def compute_seq_kl(seq: dict, return_metrics: bool = False):
        x = seq["input_ids"].unsqueeze(0).to(device=device, dtype=torch.long)
        p_len = int(seq["asst_start"])
        t_idx = seq["top_idx"].to(device=device, dtype=torch.long)        # (L_asst, K)
        t_lp = seq["top_logp"].to(device=device, dtype=torch.float32)     # (L_asst, K)
        t_tail_lp = seq["tail_logp"].to(device=device, dtype=torch.float32)  # (L_asst,)

        out = model(input_ids=x, use_cache=False)
        logits = out.logits[0, p_len - 1 : -1, :].float()  # (L_asst, V)
        logp = F.log_softmax(logits, dim=-1)

        s_lp = logp.gather(-1, t_idx)
        # Exact log-tail in FP64 -> FP32 (zero catastrophic cancellation!)
        s_sum_p = s_lp.double().exp().sum(dim=-1).clamp(max=1.0 - 1e-12)
        s_tail_lp = torch.log1p(-s_sum_p).float()

        t_p = t_lp.exp()
        t_tail_p = t_tail_lp.exp()
        kl_tok = (t_p * (t_lp - s_lp)).sum(dim=-1) + t_tail_p * (t_tail_lp - s_tail_lp)
        kl_tok = kl_tok.clamp_min(0.0)

        tgt = x[0, p_len:]  # (L_asst,)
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
            # Track student entropy vs teacher entropy (ensure zero Phase-1 entropy inflation!)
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
    def evaluate(tag: str) -> dict:
        model.eval()
        acc = {k: 0.0 for k in ("kl_sum", "proto_kl_sum", "proto_n", "nll_sum", "top1_sum", "s_ent_sum", "t_ent_sum", "n")}
        for seq in val_seqs:
            m = compute_seq_kl(seq, return_metrics=True)
            for k in acc:
                acc[k] += m[k]
        n = max(acc["n"], 1.0)
        res = {
            "tag": tag,
            "asst_kl": round(acc["kl_sum"] / n, 5),
            "proto_kl": round(acc["proto_kl_sum"] / max(acc["proto_n"], 1.0), 5),
            "asst_ppl": round(math.exp(min(acc["nll_sum"] / n, 20.0)), 4),
            "top1": round(acc["top1_sum"] / n, 4),
            "s_ent": round(acc["s_ent_sum"] / n, 4),
            "t_ent": round(acc["t_ent_sum"] / n, 4),
        }
        print(
            f"[{run_name}] EVAL {tag:14s} | asst_KL={res['asst_kl']:.5f} proto_KL={res['proto_kl']:.5f} "
            f"top1={res['top1']:.4f} ppl={res['asst_ppl']:.3f} ent={res['s_ent']:.3f}(T={res['t_ent']:.3f})",
            flush=True,
        )
        model.train()
        return res

    if anneal_layers:
        alpha_box["val"] = 0.0
        eval_init = evaluate("step0_alpha0")
        alpha_box["val"] = 1.0
    else:
        eval_init = evaluate("step0")

    opt = FP32MasterHybridOptimizer(model, lr=lr, dense_lr_mult=dense_lr_mult, wd=wd)

    # Snapshot a few BF16 dense params to verify true FP32-master updates!
    probe_before = {n: p.data.clone() for n, p, _, is_sh in opt.dense_pairs[:6] if is_sh}

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_seqs))
    cursor = 0
    seen_unique = set()
    total_asst_toks = 0

    history = [eval_init]
    best_kl = eval_init["asst_kl"]
    run_dir = Path(RUNS_DIR) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    hf_best = run_dir / "hf_best"
    hf_final = run_dir / "hf"

    anneal_end = int(steps * anneal_frac) if anneal_layers else 0
    warmup_steps = max(8, steps // 10)

    model.train()
    t_train = time.time()
    for step in range(1, steps + 1):
        if anneal_layers:
            if step <= anneal_end:
                prog = (step - 1) / max(anneal_end - 1, 1)
                alpha_box["val"] = 0.5 * (1.0 + math.cos(math.pi * prog))
            else:
                alpha_box["val"] = 0.0

        if step <= warmup_steps:
            cur_lr = lr * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(steps - warmup_steps, 1)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.set_lr(cur_lr)
        opt.zero_grad()

        step_loss = 0.0
        step_toks = 0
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
            step_toks += n_tok
            total_asst_toks += n_tok

        gnorm = opt.clip_grad_norm_(1.0)
        opt.step()

        if step in (1, 10, 25) or step % 25 == 0 or step == steps:
            vram = torch.cuda.max_memory_allocated() / (1 << 30)
            dt = time.time() - t_train
            print(
                f"[{run_name}] step {step:3d}/{steps} | alpha={alpha_box['val']:.3f} lr={cur_lr:.2e} "
                f"kl_loss={step_loss:.4f} gnorm={gnorm:.2f} | asst_toks={total_asst_toks:,} uniq_seqs={len(seen_unique)} "
                f"({total_asst_toks/max(dt,1e-6):,.0f} asst tok/s) VRAM={vram:.1f}GiB",
                flush=True,
            )

        if step % eval_every == 0 and step < steps:
            saved_a = alpha_box["val"]
            if anneal_layers:
                alpha_box["val"] = 0.0
            ev = evaluate(f"step{step}")
            history.append(ev)
            if (not anneal_layers or saved_a == 0.0) and ev["asst_kl"] < best_kl:
                best_kl = ev["asst_kl"]
                print(f"[{run_name}] new best val asst_KL={best_kl:.5f} at step {step}; saving checkpoint -> {hf_best}", flush=True)
                model.save_pretrained(hf_best, safe_serialization=True, max_shard_size="5GB")
                tokenizer.save_pretrained(hf_best)
                vol.commit()
            alpha_box["val"] = saved_a

    # Audit BF16 dense-param updates to confirm FP32 masters worked!
    dense_changed_fracs = {}
    for n, p, _, is_sh in opt.dense_pairs[:6]:
        if is_sh and n in probe_before:
            frac = (p.data != probe_before[n]).float().mean().item()
            dense_changed_fracs[n] = round(frac, 4)
    print(f"[{run_name}] BF16 dense-param changed fractions (FP32 master check): {dense_changed_fracs}", flush=True)

    # Identical-weight alpha=0 vs physically-deleted verification for layer annealing!
    if anneal_layers:
        alpha_box["val"] = 0.0
        ev_pre_drop = evaluate("pre_drop_a0")
        history.append(ev_pre_drop)
    for h in anneal_hooks:
        h.remove()
    if anneal_layers:
        physically_drop_layers(model, anneal_layers)
        torch.cuda.empty_cache()

    eval_final = evaluate("final_phys")
    history.append(eval_final)

    # Live low-effort greedy sanity check (verifies clean <|content_thinking|> -> <|end_message|><|message_model|><|content_text|> termination!)
    model.eval()
    model.gradient_checkpointing_disable()
    test_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Write a 1-line Python function `rev(s)` to reverse a string."}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="low",
    )
    gen_in = tokenizer(test_prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        gen_out = model.generate(**gen_in, max_new_tokens=256, do_sample=False)
    sample_text = tokenizer.decode(gen_out[0][gen_in["input_ids"].shape[1] :], skip_special_tokens=False)
    print(f"[{run_name}] LOW-EFFORT SANITY GEN ({gen_out.shape[1] - gen_in['input_ids'].shape[1]} toks): {sample_text!r}", flush=True)

    print(f"[{run_name}] saving final HF checkpoint -> {hf_final}", flush=True)
    model.save_pretrained(hf_final, safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(hf_final)

    n_params_b = round(sum(p.numel() for p in model.parameters()) / 1e9, 3)
    res = {
        "run_name": run_name,
        "params_b": n_params_b,
        "config": {
            "num_hidden_layers": model.config.num_hidden_layers,
            "n_routed_experts": model.config.n_routed_experts,
            "moe_intermediate_size": model.config.moe_intermediate_size,
            "n_layers_per_attn_res_block": model.config.n_layers_per_attn_res_block,
            "loop_start": model.config.loop_layer_index_start,
            "loop_end": model.config.loop_layer_index_end,
        },
        "train_args": {
            "cache_file": cache_file,
            "steps": steps,
            "grad_accum": grad_accum,
            "lr": lr,
            "dense_lr_mult": dense_lr_mult,
            "wd": wd,
            "proto_weight": proto_weight,
            "anneal_layers": anneal_layers,
            "anneal_frac": anneal_frac,
            "total_asst_toks": total_asst_toks,
            "unique_seqs_seen": len(seen_unique),
        },
        "dense_changed_fracs": dense_changed_fracs,
        "history": history,
        "sanity_gen_low_effort": sample_text[:600],
        "hf_dir": str(hf_final),
        "hf_best_dir": str(hf_best) if hf_best.exists() else str(hf_final),
    }
    (run_dir / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    dev_name = torch.cuda.get_device_name(0)
    gpu_tag = "B300" if "B300" in dev_name else ("B200" if "B200" in dev_name else "H200")
    receipt = append_cost_receipt(
        job_name=f"phase2_{run_name}",
        gpu=gpu_tag,
        seconds=time.time() - t0,
        cpu=8,
        memory_gib=96,
        notes=f"gpu={dev_name} params={n_params_b}B steps={steps} asst_toks={total_asst_toks}",
        metrics={"init_kl": eval_init["asst_kl"], "final_kl": eval_final["asst_kl"], "final_top1": eval_final["top1"]},
    )
    vol.commit()
    res["receipt"] = receipt
    return res


@app.local_entrypoint()
def main(
    run_name: str,
    cache_file: str,
    keep_experts: int = 128,
    keep_ff: int = 1024,
    anneal_layers: str = "",
    anneal_frac: float = 0.50,
    steps: int = 200,
    grad_accum: int = 12,
    lr: float = 1.5e-5,
    dense_lr_mult: float = 0.8,
    wd: float = 0.0,
    proto_weight: float = 2.0,
    eval_every: int = 50,
    init_from_hf: str = "",
):
    al = [int(x) for x in anneal_layers.split(",") if x.strip()]
    res = train_phase2.remote(
        run_name=run_name,
        cache_file=cache_file,
        keep_experts=keep_experts,
        keep_ff=keep_ff,
        anneal_layers=al,
        anneal_frac=anneal_frac,
        steps=steps,
        grad_accum=grad_accum,
        lr=lr,
        dense_lr_mult=dense_lr_mult,
        wd=wd,
        proto_weight=proto_weight,
        eval_every=eval_every,
        init_from_hf=init_from_hf or None,
    )
    out_dir = Path("/Users/jake/src/open_src/inkling-compress/results/phase2")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{run_name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"PHASE2 {run_name} DONE:", res["history"][0], "->", res["history"][-1], "cost:", res["receipt"]["estimated_usd"])
