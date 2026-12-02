"""Phase 1 Exp 1.3: Head-to-head Pilot Annealing & Distillation Healing on 1x H200.

Supports all 4 compression paradigms under identical teacher Forward-KL + CE distillation:
  1. `hybrid_80e_ff1024`   (24L x 80E x FF=1024 -> 8.20 GiB pure Q4_K / 6.22 GiB Q3_K)
  2. `hybrid_96e_ff1024`   (24L x 96E x FF=1024 -> 9.62 GiB pure Q4_K / 7.25 GiB Q3_K)
  3. `width_128e_ff768`    (24L x 128E x FF=768 -> 9.62 GiB pure Q4_K / 7.25 GiB Q3_K)
  4. `hybrid_96e_ff768`    (24L x 96E x FF=768  -> 7.49 GiB pure Q4_K / 5.71 GiB Q3_K)
  5. `anneal_20L`          (24L -> 20L selective layer annealing of L03,L08,L13,L19 -> 12.48 GiB Q4_K / 8.72 GiB Q3_K)
  6. `anneal_20L_96e_ff1024` (selective layer annealing + 96E + FF=1024 -> 8.13 GiB pure Q4_K)
  7. `anneal_80e_ff1024`   (smooth expert+width annealing BEFORE slicing -> tests annealing vs cut-then-heal!)

Memory-efficient optimizer:
  - Dense params (<1.6B): exact FP32 AdamW
  - 3D MoE expert tensors: Factored-v (Adafactor row/col FP32) + INT8 row-scaled momentum + BF16 stochastic rounding!
  - Uses precomputed top-64 teacher logprobs (zero teacher VRAM during training!).
"""

from __future__ import annotations

import copy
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

app = modal.App("inkling-compress-exp1-pilot")
image = train_image.add_local_python_source("common")


def _fp32_to_bf16_sr(dst_bf16, src_fp32):
    """Exact bit-level stochastic rounding from float32 into bfloat16 tensor in-place."""
    import torch

    bits = src_fp32.view(torch.int32)
    rand = torch.randint(0, 65536, bits.shape, device=bits.device, dtype=torch.int32)
    rounded = (bits + rand) & (-65536)
    dst_bf16.copy_(rounded.view(torch.float32).to(torch.bfloat16))


class HybridMemoryOptimizer:
    """Exact FP32 AdamW for dense params + Factored-v / INT8-m / SR-BF16 AdamW for 3D MoE experts."""

    def __init__(self, model, lr: float = 2e-5, dense_lr_mult: float = 1.5, wd: float = 0.01, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        import torch

        self.lr = lr
        self.dense_lr_mult = dense_lr_mult
        self.wd = wd
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.step_num = 0
        self.dense_params = []
        self.expert_params = []
        self.dense_state = {}
        self.expert_state = {}

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 3 and ("gate_up_proj" in name or "down_proj" in name):
                self.expert_params.append((name, p))
            else:
                self.dense_params.append((name, p))

        # Build PyTorch AdamW for dense params (keeps FP32 states for small dense tensors)
        self.dense_opt = torch.optim.AdamW(
            [p for _, p in self.dense_params],
            lr=lr * dense_lr_mult,
            betas=(beta1, beta2),
            eps=eps,
            weight_decay=wd,
        )
        print(
            f"[opt] dense={sum(p.numel() for _, p in self.dense_params)/1e6:.1f}M (FP32 AdamW) | "
            f"experts={sum(p.numel() for _, p in self.expert_params)/1e9:.2f}B (INT8-m + Factored-v + SR-BF16)",
            flush=True,
        )

    def zero_grad(self):
        self.dense_opt.zero_grad(set_to_none=True)
        for _, p in self.expert_params:
            p.grad = None

    def set_lr(self, lr: float):
        self.lr = lr
        for g in self.dense_opt.param_groups:
            g["lr"] = lr * self.dense_lr_mult

    def clip_grad_norm_(self, max_norm: float = 1.0) -> float:
        import torch

        sq_sum = 0.0
        for _, p in self.dense_params:
            if p.grad is not None:
                sq_sum += p.grad.float().pow(2).sum().item()
        for _, p in self.expert_params:
            if p.grad is not None:
                sq_sum += p.grad.float().pow(2).sum().item()
        total_norm = math.sqrt(sq_sum)
        if total_norm > max_norm and total_norm > 0:
            scale = max_norm / (total_norm + 1e-6)
            for _, p in self.dense_params:
                if p.grad is not None:
                    p.grad.mul_(scale)
            for _, p in self.expert_params:
                if p.grad is not None:
                    p.grad.mul_(scale)
        return total_norm

    @staticmethod
    def _quant_m(m_fp32):
        import torch

        # Per-row int8 quantization over last dim: (E, R, C) -> scale (E, R, 1)
        amax = m_fp32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        scale = amax / 127.0
        q = torch.clamp((m_fp32 / scale).round(), -127, 127).to(torch.int8)
        return q, scale.to(torch.float16)

    def step(self):
        import torch

        self.step_num += 1
        self.dense_opt.step()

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
                        "m_s": torch.ones((E_dim, R_dim, 1), dtype=torch.float16, device=p.device),
                        "v_r": torch.zeros((E_dim, R_dim, 1), dtype=torch.float32, device=p.device),
                        "v_c": torch.zeros((E_dim, 1, C_dim), dtype=torch.float32, device=p.device),
                    }
                    self.expert_state[name] = st

                # Process experts in chunks of 16 to keep peak temp FP32 buffer < 200 MB!
                chunk_e = 16
                for e0 in range(0, E_dim, chunk_e):
                    e1 = min(e0 + chunk_e, E_dim)
                    g = p.grad[e0:e1].float()
                    # Skip completely untouched experts (0 grad) -> faster AND preserves untouched weights!
                    if g.abs().max().item() == 0.0:
                        continue
                    w = p.data[e0:e1].float()
                    m = st["m_q"][e0:e1].float() * st["m_s"][e0:e1].float()
                    m.mul_(b1).add_(g, alpha=1.0 - b1)

                    g2 = g * g
                    vr = st["v_r"][e0:e1]
                    vc = st["v_c"][e0:e1]
                    vr.mul_(b2).add_(g2.mean(dim=-1, keepdim=True), alpha=1.0 - b2)
                    vc.mul_(b2).add_(g2.mean(dim=-2, keepdim=True), alpha=1.0 - b2)
                    # Factored second moment estimate: v_hat = (vr * vc) / mean(vr)
                    v_mean = vr.mean(dim=-2, keepdim=True).clamp_min(1e-30)
                    v_est = (vr * vc) / v_mean

                    upd = (m / bc1) / (torch.sqrt((v_est / bc2).clamp_min(0.0)) + eps)
                    if wd > 0.0:
                        w.mul_(1.0 - lr * wd)
                    w.add_(upd, alpha=-lr)

                    _fp32_to_bf16_sr(p.data[e0:e1], w)
                    mq, ms = self._quant_m(m)
                    st["m_q"][e0:e1].copy_(mq)
                    st["m_s"][e0:e1].copy_(ms)


def physically_slice_experts_and_ff(model, exp_reap, neuron_sal, keep_experts: int, keep_ff: int):
    """Physically slice experts (REAP top-k) and FFN width (neuron saliency top-k) in-place & update config."""
    import numpy as np
    import torch
    import torch.nn as nn

    cfg = model.config
    n_layers = cfg.num_hidden_layers
    orig_ff = cfg.moe_intermediate_size

    for li in range(n_layers):
        layer = model.model.layers[li]
        # 1. Expert selection (REAP top keep_experts, sorted ascending to preserve order)
        scores = exp_reap[li]
        keep_e = np.sort(np.argsort(scores)[::-1][:keep_experts].copy())
        keep_e_t = torch.tensor(keep_e, dtype=torch.long, device=layer.mlp.experts.gate_up_proj.device)

        # Slice router
        gate = layer.mlp.gate
        gate.num_experts = keep_experts
        gate.weight = nn.Parameter(gate.weight.data[keep_e_t].clone())
        gate.e_score_correction_bias = nn.Buffer(gate.e_score_correction_bias.data[keep_e_t].clone())

        # Slice expert weights
        exps = layer.mlp.experts
        gu = exps.gate_up_proj.data[keep_e_t]  # (K_e, 2*orig_ff, E)
        dn = exps.down_proj.data[keep_e_t]     # (K_e, E, orig_ff)

        if keep_ff < orig_ff:
            sal_e = neuron_sal[li][keep_e].to(gu.device)  # (K_e, orig_ff)
            # Keep top keep_ff neurons per expert, sorted ascending
            top_n = torch.topk(sal_e, k=keep_ff, dim=-1).indices
            top_n, _ = torch.sort(top_n, dim=-1)  # (K_e, keep_ff)
            g_part = gu[:, :orig_ff, :]           # (K_e, orig_ff, E)
            u_part = gu[:, orig_ff:, :]           # (K_e, orig_ff, E)
            idx_gu = top_n.unsqueeze(-1).expand(-1, -1, gu.shape[-1])
            g_new = g_part.gather(1, idx_gu)
            u_new = u_part.gather(1, idx_gu)
            gu = torch.cat([g_new, u_new], dim=1).contiguous()
            idx_dn = top_n.unsqueeze(1).expand(-1, dn.shape[1], -1)
            dn = dn.gather(2, idx_dn).contiguous()

        exps.num_experts = keep_experts
        exps.intermediate_dim = keep_ff
        exps.gate_up_proj = nn.Parameter(gu.clone())
        exps.down_proj = nn.Parameter(dn.clone())

    cfg.n_routed_experts = keep_experts
    cfg.moe_intermediate_size = keep_ff
    return model


def physically_drop_layers(model, drop_layers: list[int]):
    """Physically delete annealed-out non-boundary SWA layers (uniform 1 per block -> block_size 6->5)."""
    import torch
    import torch.nn as nn

    cfg = model.config
    drop_set = set(drop_layers)
    n_old = cfg.num_hidden_layers
    keep_idx = [i for i in range(n_old) if i not in drop_set]
    n_new = len(keep_idx)

    # Verify uniform block reduction (e.g. 1 dropped per 6-layer block -> block_size=5)
    old_blk = cfg.n_layers_per_attn_res_block
    drops_per_blk = [sum(1 for d in drop_layers if b * old_blk <= d < (b + 1) * old_blk) for b in range(n_old // old_blk)]
    assert len(set(drops_per_blk)) == 1, f"Non-uniform block drops {drops_per_blk}"
    new_blk = old_blk - drops_per_blk[0]

    # Slice message_input.query: shape (old_loop_len, 4, hidden)
    old_ls, old_le = cfg.loop_layer_index_start, cfg.loop_layer_index_end
    keep_loop_rel = [i - old_ls for i in range(old_ls, old_le) if i not in drop_set]
    msg_q = model.model.message_input.query.data[keep_loop_rel].clone()

    new_layers = nn.ModuleList()
    new_layer_types = []
    for new_i, old_i in enumerate(keep_idx):
        layer = model.model.layers[old_i]
        layer.is_block_boundary = (new_i % new_blk == 0)
        # Update layer_idx on attention & short convs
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

    # Update config cleanly
    new_ls = sum(1 for i in keep_idx if i < old_ls)
    new_le = sum(1 for i in keep_idx if i < old_le)
    cfg.num_hidden_layers = n_new
    cfg.n_layers_per_attn_res_block = new_blk
    cfg.loop_layer_index_start = new_ls
    cfg.loop_layer_index_end = new_le
    cfg.layer_types = new_layer_types
    # Also update local_layer_ids if present in config dict
    local_ids = [i for i, t in enumerate(new_layer_types) if t == "hybrid_sliding"]
    cfg.local_layer_ids = local_ids
    return model


@app.function(
    image=image,
    gpu=["H200", "B200", "B300"],
    cpu=8,
    memory=96 * 1024,
    timeout=3600,
    volumes={VOL_PATH: vol},
    secrets=[hf_secret],
)
def run_pilot(
    pilot_name: str,
    keep_experts: int = 80,
    keep_ff: int = 1024,
    anneal_layers: list[int] | None = None,
    steps: int = 100,
    batch_chunks: int = 8,
    micro_batch: int = 2,
    lr: float = 1.5e-5,
    dense_lr_mult: float = 0.5,
    anneal_frac: float = 0.55,
    kl_weight: float = 1.0,
    teacher_file: str = "teacher_chunks_800x1024_k64.pt",
    save_hf: bool = True,
):
    t0 = time.time()
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, Inkling2LoopForCausalLM

    device = torch.device("cuda")
    diag_path = Path(DIAG_DIR)
    sal = torch.load(diag_path / "saliency_tensors.pt", map_location="cpu", weights_only=False)
    tcache = torch.load(diag_path / "teacher_eval_cache.pt", map_location="cpu", weights_only=False)
    train_data = torch.load(Path(DATA_DIR) / teacher_file, map_location="cpu", weights_only=False)

    exp_reap = sal["exp_reap"].numpy()
    neuron_sal = sal["neuron_sal"]

    # Stratified 24 held-out eval sequences (same as Exp 1.2!)
    strat_idx = list(range(0, 8)) + list(range(16, 24)) + list(range(32, 40))
    eval_seqs = [tcache["eval_seqs"][i] for i in strat_idx if i < len(tcache["eval_seqs"])]
    eval_teacher = [tcache["teacher_cache"][i] for i in strat_idx if i < len(tcache["teacher_cache"])]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    print(
        f"[{pilot_name}] loading base model | keep_experts={keep_experts} keep_ff={keep_ff} "
        f"anneal_layers={anneal_layers} steps={steps} bs={batch_chunks}x1024 lr={lr}",
        flush=True,
    )
    model = Inkling2LoopForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map={"": device},
    )

    # Apply expert & FFN slicing FIRST (if requested) so memory & compute shrink immediately
    if keep_experts < model.config.n_routed_experts or keep_ff < model.config.moe_intermediate_size:
        physically_slice_experts_and_ff(model, exp_reap, neuron_sal, keep_experts, keep_ff)
        torch.cuda.empty_cache()

    # Freeze embeddings (lookup table) and any layers being annealed out
    model.model.embed_tokens.weight.requires_grad_(False)
    anneal_layers = anneal_layers or []
    anneal_set = set(anneal_layers)
    for li in anneal_layers:
        for p in model.model.layers[li].parameters():
            p.requires_grad_(False)

    # Register smooth annealing gates on post_attention_convolution & post_mlp_convolution of dying layers
    alpha_box = {"val": 1.0}
    anneal_hooks = []
    for li in anneal_layers:
        def _scale_hook(mod, inp, out):
            return out * alpha_box["val"]
        anneal_hooks.append(model.model.layers[li].post_attention_convolution.register_forward_hook(_scale_hook))
        anneal_hooks.append(model.model.layers[li].post_mlp_convolution.register_forward_hook(_scale_hook))

    # Enable gradient checkpointing for memory safety
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    @torch.no_grad()
    def evaluate(tag: str) -> dict:
        model.eval()
        total_nll = 0.0
        total_kl = 0.0
        total_top1 = 0
        total_toks = 0
        idx_base = 0
        for b0 in range(0, len(eval_seqs), 4):
            batch = eval_seqs[b0 : b0 + 4]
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
                ref = eval_teacher[idx_base + i]
                r_idx = ref["top_idx"].to(device=device, dtype=torch.long)
                r_logp = ref["top_logp"].to(device=device, dtype=torch.float32)
                r_p = r_logp.exp()
                s_logp = logp.gather(-1, r_idx)
                s_p = s_logp.exp()
                r_tail = (1.0 - r_p.sum(dim=-1)).clamp_min(1e-7)
                s_tail = (1.0 - s_p.sum(dim=-1)).clamp_min(1e-7)
                kl_top = (r_p * (r_logp - s_logp)).sum(dim=-1)
                kl_tail = r_tail * (r_tail.log() - s_tail.log())
                total_kl += (kl_top + kl_tail).clamp_min(0.0).sum().item()
                total_top1 += (l_i.argmax(dim=-1) == r_idx[:, 0]).sum().item()
                total_toks += L
            idx_base += len(batch)
        ce = total_nll / max(total_toks, 1)
        res = {
            "tag": tag,
            "ce": round(ce, 5),
            "ppl": round(math.exp(min(ce, 20.0)), 4),
            "kl": round(total_kl / max(total_toks, 1), 5),
            "top1": round(total_top1 / max(total_toks, 1), 4),
        }
        print(f"[{pilot_name}] EVAL {tag:14s} | KL={res['kl']:.5f} PPL={res['ppl']:.3f} top1={res['top1']:.4f}", flush=True)
        model.train()
        return res

    # Initial eval (at alpha=0 for annealed layers to measure zero-shot baseline!)
    if anneal_layers:
        alpha_box["val"] = 0.0
        eval_init = evaluate("step0_alpha0")
        alpha_box["val"] = 1.0
    else:
        eval_init = evaluate("step0")

    opt = HybridMemoryOptimizer(model, lr=lr, dense_lr_mult=dense_lr_mult, wd=0.01)
    n_chunks = train_data["input_ids"].shape[0]
    rng = np.random.default_rng(2026)
    perm = rng.permutation(n_chunks)
    cursor = 0

    history = [eval_init]
    anneal_end = int(steps * anneal_frac) if anneal_layers else 0
    warmup_steps = max(5, steps // 10)
    grad_accum = batch_chunks // micro_batch
    assert batch_chunks % micro_batch == 0

    model.train()
    t_train = time.time()
    for step in range(1, steps + 1):
        # Update annealing alpha smoothly from 1.0 -> 0.0
        if anneal_layers:
            if step <= anneal_end:
                prog = (step - 1) / max(anneal_end - 1, 1)
                alpha_box["val"] = 0.5 * (1.0 + math.cos(math.pi * prog))
            else:
                alpha_box["val"] = 0.0

        # Cosine LR schedule with warmup
        if step <= warmup_steps:
            cur_lr = lr * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(steps - warmup_steps, 1)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.set_lr(cur_lr)
        opt.zero_grad()

        step_kl = 0.0
        step_ce = 0.0
        for _ in range(grad_accum):
            if cursor + micro_batch > n_chunks:
                perm = rng.permutation(n_chunks)
                cursor = 0
            idxs = perm[cursor : cursor + micro_batch]
            cursor += micro_batch

            x = train_data["input_ids"][idxs].to(device=device, dtype=torch.long)
            t_idx = train_data["top_idx"][idxs].to(device=device, dtype=torch.long)
            t_logp = train_data["top_logp"][idxs].to(device=device, dtype=torch.float32)

            out = model(input_ids=x, use_cache=False)
            logits = out.logits[:, :-1, :].float()  # (B, L-1, V)
            logp = F.log_softmax(logits, dim=-1)

            # Exact top-64 + residual-tail Forward-KL distillation loss
            t_p = t_logp.exp()
            s_logp = logp.gather(-1, t_idx)
            s_p = s_logp.exp()
            t_tail = (1.0 - t_p.sum(dim=-1)).clamp_min(1e-7)
            s_tail = (1.0 - s_p.sum(dim=-1)).clamp_min(1e-7)
            kl_tok = (t_p * (t_logp - s_logp)).sum(dim=-1) + t_tail * (t_tail.log() - s_tail.log())
            kl_loss = kl_tok.mean()

            # Ground-truth CE anchor
            tgt = x[:, 1:]
            ce_loss = -logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean()

            loss = (kl_weight * kl_loss + (1.0 - kl_weight) * ce_loss) / grad_accum
            loss.backward()
            step_kl += kl_loss.item() / grad_accum
            step_ce += ce_loss.item() / grad_accum

        gnorm = opt.clip_grad_norm_(1.0)
        opt.step()

        if step in (1, 10, 25, 50, 75, steps) or step % 25 == 0:
            vram = torch.cuda.max_memory_allocated() / (1 << 30)
            dt = time.time() - t_train
            tps = (step * batch_chunks * 1024) / max(dt, 1e-6)
            print(
                f"[{pilot_name}] step {step:3d}/{steps} | alpha={alpha_box['val']:.3f} lr={cur_lr:.2e} "
                f"train_kl={step_kl:.4f} train_ce={step_ce:.4f} gnorm={gnorm:.2f} "
                f"| {tps:,.0f} tok/s VRAM={vram:.1f}GiB",
                flush=True,
            )

        if step in (25, 50, 75) and step < steps:
            saved_a = alpha_box["val"]
            if anneal_layers:
                alpha_box["val"] = 0.0
            history.append(evaluate(f"step{step}_a0"))
            alpha_box["val"] = saved_a

    # Remove hooks and physically drop annealed layers!
    for h in anneal_hooks:
        h.remove()
    if anneal_layers:
        physically_drop_layers(model, anneal_layers)
        torch.cuda.empty_cache()

    eval_final = evaluate("final_phys")
    history.append(eval_final)

    # Sanity generation on final physically compressed model
    model.eval()
    model.gradient_checkpointing_disable()
    test_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Write a 1-line Python function to reverse a string."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    gen_in = tokenizer(test_prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        gen_out = model.generate(**gen_in, max_new_tokens=96, do_sample=False)
    sample_text = tokenizer.decode(gen_out[0][gen_in["input_ids"].shape[1] :], skip_special_tokens=False)
    print(f"[{pilot_name}] SANITY GEN: {sample_text[:300]!r}", flush=True)

    run_dir = Path(RUNS_DIR) / pilot_name
    run_dir.mkdir(parents=True, exist_ok=True)
    hf_out = run_dir / "hf"
    if save_hf:
        print(f"[{pilot_name}] saving compressed HF checkpoint -> {hf_out}", flush=True)
        model.save_pretrained(hf_out, safe_serialization=True, max_shard_size="5GB")
        tokenizer.save_pretrained(hf_out)

    n_params_b = round(sum(p.numel() for p in model.parameters()) / 1e9, 3)
    res = {
        "pilot_name": pilot_name,
        "params_b": n_params_b,
        "config": {
            "num_hidden_layers": model.config.num_hidden_layers,
            "n_routed_experts": model.config.n_routed_experts,
            "moe_intermediate_size": model.config.moe_intermediate_size,
            "n_layers_per_attn_res_block": model.config.n_layers_per_attn_res_block,
            "loop_start": model.config.loop_layer_index_start,
            "loop_end": model.config.loop_layer_index_end,
            "loop_passes": model.config.loop_num_passes,
        },
        "train_args": {
            "steps": steps,
            "tokens": steps * batch_chunks * 1024,
            "lr": lr,
            "anneal_layers": anneal_layers,
            "anneal_frac": anneal_frac,
        },
        "history": history,
        "sanity_gen": sample_text[:300],
        "hf_dir": str(hf_out) if save_hf else None,
    }
    (run_dir / "pilot_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    dev_name = torch.cuda.get_device_name(0)
    gpu_tag = "B300" if "B300" in dev_name else ("B200" if "B200" in dev_name else ("H200" if "H200" in dev_name else "H100"))
    receipt = append_cost_receipt(
        job_name=f"pilot_{pilot_name}",
        gpu=gpu_tag,
        seconds=time.time() - t0,
        cpu=8,
        memory_gib=96,
        notes=f"gpu={dev_name} params={n_params_b}B steps={steps} toks={steps*batch_chunks*1024}",
        metrics={
            "init_kl": eval_init["kl"],
            "final_kl": eval_final["kl"],
            "final_top1": eval_final["top1"],
        },
    )
    vol.commit()
    res["receipt"] = receipt
    return res


@app.local_entrypoint()
def main(
    pilot_name: str,
    keep_experts: int = 80,
    keep_ff: int = 1024,
    anneal_layers: str = "",
    steps: int = 100,
    batch_chunks: int = 8,
    micro_batch: int = 2,
    lr: float = 1.5e-5,
    dense_lr_mult: float = 0.5,
    kl_weight: float = 1.0,
    anneal_frac: float = 0.55,
    save_hf: bool = True,
):
    al = [int(x) for x in anneal_layers.split(",") if x.strip()]
    res = run_pilot.remote(
        pilot_name=pilot_name,
        keep_experts=keep_experts,
        keep_ff=keep_ff,
        anneal_layers=al,
        steps=steps,
        batch_chunks=batch_chunks,
        micro_batch=micro_batch,
        lr=lr,
        dense_lr_mult=dense_lr_mult,
        kl_weight=kl_weight,
        anneal_frac=anneal_frac,
        save_hf=save_hf,
    )
    out_dir = Path("/Users/jake/src/open_src/inkling-compress/results/pilots")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{pilot_name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"PILOT {pilot_name} DONE:", res["history"][0], "->", res["history"][-1], "cost:", res["receipt"]["estimated_usd"])
