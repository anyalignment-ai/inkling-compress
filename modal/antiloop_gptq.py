"""Step 6 (Rung 1c): Frozen-Grid Cholesky GPTQ Error-Feedback Rounding for Q2_K Inkling-2-Mini.

Fixes the Phase 3 grid-mismatch defect (`codex_phase3_review.md` #12):
  - Takes a template Q2_K GGUF already quantized by `llama-quantize --imatrix` (either Champion Q2_K
    or Step 5's long-context imatrix Q2_K).
  - Accumulates exact routed per-expert FP32 input Hessians H_{l,e} = sum_t (w_{t,e} x_t)(w_{t,e} x_t)^T
    across long-context (8K) effort=0.9 calibration chunks and ALL 3 loop passes (`L6..L17` fire 3x/token!).
  - Runs GPU-accelerated Cholesky block-GPTQ error-feedback column rounding directly onto the
    EXACT FROZEN GGML Q2_K grid (fixed FP16 `d`, `dmin`, and 4-bit sub-block `scales`/`mins`).
  - Rewrites ONLY the packed 2-bit `qs` bytes inside a copy of the template GGUF using
    `scripts/antiloop/q2k_block_codec.py`, verifying bit-identical `scales`/`d`/`dmin`, exact byte size,
    and cosine similarity > 0.85 against HF BF16 weights before modifying any tensor.
  - NEVER re-runs `llama-quantize` — 100% grid fidelity, portable to every GGUF runtime.
  - Enforces the shared `< $20.00` cumulative anti-loop budget cap in `/vol/COST_LEDGER_ANTILOOP.jsonl`.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import modal

from common import (
    EXPORTS_DIR,
    RUNS_DIR,
    VOL_PATH,
    append_cost_receipt,
    estimate_usd,
    hf_secret,
    train_image,
    vol,
)

ANTILOOP_SCRIPTS_LOCAL = Path(__file__).resolve().parent.parent / "scripts" / "antiloop"
ANTILOOP_LEDGER = f"{VOL_PATH}/COST_LEDGER_ANTILOOP.jsonl"
DEFAULT_HF_DIR = f"{RUNS_DIR}/p2_c1b_128e_ff1024_exp/hf"
DEFAULT_OUT_ROOT = f"{EXPORTS_DIR}/antiloop"

app = modal.App("inkling-antiloop-gptq")
image = (
    train_image.add_local_python_source("common")
    .add_local_file(str(ANTILOOP_SCRIPTS_LOCAL / "gguf_io.py"), "/root/antiloop_lib/gguf_io.py")
    .add_local_file(str(ANTILOOP_SCRIPTS_LOCAL / "q2k_block_codec.py"), "/root/antiloop_lib/q2k_block_codec.py")
)


def _parse_layers(spec: str, n_layers: int = 24) -> list[int]:
    if spec.strip().lower() == "all":
        return list(range(n_layers))
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ".." in part:
            a, b = part.split("..", 1)
            out.update(range(int(a), int(b) + 1))
        elif "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return sorted(x for x in out if 0 <= x < n_layers)


def _antiloop_spent_usd() -> float:
    p = Path(ANTILOOP_LEDGER)
    if not p.exists():
        return 0.0
    return round(
        sum(float(json.loads(line).get("estimated_usd", 0.0)) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()),
        4,
    )


def _gptq_round_frozen_torch(
    W: "torch.Tensor",       # [out, K] float32 on GPU
    H: "torch.Tensor",       # [K, K] float32 on GPU (symmetric PSD)
    step: "torch.Tensor",    # [out, K] float32 on GPU (frozen d * sc)
    mn: "torch.Tensor",      # [out, K] float32 on GPU (frozen dmin * m)
    q_orig: "torch.Tensor",  # [out, K] uint8 on GPU (template 2-bit codes)
    damp: float = 0.01,
    block_size: int = 128,
) -> tuple["torch.Tensor", float, float, float]:
    """GPU Cholesky block-GPTQ onto the exact frozen Q2_K grid {0,1,2,3} * step - mn.

    Returns (q_new [out, K] uint8, loss_before, loss_after, flip_frac).
    """
    import torch

    out_dim, K = W.shape
    diag = torch.diagonal(H)
    mean_d = diag.mean().clamp_min(1e-12)
    dead = diag <= 0.0
    H_d = H.clone()
    H_d[dead, dead] = mean_d
    # Add adaptive damping if Cholesky hits non-PD
    H_inv = None
    cur_damp = damp
    eye = torch.eye(K, dtype=torch.float32, device=W.device)
    for _ in range(6):
        try:
            Hd_try = H_d + (cur_damp * mean_d) * eye
            L = torch.linalg.cholesky(Hd_try)
            L_inv = torch.linalg.inv(L)
            H_inv_full = L_inv.T @ L_inv
            # Upper-triangular Cholesky factor U of H^{-1} (standard Frantar et al. GPTQ formulation)
            H_inv = torch.linalg.cholesky(H_inv_full, upper=True)
            break
        except RuntimeError:
            cur_damp *= 10.0
    if H_inv is None:
        return q_orig, 0.0, 0.0, 0.0

    # Baseline quadratic loss with template codes
    W_q0 = q_orig.float() * step - mn
    diff0 = W - W_q0
    loss_before = float(((diff0 @ H_d) * diff0).sum().item())

    W_work = W.clone()
    q_new = torch.empty((out_dim, K), dtype=torch.uint8, device=W.device)
    valid_step = step > 0.0
    inv_step = torch.where(valid_step, 1.0 / step.clamp_min(1e-30), torch.zeros_like(step))

    for i1 in range(0, K, block_size):
        i2 = min(i1 + block_size, K)
        cnt = i2 - i1
        W1 = W_work[:, i1:i2].clone()
        Err1 = torch.empty_like(W1)
        Hinv1 = H_inv[i1:i2, i1:i2]
        st1 = step[:, i1:i2]
        ist1 = inv_step[:, i1:i2]
        mn1 = mn[:, i1:i2]
        vs1 = valid_step[:, i1:i2]

        for j in range(cnt):
            w_col = W1[:, j]
            q_col = torch.where(
                vs1[:, j],
                torch.clamp(torch.round((w_col + mn1[:, j]) * ist1[:, j]), 0.0, 3.0),
                torch.zeros_like(w_col),
            )
            q_new[:, i1 + j] = q_col.to(torch.uint8)
            wq_col = q_col * st1[:, j] - mn1[:, j]
            d_jj = Hinv1[j, j].clamp_min(1e-12)
            err = (w_col - wq_col) / d_jj
            Err1[:, j] = err
            if j + 1 < cnt:
                W1[:, j + 1 :] -= err.unsqueeze(1) * Hinv1[j, j + 1 :].unsqueeze(0)

        if i2 < K:
            W_work[:, i2:] -= Err1 @ H_inv[i1:i2, i2:]

    W_q1 = q_new.float() * step - mn
    diff1 = W - W_q1
    loss_after = float(((diff1 @ H_d) * diff1).sum().item())

    # Safety: never accept a code update that increases damped Hessian loss
    if loss_after >= loss_before:
        return q_orig, loss_before, loss_before, 0.0

    flip_frac = float((q_new != q_orig).float().mean().item())
    return q_new, loss_before, loss_after, flip_frac


@app.function(
    image=image,
    gpu=["H200", "B200"],
    cpu=16,
    memory=128 * 1024,
    timeout=3600,
    volumes={VOL_PATH: vol},
    secrets=[hf_secret],
)
def run_frozen_grid_gptq(
    template_gguf: str,
    calib_path: str,
    hf_dir: str = DEFAULT_HF_DIR,
    layers: str = "6..17",
    kinds: str = "down",
    seq_len: int = 8192,
    max_seqs: int = 32,
    damp: float = 0.01,
    min_tokens: int = 64,
    out_tag: str = "",
    use_quant_gu_for_down: bool = True,
    budget_cap_usd: float = 20.0,
) -> dict:
    """Accumulate long-ctx effort=0.9 routed Hessians and perform frozen-grid GPTQ rounding on Q2_K experts."""
    spent = _antiloop_spent_usd()
    if spent + 2.0 > budget_cap_usd:
        raise RuntimeError(f"[BUDGET STOP] Spent ${spent:.4f} too close to cap ${budget_cap_usd:.2f}!")
    print(f"[budget] anti-loop spent so far: ${spent:.4f} / ${budget_cap_usd:.2f}", flush=True)

    t0 = time.time()
    sys.path.insert(0, "/root/antiloop_lib")
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, Inkling2LoopForCausalLM
    from gguf_io import read_gguf_header, sha256_slice
    from q2k_block_codec import (
        BLOCK_Q2K_BYTES,
        QK_K,
        dequant_q2k_raw,
        pack_q2k_codes_into,
        subblock_step_and_min,
        unpack_q2k_raw,
    )

    tpl_p = Path(template_gguf)
    cal_p = Path(calib_path)
    assert tpl_p.exists(), f"Missing template GGUF: {tpl_p}"
    assert cal_p.exists(), f"Missing calib text: {cal_p}"

    target_layers = _parse_layers(layers, 24)
    target_kinds = [k.strip() for k in kinds.split(",") if k.strip()]
    for k in target_kinds:
        assert k in ("gate_up", "down"), f"Invalid kind: {k}"
    # Order gate_up before down when doing both so down sees updated gate_up activations!
    target_kinds = [k for k in ("gate_up", "down") if k in target_kinds]

    hdr = read_gguf_header(tpl_p)
    tmap = hdr.by_name()

    # Copy template GGUF to output location (modified strictly in-place on packed `qs` bytes!)
    out_dir = Path(DEFAULT_OUT_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not out_tag:
        cal_h = hashlib.sha256(cal_p.read_bytes()).hexdigest()[:8]
        out_tag = f"gptq_{cal_h}_L{layers.replace('..','-')}_{'+'.join(target_kinds)}_c{seq_len}x{max_seqs}"
    out_p = out_dir / f"{tpl_p.stem}-{out_tag}.gguf"
    tmp_out = Path("/tmp") / out_p.name
    shutil.copy2(tpl_p, tmp_out)
    assert tmp_out.stat().st_size == tpl_p.stat().st_size

    # Tokenize calibration corpus into fixed `seq_len` chunks
    tok = AutoTokenizer.from_pretrained(hf_dir)
    raw_txt = cal_p.read_text(encoding="utf-8", errors="replace")
    all_ids = tok.encode(raw_txt, add_special_tokens=False)
    seqs: list[torch.Tensor] = []
    for s0 in range(0, len(all_ids) - seq_len + 1, seq_len):
        seqs.append(torch.tensor(all_ids[s0 : s0 + seq_len], dtype=torch.long))
        if len(seqs) >= max_seqs:
            break
    assert seqs, f"Corpus too short ({len(all_ids)} tok) for seq_len={seq_len}"
    print(f"[gptq] prepared {len(seqs)} x {seq_len} = {len(seqs)*seq_len:,} calib tokens | layers={target_layers} kinds={target_kinds}", flush=True)

    device = torch.device("cuda:0")
    model = Inkling2LoopForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, device_map={"": device})
    model.eval()
    cfg = model.config
    n_exp = cfg.n_routed_experts
    ff = cfg.moe_intermediate_size
    E_dim = cfg.hidden_size
    gate_beta, up_beta = cfg.mlp_gate_softcap, cfg.mlp_up_softcap

    # Helper to load & verify exact alignment between HF weight and GGUF Q2_K tensor
    def read_gguf_tensor_bytes(f, tname: str) -> tuple[int, np.ndarray]:
        ti = tmap[tname]
        assert ti.tname == "Q2_K", f"Expected Q2_K for {tname}, got {ti.tname}"
        off = hdr.data_offset + ti.rel_offset
        f.seek(off)
        raw = np.frombuffer(f.read(ti.nbytes), dtype=np.uint8).copy()
        return off, raw

    def check_layout_cosine(w_hf_e0: torch.Tensor, raw_e0: np.ndarray, tname: str) -> str:
        """Verify direct [out, in] vs interleaved gate/up layout; abort if cosine < 0.85."""
        dq = torch.from_numpy(dequant_q2k_raw(raw_e0).reshape(w_hf_e0.shape)).float()
        hf_f = w_hf_e0.detach().cpu().float()
        cos_direct = float(F.cosine_similarity(hf_f.reshape(-1), dq.reshape(-1), dim=0).item())
        if cos_direct >= 0.85:
            return "direct"
        # Check interleaved gate/up ([g0, u0, g1, u1, ...]) for gate_up_exps
        if "gate_up" in tname:
            g, u = hf_f.chunk(2, dim=0)
            inter = torch.stack([g, u], dim=1).reshape_as(hf_f)
            cos_inter = float(F.cosine_similarity(inter.reshape(-1), dq.reshape(-1), dim=0).item())
            if cos_inter >= 0.85:
                return "interleaved"
            raise RuntimeError(f"Layout mismatch on {tname}: cos_direct={cos_direct:.4f}, cos_inter={cos_inter:.4f}")
        raise RuntimeError(f"Layout mismatch on {tname}: cos_direct={cos_direct:.4f}")

    layer_reports: dict[str, dict] = {}

    with tmp_out.open("r+b") as gf:
        for kind in target_kinds:
            batch_sz = 8 if kind == "gate_up" else 12
            in_dim = E_dim if kind == "gate_up" else ff
            out_dim = 2 * ff if kind == "gate_up" else E_dim
            gguf_suf = "ffn_gate_up_exps.weight" if kind == "gate_up" else "ffn_down_exps.weight"
            bytes_per_exp = out_dim * (in_dim // QK_K) * BLOCK_Q2K_BYTES

            # Optional error compensation: when rounding `down`, dequantize current Q2_K `gate_up` for computing `act`
            q_gu_override: dict[int, torch.Tensor] = {}

            for b0 in range(0, len(target_layers), batch_sz):
                batch_layers = target_layers[b0 : b0 + batch_sz]
                t_b = time.time()
                H_map = {li: torch.zeros((n_exp, in_dim, in_dim), dtype=torch.float32, device=device) for li in batch_layers}
                cnt_map = {li: torch.zeros((n_exp,), dtype=torch.int64, device=device) for li in batch_layers}

                if kind == "down" and use_quant_gu_for_down:
                    for li in batch_layers:
                        gu_tname = f"blk.{li}.ffn_gate_up_exps.weight"
                        _, gu_raw = read_gguf_tensor_bytes(gf, gu_tname)
                        gu_bytes_e = (2 * ff) * (E_dim // QK_K) * BLOCK_Q2K_BYTES
                        gu_layout = check_layout_cosine(
                            model.model.layers[li].mlp.experts.gate_up_proj.data[0],
                            gu_raw[:gu_bytes_e],
                            gu_tname,
                        )
                        dq_gu = torch.from_numpy(dequant_q2k_raw(gu_raw).reshape(n_exp, 2 * ff, E_dim))
                        if gu_layout == "interleaved":
                            dq_gu = torch.cat([dq_gu[:, 0::2, :], dq_gu[:, 1::2, :]], dim=1).contiguous()
                        q_gu_override[li] = dq_gu.to(device=device, dtype=torch.bfloat16)

                def make_hook(li: int):
                    H_l = H_map[li]
                    C_l = cnt_map[li]
                    def hook(mod, args):
                        (x,) = args
                        flat = x.reshape(-1, E_dim)
                        _, rw, se = mod.gate(flat)
                        gu_w = q_gu_override[li] if li in q_gu_override else mod.experts.gate_up_proj
                        top_k_r = se.shape[1]
                        se_flat = se.reshape(-1)
                        rw_flat = rw.reshape(-1).float()
                        tok_idx = torch.arange(flat.shape[0], device=device).repeat_interleave(top_k_r)
                        order = torch.argsort(se_flat)
                        se_sorted = se_flat[order]
                        tok_sorted = tok_idx[order]
                        rw_sorted = rw_flat[order]
                        counts = torch.bincount(se_sorted, minlength=n_exp).cpu().tolist()
                        off_e = 0
                        for e, n_tok in enumerate(counts):
                            if n_tok == 0:
                                continue
                            tp = tok_sorted[off_e : off_e + n_tok]
                            w_e = rw_sorted[off_e : off_e + n_tok].unsqueeze(-1)
                            off_e += n_tok
                            x_e = flat[tp]
                            if kind == "gate_up":
                                inp = x_e.float() * w_e
                            else:
                                g_pre, u_pre = F.linear(x_e, gu_w[e]).float().chunk(2, dim=-1)
                                act = (
                                    (gate_beta * torch.tanh(g_pre / gate_beta))
                                    * torch.sigmoid(g_pre)
                                    * (up_beta * torch.tanh(u_pre / up_beta))
                                )
                                inp = act * w_e
                            H_l[e].addmm_(inp.T, inp)
                            C_l[e] += n_tok
                    return hook

                hooks = [model.model.layers[li].mlp.register_forward_pre_hook(make_hook(li)) for li in batch_layers]
                with torch.inference_mode():
                    for si, ids in enumerate(seqs):
                        _ = model.model(input_ids=ids.unsqueeze(0).to(device), use_cache=False)
                for h in hooks:
                    h.remove()
                q_gu_override.clear()
                torch.cuda.synchronize()
                print(f"[gptq:{kind}] accumulated Hessians for layers {batch_layers} in {time.time()-t_b:.1f}s", flush=True)

                # Run frozen-grid GPTQ per layer & expert, then write ONLY packed `qs` back into tmp_out
                for li in batch_layers:
                    t_l = time.time()
                    tname = f"blk.{li}.{gguf_suf}"
                    off, raw = read_gguf_tensor_bytes(gf, tname)
                    raw_2d = raw.reshape(n_exp, bytes_per_exp)
                    w_hf_all = (
                        model.model.layers[li].mlp.experts.gate_up_proj.data
                        if kind == "gate_up"
                        else model.model.layers[li].mlp.experts.down_proj.data
                    )
                    layout = check_layout_cosine(w_hf_all[0], raw_2d[0], tname)

                    tot_before, tot_after = 0.0, 0.0
                    flip_sum = 0.0
                    updated_exps = 0
                    skipped_exps = 0

                    for e in range(n_exp):
                        n_tok = int(cnt_map[li][e].item())
                        if n_tok < min_tokens:
                            skipped_exps += 1
                            continue
                        exp_raw = raw_2d[e]
                        scales, q_np, d_np, dmin_np = unpack_q2k_raw(exp_raw)
                        st_np, mn_np = subblock_step_and_min(scales, d_np, dmin_np)
                        # Expand subblock [n_sb, 16] -> [out_dim, in_dim]
                        n_sb_row = in_dim // QK_K
                        st_t = torch.from_numpy(np.repeat(st_np, 16, axis=-1).reshape(out_dim, in_dim)).to(device)
                        mn_t = torch.from_numpy(np.repeat(mn_np, 16, axis=-1).reshape(out_dim, in_dim)).to(device)
                        q_t = torch.from_numpy(q_np.reshape(out_dim, in_dim)).to(device)

                        w_e = w_hf_all[e].float()
                        if layout == "interleaved":
                            g, u = w_e.chunk(2, dim=0)
                            w_e = torch.stack([g, u], dim=1).reshape_as(w_e)

                        q_new_t, lb, la, ff_e = _gptq_round_frozen_torch(
                            w_e, H_map[li][e], st_t, mn_t, q_t, damp=damp, block_size=128
                        )
                        tot_before += lb
                        tot_after += la
                        if ff_e > 0.0:
                            q_new_np = q_new_t.cpu().numpy().reshape(-1, QK_K)
                            packed = pack_q2k_codes_into(exp_raw, q_new_np)
                            # Hard invariant: scales (0..16) and d/dmin (80..84) MUST be byte-identical!
                            p_blk = packed.reshape(-1, BLOCK_Q2K_BYTES)
                            o_blk = exp_raw.reshape(-1, BLOCK_Q2K_BYTES)
                            assert np.array_equal(p_blk[:, :16], o_blk[:, :16]), f"scales mutated on {tname}[{e}]!"
                            assert np.array_equal(p_blk[:, 80:84], o_blk[:, 80:84]), f"d/dmin mutated on {tname}[{e}]!"
                            raw_2d[e] = packed.reshape(-1)
                            flip_sum += ff_e
                            updated_exps += 1

                    # Flush updated tensor bytes back to tmp_out at exact offset
                    gf.seek(off)
                    gf.write(raw_2d.tobytes())
                    gf.flush()
                    rel_drop = (1.0 - tot_after / tot_before) * 100.0 if tot_before > 0 else 0.0
                    mean_flip = (flip_sum / updated_exps) * 100.0 if updated_exps else 0.0
                    rep = {
                        "layout": layout,
                        "updated_exps": updated_exps,
                        "skipped_exps": skipped_exps,
                        "loss_before": round(tot_before, 4),
                        "loss_after": round(tot_after, 4),
                        "loss_drop_pct": round(rel_drop, 3),
                        "mean_code_flip_pct": round(mean_flip, 3),
                        "elapsed_s": round(time.time() - t_l, 2),
                    }
                    layer_reports[tname] = rep
                    print(
                        f"  [{tname}] upd={updated_exps}/{n_exp} skip={skipped_exps} | "
                        f"H-loss -{rel_drop:.2f}% | flipped={mean_flip:.2f}% | {rep['elapsed_s']:.1f}s",
                        flush=True,
                    )

                del H_map, cnt_map
                torch.cuda.empty_cache()

    # Final byte-integrity verification: untouched header + sample non-target tensors SHA-256 identical
    assert tmp_out.stat().st_size == tpl_p.stat().st_size
    with tpl_p.open("rb") as f_a, tmp_out.open("rb") as f_b:
        assert sha256_slice(f_a, 0, hdr.data_offset) == sha256_slice(f_b, 0, hdr.data_offset), "GGUF header changed!"
        for check_t in ("token_embd.weight", "output.weight", "blk.0.attn_q.weight", "blk.14.attn_v.weight"):
            if check_t in tmap:
                ti = tmap[check_t]
                assert sha256_slice(f_a, hdr.data_offset + ti.rel_offset, ti.nbytes) == sha256_slice(
                    f_b, hdr.data_offset + ti.rel_offset, ti.nbytes
                ), f"Non-target tensor mutated: {check_t}"

    shutil.move(str(tmp_out), str(out_p))
    rep_p = out_p.with_suffix(".gptq_report.json")

    dev = torch.cuda.get_device_name(0)
    gpu_tag = "B200" if "B200" in dev else ("H200" if "H200" in dev else "H100")
    elapsed = time.time() - t0
    cost = estimate_usd(gpu_tag, elapsed, 16, 128)
    append_cost_receipt(
        job_name=f"antiloop_{out_tag}",
        gpu=gpu_tag,
        seconds=elapsed,
        cpu=16,
        memory_gib=128,
        notes=f"template={tpl_p.name} layers={layers} kinds={kinds} seqs={len(seqs)}x{seq_len}",
        metrics={"out_path": str(out_p), "bytes": out_p.stat().st_size},
    )
    rec = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "job_name": f"antiloop_{out_tag}",
        "gpu": gpu_tag,
        "seconds": round(elapsed, 2),
        "estimated_usd": cost,
        "notes": f"layers={layers} kinds={kinds} seqs={len(seqs)}x{seq_len}",
    }
    with Path(ANTILOOP_LEDGER).open("a", encoding="utf-8") as lf:
        lf.write(json.dumps(rec) + "\n")
    rec["antiloop_cumulative_usd"] = _antiloop_spent_usd()

    summary = {
        "out_path": str(out_p),
        "size_bytes": out_p.stat().st_size,
        "size_gib": round(out_p.stat().st_size / 1024**3, 4),
        "template_gguf": str(tpl_p),
        "calib_path": str(cal_p),
        "layers": target_layers,
        "kinds": target_kinds,
        "seqs": len(seqs),
        "seq_len": seq_len,
        "damp": damp,
        "min_tokens": min_tokens,
        "receipt": rec,
        "layer_reports": layer_reports,
    }
    rep_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()
    print(f"[GPTQ DONE] {out_p.name} ({summary['size_gib']:.4f} GiB) | cost=${cost:.4f} | total=${rec['antiloop_cumulative_usd']:.4f}", flush=True)
    return summary


@app.local_entrypoint()
def main(
    template_gguf: str,
    calib_path: str,
    layers: str = "6..17",
    kinds: str = "down",
    seq_len: int = 8192,
    max_seqs: int = 32,
    damp: float = 0.01,
    min_tokens: int = 64,
    out_tag: str = "",
    budget_cap_usd: float = 20.0,
):
    res = run_frozen_grid_gptq.remote(
        template_gguf=template_gguf,
        calib_path=calib_path,
        layers=layers,
        kinds=kinds,
        seq_len=seq_len,
        max_seqs=max_seqs,
        damp=damp,
        min_tokens=min_tokens,
        out_tag=out_tag,
        budget_cap_usd=budget_cap_usd,
    )
    print(json.dumps(res["receipt"], indent=2))
