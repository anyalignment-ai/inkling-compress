#!/usr/bin/env python3
"""Bit-exact GGML Q2_K block codec + frozen-grid GPTQ column rounding.

Exact GGML layout (84 bytes per 256 weights, matching erisinky/src/kernels.metal:66,120
and llama.cpp/ggml block_q2_K):
  - scales[16] : uint8  (low nibble = 4-bit scale sc, high nibble = 4-bit min m)
  - qs[64]     : uint8  (two 32-byte chunks covering elements [0..128) and [128..256);
                         within each chunk, byte j in 0..32 stores 4 two-bit codes at
                         bit shifts 0, 2, 4, 6 for elements b*32 + j, b in 0..4)
  - d          : float16 (superblock scale)
  - dmin       : float16 (superblock min)

Dequant formula for sub-block sb = 2*b + (j >> 4) (or +8 for second 128-element half):
  w = float(d) * (scales[sb] & 0xF) * q - float(dmin) * (scales[sb] >> 4),  q in {0, 1, 2, 3}.

Frozen-grid property (per Fable 5.2 / Astra 6.2 review):
  Keep d, dmin, scales bit-for-bit identical to llama-quantize --imatrix and update ONLY
  the 2-bit qs codes, eliminating the Phase 3 254/256 block-grid mismatch by construction.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_io import read_gguf_header

QK_K = 256
BLOCK_Q2K_BYTES = 84


def unpack_q2k_raw(raw_bytes: bytes | memoryview | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (scales [N,16] u8, q [N,256] u8 in 0..3, d [N] f32, dmin [N] f32)."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    if arr.size % BLOCK_Q2K_BYTES != 0:
        raise ValueError(f"Q2_K buffer length {arr.size} not a multiple of {BLOCK_Q2K_BYTES}")
    n = arr.size // BLOCK_Q2K_BYTES
    blk = arr.reshape(n, BLOCK_Q2K_BYTES)
    scales = blk[:, :16].copy()
    qs = blk[:, 16:80]
    d = blk[:, 80:82].copy().view(np.float16).reshape(n).astype(np.float32)
    dmin = blk[:, 82:84].copy().view(np.float16).reshape(n).astype(np.float32)

    q = np.empty((n, QK_K), dtype=np.uint8)
    q0 = qs[:, :32]   # [N, 32] -> elements 0..128
    q1 = qs[:, 32:64] # [N, 32] -> elements 128..256
    for b in range(4):
        shift = 2 * b
        q[:, b * 32:(b + 1) * 32] = (q0 >> shift) & 0x3
        q[:, (b + 4) * 32:(b + 5) * 32] = (q1 >> shift) & 0x3
    return scales, q, d, dmin


def pack_q2k_codes_into(template_bytes: bytes | np.ndarray, q: np.ndarray) -> np.ndarray:
    """Rewrite ONLY the 64-byte qs payload of template Q2_K blocks from q [N,256] uint8 (0..3).

    Preserves scales[16], raw f16 bits of d, and raw f16 bits of dmin bit-for-bit!
    """
    tpl = np.frombuffer(template_bytes, dtype=np.uint8).copy()
    n = tpl.size // BLOCK_Q2K_BYTES
    assert q.shape == (n, QK_K), f"expected q shape {(n, QK_K)}, got {q.shape}"
    q_u8 = np.clip(q, 0, 3).astype(np.uint8)
    blk = tpl.reshape(n, BLOCK_Q2K_BYTES)
    q0 = np.zeros((n, 32), dtype=np.uint8)
    q1 = np.zeros((n, 32), dtype=np.uint8)
    for b in range(4):
        shift = 2 * b
        q0 |= (q_u8[:, b * 32:(b + 1) * 32] & 0x3) << shift
        q1 |= (q_u8[:, (b + 4) * 32:(b + 5) * 32] & 0x3) << shift
    blk[:, 16:48] = q0
    blk[:, 48:80] = q1
    return tpl


def subblock_step_and_min(scales: np.ndarray, d: np.ndarray, dmin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-element (step [N,16], offset [N,16]) in float32 for the 16 sub-blocks of 16 weights."""
    dl = d[:, None] * (scales & 0x0F).astype(np.float32)
    ml = dmin[:, None] * (scales >> 4).astype(np.float32)
    return dl, ml


def dequant_q2k_raw(raw_bytes: bytes | memoryview | np.ndarray) -> np.ndarray:
    """Dequantize packed Q2_K blocks to float32 [N, 256]."""
    scales, q, d, dmin = unpack_q2k_raw(raw_bytes)
    dl, ml = subblock_step_and_min(scales, d, dmin)
    q16 = q.reshape(-1, 16, 16).astype(np.float32)
    w16 = dl[:, :, None] * q16 - ml[:, :, None]
    return w16.reshape(-1, QK_K)


def requant_nearest_frozen(
    w: np.ndarray,
    scales: np.ndarray,
    d: np.ndarray,
    dmin: np.ndarray,
    orig_q: np.ndarray | None = None,
) -> np.ndarray:
    """Nearest-level 2-bit rounding onto a frozen Q2_K grid.

    When dl == 0 (all 4 grid levels represent the exact same value -ml), preserves orig_q
    if provided so round-trip pack(requant(dequant(raw))) is 100% bit-exact even on dead sub-blocks.
    """
    n = scales.shape[0]
    dl, ml = subblock_step_and_min(scales, d, dmin)
    w16 = w.reshape(n, 16, 16).astype(np.float32)
    safe_dl = np.where(dl > 0.0, dl, 1.0)
    qf = np.rint((w16 + ml[:, :, None]) / safe_dl[:, :, None])
    q = np.clip(qf, 0.0, 3.0).astype(np.uint8)
    if orig_q is not None:
        dead = (dl == 0.0)[:, :, None]
        q = np.where(dead, orig_q.reshape(n, 16, 16), q)
    return q.reshape(n, QK_K)


def gptq_round_frozen_q2k_matrix(
    w_ref: np.ndarray,
    template_raw: bytes | np.ndarray,
    hessian: np.ndarray,
    damp_rel: float = 0.01,
    block_size: int = 128,
) -> tuple[np.ndarray, float, float]:
    """Cholesky block-GPTQ error-feedback rounding of [out_dim, in_dim] onto frozen Q2_K grid.

    Args:
        w_ref: float32 reference weights [R, C] (C divisible by 256).
        template_raw: packed Q2_K bytes for [R, C] whose (scales, d, dmin) stay frozen.
        hessian: symmetric PSD matrix X^T X of shape [C, C] (float32/float64).
        damp_rel: relative diagonal damping (damp_rel * mean(diag(H))).
        block_size: lazy batch update column block size.

    Returns:
        (new_raw_bytes uint8, rel_err_before, rel_err_after) where rel_err is
        trace((W_q - W) H (W_q - W)^T) / trace(W H W^T).
    """
    rows, cols = w_ref.shape
    assert cols % QK_K == 0
    nb = cols // QK_K
    scales, orig_q, d, dmin = unpack_q2k_raw(template_raw)
    dl, ml = subblock_step_and_min(scales, d, dmin)  # [R*nb, 16]
    dl_rc = np.repeat(dl.reshape(rows, nb, 16), 16, axis=2).reshape(rows, cols)
    ml_rc = np.repeat(ml.reshape(rows, nb, 16), 16, axis=2).reshape(rows, cols)
    orig_q_rc = orig_q.reshape(rows, cols)

    h = hessian.astype(np.float64, copy=True)
    diag = np.diag(h)
    dead_cols = diag == 0.0
    h[dead_cols, dead_cols] = 1.0
    mean_d = float(np.mean(np.diag(h)))
    damp = max(damp_rel * mean_d, 1e-8)
    idx = np.arange(cols)
    h[idx, idx] += damp

    # Inverse Cholesky (upper-triangular U such that H^{-1} = U^T U)
    l_chol = None
    for mult in (1.0, 10.0, 100.0, 1000.0):
        try:
            h_try = h.copy()
            if mult > 1.0:
                h_try[idx, idx] += (mult - 1.0) * damp
            l_chol = np.linalg.cholesky(h_try)
            break
        except np.linalg.LinAlgError:
            continue
    if l_chol is None:
        raise RuntimeError("GPTQ Cholesky failed even after 1000x damping")
    h_inv = np.linalg.inv(l_chol.T) @ np.linalg.inv(l_chol)
    h_inv_chol = np.linalg.cholesky(h_inv).T.astype(np.float32)  # upper triangular

    w_orig_q = (dl_rc * orig_q_rc.astype(np.float32) - ml_rc)
    h32 = hessian.astype(np.float32)
    denom = float(np.sum((w_ref @ h32) * w_ref)) + 1e-12
    diff0 = w_orig_q - w_ref
    err_before = float(np.sum((diff0 @ h32) * diff0)) / denom

    w = w_ref.astype(np.float32, copy=True)
    q_out = np.empty((rows, cols), dtype=np.uint8)
    for c0 in range(0, cols, block_size):
        c1 = min(c0 + block_size, cols)
        cnt = c1 - c0
        w_blk = w[:, c0:c1].copy()
        err_blk = np.zeros((rows, cnt), dtype=np.float32)
        hi_blk = h_inv_chol[c0:c1, c0:c1]
        for j in range(cnt):
            col = c0 + j
            wc = w_blk[:, j]
            sc = dl_rc[:, col]
            mn = ml_rc[:, col]
            safe_sc = np.where(sc > 0.0, sc, 1.0)
            qj = np.clip(np.rint((wc + mn) / safe_sc), 0.0, 3.0).astype(np.uint8)
            qj = np.where(sc == 0.0, orig_q_rc[:, col], qj)
            q_out[:, col] = qj
            wq = sc * qj.astype(np.float32) - mn
            d_jj = hi_blk[j, j]
            e = (wc - wq) / (d_jj if abs(d_jj) > 1e-12 else 1.0)
            err_blk[:, j] = e
            if j + 1 < cnt:
                w_blk[:, j + 1:] -= np.outer(e, hi_blk[j, j + 1:])
        if c1 < cols:
            w[:, c1:] -= err_blk @ h_inv_chol[c0:c1, c1:]

    w_new_q = dl_rc * q_out.astype(np.float32) - ml_rc
    diff1 = w_new_q - w_ref
    err_after = float(np.sum((diff1 @ h32) * diff1)) / denom
    new_raw = pack_q2k_codes_into(template_raw, q_out.reshape(rows * nb, QK_K))
    return new_raw, err_before, err_after


def run_selftest(gguf_path: Path, n_blocks: int = 16384) -> None:
    hdr = read_gguf_header(gguf_path)
    q2_tensors = [t for t in hdr.tensors if t.tid == 10]
    assert q2_tensors, f"No Q2_K tensors found in {gguf_path}"
    tested_blocks = 0
    per_t = max(256, n_blocks // min(len(q2_tensors), 8))
    with open(gguf_path, "rb") as f:
        for t in q2_tensors[:8]:
            nb = min(per_t, t.nbytes // BLOCK_Q2K_BYTES)
            f.seek(hdr.data_offset + t.rel_offset)
            raw = f.read(nb * BLOCK_Q2K_BYTES)
            scales, q, d, dmin = unpack_q2k_raw(raw)
            # 1. Exact raw pack/unpack round-trip
            repacked = pack_q2k_codes_into(raw, q).tobytes()
            assert repacked == raw, f"raw pack round-trip failed on {t.name}"
            # 2. Dequant -> nearest frozen requant -> repack bit-exact round-trip
            w = dequant_q2k_raw(raw)
            assert np.isfinite(w).all(), f"non-finite dequant on {t.name}"
            q2 = requant_nearest_frozen(w, scales, d, dmin, orig_q=q)
            diff_q = int(np.sum(q2 != q))
            assert diff_q == 0, f"code mismatch on {t.name}: {diff_q} / {q.size}"
            repacked2 = pack_q2k_codes_into(raw, q2).tobytes()
            assert repacked2 == raw, f"dequant/requant byte mismatch on {t.name}"
            # 3. Cross-check single-element reference formula vs kernels.metal dot_q2k indexing
            b0 = np.frombuffer(raw[:BLOCK_Q2K_BYTES], dtype=np.uint8)
            d0 = float(b0[80:82].view(np.float16)[0])
            dm0 = float(b0[82:84].view(np.float16)[0])
            for lane_sl in range(8):
                j0 = lane_sl * 4
                hp = lane_sl >> 2
                for b in range(4):
                    sc0 = int(b0[2 * b + hp])
                    sc1 = int(b0[2 * (b + 4) + hp])
                    for k in range(4):
                        qv0 = (int(b0[16 + j0 + k]) >> (2 * b)) & 3
                        qv1 = (int(b0[48 + j0 + k]) >> (2 * b)) & 3
                        ref0 = d0 * (sc0 & 0xF) * qv0 - dm0 * (sc0 >> 4)
                        ref1 = d0 * (sc1 & 0xF) * qv1 - dm0 * (sc1 >> 4)
                        assert abs(float(w[0, b * 32 + j0 + k]) - ref0) < 1e-6
                        assert abs(float(w[0, (b + 4) * 32 + j0 + k]) - ref1) < 1e-6
            tested_blocks += nb

    # 4. Synthetic GPTQ sanity test: verify H-weighted quantization error strictly decreases!
    rng = np.random.default_rng(42)
    rows, cols = 64, 512
    with open(gguf_path, "rb") as f:
        t0 = q2_tensors[0]
        f.seek(hdr.data_offset + t0.rel_offset)
        tpl = f.read(rows * (cols // QK_K) * BLOCK_Q2K_BYTES)
    w_q0 = dequant_q2k_raw(tpl).reshape(rows, cols)
    # Perturb reference weights slightly around the frozen grid and construct correlated H
    w_ref = w_q0 + rng.normal(0.0, 0.015, size=(rows, cols)).astype(np.float32)
    a = rng.normal(0.0, 1.0, size=(256, cols)).astype(np.float32)
    # Make correlated columns so GPTQ error feedback has real off-diagonal leverage
    a[:, 1:] = 0.7 * a[:, :-1] + 0.3 * a[:, 1:]
    h = a.T @ a
    new_raw, e_before, e_after = gptq_round_frozen_q2k_matrix(w_ref, tpl, h)
    # Verify scales/d/dmin untouched bit-for-bit!
    tpl_u8 = np.frombuffer(tpl, dtype=np.uint8).reshape(-1, BLOCK_Q2K_BYTES)
    new_u8 = new_raw.reshape(-1, BLOCK_Q2K_BYTES)
    assert np.array_equal(tpl_u8[:, :16], new_u8[:, :16]), "scales modified!"
    assert np.array_equal(tpl_u8[:, 80:84], new_u8[:, 80:84]), "d/dmin modified!"
    assert e_after < e_before, f"GPTQ failed to reduce H-loss: {e_before:.6f} -> {e_after:.6f}"
    print(
        f"[PASS] Q2_K bit-exact codec verified on {tested_blocks:,} real blocks "
        f"({tested_blocks * QK_K:,} weights, 0 mismatches) + GPTQ H-loss {e_before:.5f} -> {e_after:.5f} "
        f"({100*(e_before-e_after)/e_before:.1f}% reduction, scales/d/dmin bit-identical)"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--selftest",
        default="/Users/jake/src/open_src/inkling-compress/models/p2_c1b_128e_ff1024_exp-imatrix_q2k.gguf",
    )
    ap.add_argument("--blocks", type=int, default=16384)
    args = ap.parse_args()
    run_selftest(Path(args.selftest), n_blocks=args.blocks)


if __name__ == "__main__":
    main()
