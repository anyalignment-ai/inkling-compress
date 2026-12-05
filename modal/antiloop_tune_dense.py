"""Frozen-2-Bit Dense/Attention Recovery + Anti-Loop Pilot for 7.742 GiB FF1024-Q2_K.

Freezes ALL 48 exact real GPTQ Q2_K MoE expert tensors (dequantized straight from the target
7.742 GiB GGUF — zero STE mismatch!) plus embeddings and LM head, and lightly tunes ONLY:
  1. Unquantized FP32 control knobs (~136 MiB: norms, expert routers, loop controllers,
     depth-residual mixing queries, convs, rel bias/clip) — written back to GGUF 100% losslessly!
  2. Attention projections (~360 MiB: Q/K/V/O, gate, rel, sink) — re-quantized strictly to
     official Q4_K (Q6_K for attn_v) via llama-quantize --imatrix and transplanted surgically
     into a copy of the exact GPTQ Q2_K GGUF template.

Saves TWO 7.7416 GiB GGUFs in a single H200 run (~$3-$4 total, well inside < $20 budget):
  - Stage A (`tune_kl`): pure unpruned-teacher Forward-KL (short/med tool+coding + 4K effort=0.9)
    restoring exact attention-vs-MLP balance around the frozen 2-bit experts.
  - Stage B (`tune_kl_al`): continues briefly with teacher Forward-KL + gentle thinking-only
    unlikelihood on synthetic k>=3 verbatim repeats from our leak-free calibration corpus.

Hard export invariants asserted before saving:
  - Output file size == exact template size (8,312,450,464 B / 7.7416 GiB).
  - SHA-256 of ALL 48 ffn_*_exps.weight tensors + token_embd.weight + output.weight == IDENTICAL.
  - Attention types strictly match erisinky's contract (Q4_K on q/k/o/gate/rel/sink, Q6_K on v).
"""

from __future__ import annotations

import json
import math
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

from common import (
    DATA_DIR,
    EXPORTS_DIR,
    MODEL_ID,
    RUNS_DIR,
    VOL_PATH,
    append_cost_receipt,
    cuda_llama_image,
    estimate_usd,
    hf_secret,
    vol,
)

ANTILOOP_SCRIPTS_LOCAL = Path(__file__).resolve().parent.parent / "scripts" / "antiloop"
ANTILOOP_LEDGER = f"{VOL_PATH}/COST_LEDGER_ANTILOOP.jsonl"
LLAMA_CPP_DIR = f"{VOL_PATH}/tools/llama.cpp"
CUDA_BUILD_DIR = f"{LLAMA_CPP_DIR}/build_cuda"
DEFAULT_HF_DIR = f"{RUNS_DIR}/p2_c1b_128e_ff1024_exp/hf"
DEFAULT_OUT_ROOT = f"{EXPORTS_DIR}/antiloop"

app = modal.App("inkling-antiloop-tune-dense")
image = (
    cuda_llama_image.add_local_python_source("common")
    .add_local_file(str(ANTILOOP_SCRIPTS_LOCAL / "gguf_io.py"), "/root/antiloop_lib/gguf_io.py")
    .add_local_file(str(ANTILOOP_SCRIPTS_LOCAL / "q2k_block_codec.py"), "/root/antiloop_lib/q2k_block_codec.py")
    .add_local_file(str(ANTILOOP_SCRIPTS_LOCAL / "transplant_gguf_tensors.py"), "/root/antiloop_lib/transplant_gguf_tensors.py")
)


def _antiloop_spent_usd() -> float:
    p = Path(ANTILOOP_LEDGER)
    if not p.exists():
        return 0.0
    return round(
        sum(
            float(json.loads(ln).get("estimated_usd", 0.0))
            for ln in p.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ),
        4,
    )


def _record_cost(job_name: str, gpu: str, seconds: float, cpu: int, mem_gib: int, notes: str, metrics: dict) -> dict:
    cost = estimate_usd(gpu, seconds, cpu, mem_gib)
    append_cost_receipt(
        job_name=job_name, gpu=gpu, seconds=seconds, cpu=cpu, memory_gib=mem_gib, notes=notes, metrics=metrics
    )
    rec = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "job_name": job_name,
        "gpu": gpu,
        "seconds": round(seconds, 2),
        "estimated_usd": cost,
        "notes": notes,
    }
    with Path(ANTILOOP_LEDGER).open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    rec["antiloop_cumulative_usd"] = _antiloop_spent_usd()
    print(f"[ANTILOOP COST] job={job_name} cost=${cost:.4f} total=${rec['antiloop_cumulative_usd']:.4f}", flush=True)
    return rec


def _surgical_export_gguf(
    model,
    base_hf_dir: Path,
    template_gguf: Path,
    imatrix_gguf: Path,
    out_gguf: Path,
    fp32_masters: dict[str, "torch.Tensor"],
    work_tag: str,
) -> dict:
    """Save tuned non-expert weights, convert & quantize ONLY dense tensors cleanly with official
    llama-quantize --imatrix, then transplant those tuned dense tensors straight into a copy of
    `template_gguf` — keeping all 48 GPTQ Q2_K expert tensors + embd + lm_head SHA-256 identical.
    """
    import torch
    from gguf_io import read_gguf_header, sha256_slice
    from transplant_gguf_tensors import transplant

    t0 = time.time()
    stage = Path(f"/tmp/hf_tuned_{work_tag}")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    # Copy tokenizer/config metadata, setting loop_config metadata required by convert_hf_to_gguf.py
    for item in base_hf_dir.iterdir():
        if item.name.endswith(".safetensors") or item.name == "model.safetensors.index.json":
            continue
        if item.name == "config.json":
            cfg = json.loads(item.read_text(encoding="utf-8"))
            if "loop_layer_index_start" in cfg:
                prev_lc = cfg.get("loop_config") or {}
                cfg["loop_config"] = {
                    "core_start": cfg["loop_layer_index_start"],
                    "core_end": cfg["loop_layer_index_end"],
                    "num_passes": cfg.get("loop_num_passes", prev_lc.get("num_passes", 3)),
                    "gate_rank": cfg.get("loop_gate_rank", prev_lc.get("gate_rank", 64)),
                    "is_varloop": bool(prev_lc.get("is_varloop", cfg.get("is_varloop", False))),
                }
            (stage / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        elif item.is_file():
            (stage / item.name).symlink_to(item)

    # Save tuned weights with exact FP32 masters for F32-native control knobs and BF16 for 2D attn projections
    orig_dtypes = {}
    with torch.no_grad():
        pmap = dict(model.named_parameters())
        for name, m_t in fp32_masters.items():
            p = pmap[name]
            orig_dtypes[name] = p.dtype
            if _is_attn_proj(name, p):
                p.data = m_t.detach().to(device=p.device, dtype=torch.bfloat16)
            else:
                p.data = m_t.detach().to(device=p.device, dtype=torch.float32)

    model.save_pretrained(str(stage), safe_serialization=True, max_shard_size="8GB")

    # Restore BF16 param tensors in case Stage B continues training
    with torch.no_grad():
        pmap = dict(model.named_parameters())
        for name, dt in orig_dtypes.items():
            p = pmap[name]
            p.data = fp32_masters[name].detach().to(device=p.device, dtype=dt)
    orig_dtypes.clear()

    # Write loop_config metadata AFTER save_pretrained (which overwrites config.json!)
    cfg = json.loads((base_hf_dir / "config.json").read_text(encoding="utf-8"))
    if "loop_layer_index_start" in cfg:
        prev_lc = cfg.get("loop_config") or {}
        cfg["loop_config"] = {
            "core_start": cfg["loop_layer_index_start"],
            "core_end": cfg["loop_layer_index_end"],
            "num_passes": cfg.get("loop_num_passes", prev_lc.get("num_passes", 3)),
            "gate_rank": cfg.get("loop_gate_rank", prev_lc.get("gate_rank", 64)),
            "is_varloop": bool(prev_lc.get("is_varloop", cfg.get("is_varloop", False))),
        }
    (stage / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    root = Path(LLAMA_CPP_DIR)
    cpu_quant = root / "build" / "bin" / "llama-quantize"
    quant_bin = cpu_quant if cpu_quant.exists() else (Path(CUDA_BUILD_DIR) / "bin" / "llama-quantize")
    bf16_tmp = Path(f"/tmp/tuned_{work_tag}-BF16.gguf")
    donor_tmp = Path(f"/tmp/tuned_{work_tag}-donor.gguf")
    subprocess.run(
        ["python3", str(root / "convert_hf_to_gguf.py"), str(stage), "--outfile", str(bf16_tmp), "--outtype", "bf16"],
        check=True,
        env={**__import__("os").environ, "PYTHONPATH": str(root / "gguf-py") + ":" + __import__("os").environ.get("PYTHONPATH", "")},
    )
    shutil.rmtree(stage, ignore_errors=True)

    # Fast dummy q4_0 for the 48 expert tensors (they are DISCARDED — never transplanted!),
    # while quantizing attn_q/k/o/gate/rel/sink strictly to Q4_K and attn_v to Q6_K using imatrix.
    subprocess.run(
        [
            str(quant_bin),
            "--imatrix", str(imatrix_gguf),
            "--token-embedding-type", "q4_0",
            "--output-tensor-type", "q4_0",
            "--tensor-type", "attn_v\\.weight=q6_K",
            "--tensor-type", "ffn_gate_up_exps\\.weight=q4_0",
            "--tensor-type", "ffn_down_exps\\.weight=q4_0",
            str(bf16_tmp),
            str(donor_tmp),
            "Q4_K_M",
            "16",
        ],
        check=True,
    )
    bf16_tmp.unlink(missing_ok=True)

    # Transplant ONLY non-expert, non-embedding, non-lm_head tensors whose type matches template exactly!
    ht = read_gguf_header(template_gguf)
    hd = read_gguf_header(donor_tmp)
    mt, md = ht.by_name(), hd.by_name()
    keep_frozen_suffixes = ("ffn_gate_up_exps.weight", "ffn_down_exps.weight")
    keep_frozen_exact = {"token_embd.weight", "output.weight"}
    swap_names: list[str] = []
    for name, ti in mt.items():
        if name in keep_frozen_exact or name.endswith(keep_frozen_suffixes):
            continue
        assert name in md, f"Missing tuned tensor in donor GGUF: {name}"
        di = md[name]
        assert di.tid == ti.tid and di.nbytes == ti.nbytes, (
            f"Type/size mismatch on {name}: template={ti.tname}({ti.nbytes}) vs donor={di.tname}({di.nbytes})"
        )
        swap_names.append(name)

    tmp_final = Path(f"/tmp/{out_gguf.name}")
    transplant(template_gguf, donor_tmp, tmp_final, swap_names, max_gib=0.0, verify="swapped", dry_run=False)
    donor_tmp.unlink(missing_ok=True)

    # Hard SHA-256 verification: exact file size + ALL 48 GPTQ Q2_K experts + embd + output untouched!
    assert tmp_final.stat().st_size == template_gguf.stat().st_size, (
        f"Size mismatch: {tmp_final.stat().st_size} vs {template_gguf.stat().st_size}"
    )
    hf_out = read_gguf_header(tmp_final)
    mo = hf_out.by_name()
    with template_gguf.open("rb") as fa, tmp_final.open("rb") as fb:
        for name, ti in mt.items():
            if name in keep_frozen_exact or name.endswith(keep_frozen_suffixes):
                oi = mo[name]
                assert oi.tid == ti.tid and oi.nbytes == ti.nbytes
                assert sha256_slice(fa, ht.data_offset + ti.rel_offset, ti.nbytes) == sha256_slice(
                    fb, hf_out.data_offset + oi.rel_offset, oi.nbytes
                ), f"Frozen tensor mutated: {name}"

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp_final), str(out_gguf))
    dt = time.time() - t0
    print(
        f"[export:{work_tag}] -> {out_gguf.name} ({out_gguf.stat().st_size/1024**3:.4f} GiB) | "
        f"swapped={len(swap_names)} dense tensors, verified 50 frozen tensors SHA-256 identical in {dt:.1f}s",
        flush=True,
    )
    return {"path": str(out_gguf), "bytes": out_gguf.stat().st_size, "swapped_dense": len(swap_names), "secs": round(dt, 1)}


def _is_attn_proj(name: str, p=None) -> bool:
    is_2d = True if p is None else (p.ndim == 2)
    return is_2d and "self_attn." in name and name.endswith(".weight") and "norm" not in name and "bias" not in name and "clip" not in name


def _is_frozen_param(name: str, p) -> bool:
    if "embed_tokens" in name or "lm_head" in name:
        return True
    if p.ndim == 3 and ("gate_up_proj" in name or "down_proj" in name):
        return True
    if "experts." in name:
        return True
    return False


def _build_synthetic_repeat_seqs(
    calib_txt: Path,
    tokenizer,
    n_seqs: int = 48,
    max_prefix_toks: int = 2200,
    seed: int = 2026,
) -> list[dict]:
    """Build leak-free synthetic thinking-only repeat sequences (k=1..5) from real non-eval
    `<|content_thinking|>` segments inside `antiloop_calib_longctx_v1_*.txt`.
    Marks ONLY repeat tokens at k >= 3 (3rd, 4th, 5th consecutive verbatim emission) for gentle
    anti-loop unlikelihood — leaving normal reasoning and 1x/2x references untouched!
    """
    import torch

    rng = random.Random(seed)
    raw = calib_txt.read_text(encoding="utf-8", errors="replace")
    # Grab segments starting right after <|content_thinking|> up to <|end_message|>
    blocks = re.findall(r"<\|content_thinking\|>(.*?)<\|end_message\|>", raw, re.S)
    long_blocks = [b for b in blocks if len(b) >= 600]
    if not long_blocks:
        # Fallback: split whole documents at <|content_thinking|>
        parts = raw.split("<|content_thinking|>")
        long_blocks = [p[:12000] for p in parts[1:] if len(p) >= 600]

    # Also grab preceding context so repeats occur inside real multi-turn 2K-3K contexts!
    doc_splits = [m.start() for m in re.finditer(r"<\|content_thinking\|>", raw)]
    rng.shuffle(doc_splits)

    out: list[dict] = []
    for pos in doc_splits:
        if len(out) >= n_seqs:
            break
        end_m = raw.find("<|end_message|>", pos + 20)
        if end_m < 0:
            end_m = min(len(raw), pos + 8000)
        think_body = raw[pos + len("<|content_thinking|>") : end_m]
        if len(think_body) < 400:
            continue
        t_ids = tokenizer.encode(think_body, add_special_tokens=False)
        if len(t_ids) < 120:
            continue
        # Context before <|content_thinking|> (up to ~6K chars)
        ctx_start = max(0, pos - 6500)
        ctx_txt = raw[ctx_start : pos + len("<|content_thinking|>")]
        c_ids = tokenizer.encode(ctx_txt, add_special_tokens=False)
        if len(c_ids) > max_prefix_toks - 200:
            c_ids = c_ids[-(max_prefix_toks - 200) :]

        period = rng.choice([3, 4, 6, 10, 14, 19, 24, 32, 44])
        reps = 8 if period <= 8 else 5
        if len(t_ids) < period + 40:
            continue
        cut = rng.randint(30, min(len(t_ids) - period, 700))
        unit = t_ids[cut : cut + period]
        seq_ids = c_ids + t_ids[:cut] + unit * reps
        onset = len(c_ids) + cut
        # Apply gentle unlikelihood starting at k=3 (index onset + 2*period) for medium, k=4 for tiny
        ul_start = onset + (3 if period <= 8 else 2) * period
        out.append({
            "input_ids": torch.tensor(seq_ids, dtype=torch.long),
            "ul_start": ul_start,
            "ul_end": len(seq_ids),
            "period": period,
            "reps": reps,
        })
    print(f"[antiloop-synth] built {len(out)} leak-free thinking-only synthetic repeat seqs", flush=True)
    return out


@app.function(
    image=image,
    cpu=16,
    memory=128 * 1024,
    timeout=2400,
    volumes={VOL_PATH: vol},
)
def export_dense_batch_on_cpu(
    items: list[dict],
    base_hf_dir: str,
    template_gguf: str,
    imatrix_gguf: str,
    out_prefix: str,
) -> dict:
    """Cheap CPU-only sequential batch export (~$0.14/GGUF vs ~$0.51 on H200).
    Loads base HF once, exports each saved dense checkpoint via official llama-quantize --imatrix,
    transplants into template_gguf, SHA-256 verifies all 50 frozen tensors, and does a single clean
    vol.commit() with zero concurrent ledger-write race."""
    t0 = time.time()
    sys.path.insert(0, "/root/antiloop_lib")
    import torch
    from transformers import Inkling2LoopForCausalLM

    subprocess.run(["pip", "install", "-q", "-e", str(Path(LLAMA_CPP_DIR) / "gguf-py")], check=True)
    vol.reload()
    model = Inkling2LoopForCausalLM.from_pretrained(base_hf_dir, dtype=torch.bfloat16)
    results = {}
    for it in items:
        key = it["key"]
        pt_p = Path(it["dense_pt"])
        dense_sd = torch.load(pt_p, map_location="cpu", weights_only=True)
        results[key] = _surgical_export_gguf(
            model=model,
            base_hf_dir=Path(base_hf_dir),
            template_gguf=Path(template_gguf),
            imatrix_gguf=Path(imatrix_gguf),
            out_gguf=Path(it["out_gguf"]),
            fp32_masters=dense_sd,
            work_tag=it["work_tag"],
        )
        del dense_sd
        pt_p.unlink(missing_ok=True)
    del model
    receipt = _record_cost(
        job_name=f"antiloop_export_{out_prefix}",
        gpu="cpu",
        seconds=time.time() - t0,
        cpu=16,
        mem_gib=128,
        notes=f"cpu surgical export ({len(items)} ggufs) for {out_prefix}",
        metrics=results,
    )
    # Also update the report json on /vol with export metadata
    rep_p = Path(DEFAULT_OUT_ROOT) / f"{out_prefix}_report.json"
    if rep_p.exists():
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        rep["exports"] = results
        rep["export_receipt"] = receipt
        rep_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    vol.commit()
    return {"exports": results, "receipt": receipt}


@app.function(
    image=image,
    gpu="H200",
    cpu=16,
    memory=128 * 1024,
    timeout=3600,
    volumes={VOL_PATH: vol},
    secrets=[hf_secret],
)
def run_tune_dense_pilot(
    template_gguf: str,
    imatrix_gguf: str,
    calib_path: str,
    hf_dir: str = DEFAULT_HF_DIR,
    short_cache_file: str = "teacher_onpolicy_full2400_k72.pt",
    long_seq_len: int = 4096,
    long_num_seqs: int = 28,
    steps_a: int = 80,
    steps_b: int = 40,
    grad_accum: int = 4,
    lr_fp32: float = 3e-5,
    lr_attn: float = 1.2e-5,
    proto_weight: float = 2.0,
    ul_alpha: float = 0.04,
    ul_prob_thresh: float = 0.35,
    out_prefix: str = "ff1024_q2k_gptq_v2",
    max_minutes: float = 25.0,
    seed: int = 2026,
    budget_cap_usd: float = 20.0,
    defer_export: bool = True,
) -> dict:
    spent = _antiloop_spent_usd()
    if spent + 2.0 > budget_cap_usd:
        raise RuntimeError(f"[BUDGET STOP] Spent ${spent:.4f} too close to cap ${budget_cap_usd:.2f}!")
    print(f"[budget] anti-loop spent so far: ${spent:.4f} / ${budget_cap_usd:.2f}", flush=True)

    t0 = time.time()
    sys.path.insert(0, "/root/antiloop_lib")
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from transformers import AutoTokenizer, Inkling2LoopForCausalLM
    from gguf_io import read_gguf_header
    from q2k_block_codec import dequant_q2k_raw

    # Ensure gguf-py is importable in the current process (no pip restart needed!)
    gguf_py_dir = str(Path(LLAMA_CPP_DIR) / "gguf-py")
    if gguf_py_dir not in sys.path:
        sys.path.insert(0, gguf_py_dir)
    if not defer_export:
        subprocess.run(["pip", "install", "-q", "-e", gguf_py_dir], check=True)
    import gguf as gguf_lib

    device = torch.device("cuda:0")
    dev_name = torch.cuda.get_device_name(0)
    gpu_tag = "B200" if "B200" in dev_name else ("H200" if "H200" in dev_name else "H100")

    tpl_p = Path(template_gguf)
    im_p = Path(imatrix_gguf)
    cal_p = Path(calib_path)
    assert tpl_p.exists() and im_p.exists() and cal_p.exists()

    def apply_lm_head(h_c: torch.Tensor, w_lm: torch.Tensor, softcap: float | None, out_scale: float | None = None) -> torch.Tensor:
        lg = F.linear(h_c, w_lm).float()
        if out_scale is not None and out_scale != 1.0:
            lg = lg * float(out_scale)
        if softcap is not None and float(softcap) > 0.0:
            sc = float(softcap)
            lg = sc * torch.tanh(lg / sc)
        return lg

    def verify_lm_head_parity(m, sample_ids: torch.Tensor) -> tuple[float | None, float | None]:
        """Hard assertion guaranteeing chunked head matches m.forward().logits exactly (softcap/scale/etc.)."""
        sc = getattr(m.config, "final_logit_softcapping", None) or getattr(m.config, "logit_softcap", None)
        if sc is None:
            for k, v in vars(m.config).items():
                if "softcap" in k.lower() and "attn" not in k.lower() and "mlp" not in k.lower() and v:
                    sc = v
                    break
        osc = getattr(m.config, "logit_scale", None)
        x16 = sample_ids[:16].unsqueeze(0).to(device=device, dtype=torch.long)
        with torch.inference_mode():
            ref_lg = m(input_ids=x16, use_cache=False).logits[0].float()
            h16 = m.model(input_ids=x16, use_cache=False).last_hidden_state[0]
            got_lg = apply_lm_head(h16, m.lm_head.weight.data, sc, osc)
            err = float((ref_lg - got_lg).abs().max().item())
            if err > 5e-2 and osc is not None:
                got_no = apply_lm_head(h16, m.lm_head.weight.data, sc, None)
                err_no = float((ref_lg - got_no).abs().max().item())
                if err_no < err:
                    osc, err = None, err_no
            if err > 5e-2 and sc is None:
                got_30 = apply_lm_head(h16, m.lm_head.weight.data, 30.0, osc)
                err_30 = float((ref_lg - got_30).abs().max().item())
                if err_30 < err:
                    sc, err = 30.0, err_30
            if err >= 5e-2:
                rel_cfg = {k: v for k, v in vars(m.config).items() if any(w in k.lower() for w in ("soft", "cap", "scale", "logit"))}
                raise AssertionError(f"LM head parity FAILED: max_abs_err={err:.4f} (softcap={sc}, scale={osc}, cfg={rel_cfg})")
        print(f"[parity OK] chunked lm_head matches model.forward().logits (max_abs={err:.5f}, softcap={sc}, scale={osc})", flush=True)
        return sc, osc

    tokenizer = AutoTokenizer.from_pretrained(hf_dir)
    cal_tag = cal_p.stem[-10:]
    # Keyed with `_sc` suffix so we NEVER reuse any prior un-softcapped teacher cache!
    long_cache_p = Path(DATA_DIR) / f"teacher_longctx_{cal_tag}_L{long_seq_len}_n{long_num_seqs}_k64_sc.pt"

    # ------------------------------------------------------------------
    # 1. Pre-cache unpruned FF=1152 teacher top-64 logprobs on 4K effort=0.9 traces (reusable!)
    # ------------------------------------------------------------------
    if not long_cache_p.exists():
        t_tc = time.time()
        print(f"[teacher] caching unpruned {MODEL_ID} top-64 softcapped logprobs ({long_num_seqs}x{long_seq_len})...", flush=True)
        raw_ids = tokenizer.encode(cal_p.read_text(encoding="utf-8", errors="replace"), add_special_tokens=False)
        chunks_ids = []
        for s0 in range(0, len(raw_ids) - long_seq_len + 1, long_seq_len):
            chunks_ids.append(torch.tensor(raw_ids[s0 : s0 + long_seq_len], dtype=torch.long))
            if len(chunks_ids) >= long_num_seqs:
                break
        teacher = Inkling2LoopForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device)
        teacher.eval()
        t_sc, t_osc = verify_lm_head_parity(teacher, chunks_ids[0])
        lm_w_t = teacher.lm_head.weight.data
        long_seqs = []
        with torch.inference_mode():
            for ci, ids in enumerate(chunks_ids):
                h = teacher.model(input_ids=ids.unsqueeze(0).to(device), use_cache=False).last_hidden_state[0, :-1, :]
                idxs, lps, tails = [], [], []
                for c0 in range(0, h.shape[0], 512):
                    lg = apply_lm_head(h[c0 : c0 + 512], lm_w_t, t_sc, t_osc)
                    logp = F.log_softmax(lg, dim=-1)
                    tlp, tidx = torch.topk(logp, k=64, dim=-1)
                    sump = tlp.double().exp().sum(dim=-1).clamp(max=1.0 - 1e-12)
                    tail = torch.log1p(-sump).float()
                    idxs.append(tidx.to(torch.int32).cpu())
                    lps.append(tlp.to(torch.float16).cpu())
                    tails.append(tail.to(torch.float16).cpu())
                long_seqs.append({
                    "input_ids": ids,
                    "asst_start": 1,
                    "top_idx": torch.cat(idxs, dim=0),
                    "top_logp": torch.cat(lps, dim=0),
                    "tail_logp": torch.cat(tails, dim=0),
                })
        del teacher, lm_w_t
        torch.cuda.empty_cache()
        torch.save({"seqs": long_seqs, "calib": str(cal_p), "seq_len": long_seq_len, "softcap": t_sc}, long_cache_p)
        vol.commit()
        print(f"[teacher] cached {len(long_seqs)} x {long_seq_len} seqs in {time.time()-t_tc:.1f}s -> {long_cache_p.name}", flush=True)
    else:
        print(f"[teacher] reusing {long_cache_p.name}", flush=True)

    long_all = torch.load(long_cache_p, map_location="cpu", weights_only=False)["seqs"]
    long_val = long_all[-4:]
    long_train = long_all[:-4]

    short_cache = torch.load(Path(DATA_DIR) / short_cache_file, map_location="cpu", weights_only=False)
    short_all = short_cache["seqs"]
    proto_t = torch.tensor(sorted(short_cache["protocol_ids"]), dtype=torch.long, device=device)
    short_val = short_all[-32:]
    short_train = short_all[:-32]

    synth_ul = _build_synthetic_repeat_seqs(cal_p, tokenizer, n_seqs=48, seed=seed)

    # ------------------------------------------------------------------
    # 2. Load FF1024 student & lock ALL 48 expert tensors to EXACT dequantized GPTQ Q2_K values!
    # ------------------------------------------------------------------
    model = Inkling2LoopForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16).to(device)
    hdr = read_gguf_header(tpl_p)
    tmap = hdr.by_name()
    n_exp = model.config.n_routed_experts
    ff = model.config.moe_intermediate_size
    E_dim = model.config.hidden_size
    min_cos = 1.0
    with tpl_p.open("rb") as gf, torch.no_grad():
        for li in range(model.config.num_hidden_layers):
            exps = model.model.layers[li].mlp.experts
            for kind, param, shape in (
                ("ffn_gate_up_exps.weight", exps.gate_up_proj, (n_exp, 2 * ff, E_dim)),
                ("ffn_down_exps.weight", exps.down_proj, (n_exp, E_dim, ff)),
            ):
                ti = tmap[f"blk.{li}.{kind}"]
                gf.seek(hdr.data_offset + ti.rel_offset)
                raw = np.frombuffer(gf.read(ti.nbytes), dtype=np.uint8)
                if ti.tname == "Q2_K":
                    dq_np = dequant_q2k_raw(raw).reshape(shape)
                else:
                    qtype = gguf_lib.GGMLQuantizationType(ti.tid)
                    dq_np = gguf_lib.quants.dequantize(raw.copy(), qtype).reshape(shape).astype(np.float32, copy=False)
                dq = torch.from_numpy(dq_np)
                # Verify layout alignment via cosine similarity on expert 0
                w0_hf = param.data[0].detach().cpu().float()
                cos_d = float(F.cosine_similarity(w0_hf.reshape(-1), dq[0].float().reshape(-1), dim=0).item())
                if cos_d < 0.85 and "gate_up" in kind:
                    dq_un = torch.cat([dq[:, 0::2, :], dq[:, 1::2, :]], dim=1).contiguous()
                    cos_i = float(F.cosine_similarity(w0_hf.reshape(-1), dq_un[0].float().reshape(-1), dim=0).item())
                    assert cos_i >= 0.85, f"Layout mismatch on {ti.name}: cos_d={cos_d:.4f} cos_i={cos_i:.4f}"
                    dq = dq_un
                    cos_d = cos_i
                else:
                    assert cos_d >= 0.85, f"Layout mismatch on {ti.name}: cos_d={cos_d:.4f}"
                min_cos = min(min_cos, cos_d)
                param.data.copy_(dq.to(device=device, dtype=torch.bfloat16))
    print(f"[init] loaded 48 exact frozen quantized expert tensors (min_cos={min_cos:.4f})", flush=True)
    s_sc, s_osc = verify_lm_head_parity(model, short_val[0]["input_ids"])

    # Freeze experts + embed_tokens + lm_head; keep FP32 master weights for trainable dense knobs + attn
    fp32_masters: dict[str, torch.Tensor] = {}
    grp_fp32: list[torch.nn.Parameter] = []
    grp_attn: list[torch.nn.Parameter] = []
    n_frozen = 0
    grp_fp32_names: list[str] = []
    grp_attn_names: list[str] = []
    for name, p in model.named_parameters():
        if _is_frozen_param(name, p):
            p.requires_grad_(False)
            n_frozen += p.numel()
        else:
            p.requires_grad_(True)
            m = torch.nn.Parameter(p.data.detach().float().clone())
            fp32_masters[name] = m
            if _is_attn_proj(name, p):
                grp_attn.append(m)
                grp_attn_names.append(name)
            else:
                grp_fp32.append(m)
                grp_fp32_names.append(name)
    n_t_fp32 = sum(p.numel() for p in grp_fp32)
    n_t_attn = sum(p.numel() for p in grp_attn)
    print(
        f"[params] frozen={n_frozen/1e9:.2f}B | trainable FP32-knobs={n_t_fp32/1e6:.2f}M ({len(grp_fp32_names)} tensors, lr={lr_fp32}) | "
        f"trainable attn={n_t_attn/1e6:.2f}M ({len(grp_attn_names)} tensors, lr={lr_attn})",
        flush=True,
    )
    print(f"[params] sample attn: {grp_attn_names[:8]}", flush=True)
    print(f"[params] sample fp32: {grp_fp32_names[:10]}", flush=True)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    opt = torch.optim.AdamW(
        [
            {"params": grp_fp32, "lr": lr_fp32, "weight_decay": 0.0},
            {"params": grp_attn, "lr": lr_attn, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    lm_w = model.lm_head.weight  # frozen [V, E_dim]
    pmap = dict(model.named_parameters())

    def sync_masters_to_model():
        with torch.no_grad():
            for nm, m in fp32_masters.items():
                pmap[nm].data.copy_(m.data.to(pmap[nm].dtype))

    def copy_grads_to_masters_and_step(lr_scale: float):
        for g, base_lr in zip(opt.param_groups, (lr_fp32, lr_attn)):
            g["lr"] = base_lr * lr_scale
        for nm, m in fp32_masters.items():
            g = pmap[nm].grad
            m.grad = g.float() if g is not None else None
            pmap[nm].grad = None
        gnorm = float(torch.nn.utils.clip_grad_norm_(list(fp32_masters.values()), 1.0).item())
        opt.step()
        opt.zero_grad(set_to_none=True)
        sync_masters_to_model()
        return gnorm

    # Memory-safe chunked Forward-KL (peak logits VRAM ~256 MiB even on 4K-8K sequences!)
    def chunk_kl_fn(h_c, tidx_c, tlp_c, ttail_c, w_c):
        lg = apply_lm_head(h_c, lm_w, s_sc, s_osc)
        logp = F.log_softmax(lg, dim=-1)
        s_lp = logp.gather(-1, tidx_c)
        s_sump = s_lp.double().exp().sum(dim=-1).clamp(max=1.0 - 1e-12)
        s_tail = torch.log1p(-s_sump).float()
        t_p = tlp_c.exp()
        t_tail_p = ttail_c.exp()
        kl = ((t_p * (tlp_c - s_lp)).sum(dim=-1) + t_tail_p * (ttail_c - s_tail)).clamp_min(0.0)
        return (kl * w_c).sum()

    def seq_kl_loss(seq: dict, use_proto: bool, chunk_sz: int = 256):
        x = seq["input_ids"].unsqueeze(0).to(device=device, dtype=torch.long)
        p_len = int(seq["asst_start"])
        h = model.model(input_ids=x, use_cache=False).last_hidden_state[0, p_len - 1 : -1, :]
        tidx = seq["top_idx"].to(device=device, dtype=torch.long)
        tlp = seq["top_logp"].to(device=device, dtype=torch.float32)
        ttail = seq["tail_logp"].to(device=device, dtype=torch.float32)
        T = h.shape[0]
        if use_proto and proto_weight != 1.0:
            tgt = x[0, p_len:]
            is_p = (tgt.unsqueeze(-1) == proto_t.unsqueeze(0)).any(dim=-1)
            w = torch.where(is_p, torch.full((T,), proto_weight, device=device), torch.ones((T,), device=device))
        else:
            w = torch.ones((T,), device=device)
        tot = h.new_zeros((), dtype=torch.float32)
        for c0 in range(0, T, chunk_sz):
            c1 = min(T, c0 + chunk_sz)
            if torch.is_grad_enabled():
                tot = tot + checkpoint(chunk_kl_fn, h[c0:c1], tidx[c0:c1], tlp[c0:c1], ttail[c0:c1], w[c0:c1], use_reentrant=False)
            else:
                tot = tot + chunk_kl_fn(h[c0:c1], tidx[c0:c1], tlp[c0:c1], ttail[c0:c1], w[c0:c1])
        return tot / w.sum().clamp_min(1.0)

    def seq_ul_loss(item: dict) -> tuple[torch.Tensor, float]:
        """Gentle thinking-only unlikelihood on k>=3 verbatim copy tokens where P(copy) > thresh."""
        x = item["input_ids"].unsqueeze(0).to(device=device, dtype=torch.long)
        u0, u1 = int(item["ul_start"]), int(item["ul_end"])
        h = model.model(input_ids=x, use_cache=False).last_hidden_state[0, u0 - 1 : u1 - 1, :]
        tgt = x[0, u0:u1]
        lg = apply_lm_head(h, lm_w, s_sc, s_osc)
        logp = F.log_softmax(lg, dim=-1)
        p_copy = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).exp()
        mask = (p_copy > ul_prob_thresh).float()
        ul = -torch.log((1.0 - p_copy * 0.999).clamp_min(1e-4))
        loss = (ul * mask).sum() / max(1.0, float(tgt.numel()))
        return loss, float(p_copy.mean().item())

    @torch.no_grad()
    def eval_all(tag: str) -> dict:
        model.eval()
        sk = [float(seq_kl_loss(s, use_proto=False, chunk_sz=512).item()) for s in short_val]
        lk = [float(seq_kl_loss(s, use_proto=False, chunk_sz=512).item()) for s in long_val]
        # Track student vs teacher entropy on first 8 short_val seqs to catch logit drift immediately
        se_list, te_list = [], []
        for s in short_val[:8]:
            x = s["input_ids"].unsqueeze(0).to(device=device, dtype=torch.long)
            p_len = int(s["asst_start"])
            h = model.model(input_ids=x, use_cache=False).last_hidden_state[0, p_len - 1 : -1, :]
            lg = apply_lm_head(h[:256], lm_w, s_sc, s_osc)
            lp = F.log_softmax(lg, dim=-1)
            se_list.append(float(-(lp.exp() * lp).sum(dim=-1).mean().item()))
            tlp = s["top_logp"][: lg.shape[0]].float()
            tt = s["tail_logp"][: lg.shape[0]].float()
            te_list.append(float((-(tlp.exp() * tlp).sum(dim=-1) - tt.exp() * tt).mean().item()))
        pcs = []
        for it in synth_ul[:12]:
            _, pc = seq_ul_loss(it)
            pcs.append(pc)
        r = {
            "tag": tag,
            "short_val_kl": round(sum(sk) / len(sk), 5),
            "long_val_kl": round(sum(lk) / len(lk), 5),
            "s_ent": round(sum(se_list) / max(1, len(se_list)), 4),
            "t_ent": round(sum(te_list) / max(1, len(te_list)), 4),
            "synth_copy_p": round(sum(pcs) / max(1, len(pcs)), 4),
            "synth_esc_p": round(1.0 - sum(pcs) / max(1, len(pcs)), 4),
        }
        print(
            f"[EVAL {tag}] short_kl={r['short_val_kl']:.5f} | long_kl={r['long_val_kl']:.5f} | "
            f"ent={r['s_ent']:.3f}(T={r['t_ent']:.3f}) | synth_k3+_P(esc)={r['synth_esc_p']:.4f}",
            flush=True,
        )
        model.train()
        return r

    eval_log = [eval_all("init_frozen_exps")]
    rng = random.Random(seed)
    exports = {}
    dense_pts = {}
    out_dir = Path(DEFAULT_OUT_ROOT)
    tmp_pt_dir = Path(RUNS_DIR) / "antiloop_tmp"
    if defer_export:
        tmp_pt_dir.mkdir(parents=True, exist_ok=True)

    def _save_or_export(stage_key: str, out_path: Path, work_tag: str):
        if defer_export:
            pt_p = tmp_pt_dir / f"{work_tag}_dense.pt"
            t_sv = time.time()
            sd = {nm: m.detach().cpu().to(torch.bfloat16 if _is_attn_proj(nm, m) else torch.float32) for nm, m in fp32_masters.items()}
            torch.save(sd, pt_p)
            vol.commit()
            print(f"[save:{work_tag}] saved {len(sd)} tuned dense tensors -> {pt_p.name} in {time.time()-t_sv:.1f}s (deferred CPU export)", flush=True)
            dense_pts[stage_key] = {"dense_pt": str(pt_p), "out_gguf": str(out_path), "work_tag": work_tag}
        else:
            exports[stage_key] = _surgical_export_gguf(model, Path(hf_dir), tpl_p, im_p, out_path, fp32_masters, work_tag)

    # ------------------------------------------------------------------
    # 3. Stage A: Pure teacher Forward-KL recovery (60% short tool/code + 40% long 4K effort=0.9)
    # ------------------------------------------------------------------
    print(f"\n=== STAGE A: pure teacher KL ({steps_a} steps x accum {grad_accum}) ===", flush=True)
    model.train()
    si, li_idx = 0, 0
    s_order = list(range(len(short_train)))
    l_order = list(range(len(long_train)))
    rng.shuffle(s_order)
    rng.shuffle(l_order)
    for step in range(1, steps_a + 1):
        if (time.time() - t0) / 60.0 > max_minutes * 0.65:
            print(f"[stage-a] time guard hit at step {step-1}", flush=True)
            break
        loss_acc = 0.0
        for ai in range(grad_accum):
            use_long = (ai % 5) in (1, 3)  # 40% long 4K effort=0.9, 60% short tool/code
            if use_long:
                seq = long_train[l_order[li_idx % len(l_order)]]
                li_idx += 1
                loss = seq_kl_loss(seq, use_proto=False, chunk_sz=256) / grad_accum
            else:
                seq = short_train[s_order[si % len(s_order)]]
                si += 1
                loss = seq_kl_loss(seq, use_proto=True, chunk_sz=256) / grad_accum
            loss.backward()
            loss_acc += float(loss.item())
        # Warmup 10 steps + cosine decay to 0.15
        if step <= 10:
            sc = step / 10.0
        else:
            prog = (step - 10) / max(1, steps_a - 10)
            sc = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))
        gn = copy_grads_to_masters_and_step(sc)
        if step % 20 == 0 or step == steps_a:
            print(f"  [A step {step:3d}/{steps_a}] loss={loss_acc:.5f} gnorm={gn:.3f} lr_sc={sc:.2f} elapsed={(time.time()-t0):.0f}s", flush=True)
        if step % 40 == 0 and step < steps_a:
            eval_log.append(eval_all(f"stageA_s{step}"))

    eval_log.append(eval_all("stageA_final"))
    out_a = out_dir / f"{out_prefix}-tune_kl.gguf"
    _save_or_export("tune_kl", out_a, f"{out_prefix}_A")

    # ------------------------------------------------------------------
    # 4. Stage B: Continue with teacher KL + gentle thinking-only unlikelihood on k>=3 repeats
    # ------------------------------------------------------------------
    if steps_b > 0 and synth_ul and (time.time() - t0) / 60.0 < max_minutes * 0.90:
        print(f"\n=== STAGE B: KL + gentle thinking-only unlikelihood ({steps_b} steps, alpha={ul_alpha}) ===", flush=True)
        model.train()
        u_train = synth_ul[12:] if len(synth_ul) > 16 else synth_ul
        ui = 0
        for step in range(1, steps_b + 1):
            if (time.time() - t0) / 60.0 > max_minutes:
                print(f"[stage-b] time guard hit at step {step-1}", flush=True)
                break
            kl_acc, ul_acc = 0.0, 0.0
            for ai in range(grad_accum):
                if ai == grad_accum - 1:
                    # 25% gentle thinking-only unlikelihood on k>=3 repeats
                    it = u_train[ui % len(u_train)]
                    ui += 1
                    ul_l, _ = seq_ul_loss(it)
                    (ul_alpha * ul_l).backward()
                    ul_acc += float(ul_l.item())
                elif ai == 1:
                    seq = long_train[l_order[li_idx % len(l_order)]]
                    li_idx += 1
                    l = seq_kl_loss(seq, use_proto=False, chunk_sz=256) / (grad_accum - 1)
                    l.backward()
                    kl_acc += float(l.item())
                else:
                    seq = short_train[s_order[si % len(s_order)]]
                    si += 1
                    l = seq_kl_loss(seq, use_proto=True, chunk_sz=256) / (grad_accum - 1)
                    l.backward()
                    kl_acc += float(l.item())
            prog = step / max(1, steps_b)
            sc = 0.05 + 0.35 * 0.5 * (1.0 + math.cos(math.pi * prog))
            gn = copy_grads_to_masters_and_step(sc)
            if step % 10 == 0 or step == steps_b:
                print(f"  [B step {step:3d}/{steps_b}] kl={kl_acc:.5f} ul={ul_acc:.4f} gnorm={gn:.3f} elapsed={(time.time()-t0):.0f}s", flush=True)
            if step % 20 == 0 and step < steps_b:
                eval_log.append(eval_all(f"stageB_s{step}"))

        eval_log.append(eval_all("stageB_final"))
        out_b = out_dir / f"{out_prefix}-tune_kl_al.gguf"
        _save_or_export("tune_kl_al", out_b, f"{out_prefix}_B")

    receipt = _record_cost(
        job_name=f"antiloop_tune_{out_prefix}",
        gpu=gpu_tag,
        seconds=time.time() - t0,
        cpu=16,
        mem_gib=128,
        notes=f"tpl={tpl_p.name} steps_a={steps_a} steps_b={steps_b} ga={grad_accum} lr_fp32={lr_fp32} lr_attn={lr_attn} ul_alpha={ul_alpha} defer={defer_export}",
        metrics={"eval_log": eval_log, "exports": exports, "dense_pts": dense_pts},
    )
    rep_p = out_dir / f"{out_prefix}_report.json"
    summary = {"eval_log": eval_log, "exports": exports, "dense_pts": dense_pts, "receipt": receipt}
    rep_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()
    print(f"[TUNE PILOT DONE] total_antiloop_usd=${receipt['antiloop_cumulative_usd']:.4f}", flush=True)
    return summary


@app.local_entrypoint()
def main(
    template_gguf: str = "/vol/exports/antiloop/p2_c1b-im_8e71bf4f0f_c8192_n48-q2k-gptq_all24_c8192.gguf",
    imatrix_gguf: str = "/vol/exports/antiloop/p2_c1b-im_8e71bf4f0f_c8192_n48.imatrix.gguf",
    calib_path: str = "/vol/data/antiloop_calib_longctx_v1_8e71bf4f0f.txt",
    out_prefix: str = "ff1024_q2k_gptq_v2",
    steps_a: int = 80,
    steps_b: int = 40,
    grad_accum: int = 4,
    lr_fp32: float = 3e-5,
    lr_attn: float = 1.2e-5,
    ul_alpha: float = 0.04,
    max_minutes: float = 25.0,
    budget_cap_usd: float = 20.0,
    defer_export: bool = True,
):
    res = run_tune_dense_pilot.remote(
        template_gguf=template_gguf,
        imatrix_gguf=imatrix_gguf,
        calib_path=calib_path,
        out_prefix=out_prefix,
        steps_a=steps_a,
        steps_b=steps_b,
        grad_accum=grad_accum,
        lr_fp32=lr_fp32,
        lr_attn=lr_attn,
        ul_alpha=ul_alpha,
        max_minutes=max_minutes,
        budget_cap_usd=budget_cap_usd,
        defer_export=defer_export,
    )
    if defer_export and res.get("dense_pts"):
        items = [{"key": k, **info} for k, info in res["dense_pts"].items()]
        print(f"[main] launching single CPU-only batch export for {len(items)} GGUFs (~$0.14 each)...", flush=True)
        exp_out = export_dense_batch_on_cpu.remote(
            items=items,
            base_hf_dir=DEFAULT_HF_DIR,
            template_gguf=template_gguf,
            imatrix_gguf=imatrix_gguf,
            out_prefix=out_prefix,
        )
        res["exports"] = exp_out["exports"]
        res["export_receipt"] = exp_out["receipt"]
    print(json.dumps(res, indent=2))
