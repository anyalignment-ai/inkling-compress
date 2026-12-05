"""Step 5 (Rung 1b): Non-eval-leaking long-context effort=0.9 calibration + CUDA llama-imatrix Q2_K export.

Fixes two bugs flagged in the v2 anti-loop design doc:
  1. Hardcoded `-c 512` low-effort (`0.2`) calibration in `cuda_llama_tools.py:164-174` / `export_to_gguf.py:149`.
  2. Unkeyed imatrix cache filename (`{out_prefix}-imatrix.gguf`) in `export_to_gguf.py:222` — now keyed by
     corpus SHA-256 prefix, `--ctx-len`, and `--chunks` so stale imatrix files are never silently reused.

Enforces a hard cumulative anti-loop budget cap (`--budget-cap-usd 20.0`) tracked in
`/vol/COST_LEDGER_ANTILOOP.jsonl` (in addition to `/vol/COST_LEDGER.jsonl`).

DO NOT leak any of the 12 Polyglot SWE-bench evaluation tasks/repos (`tokio`, `redis`, `prometheus`, `sympy`).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import subprocess
import time
from pathlib import Path

import modal

from common import (
    DATA_DIR,
    EXPORTS_DIR,
    RUNS_DIR,
    VOL_PATH,
    append_cost_receipt,
    cuda_llama_image,
    estimate_usd,
    hf_secret,
    vol,
)
from export_to_gguf import audit_gguf_types

app = modal.App("inkling-antiloop-imatrix")
image = cuda_llama_image.add_local_python_source("common", "export_to_gguf")

LLAMA_CPP_DIR = f"{VOL_PATH}/tools/llama.cpp"
CUDA_BUILD_DIR = f"{LLAMA_CPP_DIR}/build_cuda"
ANTILOOP_LEDGER = f"{VOL_PATH}/COST_LEDGER_ANTILOOP.jsonl"
DEFAULT_HF_DIR = f"{RUNS_DIR}/p2_c1b_128e_ff1024_exp/hf"
DEFAULT_OUT_ROOT = f"{EXPORTS_DIR}/antiloop"

# Strict denylist so ZERO Polyglot SWE-bench eval repos/issues leak into calibration
EVAL_DENY_PATTERNS = [
    re.compile(p, re.I)
    for p in (
        r"tokio-rs/tokio",
        r"tokio[-_]4384",
        r"tokio[-_]4867",
        r"tokio[-_]4898",
        r"redis/redis",
        r"redis[-_]10068",
        r"redis[-_]10095",
        r"redis[-_]10764",
        r"prometheus/prometheus",
        r"prometheus[-_]10633",
        r"prometheus[-_]10720",
        r"prometheus[-_]11859",
        r"sympy/sympy",
        r"sympy[-_]23824",
        r"sympy[-_]23950",
        r"sympy[-_]24066",
    )
]


def _is_clean_of_eval(text: str) -> bool:
    return not any(rx.search(text) for rx in EVAL_DENY_PATTERNS)


def _antiloop_spent_usd() -> float:
    p = Path(ANTILOOP_LEDGER)
    if not p.exists():
        return 0.0
    total = 0.0
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            total += float(json.loads(line).get("estimated_usd", 0.0))
    return round(total, 4)


def _check_budget(cap_usd: float, est_next_usd: float = 0.0) -> float:
    spent = _antiloop_spent_usd()
    if spent + est_next_usd > cap_usd:
        raise RuntimeError(
            f"[BUDGET STOP] Anti-loop spend ${spent:.4f} + est ${est_next_usd:.4f} exceeds hard cap ${cap_usd:.2f}!"
        )
    print(f"[budget] anti-loop spent so far: ${spent:.4f} / ${cap_usd:.2f} (est next ~${est_next_usd:.2f})", flush=True)
    return spent


def _record_antiloop_cost(
    *,
    job_name: str,
    gpu: str,
    seconds: float,
    cpu: int,
    memory_gib: int,
    notes: str = "",
    metrics: dict | None = None,
) -> dict:
    cost = estimate_usd(gpu, seconds, cpu, memory_gib)
    append_cost_receipt(
        job_name=job_name,
        gpu=gpu,
        seconds=seconds,
        cpu=cpu,
        memory_gib=memory_gib,
        notes=notes,
        metrics=metrics,
    )
    rec = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "job_name": job_name,
        "gpu": gpu,
        "seconds": round(seconds, 2),
        "estimated_usd": cost,
        "notes": notes,
        "metrics": metrics or {},
    }
    lp = Path(ANTILOOP_LEDGER)
    lp.parent.mkdir(parents=True, exist_ok=True)
    with lp.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    tot = _antiloop_spent_usd()
    rec["antiloop_cumulative_usd"] = tot
    print(f"[ANTILOOP COST] job={job_name} cost=${cost:.4f} antiloop_total=${tot:.4f}", flush=True)
    return rec


def _collect_non_eval_code_contexts(n_prompts: int, seed: int = 2026) -> list[dict[str, str]]:
    """Build realistic multi-file long-context debugging prompts (6K-10K tok each)
    from local non-eval open-source code in /vol/tools/llama.cpp (C/C++/CUDA/Python/CMake)
    plus long coding samples in /vol/data/train_mix.jsonl (filtered against eval denylist).
    """
    rng = random.Random(seed)
    llama_root = Path(LLAMA_CPP_DIR)
    exts = {".c", ".cpp", ".h", ".hpp", ".py", ".go", ".rs", ".cu"}
    src_files: list[Path] = []
    for sub in ("src", "common", "ggml/src", "tools/server", "tools/imatrix", "tools/quantize", "gguf-py/gguf"):
        d = llama_root / sub
        if not d.exists():
            continue
        for p in d.rglob("*"):
            if p.is_file() and p.suffix in exts and 4_000 <= p.stat().st_size <= 160_000:
                src_files.append(p)
    rng.shuffle(src_files)

    tasks = [
        "Trace potential edge cases around integer overflow, boundary indexing, or off-by-one slicing in the mounted code. Verify every invariant carefully across callers and propose a minimal patch if needed.",
        "Analyze lifetime, concurrency, and buffer-reuse invariants across these mounted files. Walk through failure paths where partial state could leak or corrupt a subsequent request.",
        "Audit the serialization, alignment, and error-propagation logic in the code below. Identify subtle mismatches between header metadata and payload offsets, checking concrete byte widths.",
        "Explain how caching, checkpoint rollback, and truncation interact across these functions under long sequences (32K-128K). Check for stale pointers, missed invalidations, or infinite loops.",
        "Investigate numerical stability and rounding edge cases (NaN/Inf, zero denominators, subnormal scales, unsigned underflow) in the shown routines. Trace concrete extreme inputs step by step.",
        "Design a minimal refactor to eliminate redundant allocations and duplicate work across these two helpers without changing externally visible ABI or output determinism.",
    ]

    prompts: list[dict[str, str]] = []
    idx = 0
    for i in range(n_prompts):
        target_chars = rng.randint(18_000, 30_000)
        chunks: list[str] = []
        acc = 0
        while acc < target_chars and src_files:
            fp = src_files[idx % len(src_files)]
            idx += 1
            txt = fp.read_text(encoding="utf-8", errors="replace")
            if not _is_clean_of_eval(txt):
                continue
            rel = str(fp.relative_to(llama_root))
            take = min(len(txt), target_chars - acc, 14_000)
            start = rng.randint(0, max(0, len(txt) - take)) if len(txt) > take else 0
            snippet = txt[start : start + take]
            chunks.append(
                f"<|message_tool|>read_file<|content_text|>File `{rel}` (chars {start}..{start+take}):\n{snippet}<|end_message|>"
            )
            acc += len(snippet)
        task_q = tasks[i % len(tasks)]
        native_prompt = (
            "<|message_system|><|content_text|>You are an expert systems software engineer auditing C/C++/Python code. "
            "Reason thoroughly before answering; trace line-by-line without repeating yourself.<|end_message|>"
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
            f"<|message_user|><|content_text|>{task_q}<|end_message|>"
            "<|message_model|><|content_thinking|>Let me inspect the relevant source files first.<|end_message|>"
            + "".join(chunks)
            + "<|message_model|><|content_thinking|>"
        )
        prompts.append({"id": f"code_audit_{i:02d}", "prompt": native_prompt})
    return prompts


@app.function(
    image=image,
    gpu=["H100", "H200"],
    cpu=16,
    memory=96 * 1024,
    timeout=2400,
    volumes={VOL_PATH: vol},
    secrets=[hf_secret],
)
def build_longctx_calib(
    n_teacher_traces: int = 24,
    max_gen_tokens: int = 2048,
    ctx_per_slot: int = 16384,
    parallel_slots: int = 4,
    out_name: str = "antiloop_calib_longctx_v1",
    seed: int = 2026,
    budget_cap_usd: float = 20.0,
) -> dict:
    """Build a 50/50 non-eval-leaking calibration corpus:
      - 50% existing calib_160 + sampled onpolicy_rollouts + train_mix (eval-filtered)
      - 50% genuine effort=0.9 long-context (8K-14K tok) teacher_base_Q8_0 debugging traces
    """
    _check_budget(budget_cap_usd, est_next_usd=1.0)
    t0 = time.time()
    import concurrent.futures
    import urllib.request
    import torch
    from transformers import AutoTokenizer

    teacher_gguf = Path(DATA_DIR) / "teacher_base_Q8_0.gguf"
    server_bin = Path(CUDA_BUILD_DIR) / "bin" / "llama-server"
    assert teacher_gguf.exists(), f"Missing {teacher_gguf}"
    assert server_bin.exists(), f"Missing {server_bin}"

    prompts = _collect_non_eval_code_contexts(n_teacher_traces, seed=seed)

    # Launch cached CUDA llama-server with teacher Q8_0 for fast on-policy effort=0.9 rollouts
    port = 18190
    total_ctx = ctx_per_slot * parallel_slots
    srv_log = open("/tmp/teacher_srv.log", "wb")
    srv = subprocess.Popen(
        [
            str(server_bin),
            "-m", str(teacher_gguf),
            "--host", "127.0.0.1",
            "--port", str(port),
            "-c", str(total_ctx),
            "-np", str(parallel_slots),
            "-ngl", "99",
            "-fa", "on",
            "--no-webui",
        ],
        stdout=srv_log,
        stderr=subprocess.STDOUT,
    )
    long_docs: list[str] = []
    try:
        t_wait = time.time()
        while time.time() - t_wait < 240:
            if srv.poll() is not None:
                raise RuntimeError(f"teacher llama-server died rc={srv.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                    if json.loads(r.read().decode()).get("status") == "ok":
                        break
            except Exception:
                pass
            time.sleep(0.5)
        else:
            raise TimeoutError("teacher llama-server failed health check")
        print(f"[calib] teacher Q8_0 server ready in {time.time()-t_wait:.1f}s; generating {len(prompts)} traces...", flush=True)

        def run_one(item: dict[str, str], i: int) -> str:
            payload = {
                "prompt": item["prompt"],
                "n_predict": max_gen_tokens,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 64,
                "seed": seed + i,
                "stop": ["<|content_model_end_sampling|>"],
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/completion",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=600) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            gen = data.get("content", "")
            print(f"  [trace {i+1:02d}/{len(prompts)}] {item['id']} gen_tok={data.get('tokens_predicted')} prompt_tok={data.get('tokens_evaluated')}", flush=True)
            return item["prompt"] + gen + "<|end_message|>"

        with concurrent.futures.ThreadPoolExecutor(max_workers=parallel_slots) as ex:
            futs = [ex.submit(run_one, it, i) for i, it in enumerate(prompts)]
            for f in futs:
                doc = f.result()
                assert _is_clean_of_eval(doc), "Eval leakage detected in generated doc!"
                long_docs.append(doc)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=15)
        except subprocess.TimeoutExpired:
            srv.kill()
        srv_log.close()

    # Mix ~50% original general/coding calibration (by byte size) to preserve short-ctx & MBPP+ accuracy
    long_bytes = sum(len(d.encode("utf-8")) for d in long_docs)
    tok = AutoTokenizer.from_pretrained(DEFAULT_HF_DIR)
    base_docs: list[str] = []
    base_bytes = 0

    calib_160 = Path(DATA_DIR) / "calib_160.jsonl"
    if calib_160.exists():
        for i, line in enumerate(calib_160.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            eff = "high" if i % 2 == 0 else "low"
            txt = tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False, reasoning_effort=eff)
            if _is_clean_of_eval(txt):
                base_docs.append(txt)
                base_bytes += len(txt.encode("utf-8"))

    # Top up base_docs to match ~long_bytes using eval-filtered onpolicy_rollouts / train_mix
    rng = random.Random(seed + 1)
    extra_pool: list[str] = []
    for p in sorted(Path(DATA_DIR).glob("onpolicy_rollouts_full2400_*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            txt = row.get("text") or row.get("rendered") or ""
            if not txt and "messages" in row:
                txt = tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
            if txt and len(txt) >= 512 and _is_clean_of_eval(txt):
                extra_pool.append(txt)
    if len(extra_pool) < 50:
        tm = Path(DATA_DIR) / "train_mix.jsonl"
        if tm.exists():
            for line in tm.read_text(encoding="utf-8").splitlines()[:2000]:
                if not line.strip():
                    continue
                row = json.loads(line)
                if "messages" in row:
                    txt = tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
                    if _is_clean_of_eval(txt):
                        extra_pool.append(txt)
    rng.shuffle(extra_pool)
    for txt in extra_pool:
        if base_bytes >= long_bytes:
            break
        base_docs.append(txt)
        base_bytes += len(txt.encode("utf-8"))

    # Interleave so every subset of --chunks sees both base and long-ctx effort=0.9 traces
    all_docs: list[str] = []
    b_per_l = max(1, len(base_docs) // max(1, len(long_docs)))
    bi = 0
    for ld in long_docs:
        all_docs.append(ld)
        for _ in range(b_per_l):
            if bi < len(base_docs):
                all_docs.append(base_docs[bi])
                bi += 1
    while bi < len(base_docs):
        all_docs.append(base_docs[bi])
        bi += 1

    corpus_text = "\n\n".join(all_docs)
    assert _is_clean_of_eval(corpus_text), "Final corpus failed eval denylist check!"
    sha = hashlib.sha256(corpus_text.encode("utf-8")).hexdigest()
    short_hash = sha[:10]

    out_txt = Path(DATA_DIR) / f"{out_name}_{short_hash}.txt"
    out_meta = Path(DATA_DIR) / f"{out_name}_{short_hash}.json"
    out_txt.write_text(corpus_text, encoding="utf-8")
    meta = {
        "path": str(out_txt),
        "sha256": sha,
        "short_hash": short_hash,
        "n_long_docs": len(long_docs),
        "long_bytes": long_bytes,
        "n_base_docs": len(base_docs),
        "base_bytes": base_bytes,
        "total_bytes": len(corpus_text.encode("utf-8")),
        "n_teacher_traces": n_teacher_traces,
        "max_gen_tokens": max_gen_tokens,
        "seed": seed,
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    dev = torch.cuda.get_device_name(0)
    gpu_tag = "B200" if "B200" in dev else ("H200" if "H200" in dev else "H100")
    receipt = _record_antiloop_cost(
        job_name=f"build_longctx_calib_{short_hash}",
        gpu=gpu_tag,
        seconds=time.time() - t0,
        cpu=16,
        memory_gib=96,
        notes=f"long={len(long_docs)} ({long_bytes/1e6:.2f}MB) base={len(base_docs)} ({base_bytes/1e6:.2f}MB)",
        metrics=meta,
    )
    vol.commit()
    return {"meta": meta, "receipt": receipt}


@app.function(
    image=image,
    gpu=["H100", "H200"],
    cpu=16,
    memory=96 * 1024,
    timeout=3600,
    volumes={VOL_PATH: vol},
    secrets=[hf_secret],
)
def run_longctx_imatrix_export(
    calib_path: str,
    hf_dir: str = DEFAULT_HF_DIR,
    ctx_len: int = 8192,
    chunks: int = 48,
    export_q3k: bool = False,
    export_q2k_q4dn: bool = False,
    export_raw_q2k: bool = False,
    keep_bf16: bool = False,
    force_recompute: bool = False,
    budget_cap_usd: float = 20.0,
) -> dict:
    """Convert HF -> BF16 GGUF (via symlinked /tmp dir), compute hashed long-ctx imatrix, export exact 7.742 GiB Q2_K."""
    _check_budget(budget_cap_usd, est_next_usd=1.5)
    t0 = time.time()
    import torch

    calib_p = Path(calib_path)
    assert calib_p.exists(), f"Missing calib file: {calib_p}"
    calib_sha = hashlib.sha256(calib_p.read_bytes()).hexdigest()[:10]
    tag = f"im_{calib_sha}_c{ctx_len}_n{chunks}"

    root = Path(LLAMA_CPP_DIR)
    bdir = Path(CUDA_BUILD_DIR)
    quant_bin = bdir / "bin" / "llama-quantize"
    imatrix_bin = bdir / "bin" / "llama-imatrix"
    assert quant_bin.exists() and imatrix_bin.exists(), "Run cuda_llama_tools.build_cuda_llama first!"

    out_dir = Path(DEFAULT_OUT_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    bf16_cached = out_dir / "p2_c1b_128e_ff1024_exp-BF16.gguf"
    bf16_path = bf16_cached if bf16_cached.exists() else Path("/tmp/p2_c1b-BF16.gguf")

    if not bf16_path.exists():
        # Stage symlinked HF dir in /tmp so /vol checkpoint config.json is NEVER mutated in place
        stage_dir = Path("/tmp/hf_stage_antiloop")
        if stage_dir.exists():
            subprocess.run(["rm", "-rf", str(stage_dir)], check=True)
        stage_dir.mkdir(parents=True)
        for item in Path(hf_dir).iterdir():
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
                (stage_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            else:
                (stage_dir / item.name).symlink_to(item)
        subprocess.run(["pip", "install", "-q", "-e", str(root / "gguf-py")], check=True)
        t_c = time.time()
        subprocess.run(
            ["python3", str(root / "convert_hf_to_gguf.py"), str(stage_dir), "--outfile", str(bf16_path), "--outtype", "bf16"],
            check=True,
        )
        print(f"[bf16] converted in {time.time()-t_c:.1f}s ({bf16_path.stat().st_size/(1<<30):.2f} GiB)", flush=True)
    else:
        print(f"[bf16] reusing {bf16_path}", flush=True)

    # Key imatrix strictly by (calib_sha, ctx_len, chunks) — never silently reuse stale 512-tok imatrix!
    imatrix_file = out_dir / f"p2_c1b-{tag}.imatrix.gguf"
    if force_recompute or not (imatrix_file.exists() and imatrix_file.stat().st_size > 1_000_000):
        t_im = time.time()
        im_cmd = [
            str(imatrix_bin),
            "-m", str(bf16_path),
            "-f", str(calib_p),
            "-o", str(imatrix_file),
            "-c", str(ctx_len),
            "--chunks", str(chunks),
            "--parse-special",
            "-fa", "on",
            "-ngl", "99",
            "-t", "16",
        ]
        print(f"[imatrix] running: {' '.join(im_cmd)}", flush=True)
        subprocess.run(im_cmd, check=True)
        print(f"[imatrix] DONE in {time.time()-t_im:.1f}s -> {imatrix_file.name} ({imatrix_file.stat().st_size/1e6:.1f} MB)", flush=True)
    else:
        print(f"[imatrix] reusing keyed {imatrix_file.name}", flush=True)

    exported = {}
    # (short_name, gate_up_type, down_type, use_imatrix)
    specs: list[tuple[str, str, str, bool]] = [("q2k", "q2_K", "q2_K", True)]
    if export_q3k:
        specs.append(("q3k", "q3_K", "q3_K", True))
    if export_q2k_q4dn:
        specs.append(("q2k_q4dn", "q2_K", "q4_K", True))
    if export_raw_q2k:
        specs.append(("raw_q2k", "q2_K", "q2_K", False))

    for short_t, gu_t, dn_t, use_im in specs:
        q_out = out_dir / (f"p2_c1b-{tag}-{short_t}.gguf" if use_im else f"p2_c1b-{short_t}.gguf")
        cmd = [str(quant_bin)]
        if use_im:
            cmd += ["--imatrix", str(imatrix_file)]
        cmd += [
            "--token-embedding-type", "q4_K",
            "--output-tensor-type", "q6_K",
            "--tensor-type", "attn_v\\.weight=q6_K",
            "--tensor-type", f"ffn_gate_up_exps\\.weight={gu_t}",
            "--tensor-type", f"ffn_down_exps\\.weight={dn_t}",
            str(bf16_path),
            str(q_out),
            "Q4_K_M",
            "16",
        ]
        print(f"[quant] running: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
        nbytes = q_out.stat().st_size
        audit = audit_gguf_types(q_out)
        assert list(audit.get("attn_v.weight", {}).keys()) == ["Q6_K"], f"attn_v mismatch: {audit}"
        assert list(audit.get("ffn_gate_up_exps", {}).keys()) == [gu_t.upper()], f"gu mismatch: {audit}"
        assert list(audit.get("ffn_down_exps", {}).keys()) == [dn_t.upper()], f"dn mismatch: {audit}"
        if short_t == "q2k" and nbytes > 8 * 1024**3:
            print(f"[quant][note] {q_out.name} is {nbytes/1024**3:.4f} GiB (> 8.0 GiB; within 12-16 GB card envelope)", flush=True)
        exported[short_t] = {"path": str(q_out), "bytes": nbytes, "gib": round(nbytes / 1024**3, 4), "types": audit}
        print(f"[quant] -> {q_out.name}: {nbytes:,} B ({nbytes/1024**3:.4f} GiB)", flush=True)

    if keep_bf16 and bf16_path != bf16_cached:
        bf16_path.replace(bf16_cached)
    elif not keep_bf16 and bf16_path == Path("/tmp/p2_c1b-BF16.gguf"):
        bf16_path.unlink(missing_ok=True)

    dev = torch.cuda.get_device_name(0)
    gpu_tag = "B200" if "B200" in dev else ("H200" if "H200" in dev else "H100")
    receipt = _record_antiloop_cost(
        job_name=f"imatrix_export_{tag}",
        gpu=gpu_tag,
        seconds=time.time() - t0,
        cpu=16,
        memory_gib=96,
        notes=f"calib={calib_p.name} ctx={ctx_len} chunks={chunks} keep_bf16={keep_bf16}",
        metrics=exported,
    )
    vol.commit()
    return {"tag": tag, "imatrix": str(imatrix_file), "exported": exported, "receipt": receipt}


@app.local_entrypoint()
def main(
    action: str = "both",
    calib_path: str = "",
    n_teacher_traces: int = 24,
    max_gen_tokens: int = 2048,
    ctx_len: int = 8192,
    chunks: int = 48,
    export_q3k: bool = False,
    export_q2k_q4dn: bool = False,
    export_raw_q2k: bool = False,
    keep_bf16: bool = False,
    budget_cap_usd: float = 20.0,
):
    if action in ("calib", "both"):
        res_c = build_longctx_calib.remote(
            n_teacher_traces=n_teacher_traces,
            max_gen_tokens=max_gen_tokens,
            budget_cap_usd=budget_cap_usd,
        )
        print(json.dumps(res_c, indent=2))
        calib_path = res_c["meta"]["path"]
    if action in ("imatrix", "both"):
        if not calib_path:
            raise ValueError("Provide --calib-path when action=imatrix")
        res_i = run_longctx_imatrix_export.remote(
            calib_path=calib_path,
            ctx_len=ctx_len,
            chunks=chunks,
            export_q3k=export_q3k,
            export_q2k_q4dn=export_q2k_q4dn,
            export_raw_q2k=export_raw_q2k,
            keep_bf16=keep_bf16,
            budget_cap_usd=budget_cap_usd,
        )
        print(json.dumps(res_i, indent=2))
