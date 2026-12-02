#!/usr/bin/env python3
"""Verify native erisinky-compress DSpark greedy parity, SWA>1024 rollback, accept length, speed, and peak RSS."""

from __future__ import annotations

import argparse
import re
import subprocess
import time
from pathlib import Path

BIN = "/Users/jake/src/open_src/erisinky-compress/target/release/inkling"
STOCK_MTP = "/Users/jake/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/mtp.safetensors"
INTUIT_MTP = "/Users/jake/.cache/huggingface/hub/models--intuit--Inkling-2-Mini-dspark/snapshots/826a1be5896e36e3c4d26d7f9f9e1b7eca76c9b0/mtp.safetensors"

PROMPTS = {
    "code_avl": "Write a complete Python implementation of an AVL tree with insert, delete, and in-order traversal.",
    "code_rust": "Write a lock-free single-producer single-consumer ring buffer in Rust with unit tests.",
    "math_proof": "Prove that there are infinitely many primes congruent to 3 mod 4, then write a Python script to find the first 20.",
}


def run_inkling(model: str, prompt: str, n: int, ctx: int, draft: str | None = None, draft_k: int = 7, kv8: bool = False, extra_env: dict | None = None):
    cmd = ["/usr/bin/time", "-l", BIN, "run", "-m", model, "-c", str(ctx), "--effort", "low", "--greedy", "-n", str(n), "-p", prompt]
    if draft:
        cmd += ["--draft", draft, "--draft-k", str(draft_k)]
    if kv8:
        cmd += ["--kv8"]
    env = dict(**(extra_env or {}))
    import os
    full_env = os.environ.copy()
    full_env.update(env)
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, env=full_env, timeout=300)
    elapsed = time.time() - t0
    assert p.returncode == 0, f"inkling failed:\n{p.stderr[-800:]}"
    rss_m = re.search(r"(\d+)\s+maximum resident set size", p.stderr)
    foot_m = re.search(r"(\d+)\s+peak memory footprint", p.stderr)
    rss_gib = int(rss_m.group(1)) / (1024**3) if rss_m else 0.0
    foot_gib = int(foot_m.group(1)) / (1024**3) if foot_m else 0.0
    tps_m = re.search(r"generated\s+(\d+)\s+tok\s+@\s+([\d.]+)\s+tok/s", p.stderr)
    acc_m = re.search(r"mean_accept=([\d.]+),\s+draft=([\d.]+)ms/step,\s+verify=([\d.]+)ms/step", p.stderr)
    return {
        "text": p.stdout,
        "gen_toks": int(tps_m.group(1)) if tps_m else 0,
        "tps": float(tps_m.group(2)) if tps_m else 0.0,
        "mean_accept": float(acc_m.group(1)) if acc_m else 1.0,
        "draft_ms": float(acc_m.group(2)) if acc_m else 0.0,
        "verify_ms": float(acc_m.group(3)) if acc_m else 0.0,
        "rss_gib": round(rss_gib, 3),
        "foot_gib": round(foot_gib, 3),
        "elapsed_s": round(elapsed, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/Users/jake/src/open_src/inkling-compress/models/zs_128e_ff1024-imatrix_q3k.gguf")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--ks", default="5,7")
    ap.add_argument("--long-swa-test", action="store_true", help="Test >1050-token prompt to exercise SWA=1024 ring rollback!")
    ap.add_argument("--ram-11k-test", action="store_true", help="Measure peak RSS/footprint at ~11.5K context with --kv8 + INK_CHUNK=512 + DSpark!")
    args = ap.parse_args()

    if args.ram_11k_test:
        print(f"\n=== 11.5K Context RAM Test ({Path(args.model).name}, --kv8, INK_CHUNK=512) ===", flush=True)
        # ~11,500 tokens of realistic Python code
        big_code = "\n".join(
            f"def compute_metric_{i}(xs: list[float], scale: float = {i % 17 + 1}.0) -> float:\n"
            f"    return sum((x * scale + {i}) ** 2 for x in xs) / max(len(xs), 1)\n"
            for i in range(235)
        )
        p11k = f"Review this Python codebase:\n```python\n{big_code}\n```\nSummarize the common pattern in 3 bullet points."
        r_base = run_inkling(args.model, p11k, 64, 16384, draft=None, kv8=True, extra_env={"INK_CHUNK": "512"})
        r_dsp = run_inkling(args.model, p11k, 64, 16384, draft=INTUIT_MTP, draft_k=5, kv8=True, extra_env={"INK_CHUNK": "512"})
        print(f"  11.5K BASE  (--kv8): {r_base['tps']:6.2f} tok/s | foot={r_base['foot_gib']:.2f} GiB | rss={r_base['rss_gib']:.2f} GiB", flush=True)
        print(f"  11.5K DSPARK(--kv8): {r_dsp['tps']:6.2f} tok/s ({r_dsp['tps']/max(r_base['tps'],1e-6):.2f}x) | accept={r_dsp['mean_accept']:.2f} | foot={r_dsp['foot_gib']:.2f} GiB | rss={r_dsp['rss_gib']:.2f} GiB | parity={'EXACT' if r_dsp['text']==r_base['text'] else 'DIFF'}", flush=True)

    prompts = dict(PROMPTS)
    if args.long_swa_test:
        filler = "\n".join(f"def helper_{i}(x: int) -> int:\n    return (x * {i + 3} + {i * 7}) % 1000003" for i in range(60))
        prompts["long_swa_1200"] = f"Here is a module of helper functions:\n```python\n{filler}\n```\nNow write a Python function `combine_all(x)` that sums `helper_0(x)` through `helper_5(x)` and explains the formula."

    for pname, ptxt in prompts.items():
        print(f"\n=== Prompt: {pname} (n={args.n}) ===", flush=True)
        base = run_inkling(args.model, ptxt, args.n, args.ctx, draft=None, extra_env={"INK_CHUNK": "512"})
        print(f"  BASELINE : {base['tps']:6.2f} tok/s | {base['gen_toks']} tok | foot={base['foot_gib']:.2f} GiB", flush=True)
        for label, mtp in [("STOCK", STOCK_MTP), ("INTUIT", INTUIT_MTP)]:
            for k in [int(x) for x in args.ks.split(",")]:
                r = run_inkling(args.model, ptxt, args.n, args.ctx, draft=mtp, draft_k=k, extra_env={"INK_CHUNK": "512"})
                exact = (r["text"] == base["text"])
                speedup = r["tps"] / max(base["tps"], 1e-6)
                print(
                    f"  {label:6s} k={k}: {r['tps']:6.2f} tok/s ({speedup:.2f}x) | accept={r['mean_accept']:.2f} | "
                    f"draft={r['draft_ms']:.2f}ms ver={r['verify_ms']:.2f}ms | foot={r['foot_gib']:.2f} GiB | parity={'EXACT' if exact else 'DIFF!'}",
                    flush=True,
                )
                if not exact:
                    for i, (a, b) in enumerate(zip(base["text"], r["text"])):
                        if a != b:
                            print(f"    FIRST DIFF @ char {i}: base={base['text'][max(0,i-20):i+40]!r} vs dsp={r['text'][max(0,i-20):i+40]!r}", flush=True)
                            break


if __name__ == "__main__":
    main()
