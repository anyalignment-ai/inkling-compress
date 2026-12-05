#!/usr/bin/env python3
"""Prepare Rung 0b sampled-loop prompt files (3 cut points: turn_start, -2K, -256)
plus TSV manifest for `inkling-ikv bench-loop`, AND a matching `llama-server` runner
using the exact same `ExactCycleDetector` thresholds for apples-to-apples dense FP16 parity.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_escape_prob import DEFAULT_SEGMENTS, MODEL_ALIASES, reconstruct_native_prompt, wait_for_health

ROOT = Path("/Users/jake/src/open_src/inkling-compress")
DEFAULT_WORK = ROOT / "results/antiloop/rung0b"


def check_exact_cycle(toks: list[int]) -> tuple[int, int] | None:
    """Exact mirror of Rust `ExactCycleDetector` in `inkling-ikv-bench/src/harness/worker.rs`."""
    n = len(toks)
    if n < 24:
        return None
    max_p = min(256, n // 4)
    for p in range(2, max_p + 1):
        need = 12 if p <= 8 else 4
        if n < p * need:
            continue
        unit = toks[n - p : n]
        reps = 1
        while n >= (reps + 1) * p and toks[n - (reps + 1) * p : n - reps * p] == unit:
            reps += 1
            if reps >= need:
                return (p, reps)
    return None


def build_manifest(
    segments_path: Path,
    out_dir: Path,
    seeds: list[int],
    max_new: int,
    cuts: list[str],
    max_history_chars: int = 80_000,
    include_drift: bool = False,
) -> Path:
    segs = json.loads(segments_path.read_text(encoding="utf-8"))
    pdir = out_dir / "prompts"
    pdir.mkdir(parents=True, exist_ok=True)
    lines = ["# id\tseed\tmax_new\tprompt_path"]
    # Approximate char-per-token ~3.2 for cut offsets (-2K tok ~= 6400 chars, -256 tok ~= 820 chars)
    for seg in segs:
        if seg["kind"] != "exact_cycle" and not include_drift:
            continue
        lbl = seg["label"]
        rec = reconstruct_native_prompt(
            Path(seg["path"]),
            ctx_mode="full",
            max_history_chars=max_history_chars,
            char_onset=seg.get("char_onset"),
            char_period=seg.get("char_period"),
            max_k=4,
        )
        prefix = rec["prefix_text"]  # ends with <|message_model|><|content_thinking|>
        think = rec["thinking_text"]
        onset_c = seg.get("char_onset") or (len(think) // 2)
        per_c = seg.get("char_period") or 0

        for cut in cuts:
            if cut == "turn_start":
                # Open right before model decides <|content_thinking|> so L17-Coda & DSpark activate naturally
                text = prefix[: -len("<|content_thinking|>")] if prefix.endswith("<|content_thinking|>") else prefix
            elif cut == "pre2k":
                c_end = max(0, onset_c - 6400)
                if onset_c < 1200:
                    continue  # thinking block too short for distinct -2K cut
                text = prefix + think[:c_end]
            elif cut == "pre256":
                c_end = max(0, onset_c - 820)
                text = prefix + think[:c_end]
            elif cut == "seed_k2":
                # Positive-control: feed 2 verbatim occurrences of the cycle unit and test escape!
                c_end = min(len(think), onset_c + 2 * per_c)
                text = prefix + think[:c_end]
            else:
                raise ValueError(f"Unknown cut: {cut}")
            pf = pdir / f"{lbl}__{cut}.txt"
            pf.write_text(text, encoding="utf-8")
            for s in seeds:
                lines.append(f"{lbl}__{cut}\t{s}\t{max_new}\t{pf}")

    mpath = out_dir / "manifest.tsv"
    mpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[ok] wrote {len(lines)-1} rollout jobs -> {mpath}")
    return mpath


def run_llama_server_manifest(
    model_path: Path,
    manifest_path: Path,
    out_jsonl: Path,
    ctx_size: int = 65536,
    port: int = 18090,
    temp: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 64,
    chunk_tok: int = 128,
) -> None:
    """Run the exact same TSV manifest against stock `llama-server` (dense FP16 KV)
    with chunked streaming and exact `ExactCycleDetector` early stop.
    """
    jobs = []
    for ln in manifest_path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        jid, seed_s, mn_s, ppath = ln.split("\t")[:4]
        jobs.append((jid, int(seed_s), int(mn_s), Path(ppath)))

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(out_jsonl.with_suffix(".server.log"), "wb")
    cmd = [
        "llama-server",
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", str(ctx_size),
        "-ngl", "99",
        "-fa", "on",
        "-np", "1",
        "--no-webui",
    ]
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    base_url = f"http://127.0.0.1:{port}"
    try:
        wait_for_health(base_url, proc, timeout_s=240.0)
        # Fetch special token IDs once
        def tok_ids(s: str, add_sp: bool = False) -> list[int]:
            req = urllib.request.Request(
                f"{base_url}/tokenize",
                data=json.dumps({"content": s, "add_special": add_sp, "parse_special": True}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                raw = json.loads(r.read().decode()).get("tokens", [])
            return [int(x["id"] if isinstance(x, dict) else x) for x in raw]

        end_msg_id = (tok_ids("<|end_message|>") or [0])[0]
        think_id = (tok_ids("<|content_thinking|>") or [0])[0]
        end_samp_id = (tok_ids("<|content_model_end_sampling|>") or [0])[0]

        with out_jsonl.open("w", encoding="utf-8") as fout:
            for ji, (jid, seed, max_new, ppath) in enumerate(jobs):
                ptxt = ppath.read_text(encoding="utf-8")
                ptoks = tok_ids(ptxt, add_sp=True)
                budget = ctx_size - max_new - 32
                if len(ptoks) > budget and budget > 512:
                    ptoks = ptoks[:256] + ptoks[-(budget - 256) :]
                n_prompt = len(ptoks)
                lt, le = ptxt.rfind("<|content_thinking|>"), ptxt.rfind("<|end_message|>")
                in_think = lt >= 0 and (le < 0 or lt > le)

                gen_all: list[int] = []
                think_buf: list[int] = []
                loop_hit: tuple[int, int] | None = None
                stop_reason = "max_new"
                t0 = time.time()
                cur_prompt = list(ptoks)
                step_i = 0
                while len(gen_all) < max_new:
                    n_req = min(chunk_tok, max_new - len(gen_all))
                    payload = {
                        "prompt": cur_prompt,
                        "n_predict": n_req,
                        "temperature": temp,
                        "top_p": top_p,
                        "top_k": top_k,
                        "min_p": 0.0,
                        "repeat_penalty": 1.0,
                        "seed": seed + step_i,
                        "cache_prompt": True,
                        "id_slot": 0,
                        "return_tokens": True,
                        "stop": ["<|end_message|>", "<|content_model_end_sampling|>"],
                    }
                    req = urllib.request.Request(
                        f"{base_url}/completion",
                        data=json.dumps(payload).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=600) as resp:
                        r = json.loads(resp.read().decode())
                    new_toks = [int(t) for t in (r.get("tokens") or [])]
                    if not new_toks and r.get("content"):
                        new_toks = tok_ids(r["content"], add_sp=False)
                    for t in new_toks:
                        gen_all.append(t)
                        if t == end_samp_id:
                            stop_reason = "eos"
                            break
                        if t == think_id:
                            in_think = True
                            think_buf.clear()
                            continue
                        if t == end_msg_id:
                            if in_think:
                                stop_reason = "end_think"
                                in_think = False
                                break
                            think_buf.clear()
                            continue
                        if in_think:
                            think_buf.append(t)
                            if len(think_buf) >= 4096:
                                think_buf = think_buf[-2048:]
                            if len(think_buf) % 8 == 0:
                                h = check_exact_cycle(think_buf)
                                if h is not None:
                                    loop_hit = h
                                    stop_reason = "loop"
                                    break
                    if loop_hit is not None or stop_reason in ("eos", "end_think"):
                        break
                    if r.get("stopped_word") or r.get("stopped_eos"):
                        sw = r.get("stopping_word", "")
                        if sw == "<|end_message|>" and in_think:
                            stop_reason = "end_think"
                        else:
                            stop_reason = "eos"
                        break
                    if not new_toks:
                        stop_reason = "eos"
                        break
                    cur_prompt.extend(new_toks)
                    step_i += 1

                dt = max(1e-6, time.time() - t0)
                rec = {
                    "id": jid,
                    "seed": seed,
                    "prompt_tok": n_prompt,
                    "gen_tok": len(gen_all),
                    "loop": loop_hit is not None,
                    "period": loop_hit[0] if loop_hit else None,
                    "repeats": loop_hit[1] if loop_hit else None,
                    "stop_reason": stop_reason,
                    "gen_s": round(dt, 2),
                    "tps": round(len(gen_all) / dt, 1),
                    "mode": f"llama-server DENSE FP16 ({model_path.name})",
                }
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                print(
                    f"  [{ji+1:02d}/{len(jobs)}] {jid:34s} seed={seed} ctx={n_prompt} gen={len(gen_all):4d} "
                    f"stop={stop_reason:9s} loop={loop_hit} ({dt:.1f}s)",
                    flush=True,
                )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_fh.close()


def summarize_jsonl(paths: list[Path]) -> None:
    print("| Arm | Rollouts | Loops (rate) | end_think | max_new | By Cut (loops/n) | Unique Issues Looped | Mean Gen Tok | Mean tok/s |")
    print("|---|---:|---:|---:|---:|---|---:|---:|---:|")
    for p in paths:
        rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not rows:
            continue
        n = len(rows)
        n_loop = sum(1 for r in rows if r.get("loop"))
        n_et = sum(1 for r in rows if r.get("stop_reason") == "end_think")
        n_mn = sum(1 for r in rows if r.get("stop_reason") == "max_new")
        by_cut: dict[str, list[bool]] = {}
        issues_loop: set[str] = set()
        issues_all: set[str] = set()
        for r in rows:
            parts = r["id"].rsplit("__", 1)
            cut = parts[1] if len(parts) == 2 else "all"
            iss = parts[0].split("__")[-1]
            issues_all.add(iss)
            if r.get("loop"):
                issues_loop.add(iss)
            by_cut.setdefault(cut, []).append(bool(r.get("loop")))
        cut_s = ", ".join(f"{c}:{sum(v)}/{len(v)}" for c, v in sorted(by_cut.items()))
        mg = statistics.mean(r.get("gen_tok", 0) for r in rows)
        mt = statistics.mean(r.get("tps", 0.0) for r in rows)
        print(
            f"| {p.stem} | {n} | **{n_loop}/{n} ({n_loop/n*100:.1f}%)** | {n_et} | {n_mn} | "
            f"{cut_s} | {len(issues_loop)}/{len(issues_all)} | {mg:.0f} | {mt:.1f} |"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--segments", type=Path, default=DEFAULT_SEGMENTS)
    b.add_argument("--out-dir", type=Path, default=DEFAULT_WORK)
    b.add_argument("--seeds", type=str, default="101,202")
    b.add_argument("--max-new", type=int, default=1536)
    b.add_argument("--cuts", type=str, default="turn_start,pre2k,pre256,seed_k2")
    b.add_argument("--max-history-chars", type=int, default=80_000)

    rl = sub.add_parser("run-llama")
    rl.add_argument("--model", type=str, required=True, help="Alias or GGUF path")
    rl.add_argument("--manifest", type=Path, required=True)
    rl.add_argument("--out", type=Path, required=True)
    rl.add_argument("--ctx-size", type=int, default=65536)
    rl.add_argument("--port", type=int, default=18090)

    sm = sub.add_parser("summarize")
    sm.add_argument("files", nargs="+", type=Path)

    args = ap.parse_args()
    if args.cmd == "build":
        seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
        cuts = [x.strip() for x in args.cuts.split(",") if x.strip()]
        build_manifest(args.segments, args.out_dir, seeds, args.max_new, cuts, args.max_history_chars)
    elif args.cmd == "run-llama":
        mp = MODEL_ALIASES.get(args.model, Path(args.model))
        assert mp.exists(), f"Missing model: {mp}"
        run_llama_server_manifest(mp, args.manifest, args.out, ctx_size=args.ctx_size, port=args.port)
    elif args.cmd == "summarize":
        summarize_jsonl(sorted(args.files))


if __name__ == "__main__":
    main()
