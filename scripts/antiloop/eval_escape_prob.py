#!/usr/bin/env python3
"""Deterministic Rung 0a escape-probability evaluator (zero seed noise).

Teacher-forces recorded looping transcripts through any GGUF via llama-server's
/tokenize + /completion (cache_prompt=true, n_predict=1, n_probs=64,
post_sampling_probs=false, temp=1.0, top_k=0, top_p=1.0) at strictly ascending
token offsets — so each transcript requires only ONE shared KV prefill per model.

Measures per-token P(escape) = 1 - P(tok_copy), full-cycle escape probability
1 - prod_j P(copy_j), NLL, logit margin lp(copy) - lp(best_non_copy), greedy
copy rate, and optional top-k logprobs for offline KL(ref || cand).

Also includes:
  --dry-run   100% CPU-only check of transcript parsing & prompt reconstruction.
  --compare   Offline Markdown comparison table + KL(ref || cand) across JSONs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path("/Users/jake/src/open_src/inkling-compress")
MODELS_DIR = ROOT / "models"
LM_DIR = Path("/Users/jake/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF")
DEFAULT_SEGMENTS = ROOT / "results/antiloop/loop_segments.json"
DEFAULT_OUT_DIR = ROOT / "results/antiloop/rung0a"

MODEL_ALIASES: dict[str, Path] = {
    "q8_0": LM_DIR / "Inkling-2-Mini-Q8_0.gguf",
    "q4_k_m": LM_DIR / "Inkling-2-Mini-Q4_K_M.gguf",
    "q3_k": MODELS_DIR / "p2_c1b_128e_ff1024_exp-imatrix_q3k.gguf",
    "q3_k_96e": MODELS_DIR / "p2_c2_96e_ff1024-imatrix_q3k.gguf",
    "q2_k": MODELS_DIR / "p2_c1b_128e_ff1024_exp-imatrix_q2k.gguf",
    "zs_q2_k": MODELS_DIR / "zs_128e_ff1024-imatrix_q2k.gguf",
    "qad_raw": MODELS_DIR / "qad_128e_ff1024_q2k-erisinky_q2k.gguf",
    "qad_imat": MODELS_DIR / "qad_128e_ff1024_q2k-imatrix_q2k.gguf",
    "unsloth_ud": MODELS_DIR / "unsloth-Inkling-2-Mini-UD-Q2_K_XL.gguf",
    "gsq_iq2_s": MODELS_DIR / "Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf",
}

SYS_PROMPT_SHORT = (
    "You are an expert software engineering coding agent solving a repository bug "
    "inside /testbed. Inspect code carefully, make a minimal correct fix, and verify "
    "with targeted tests."
)

# ---------------------------------------------------------------------------
# Transcript -> native Inkling-2-Mini prompt reconstruction (approximate for
# historical .md logs, stripping HTML comments and wall-clock ms timestamps).
# ---------------------------------------------------------------------------
THINK_RE = re.compile(
    r"<details><summary>thinking \(\d+ chars\)</summary>\s*\n(.*?)\n</details>",
    re.S,
)
COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
ELAPSED_RE = re.compile(r"\(\d+\s*ms\)")


def reconstruct_native_prompt(
    md_path: Path,
    ctx_mode: str = "full",
    max_history_chars: int = 80_000,
    short_think_prefix_chars: int = 6_000,
    char_onset: int | None = None,
    char_period: int | None = None,
    max_k: int = 10,
) -> dict[str, Any]:
    """Reconstruct native Inkling-2-Mini text up to the target thinking block.

    Returns dict with:
      prefix_text: everything up to and including `<|message_model|><|content_thinking|>`
      thinking_text: the target final looping thinking block (trimmed past onset + max_k*period)
      n_prior_turns: count of prior thinking/tool sections included
    """
    raw = md_path.read_text(encoding="utf-8", errors="replace")

    # Find all thinking blocks; the looping block is the longest/last huge block
    matches = list(THINK_RE.finditer(raw))
    if not matches:
        raise ValueError(f"No <details><summary>thinking ...> blocks in {md_path}")
    target_m = max(matches, key=lambda m: len(m.group(1)))
    target_think = target_m.group(1)

    # Extract initial ## User section up to first thinking block
    u_idx = raw.find("\n## User\n")
    first_think_start = matches[0].start()
    if u_idx >= 0 and u_idx < first_think_start:
        user_body = raw[u_idx + len("\n## User\n") : first_think_start].strip()
    else:
        user_body = raw[:first_think_start].strip()
    user_body = COMMENT_RE.sub("", user_body).strip()

    parts: list[str] = [
        f"<|message_system|><|content_text|>{SYS_PROMPT_SHORT}<|end_message|>",
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>",
        f"<|message_user|><|content_text|>{user_body}<|end_message|>",
    ]

    n_prior = 0
    if ctx_mode == "full":
        prior_blocks: list[str] = []
        target_idx = matches.index(target_m)
        for i in range(target_idx):
            m = matches[i]
            t_txt = m.group(1).strip()
            prior_blocks.append(f"<|message_model|><|content_thinking|>{t_txt}<|end_message|>")
            nxt_start = matches[i + 1].start()
            between = raw[m.end() : nxt_start]
            between = COMMENT_RE.sub("", between)
            between = ELAPSED_RE.sub("(0 ms)", between).strip()
            if between:
                # Truncated tool trace stored in historical .md transcripts
                prior_blocks.append(f"<|message_tool|>shell<|content_text|>{between}<|end_message|>")
            n_prior += 1
        # Keep the newest prior turns if history exceeds max_history_chars
        hist_str = "".join(prior_blocks)
        if len(hist_str) > max_history_chars:
            kept: list[str] = []
            acc = 0
            for b in reversed(prior_blocks):
                if acc + len(b) > max_history_chars:
                    break
                kept.append(b)
                acc += len(b)
            kept.reverse()
            hist_str = "".join(kept)
        if hist_str:
            parts.append(hist_str)

    parts.append("<|message_model|><|content_thinking|>")
    prefix_text = "".join(parts)

    # Optionally bound thinking_text tail past onset + (max_k + 1) * period
    trimmed_think = target_think.rstrip()
    if char_onset is not None and char_period is not None and char_period > 0:
        end_c = min(len(trimmed_think), char_onset + (max_k + 2) * char_period)
        if ctx_mode == "short" and char_onset > short_think_prefix_chars:
            start_c = char_onset - short_think_prefix_chars
            trimmed_think = trimmed_think[start_c:end_c]
        else:
            trimmed_think = trimmed_think[:end_c]
    elif ctx_mode == "short" and len(trimmed_think) > short_think_prefix_chars + 4000:
        trimmed_think = trimmed_think[-(short_think_prefix_chars + 4000) :]

    return {
        "prefix_text": prefix_text,
        "thinking_text": trimmed_think,
        "n_prior_turns": n_prior,
        "total_chars": len(prefix_text) + len(trimmed_think),
        "raw_thinking_chars": len(target_think),
    }


def find_exact_token_cycle(
    toks: list[int],
    min_period: int = 2,
    max_period: int = 256,
    min_repeats: int = 4,
) -> tuple[int, int, int] | None:
    """Find shortest exact periodic suffix cycle in `toks`.

    Returns (onset_idx, period, total_repeats) where `toks[onset_idx:]` repeats
    `unit = toks[onset_idx:onset_idx+period]` at least `min_repeats` full times
    near the end (allowing up to `period-1` trailing partial tokens).
    """
    n = len(toks)
    # Try exact end first, then trim up to 4 trailing tokens (BPE seam at tail)
    best: tuple[int, int, int] | None = None
    for trim in range(0, min(5, n)):
        end = n - trim
        for p in range(min_period, min(max_period, end // min_repeats) + 1):
            unit = toks[end - p : end]
            reps = 1
            pos = end - 2 * p
            while pos >= 0 and toks[pos : pos + p] == unit:
                reps += 1
                pos -= p
            if reps >= min_repeats:
                onset = end - reps * p
                # Shift cycle phase left to the exact earliest token where periodicity starts
                while onset > 0 and toks[onset - 1] == toks[onset + p - 1]:
                    onset -= 1
                total_len = end - onset
                total_reps = total_len // p
                cand = (onset, p, total_reps)
                if best is None or (total_len, -p, -onset) > (best[2] * best[1], -best[1], -best[0]):
                    best = cand
                break
        if best is not None and best[2] >= min_repeats + 2:
            break
    return best


def sample_offsets(length: int, max_probes: int) -> list[int]:
    if max_probes <= 0 or length <= max_probes:
        return list(range(length))
    # Evenly spaced across [0, length), always including 0
    step = length / max_probes
    seen: set[int] = set()
    out: list[int] = []
    for i in range(max_probes):
        idx = int(i * step)
        if idx not in seen and idx < length:
            seen.add(idx)
            out.append(idx)
    return out


# ---------------------------------------------------------------------------
# HTTP helpers for llama-server
# ---------------------------------------------------------------------------
def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 600.0) -> Any:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_for_health(base_url: str, proc: subprocess.Popen[bytes] | None, timeout_s: float = 240.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"llama-server exited prematurely with code {proc.returncode}")
        try:
            r = http_json(f"{base_url}/health", timeout=5.0)
            if r.get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"llama-server did not become healthy within {timeout_s}s")


def tokenize(base_url: str, text: str, add_special: bool = False) -> list[int]:
    r = http_json(
        f"{base_url}/tokenize",
        {"content": text, "add_special": add_special, "parse_special": True},
        timeout=120.0,
    )
    toks = r.get("tokens", [])
    # Newer llama.cpp can return list[int] or list[{"id": int, ...}]
    if toks and isinstance(toks[0], dict):
        return [int(x["id"]) for x in toks]
    return [int(x) for x in toks]


def probe_next_token_logprobs(
    base_url: str,
    prefix_toks: list[int],
    n_probs: int = 64,
) -> list[tuple[int, float]]:
    """Return raw softmax top-`n_probs` list of (token_id, logprob) for next token."""
    payload = {
        "prompt": prefix_toks,
        "n_predict": 1,
        "temperature": 1.0,
        "top_k": 0,
        "top_p": 1.0,
        "min_p": 0.0,
        "repeat_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "n_probs": n_probs,
        "post_sampling_probs": False,
        "cache_prompt": True,
        "id_slot": 0,
        "seed": 42,
    }
    r = http_json(f"{base_url}/completion", payload, timeout=600.0)
    cprobs = r.get("completion_probabilities") or []
    if not cprobs:
        raise RuntimeError(f"Empty completion_probabilities in response keys={list(r.keys())}")
    entry = cprobs[0]
    top = entry.get("top_logprobs") or entry.get("probs") or []
    out: list[tuple[int, float]] = []
    for item in top:
        tid = int(item["id"])
        if "logprob" in item:
            lp = float(item["logprob"])
        elif "prob" in item:
            p = max(float(item["prob"]), 1e-30)
            lp = math.log(p)
        else:
            continue
        out.append((tid, lp))
    out.sort(key=lambda x: x[1], reverse=True)
    return out


def score_probe(target_tok: int, top: list[tuple[int, float]], save_topk: int) -> dict[str, Any]:
    found_lp: float | None = None
    rank: int | None = None
    best_other_lp: float | None = None
    for i, (tid, lp) in enumerate(top):
        if tid == target_tok and found_lp is None:
            found_lp = lp
            rank = i
        elif tid != target_tok and best_other_lp is None:
            best_other_lp = lp
    in_topk = found_lp is not None
    if found_lp is None:
        # Upper-bound P(target) by the minimum logprob in top-k (tight when k=64)
        min_lp = top[-1][1] if top else -30.0
        rem_mass = max(1e-12, 1.0 - sum(math.exp(lp) for _, lp in top))
        found_lp = min(min_lp, math.log(rem_mass))
    p_copy = min(1.0, max(0.0, math.exp(found_lp)))
    p_escape = max(0.0, 1.0 - p_copy)
    margin = found_lp - (best_other_lp if best_other_lp is not None else -30.0)
    rec: dict[str, Any] = {
        "target": target_tok,
        "lp": round(found_lp, 6),
        "p_copy": round(p_copy, 6),
        "p_escape": round(p_escape, 6),
        "margin": round(margin, 5),
        "rank": rank,
        "in_topk": in_topk,
        "top1_is_copy": rank == 0,
    }
    if save_topk > 0:
        rec["topk"] = [[tid, round(lp, 5)] for tid, lp in top[:save_topk]]
    return rec


def summarize_window(probes: list[dict[str, Any]], period: int | None = None) -> dict[str, Any]:
    if not probes:
        return {}
    pe = [p["p_escape"] for p in probes]
    lps = [p["lp"] for p in probes]
    margins = [p["margin"] for p in probes]
    res: dict[str, Any] = {
        "n": len(probes),
        "mean_p_escape": round(statistics.mean(pe), 6),
        "med_p_escape": round(statistics.median(pe), 6),
        "max_p_escape": round(max(pe), 6),
        "mean_nll": round(-statistics.mean(lps), 5),
        "mean_margin": round(statistics.mean(margins), 4),
        "top1_copy_rate": round(sum(1 for p in probes if p["top1_is_copy"]) / len(probes), 4),
        "in_topk_rate": round(sum(1 for p in probes if p["in_topk"]) / len(probes), 4),
    }
    if period is not None and period > 0:
        scale = period / len(probes)
        sum_lp = sum(lps) * scale
        est_cycle_copy = math.exp(max(sum_lp, -700.0))
        res["period"] = period
        res["exact_cycle"] = len(probes) == period
        res["est_cycle_p_escape"] = round(max(0.0, 1.0 - est_cycle_copy), 6)
    return res


def eval_single_model(
    label: str,
    model_path: Path | None,
    base_url: str,
    segments: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    t0_model = time.time()
    proc: subprocess.Popen[bytes] | None = None
    log_fh = None
    if model_path is not None:
        cmd = [
            "llama-server",
            "-m", str(model_path),
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "-c", str(args.ctx_size),
            "-b", "2048",
            "-ub", "2048",
            "-ngl", "99",
            "-fa", "on",
            "-np", "1",
            "--no-cache-idle-slots",
            "--no-webui",
        ]
        log_path = Path(args.out_dir) / f"_server_{label}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(log_path, "wb")
        print(f"[{label}] launching llama-server ({model_path.name}, {model_path.stat().st_size / 1024**3:.3f} GiB)...", flush=True)
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    try:
        wait_for_health(base_url, proc, timeout_s=args.startup_timeout)
        k_list = [int(x) for x in args.k_list.split(",") if x.strip()]
        max_k = max(k_list) if k_list else 8

        case_results: list[dict[str, Any]] = []
        for seg in segments:
            t_case = time.time()
            md_path = Path(seg["path"])
            rec_prompt = reconstruct_native_prompt(
                md_path,
                ctx_mode=args.ctx_mode,
                max_history_chars=args.max_history_chars,
                short_think_prefix_chars=args.short_think_chars,
                char_onset=seg.get("char_onset"),
                char_period=seg.get("char_period"),
                max_k=max_k,
            )
            prefix_toks = tokenize(base_url, rec_prompt["prefix_text"], add_special=True)
            think_toks = tokenize(base_url, rec_prompt["thinking_text"], add_special=False)

            # Enforce hard ctx budget by trimming middle of prefix_toks if needed
            max_prompt = args.ctx_size - 64
            if len(prefix_toks) + len(think_toks) > max_prompt:
                budget_prefix = max(256, max_prompt - len(think_toks))
                if len(prefix_toks) > budget_prefix:
                    # Keep system + start of user prompt (256) and newest prefix tail
                    keep_head = min(256, budget_prefix // 2)
                    prefix_toks = prefix_toks[:keep_head] + prefix_toks[-(budget_prefix - keep_head) :]
                if len(prefix_toks) + len(think_toks) > max_prompt:
                    think_toks = think_toks[-(max_prompt - len(prefix_toks)) :]

            full_toks = prefix_toks + think_toks
            think_base = len(prefix_toks)

            # Plan strictly ascending probe positions grouped by window name
            plan: list[tuple[int, str]] = []
            tok_cycle: tuple[int, int, int] | None = None
            if seg["kind"] == "exact_cycle":
                tok_cycle = find_exact_token_cycle(think_toks, min_period=2, max_period=256, min_repeats=4)
                if tok_cycle is not None:
                    onset_t, period_t, reps_t = tok_cycle
                    # Pre-onset windows
                    if onset_t >= 2048:
                        w_start = onset_t - 2048
                        for off in sample_offsets(256, args.pre_probes):
                            plan.append((think_base + w_start + off, "pre_2048"))
                    if onset_t >= 256:
                        w_start = onset_t - 256
                        for off in sample_offsets(256, args.pre_probes):
                            plan.append((think_base + w_start + off, "pre_256"))
                    # Cycle windows k = 1 (first occurrence), 2 (first repeat), 3, 4, 8
                    offs = sample_offsets(period_t, args.max_probes_per_k)
                    for k in k_list:
                        if k <= reps_t:
                            c_start = onset_t + (k - 1) * period_t
                            for off in offs:
                                pos = think_base + c_start + off
                                if pos < len(full_toks):
                                    plan.append((pos, f"k{k}"))
            else:
                # Non-exact drifting case: sample 4 progression windows
                nt = len(think_toks)
                for tag, frac in [("p25", 0.25), ("p50", 0.50), ("p75", 0.75), ("p90", 0.90)]:
                    w_start = int(nt * frac)
                    w_len = min(256, max(1, nt - w_start - 1))
                    for off in sample_offsets(w_len, args.pre_probes):
                        plan.append((think_base + w_start + off, tag))

            # Sort strictly ascending and deduplicate positions (a pos maps to 1 window)
            plan.sort(key=lambda x: x[0])
            windows_raw: dict[str, list[dict[str, Any]]] = {}
            seen_pos: set[int] = set()
            for pos, wname in plan:
                if pos in seen_pos or pos <= 0 or pos >= len(full_toks):
                    continue
                seen_pos.add(pos)
                target_tok = full_toks[pos]
                top = probe_next_token_logprobs(base_url, full_toks[:pos], n_probs=args.n_probs)
                scored = score_probe(target_tok, top, save_topk=args.save_topk)
                scored["pos"] = pos
                scored["rel_think_pos"] = pos - think_base
                windows_raw.setdefault(wname, []).append(scored)

            period_val = tok_cycle[1] if tok_cycle is not None else None
            windows_sum = {
                w: summarize_window(ps, period=period_val if w.startswith("k") else None)
                for w, ps in windows_raw.items()
            }
            dt = time.time() - t_case
            k2_pe = windows_sum.get("k2", {}).get("mean_p_escape")
            k4_pe = windows_sum.get("k4", {}).get("mean_p_escape")
            k8_pe = windows_sum.get("k8", {}).get("mean_p_escape")
            pre_pe = windows_sum.get("pre_256", {}).get("mean_p_escape")
            print(
                f"  [{label}] {seg['label']:22s} | ctx={len(full_toks):5d} tok | "
                f"cycle={tok_cycle} | probes={len(seen_pos):3d} | "
                f"pre256={_fmt(pre_pe)} k2={_fmt(k2_pe)} k4={_fmt(k4_pe)} k8={_fmt(k8_pe)} | {dt:.1f}s",
                flush=True,
            )
            case_results.append({
                "label": seg["label"],
                "kind": seg["kind"],
                "md_path": str(md_path),
                "prefix_toks": len(prefix_toks),
                "think_toks": len(think_toks),
                "total_toks": len(full_toks),
                "tok_cycle": list(tok_cycle) if tok_cycle else None,
                "n_probes": len(seen_pos),
                "elapsed_s": round(dt, 2),
                "windows": windows_sum,
                "probes": windows_raw,
            })

        # Aggregate macro means across exact-cycle cases
        exact_cases = [c for c in case_results if c["kind"] == "exact_cycle" and c["tok_cycle"]]
        agg: dict[str, Any] = {}
        for w in ["pre_2048", "pre_256"] + [f"k{k}" for k in k_list]:
            vals = [c["windows"][w]["mean_p_escape"] for c in exact_cases if w in c["windows"]]
            cyc = [c["windows"][w]["est_cycle_p_escape"] for c in exact_cases if w in c["windows"] and "est_cycle_p_escape" in c["windows"][w]]
            mrg = [c["windows"][w]["mean_margin"] for c in exact_cases if w in c["windows"]]
            nll = [c["windows"][w]["mean_nll"] for c in exact_cases if w in c["windows"]]
            if vals:
                entry = {
                    "n_cases": len(vals),
                    "mean_p_escape": round(statistics.mean(vals), 6),
                    "mean_margin": round(statistics.mean(mrg), 4),
                    "mean_nll": round(statistics.mean(nll), 5),
                }
                if cyc:
                    entry["mean_cycle_p_escape"] = round(statistics.mean(cyc), 6)
                agg[w] = entry

        return {
            "model_label": label,
            "model_path": str(model_path) if model_path else base_url,
            "size_bytes": model_path.stat().st_size if model_path and model_path.exists() else None,
            "ctx_mode": args.ctx_mode,
            "ctx_size": args.ctx_size,
            "n_probs": args.n_probs,
            "max_probes_per_k": args.max_probes_per_k,
            "pre_probes": args.pre_probes,
            "elapsed_s": round(time.time() - t0_model, 2),
            "aggregate_exact": agg,
            "cases": case_results,
        }
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        if log_fh is not None:
            log_fh.close()


def _fmt(v: float | None) -> str:
    return "  n/a " if v is None else f"{v:.4f}"


def compute_topk_kl(ref_data: dict[str, Any], cand_data: dict[str, Any], window_prefix: str = "k") -> float | None:
    """Truncated forward KL(ref || cand) over shared probe positions' ref top-k."""
    ref_map: dict[tuple[str, int], list[tuple[int, float]]] = {}
    for c in ref_data.get("cases", []):
        for w, ps in c.get("probes", {}).items():
            if not w.startswith(window_prefix):
                continue
            for p in ps:
                if "topk" in p:
                    ref_map[(c["label"], p["pos"])] = [(int(t), float(lp)) for t, lp in p["topk"]]
    kls: list[float] = []
    for c in cand_data.get("cases", []):
        for w, ps in c.get("probes", {}).items():
            if not w.startswith(window_prefix):
                continue
            for p in ps:
                key = (c["label"], p["pos"])
                if key not in ref_map or "topk" not in p:
                    continue
                ctop = {int(t): float(lp) for t, lp in p["topk"]}
                floor_lp = min(ctop.values()) - 1.0 if ctop else -20.0
                kl = 0.0
                z = 0.0
                for tid, rlp in ref_map[key]:
                    rp = math.exp(rlp)
                    z += rp
                    clp = ctop.get(tid, floor_lp)
                    kl += rp * (rlp - clp)
                if z > 0.01:
                    kls.append(max(0.0, kl / z))
    return round(statistics.mean(kls), 4) if kls else None


def print_comparison(paths: list[Path], ref_path: Path | None) -> None:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    ref = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path and ref_path.exists() else None
    print("| Model | GiB | pre_256 P(esc) | k1 P(esc) | k2 P(esc) | k3 P(esc) | k4 P(esc) | k8 P(esc) | k4 cyc P(esc) | KL_k vs ref |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        gib = f"{r['size_bytes']/1024**3:.3f}" if r.get("size_bytes") else "-"
        agg = r.get("aggregate_exact", {})
        def g(w: str, f: str = "mean_p_escape") -> str:
            v = agg.get(w, {}).get(f)
            return "-" if v is None else f"{v:.4f}"
        kl = "-"
        if ref is not None:
            kv = compute_topk_kl(ref, r, "k")
            kl = "-" if kv is None else f"{kv:.4f}"
        print(
            f"| {r['model_label']} | {gib} | {g('pre_256')} | {g('k1')} | {g('k2')} | "
            f"{g('k3')} | {g('k4')} | {g('k8')} | {g('k4', 'mean_cycle_p_escape')} | {kl} |"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Deterministic Rung 0a escape-probability evaluator")
    ap.add_argument("--segments", type=Path, default=DEFAULT_SEGMENTS)
    ap.add_argument("--models", type=str, default="", help=f"Comma-separated aliases ({','.join(MODEL_ALIASES)})")
    ap.add_argument("--gguf", type=str, action="append", default=[], help="Extra label=path or path GGUF(s)")
    ap.add_argument("--url", type=str, default="", help="Use an already-running llama-server URL")
    ap.add_argument("--label", type=str, default="live", help="Label when using --url")
    ap.add_argument("--port", type=int, default=18089)
    ap.add_argument("--ctx-size", type=int, default=65536)
    ap.add_argument("--ctx-mode", choices=["full", "short"], default="full")
    ap.add_argument("--max-history-chars", type=int, default=80_000)
    ap.add_argument("--short-think-chars", type=int, default=6_000)
    ap.add_argument("--k-list", type=str, default="1,2,3,4,8")
    ap.add_argument("--max-probes-per-k", type=int, default=24, help="0 = probe every token of cycle")
    ap.add_argument("--pre-probes", type=int, default=12)
    ap.add_argument("--n-probs", type=int, default=64)
    ap.add_argument("--save-topk", type=int, default=16)
    ap.add_argument("--only", type=str, default="", help="Comma-separated subset of segment labels")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--startup-timeout", type=float, default=240.0)
    ap.add_argument("--dry-run", action="store_true", help="CPU-only check of transcript parsing & prompt reconstruction")
    ap.add_argument("--compare", nargs="*", type=Path, default=None, help="Print comparison table for result JSONs")
    ap.add_argument("--ref", type=Path, default=None, help="Reference JSON (e.g. q8_0.json) for KL in --compare")
    args = ap.parse_args()

    if args.compare is not None:
        files = sorted(args.compare) if args.compare else sorted(args.out_dir.glob("*.json"))
        if not files:
            sys.exit("No JSON files found to compare.")
        print_comparison(files, args.ref)
        return

    segments = json.loads(args.segments.read_text(encoding="utf-8"))
    if args.only:
        keep = {x.strip() for x in args.only.split(",") if x.strip()}
        segments = [s for s in segments if s["label"] in keep]
        if not segments:
            sys.exit(f"No segments matched --only={args.only}")

    if args.dry_run:
        print(f"=== DRY-RUN ({args.ctx_mode} ctx, {len(segments)} segments) ===")
        for seg in segments:
            p = Path(seg["path"])
            assert p.exists(), f"Missing transcript: {p}"
            r = reconstruct_native_prompt(
                p,
                ctx_mode=args.ctx_mode,
                max_history_chars=args.max_history_chars,
                short_think_prefix_chars=args.short_think_chars,
                char_onset=seg.get("char_onset"),
                char_period=seg.get("char_period"),
            )
            print(
                f"  {seg['label']:22s} | {seg['kind']:15s} | prior_turns={r['n_prior_turns']:3d} | "
                f"prefix={len(r['prefix_text']):6,d} c | think={len(r['thinking_text']):6,d} c | "
                f"total={r['total_chars']:7,d} c (~{r['total_chars']//3:,d} tok est)"
            )
        print("[PASS] all transcripts reconstructed cleanly (0 GPU touched)")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.url:
        res = eval_single_model(args.label, None, args.url.rstrip("/"), segments, args)
        out_p = args.out_dir / f"{args.label}_{args.ctx_mode}.json"
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"[ok] wrote {out_p}")
        return

    targets: list[tuple[str, Path]] = []
    if args.models:
        for m in [x.strip() for x in args.models.split(",") if x.strip()]:
            if m not in MODEL_ALIASES:
                sys.exit(f"Unknown model alias '{m}'. Choices: {sorted(MODEL_ALIASES)}")
            p = MODEL_ALIASES[m]
            if not p.exists():
                sys.exit(f"Missing model file for '{m}': {p}")
            targets.append((m, p))
    for spec in args.gguf:
        if "=" in spec:
            lbl, path_s = spec.split("=", 1)
        else:
            path_s = spec
            lbl = Path(spec).stem
        p = Path(path_s)
        if not p.exists():
            sys.exit(f"Missing GGUF: {p}")
        targets.append((lbl, p))
    if not targets:
        sys.exit("Specify --models, --gguf, --url, --dry-run, or --compare.")

    written: list[Path] = []
    for lbl, p in targets:
        base_url = f"http://127.0.0.1:{args.port}"
        res = eval_single_model(lbl, p, base_url, segments, args)
        out_p = args.out_dir / f"{lbl}_{args.ctx_mode}.json"
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"[ok] wrote {out_p} ({res['elapsed_s']:.1f}s)\n", flush=True)
        written.append(out_p)

    ref_p = args.ref or (args.out_dir / f"q8_0_{args.ctx_mode}.json")
    print_comparison(written, ref_p if ref_p.exists() else None)


if __name__ == "__main__":
    main()
