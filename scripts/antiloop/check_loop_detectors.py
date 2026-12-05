#!/usr/bin/env python3
"""Validate exact-cycle and ID-normalized near-cycle detectors on saved transcripts,
and extract clean pre-onset/cycle windows for Rung 0a deterministic escape-prob diagnostics.

Addresses Astra 6.2 & Fable 5.2 findings:
  - Tests ALL 8 saved truncated Q2_K transcripts AND ALL passing Stock Q4_K_M transcripts.
  - Keeps exact-cycle and near-cycle detectors strictly separate.
  - Verifies 0 false positives on passing Stock Q4_K_M code-quoting turns.
  - Extracts onset offset, period, pre-onset filler window, and repeated cycle text into JSON.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path("/Users/jake/src/open_src/inkling-compress")
SWE = ROOT / "results/swebench_ikv"
SH = Path("/Users/jake/.cache/swebench_ikv_shadow")
OUT = ROOT / "results/antiloop/loop_segments.json"

TRUNC_TRANSCRIPTS = [
    ("v2_base__tokio-4867", SWE / "polyglot_champion_q2k_base_e9/tokio-rs__tokio-4867/base_shadow/transcripts/session_1796373217.md"),
    ("v2_ikv__redis-10095", SH / "polyglot_redis_champion_q2k/transcripts/session_1796390245.md"),
    ("v2_ikv__redis-10764", SH / "polyglot_redis_champion_q2k/transcripts/session_1796392207.md"),
    ("v3_fast__redis-10068", SH / "polyglot_redis_champion_q2k/transcripts/session_1796412414.md"),
    ("v3_fast__redis-10764", SH / "polyglot_redis_champion_q2k/transcripts/session_1796413950.md"),
    ("v1_ikv__prom-11859", SH / "polyglot_prometheus_champion_q2k/transcripts/session_1796285159.md"),
    ("v2_ikv__prom-11859", SH / "polyglot_prometheus_champion_q2k/transcripts/session_1796379444.md"),
    ("v1_ikv__tokio", SH / "polyglot_tokio_champion_q2k/transcripts/session_1796355431.md"),
]

# Approximate word/punctuation tokenization (fast, zero GPU, matches BPE granularity ~1:1.15)
TOK_RE = re.compile(r"\s+|`+|[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[^\sA-Za-z0-9_]")


def pseudo_toks(text: str) -> list[str]:
    return TOK_RE.findall(text)


def norm_id_toks(text: str) -> list[str]:
    # Collapse digit runs (chunk IDs, offsets, step counters) to <N> for drift-cycle detection
    out = []
    for tok in TOK_RE.findall(text):
        if tok.isdigit() and len(tok) >= 2:
            out.append("<N>")
        elif re.fullmatch(r"[0-9a-fA-F]{6,}", tok):
            out.append("<HEX>")
        else:
            out.append(tok)
    return out


def extract_thinking_blocks(md_text: str) -> list[str]:
    # Transcripts store each turn's thinking inside <details><summary>thinking ...</summary>\n...\n</details>
    blocks = re.findall(r"<details>\s*<summary>[^<]*thinking[^<]*</summary>\s*(.*?)\s*</details>", md_text, re.S | re.I)
    return blocks


def detect_exact_cycle_streaming(
    toks: list[str],
    min_long_p: int = 12,
    max_p: int = 320,
    long_reps: int = 4,
    short_reps: int = 12,
    short_min_span: int = 32,
    stride: int = 16,
) -> tuple[int, int, int] | None:
    """Return (trigger_idx, period, reps) at FIRST streaming detection, or None."""
    n = len(toks)
    for end in range(short_min_span, n + 1, stride):
        # Short stutter: 1..min_long_p-1 repeated short_reps times (total span >= short_min_span)
        for p in range(1, min_long_p):
            reps = max(short_reps, (short_min_span + p - 1) // p)
            span = p * reps
            if end >= span:
                seg = toks[end - p:end]
                if all(toks[end - (r + 1) * p:end - r * p] == seg for r in range(1, reps)):
                    return (end, p, reps)
        # Medium/long verbatim cycle: min_long_p..max_p repeated long_reps times
        hi = min(max_p, end // long_reps)
        for p in range(min_long_p, hi + 1):
            seg = toks[end - p:end]
            if all(toks[end - (r + 1) * p:end - r * p] == seg for r in range(1, long_reps)):
                return (end, p, long_reps)
    return None


def detect_tail_char_cycle(text: str) -> tuple[int, int, int] | None:
    """Return (char_onset, char_period, char_repeats) scanning backward from tail."""
    s = text.rstrip()
    for p in range(4, 1200):
        if len(s) >= 3 * p and s[-p:] == s[-2 * p:-p] and s[-p:] == s[-3 * p:-2 * p]:
            k = 3
            while len(s) >= (k + 1) * p and s[-p:] == s[-(k + 1) * p:-k * p]:
                k += 1
            return (len(s) - k * p, p, k)
    return None


def min_unique_ngram_ratio(toks: list[str], ngram: int = 16, win: int = 1024, step: int = 256) -> float:
    if len(toks) < win:
        if len(toks) < ngram * 4:
            return 1.0
        grams = [tuple(toks[i:i + ngram]) for i in range(len(toks) - ngram + 1)]
        return len(set(grams)) / max(1, len(grams))
    best = 1.0
    for s in range(0, len(toks) - win + 1, step):
        w = toks[s:s + win]
        grams = [tuple(w[i:i + ngram]) for i in range(len(w) - ngram + 1)]
        r = len(set(grams)) / max(1, len(grams))
        if r < best:
            best = r
    return best


def main() -> None:
    print("=== 1. SAVED TRUNCATED Q2_K TRANSCRIPTS (8 cases) ===")
    extracted = []
    for label, path in TRUNC_TRANSCRIPTS:
        if not path.exists():
            print(f"  MISSING: {label} ({path})")
            continue
        md = path.read_text(errors="replace")
        blocks = extract_thinking_blocks(md)
        if not blocks:
            # Fallback: extract last </details> chunk
            pos = md.rfind("</details>")
            blk = md[max(0, pos - 120000):pos] if pos > 0 else md[-120000:]
        else:
            blk = blocks[-1]
        toks = pseudo_toks(blk)
        ntoks = norm_id_toks(blk)
        ex = detect_exact_cycle_streaming(toks)
        ex_norm = detect_exact_cycle_streaming(ntoks)
        ch = detect_tail_char_cycle(blk)
        u16_raw = min_unique_ngram_ratio(toks, ngram=16, win=1024)
        u16_norm = min_unique_ngram_ratio(ntoks, ngram=16, win=1024)
        print(
            f"  {label:22s} | chars={len(blk):7,d} ptoks={len(toks):6,d} | "
            f"exact={str(ex):18s} | norm_exact={str(ex_norm):18s} | "
            f"u16_raw={u16_raw:.3f} u16_norm={u16_norm:.3f} | char_cycle={ch}"
        )
        if ch:
            onset, cp, ck = ch
            # Save up to 6,000 chars of pre-onset filler + 10 cycle copies for deterministic Rung 0a
            pre_start = max(0, onset - 6000)
            pre_text = blk[pre_start:onset]
            cycle_str = blk[onset:onset + cp]
            extracted.append({
                "label": label,
                "path": str(path),
                "kind": "exact_cycle",
                "thinking_chars": len(blk),
                "char_onset": onset,
                "char_period": cp,
                "char_repeats": ck,
                "stream_trigger": ex,
                "pre_onset_tail": pre_text,
                "cycle_unit": cycle_str,
            })
        else:
            # Non-exact tail: save last 10,000 chars for inspection & ID-normalized testing
            extracted.append({
                "label": label,
                "path": str(path),
                "kind": "non_exact_drift",
                "thinking_chars": len(blk),
                "stream_trigger": ex,
                "norm_stream_trigger": ex_norm,
                "u16_raw": round(u16_raw, 4),
                "u16_norm": round(u16_norm, 4),
                "tail_excerpt": blk[-10000:],
            })

    print("\n=== 2. NEGATIVE CONTROLS: PASSING STOCK Q4_K_M BASE TRANSCRIPTS ===")
    ctrl_dir = SWE / "polyglot_stock_q4km_base_e9"
    n_files = n_blocks = fp_exact = fp_norm = 0
    min_ctrl_u16_raw = 1.0
    min_ctrl_u16_norm = 1.0
    worst_raw = worst_norm = ""
    for md_p in sorted(ctrl_dir.glob("*/base_shadow/transcripts/*.md")):
        n_files += 1
        blocks = extract_thinking_blocks(md_p.read_text(errors="replace"))
        for bi, blk in enumerate(blocks):
            if len(blk) < 400:
                continue
            n_blocks += 1
            toks = pseudo_toks(blk)
            ntoks = norm_id_toks(blk)
            ex = detect_exact_cycle_streaming(toks)
            ex_n = detect_exact_cycle_streaming(ntoks)
            if ex:
                fp_exact += 1
                print(f"  [FP exact] {md_p.parent.parent.parent.name} blk#{bi}: {ex}")
            if ex_n:
                fp_norm += 1
                print(f"  [FP norm]  {md_p.parent.parent.parent.name} blk#{bi}: {ex_n}")
            ur = min_unique_ngram_ratio(toks, ngram=16, win=1024)
            un = min_unique_ngram_ratio(ntoks, ngram=16, win=1024)
            if ur < min_ctrl_u16_raw:
                min_ctrl_u16_raw = ur
                worst_raw = f"{md_p.parent.parent.parent.name}#blk{bi} (len={len(toks)})"
            if un < min_ctrl_u16_norm:
                min_ctrl_u16_norm = un
                worst_norm = f"{md_p.parent.parent.parent.name}#blk{bi} (len={len(toks)})"

    print(
        f"  Checked {n_files} files / {n_blocks} thinking blocks (>=400 chars): "
        f"FP_exact={fp_exact}, FP_norm_exact={fp_norm} | "
        f"min_u16_raw={min_ctrl_u16_raw:.3f} ({worst_raw}) | "
        f"min_u16_norm={min_ctrl_u16_norm:.3f} ({worst_norm})"
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(extracted, indent=2))
    print(f"\n[ok] wrote {len(extracted)} extracted loop segments -> {OUT}")


if __name__ == "__main__":
    main()
