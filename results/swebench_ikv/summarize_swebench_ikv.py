#!/usr/bin/env python3
"""Aggregate 3-tier polyglot SWE-bench evaluation results:
  Tier 1: Vanilla Q8_0 (25.91 GiB, stock llama-server — 131K dense FP16 KV, no erisinky, no .ikv)
  Tier 2: Stock Q4_K_M (16.28 GiB, erisinky-compress v0.2.1 — 262K Sparse KV4, Base vs .ikv)
  Tier 3: Champion Q2_K (7.74 GiB, erisinky-compress v0.2.1 — 262K Sparse KV4, Base vs .ikv)
Writes SWEBENCH_IKV_SUMMARY.md and SWEBENCH_IKV_SUMMARY.json."""

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path("/Users/jake/src/open_src/inkling-compress/results/swebench_ikv")
DATASET_PATH = ROOT / "polyglot_systems_12.json"

ARM_ORDER = [
    ("polyglot_vanilla_q8_0_llama_e9", "Vanilla `Q8_0` (`llama-server`)", "25.91 GiB"),
    ("polyglot_stock_q4km_base_e9", "Stock `Q4_K_M` (`erisinky`, Base)", "16.28 GiB"),
    ("polyglot_stock_q4km_ikv_e9", "Stock `Q4_K_M` (`erisinky` + `.ikv`)", "16.28 GiB"),
    ("polyglot_champion_q2k_base_e9", "Champion `Q2_K` (`erisinky`, Base)", "7.74 GiB"),
    ("polyglot_champion_q2k_ikv_e9", "Champion `Q2_K` (`erisinky` + `.ikv`)", "7.74 GiB"),
]

REPO_LABELS = {
    "tokio-rs/tokio": "Rust (`tokio-rs/tokio`)",
    "redis/redis": "C (`redis/redis`)",
    "prometheus/prometheus": "Go (`prometheus/prometheus`)",
    "sympy/sympy": "Python (`sympy/sympy`)",
}


def load_run(run_dir: Path) -> dict[str, dict]:
    out = {}
    if not run_dir.exists():
        return out
    for rpath in sorted(run_dir.glob("*/result.json")):
        d = json.loads(rpath.read_text())
        out[d["instance_id"]] = d
    return out


def agg_stats(items: list[dict]) -> dict:
    n = len(items)
    if n == 0:
        return {}
    resolved = sum(1 for v in items if v["verdict"]["resolved"])
    f2p_task_pass = sum(
        1
        for v in items
        if v["verdict"].get("f2p_total", 0) > 0
        and v["verdict"]["f2p_passed"] == v["verdict"]["f2p_total"]
    )
    f2p = sum(v["verdict"]["f2p_passed"] / max(1, v["verdict"]["f2p_total"]) for v in items) / n
    # Only include tasks where a non-empty patch was actually applied & tested (avoid empty_patch 100% inflation!)
    tested_p2p_vals = [
        v["verdict"]["p2p_passed"] / v["verdict"]["p2p_total"]
        for v in items
        if v["verdict"].get("patch_applied") and v["verdict"].get("p2p_total", 0) > 0
    ]
    p2p_tested = (sum(tested_p2p_vals) / len(tested_p2p_vals)) if tested_p2p_vals else None
    empty_patches = sum(1 for v in items if v["verdict"].get("reason") == "empty_patch")
    wall = sum(v["wall_total_secs"] for v in items) / n
    with_m = [v["metrics"] for v in items if isinstance(v.get("metrics"), dict) and v["metrics"]]
    mn = max(1, len(with_m))
    turns = sum(m.get("tool_turns", 0) for m in with_m) / mn
    skip_macro = sum(m.get("skipped_pct", 0.0) for m in with_m) / mn
    tot_ikv = sum(m.get("mounted_ikv_tok", 0) for m in with_m)
    tot_naive = sum(m.get("naive_tok", 0) for m in with_m)
    tot_inp = sum(
        m.get("sys_tok", 0) + m.get("mounted_ikv_tok", 0) + m.get("raw_text_tok", 0)
        for m in with_m
    )
    skip_micro = (100.0 * tot_ikv / tot_naive) if tot_naive > 0 else 0.0
    ikv_of_input = (100.0 * tot_ikv / tot_inp) if tot_inp > 0 else 0.0
    stitch = sum(m.get("stitch_ms", 0.0) for m in with_m) / mn
    return {
        "n": n,
        "resolved": resolved,
        "resolved_pct": 100.0 * resolved / n,
        "f2p_task_pass": f2p_task_pass,
        "f2p_pct": 100.0 * f2p,
        "p2p_tested_pct": (100.0 * p2p_tested) if p2p_tested is not None else None,
        "p2p_tested_n": len(tested_p2p_vals),
        "empty_patches": empty_patches,
        "wall_s": wall,
        "turns": turns,
        "skip_macro_pct": skip_macro,
        "skip_micro_pct": skip_micro,
        "ikv_of_input_pct": ikv_of_input,
        "tot_ikv_tok": tot_ikv,
        "stitch_ms": stitch,
    }


def fmt_skip_cell(sk: float) -> str:
    if sk <= 0.0:
        return ""
    if sk < 0.5:
        return " · <1% skip"
    return f" · {sk:.0f}% skip"


def main():
    tasks = json.loads(DATASET_PATH.read_text()) if DATASET_PATH.exists() else []
    polyglot_ids = [t["instance_id"] for t in tasks]
    total_tasks = len(polyglot_ids) or 12

    lines = [
        "# Polyglot SWE-bench 3-Tier Evaluation — Vanilla `Q8_0` vs. Stock `Q4_K_M` vs. Champion `Q2_K` (Base & `.ikv`)",
        "",
        "All 5 arms run locally on Apple M4 Max (`128 GiB`, Metal 4, `$0` cloud spend) with identical `effort=0.9` (`high`, official default), `temp=1.0`, `top_p=0.95`, `top_k=64`, `-n 24576`, `1800s` (30m) timeout, `200` max turns, 7 workspace tools, official SWE-bench Docker containers, and verbatim official test suites. Context windows: `llama-server` uses `131K` dense FP16 KV; `erisinky` uses `262K` `Kv256k-Sparse` (`pool-bits=4`, `top-k=128`).",
        "",
        f"## 1. Overall 5-Arm Polyglot Summary ({total_tasks} Tasks: Rust / C / Go / Python)",
        "",
        "| Arm | Size | Done | Strict Resolved | Task F2P Pass | Mean F2P | Tested P2P | Empty | Mean Wall | Mean Turns | Skip % (micro / of-input) | Mean Stitch |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    arm_data = {}
    summary_json = {"arms": {}, "per_repo": {}, "per_task": {}, "extras": {}}

    for run_name, label, sz in ARM_ORDER:
        rdir = ROOT / run_name
        res = load_run(rdir)
        arm_data[run_name] = res
        items = [res[i] for i in polyglot_ids if i in res]
        if not items:
            continue
        st = agg_stats(items)
        summary_json["arms"][run_name] = {"label": label, "size": sz, **st}
        p2p_str = f"{st['p2p_tested_pct']:.1f}% (n={st['p2p_tested_n']})" if st["p2p_tested_pct"] is not None else "—"
        skip_str = f"{st['skip_micro_pct']:.1f}% / {st['ikv_of_input_pct']:.1f}%" if st["tot_ikv_tok"] > 0 else "0.0%"
        lines.append(
            f"| {label} | {sz} | {st['n']}/{total_tasks} | **{st['resolved']}/{st['n']} ({st['resolved_pct']:.1f}%)** | "
            f"{st['f2p_task_pass']}/{st['n']} | {st['f2p_pct']:.1f}% | {p2p_str} | {st['empty_patches']} | "
            f"{st['wall_s']:.1f}s | {st['turns']:.1f} | {skip_str} | {st['stitch_ms']:.1f}ms |"
        )

    # Speedup highlights (both all-paired AND resolved-on-both subset)
    speedups = []
    for base_arm, ikv_arm, tag in [
        ("polyglot_champion_q2k_base_e9", "polyglot_champion_q2k_ikv_e9", "Champion `Q2_K` (`.ikv` vs Base)"),
        ("polyglot_stock_q4km_base_e9", "polyglot_stock_q4km_ikv_e9", "Stock `Q4_K_M` (`.ikv` vs Base)"),
        ("polyglot_vanilla_q8_0_llama_e9", "polyglot_stock_q4km_base_e9", "Stock `Q4_K_M` Base vs Vanilla `Q8_0` (`llama-server`)"),
        ("polyglot_vanilla_q8_0_llama_e9", "polyglot_stock_q4km_ikv_e9", "Stock `Q4_K_M` + `.ikv` vs Vanilla `Q8_0` (`llama-server`)"),
        ("polyglot_vanilla_q8_0_llama_e9", "polyglot_champion_q2k_ikv_e9", "Champion `Q2_K` + `.ikv` vs Vanilla `Q8_0` (`llama-server`)"),
    ]:
        shared = [i for i in polyglot_ids if i in arm_data.get(base_arm, {}) and i in arm_data.get(ikv_arm, {})]
        if not shared:
            continue
        w_base = sum(arm_data[base_arm][i]["wall_total_secs"] for i in shared) / len(shared)
        w_ikv = sum(arm_data[ikv_arm][i]["wall_total_secs"] for i in shared) / len(shared)
        both_ok = [
            i for i in shared
            if arm_data[base_arm][i]["verdict"]["resolved"] and arm_data[ikv_arm][i]["verdict"]["resolved"]
        ]
        ok_note = ""
        if both_ok:
            wb = sum(arm_data[base_arm][i]["wall_total_secs"] for i in both_ok) / len(both_ok)
            wi = sum(arm_data[ikv_arm][i]["wall_total_secs"] for i in both_ok) / len(both_ok)
            if wi > 0:
                ok_note = f" | resolved-on-both (n={len(both_ok)}): `{wb:.1f}s` -> `{wi:.1f}s` (**`{wb/wi:.2f}x`**)"
        if w_ikv > 0:
            speedups.append(
                f"- **{tag}** (all n={len(shared)}): `{w_base:.1f}s` -> `{w_ikv:.1f}s` (**`{w_base/w_ikv:.2f}x`**){ok_note}"
            )
    if speedups:
        lines.extend(["", "### Paired Wall-Clock Ratios", *speedups])

    # Section 2: Per-Repo Breakdown
    active_arms = [(rn, lbl) for rn, lbl, _ in ARM_ORDER if any(i in arm_data.get(rn, {}) for i in polyglot_ids)]
    if active_arms:
        lines.extend(["", "## 2. Per-Language / Repository Breakdown", ""])
        hdr = "| Repository | " + " | ".join(lbl for _, lbl in active_arms) + " |"
        sep = "|---|" + "|".join("---:" for _ in active_arms) + "|"
        lines.extend([hdr, sep])
        by_repo = defaultdict(list)
        for t in tasks:
            by_repo[t["repo"]].append(t["instance_id"])
        for repo, iids in by_repo.items():
            row = [REPO_LABELS.get(repo, repo)]
            summary_json["per_repo"][repo] = {}
            for rn, _ in active_arms:
                items = [arm_data[rn][i] for i in iids if i in arm_data[rn]]
                if not items:
                    row.append("—")
                else:
                    st = agg_stats(items)
                    summary_json["per_repo"][repo][rn] = st
                    row.append(f"**{st['resolved']}/{st['n']}** ({st['wall_s']:.0f}s)")
            lines.append("| " + " | ".join(row) + " |")

        # Section 3: Per-Task Matrix
        lines.extend(["", "## 3. Per-Task Matrix (Verdict, Wall Time, `.ikv` Skip %)", ""])
        hdr = "| Task | " + " | ".join(lbl for _, lbl in active_arms) + " |"
        lines.extend([hdr, sep])
        for iid in polyglot_ids:
            row = [f"`{iid}`"]
            summary_json["per_task"][iid] = {}
            for rn, _ in active_arms:
                v = arm_data[rn].get(iid)
                if not v:
                    row.append("—")
                    continue
                ok = v["verdict"]["resolved"]
                f2p_s = f"{v['verdict']['f2p_passed']}/{v['verdict']['f2p_total']}"
                w = v["wall_total_secs"]
                sk = (v.get("metrics") or {}).get("skipped_pct", 0.0)
                badge = "PASS" if ok else f"FAIL ({f2p_s})"
                cell = f"{'**PASS**' if ok else badge} · {w:.0f}s{fmt_skip_cell(sk)}"
                row.append(cell)
                summary_json["per_task"][iid][rn] = {
                    "resolved": ok,
                    "f2p": f2p_s,
                    "reason": v["verdict"].get("reason"),
                    "wall_s": w,
                    "skip_pct": sk,
                }
            lines.append("| " + " | ".join(row) + " |")

    # Section 4: Archived / Smoke / v1 Runs (top-level subdirs of RESULTS_ROOT)
    known = {rn for rn, _, _ in ARM_ORDER}
    extras = sorted(p for p in ROOT.iterdir() if p.is_dir() and p.name not in known and any(p.glob("*/result.json")))
    if extras:
        lines.extend([
            "",
            "## 4. Additional / Archived / Smoke Runs",
            "",
            "| Run | Tasks | Resolved | Task F2P | Tested P2P | Mean Wall | Mean Turns | Skip % (micro / of-input) | Mean Stitch |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for rdir in extras:
            res = load_run(rdir)
            st = agg_stats(list(res.values()))
            if not st:
                continue
            summary_json["extras"][rdir.name] = st
            p2p_str = f"{st['p2p_tested_pct']:.1f}%" if st["p2p_tested_pct"] is not None else "—"
            skip_str = f"{st['skip_micro_pct']:.1f}% / {st['ikv_of_input_pct']:.1f}%" if st["tot_ikv_tok"] > 0 else "0.0%"
            lines.append(
                f"| `{rdir.name}` | {st['n']} | **{st['resolved']}/{st['n']} ({st['resolved_pct']:.1f}%)** | "
                f"{st['f2p_task_pass']}/{st['n']} | {p2p_str} | {st['wall_s']:.1f}s | {st['turns']:.1f} | {skip_str} | {st['stitch_ms']:.1f}ms |"
            )

    md = "\n".join(lines) + "\n"
    (ROOT / "SWEBENCH_IKV_SUMMARY.md").write_text(md)
    (ROOT / "SWEBENCH_IKV_SUMMARY.json").write_text(json.dumps(summary_json, indent=2))
    print(md)


if __name__ == "__main__":
    main()
