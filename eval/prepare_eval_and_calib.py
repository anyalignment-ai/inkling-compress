#!/usr/bin/env python3
"""Prepare strictly disjoint eval suites and coding+agentic calibration/distillation data."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

from datasets import load_dataset

ROOT = Path("/Users/jake/src/open_src/inkling-compress")
DATA_DIR = ROOT / "data"
EVAL_DIR = ROOT / "eval" / "benchmarks"
DATA_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows):5d} rows -> {path}")


def build_humaneval_mbpp() -> None:
    he = list(load_dataset("evalplus/humanevalplus", split="test"))
    write_jsonl(EVAL_DIR / "humaneval_plus_all.jsonl", he)
    # Stratified deterministic 64-problem screening slice
    rng = random.Random(42)
    idxs = sorted(rng.sample(range(len(he)), 64))
    write_jsonl(EVAL_DIR / "humaneval_plus_64.jsonl", [he[i] for i in idxs])

    mbpp = list(load_dataset("evalplus/mbppplus", split="test"))
    write_jsonl(EVAL_DIR / "mbpp_plus_all.jsonl", mbpp)
    rng = random.Random(43)
    idxs = sorted(rng.sample(range(len(mbpp)), 64))
    write_jsonl(EVAL_DIR / "mbpp_plus_64.jsonl", [mbpp[i] for i in idxs])


def build_xlam_tool_calling() -> list[dict]:
    ds = load_dataset("Salesforce/xlam-function-calling-60k", split="train")
    n = len(ds)
    # Last 1000 rows reserved strictly for eval; first n-1000 for train/calib
    eval_pool = [ds[i] for i in range(n - 1000, n)]
    single, multi = [], []
    for row in eval_pool:
        try:
            ans = json.loads(row["answers"])
            tools = json.loads(row["tools"])
            if not isinstance(ans, list) or not ans or not isinstance(tools, list):
                continue
        except Exception:
            continue
        item = {
            "id": row["id"],
            "query": row["query"],
            "tools": tools,
            "answers": ans,
            "n_calls": len(ans),
        }
        if len(ans) == 1:
            single.append(item)
        else:
            multi.append(item)
    rng = random.Random(44)
    rng.shuffle(single)
    rng.shuffle(multi)
    eval_rows = single[:40] + multi[:40]
    write_jsonl(EVAL_DIR / "xlam_tools_80.jsonl", eval_rows)

    # Also build formatted training/calib examples from the first 40,000 rows
    train_rows = []
    rng_t = random.Random(101)
    sample_idxs = rng_t.sample(range(0, n - 1000), 3000)
    for i in sample_idxs:
        row = ds[i]
        try:
            tools = json.loads(row["tools"])
            ans = json.loads(row["answers"])
        except Exception:
            continue
        sys_msg = (
            "You are a helpful tool-calling assistant. Given the available tools in JSON schema format, "
            "respond ONLY with a JSON array of tool calls [{\"name\": ..., \"arguments\": {...}}].\n\n"
            f"Available tools:\n{json.dumps(tools, ensure_ascii=False)}"
        )
        train_rows.append(
            {
                "source": "xlam",
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": row["query"]},
                    {"role": "assistant", "content": json.dumps(ans, ensure_ascii=False)},
                ],
            }
        )
    return train_rows


def build_toolace_train() -> list[dict]:
    ds = load_dataset("Team-ACE/ToolACE", split="train")
    rng = random.Random(102)
    idxs = rng.sample(range(len(ds)), min(2500, len(ds)))
    rows = []
    for i in idxs:
        item = ds[i]
        convs = item.get("conversations", [])
        sys_text = item.get("system", "")
        msgs = []
        if sys_text:
            msgs.append({"role": "system", "content": sys_text})
        role_map = {"user": "user", "assistant": "assistant", "tool": "user", "human": "user", "gpt": "assistant"}
        for turn in convs:
            r = role_map.get(turn.get("from", ""), None)
            v = turn.get("value", "")
            if r and v:
                msgs.append({"role": r, "content": v})
        if len(msgs) >= 2 and any(m["role"] == "assistant" for m in msgs):
            rows.append({"source": "toolace", "messages": msgs})
    return rows


def build_opencode_train() -> list[dict]:
    # Stream 4000 high-quality coding instruction-solution pairs
    ds = load_dataset("nvidia/OpenCodeInstruct", split="train", streaming=True)
    rows = []
    for i, item in enumerate(ds):
        if i >= 4500:
            break
        inp = item.get("input", "") or ""
        out = item.get("output", "") or ""
        if len(inp) < 20 or len(out) < 40 or len(inp) + len(out) > 12000:
            continue
        rows.append(
            {
                "source": "opencodeinstruct",
                "messages": [
                    {"role": "user", "content": inp},
                    {"role": "assistant", "content": out},
                ],
            }
        )
    return rows


def build_deepswe_local_diffs() -> tuple[list[dict], list[dict]]:
    base = Path.home() / "data" / "anyalignment" / "deep-swe-twins-v1" / "tasks"
    if not base.exists():
        return [], []
    tasks = sorted([p for p in base.iterdir() if p.is_dir()])
    train_rows, eval_rows = [], []
    # Hold out last 20 tasks strictly for PPL/KL eval; first ~93 for SWE-diff calib/train
    for idx, tdir in enumerate(tasks):
        instr_p = tdir / "instruction.md"
        patch_p = tdir / "solution" / "solution.patch"
        if not instr_p.exists() or not patch_p.exists():
            continue
        instr = instr_p.read_text(errors="replace")[:4500]
        patch = patch_p.read_text(errors="replace")[:4500]
        if len(instr) < 50 or len(patch) < 30:
            continue
        row = {
            "source": "deep_swe_twins",
            "task_id": tdir.name,
            "messages": [
                {
                    "role": "user",
                    "content": f"Solve the following software engineering issue and provide a unified diff patch.\n\n{instr}",
                },
                {"role": "assistant", "content": f"```diff\n{patch}\n```"},
            ],
        }
        if idx >= len(tasks) - 20:
            eval_rows.append(row)
        else:
            train_rows.append(row)
    return train_rows, eval_rows


def main() -> None:
    build_humaneval_mbpp()
    xlam_train = build_xlam_tool_calling()
    toolace_train = build_toolace_train()
    code_train = build_opencode_train()
    swe_train, swe_eval = build_deepswe_local_diffs()

    # Held-out PPL/KL evaluation set: 48 diverse coding + tool-calling + SWE diff sequences
    # Strictly disjoint from calib/train!
    rng_e = random.Random(999)
    xlam_eval_raw = [json.loads(l) for l in (EVAL_DIR / "xlam_tools_80.jsonl").read_text().splitlines()]
    xlam_kl_rows = []
    for r in xlam_eval_raw[:16]:
        sys_msg = (
            "You are a helpful tool-calling assistant. Respond with JSON tool calls.\n"
            f"Available tools:\n{json.dumps(r['tools'], ensure_ascii=False)}"
        )
        xlam_kl_rows.append(
            {
                "source": "xlam_eval",
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": r["query"]},
                    {"role": "assistant", "content": json.dumps(r["answers"], ensure_ascii=False)},
                ],
            }
        )
    he_all = [json.loads(l) for l in (EVAL_DIR / "humaneval_plus_all.jsonl").read_text().splitlines()]
    he_kl_rows = [
        {
            "source": "humaneval_eval",
            "messages": [
                {"role": "user", "content": f"Complete the following Python function:\n```python\n{r['prompt']}\n```"},
                {"role": "assistant", "content": f"```python\n{r['prompt']}{r['canonical_solution']}\n```"},
            ],
        }
        for r in he_all[:16]
    ]
    ppl_kl_eval = swe_eval[:16] + xlam_kl_rows + he_kl_rows
    write_jsonl(EVAL_DIR / "ppl_kl_eval_48.jsonl", ppl_kl_eval)

    # Split code_train / toolace_train / xlam_train / swe_train into:
    # 1. calib_160.jsonl (160 balanced coding + agentic + SWE sequences for REAP/layer/neuron diagnostics)
    # 2. train_mix.jsonl (all remaining ~8,000 sequences for distillation / annealing / healing!)
    rng = random.Random(2026)
    rng.shuffle(code_train)
    rng.shuffle(toolace_train)
    rng.shuffle(xlam_train)
    rng.shuffle(swe_train)

    calib = code_train[:60] + toolace_train[:40] + xlam_train[:40] + swe_train[:20]
    rng.shuffle(calib)
    write_jsonl(DATA_DIR / "calib_160.jsonl", calib)

    train_mix = code_train[60:] + toolace_train[40:] + xlam_train[40:] + swe_train[20:]
    rng.shuffle(train_mix)
    write_jsonl(DATA_DIR / "train_mix.jsonl", train_mix)


if __name__ == "__main__":
    main()
