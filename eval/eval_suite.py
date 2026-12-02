#!/usr/bin/env python3
"""Unified deterministic coding + agentic + systems evaluation harness for Inkling 2 Mini variants.

Evaluates any GGUF via `llama-server` (OpenAI-compatible API, native chat template + tool calling)
or via an external OpenAI-compatible server, measuring:
  1. HumanEval+ pass@1 (execution-verified against full EvalPlus test suite)
  2. MBPP+ pass@1 (execution-verified against full EvalPlus test suite)
  3. xLAM Tool-Calling accuracy (single + multi/parallel calls, exact name & normalized args match)
  4. 12-Task Multi-Turn Coding Agent Bench (sandboxed tool loop + unit test verification)
  5. Systems metrics: GGUF file size, llama-bench pp512 & tg64 tok/s, peak process RSS (GiB)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_bench

ROOT = Path(os.environ.get("INKLING_EVAL_ROOT", str(Path(__file__).resolve().parent.parent)))
BENCH_DIR = ROOT / "eval" / "benchmarks"
RESULTS_DIR = Path(os.environ.get("INKLING_RESULTS_DIR", str(ROOT / "results" / "evals")))
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LLAMA_SERVER_BIN = os.environ.get("LLAMA_SERVER_BIN", "llama-server")
LLAMA_BENCH_BIN = os.environ.get("LLAMA_BENCH_BIN", "llama-bench")


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_post_json(url: str, payload: dict, timeout: int = 180) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_server_ready(base_url: str, timeout: int = 180) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"Server at {base_url} did not become ready within {timeout}s")


def get_rss_gib(pid: int) -> float:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return round(int(out) / (1024 * 1024), 3)
    except Exception:
        return 0.0


def extract_python_code(text: str, entry_point: str | None = None) -> str:
    # Strip any thinking blocks if present
    text = re.sub(r"<think>[\s\S]*?</think>", "", text)
    blocks = re.findall(r"```(?:python|py)?\s*\n([\s\S]*?)```", text)
    if blocks:
        if entry_point:
            for b in reversed(blocks):
                if f"def {entry_point}" in b:
                    return b
        return blocks[-1]
    return text


def run_python_code_check(script: str, timeout: int = 8) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(script)
        tmp_path = f.name
    try:
        proc = subprocess.run(
            ["python3", tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        ok = proc.returncode == 0
        err = "" if ok else (proc.stderr[-300:] or proc.stdout[-300:])
        return ok, err
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    except Exception as e:
        return False, str(e)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def chat_completion(
    base_url: str,
    messages: list[dict],
    tools: list[dict] | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    reasoning_effort: str = "low",
) -> dict:
    payload: dict = {
        "model": "local",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
        "reasoning_effort": reasoning_effort,
    }
    if tools is not None:
        payload["tools"] = tools
    res = http_post_json(f"{base_url}/v1/chat/completions", payload, timeout=480)
    choice = res["choices"][0]["message"]
    return {
        "content": choice.get("content") or "",
        "reasoning_content": choice.get("reasoning_content") or "",
        "tool_calls": choice.get("tool_calls") or [],
        "usage": res.get("usage") or {},
    }


def eval_humaneval(
    base_url: str,
    limit: int = 64,
    effort: str = "low",
    workers: int = 4,
) -> dict:
    path = BENCH_DIR / ("humaneval_plus_64.jsonl" if limit <= 64 else "humaneval_plus_all.jsonl")
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()][:limit]

    def run_one(row: dict) -> dict:
        prompt = (
            "Complete the following Python function. Output ONLY the complete valid Python code "
            "(including imports and the function signature) inside a single ```python code block.\n\n"
            f"```python\n{row['prompt']}\n```"
        )
        t0 = time.time()
        try:
            resp = chat_completion(
                base_url,
                [{"role": "user", "content": prompt}],
                max_tokens=2048,
                temperature=0.0,
                reasoning_effort=effort,
            )
            code = extract_python_code(resp["content"], row["entry_point"])
            # If the model only emitted the function body without def, prepend prompt
            if f"def {row['entry_point']}" not in code:
                full_code = row["prompt"] + "\n" + code
            else:
                # Preserve any helper imports/defs from prompt if missing
                full_code = row["prompt"] + "\n" + code
            script = f"{full_code}\n\n{row['test']}\n\ncheck({row['entry_point']})\n"
            passed, err = run_python_code_check(script, timeout=8)
            return {
                "task_id": row["task_id"],
                "passed": passed,
                "err": err,
                "toks": resp["usage"].get("completion_tokens", 0),
                "s": round(time.time() - t0, 2),
            }
        except Exception as e:
            return {"task_id": row["task_id"], "passed": False, "err": str(e)[:200], "toks": 0, "s": 0.0}

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(run_one, rows))
    n_pass = sum(1 for r in results if r["passed"])
    return {
        "n": len(results),
        "passed": n_pass,
        "pass_at_1": round(n_pass / max(len(results), 1), 4),
        "avg_toks": round(sum(r["toks"] for r in results) / max(len(results), 1), 1),
        "elapsed_s": round(time.time() - t0, 1),
        "details": results,
    }


def eval_mbpp(
    base_url: str,
    limit: int = 48,
    effort: str = "low",
    workers: int = 4,
) -> dict:
    path = BENCH_DIR / ("mbpp_plus_64.jsonl" if limit <= 64 else "mbpp_plus_all.jsonl")
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()][:limit]

    def run_one(row: dict) -> dict:
        sample_tests = "\n".join(row.get("test_list", [])[:2])
        prompt = (
            f"Write a Python function to solve the following task. Your solution must pass these example assertions:\n"
            f"{sample_tests}\n\nTask:\n{row['prompt']}\n\n"
            "Output ONLY the Python code inside a single ```python code block."
        )
        t0 = time.time()
        try:
            resp = chat_completion(
                base_url,
                [{"role": "user", "content": prompt}],
                max_tokens=2048,
                temperature=0.0,
                reasoning_effort=effort,
            )
            code = extract_python_code(resp["content"])
            imports = "\n".join(row.get("test_imports", []))
            script = f"{imports}\n{code}\n\n{row['test']}\n"
            passed, err = run_python_code_check(script, timeout=8)
            return {
                "task_id": row["task_id"],
                "passed": passed,
                "err": err,
                "toks": resp["usage"].get("completion_tokens", 0),
                "s": round(time.time() - t0, 2),
            }
        except Exception as e:
            return {"task_id": row["task_id"], "passed": False, "err": str(e)[:200], "toks": 0, "s": 0.0}

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(run_one, rows))
    n_pass = sum(1 for r in results if r["passed"])
    return {
        "n": len(results),
        "passed": n_pass,
        "pass_at_1": round(n_pass / max(len(results), 1), 4),
        "avg_toks": round(sum(r["toks"] for r in results) / max(len(results), 1), 1),
        "elapsed_s": round(time.time() - t0, 1),
        "details": results,
    }


def _norm_val(v):
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str):
        s = v.strip()
        try:
            if s.isdigit():
                return int(s)
        except Exception:
            pass
        return s.lower()
    if isinstance(v, dict):
        return {k: _norm_val(val) for k, val in sorted(v.items())}
    if isinstance(v, list):
        return [_norm_val(x) for x in v]
    return v


def _canonical_call(c: dict) -> tuple[str, str]:
    name = str(c.get("name", "")).strip()
    args = c.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            pass
    return name, json.dumps(_norm_val(args), sort_keys=True)


def eval_xlam_tools(
    base_url: str,
    limit: int = 60,
    effort: str = "low",
    workers: int = 4,
) -> dict:
    rows = [json.loads(l) for l in (BENCH_DIR / "xlam_tools_80.jsonl").read_text(encoding="utf-8").splitlines()][:limit]

    def run_one(row: dict) -> dict:
        sys_msg = (
            "You are a precise tool-calling assistant. Given the available tools in JSON format, "
            "respond ONLY with a valid JSON array of tool calls: "
            '[{"name": "<tool_name>", "arguments": {<args>}}]. No prose.'
        )
        user_msg = f"Available tools:\n{json.dumps(row['tools'], ensure_ascii=False)}\n\nUser query:\n{row['query']}"
        try:
            resp = chat_completion(
                base_url,
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                max_tokens=1536,
                temperature=0.0,
                reasoning_effort=effort,
            )
            txt = re.sub(r"<think>[\s\S]*?</think>", "", resp["content"]).strip()
            blocks = re.findall(r"```(?:json)?\s*([\s\S]*?)```", txt)
            raw = blocks[-1].strip() if blocks else txt
            # Find outermost JSON array
            s_idx = raw.find("[")
            e_idx = raw.rfind("]")
            if s_idx != -1 and e_idx != -1 and e_idx > s_idx:
                raw = raw[s_idx : e_idx + 1]
            pred = json.loads(raw)
            if isinstance(pred, dict):
                pred = [pred]
            if not isinstance(pred, list):
                return {"id": row["id"], "exact": False, "name_match": False, "json_ok": False, "n_calls": row["n_calls"]}
            gold_set = sorted(_canonical_call(c) for c in row["answers"])
            pred_set = sorted(_canonical_call(c) for c in pred if isinstance(c, dict))
            exact = pred_set == gold_set
            name_match = sorted(x[0] for x in pred_set) == sorted(x[0] for x in gold_set)
            return {"id": row["id"], "exact": exact, "name_match": name_match, "json_ok": True, "n_calls": row["n_calls"]}
        except Exception:
            return {"id": row["id"], "exact": False, "name_match": False, "json_ok": False, "n_calls": row["n_calls"]}

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(run_one, rows))
    n = max(len(results), 1)
    return {
        "n": len(results),
        "exact_acc": round(sum(1 for r in results if r["exact"]) / n, 4),
        "name_acc": round(sum(1 for r in results if r["name_match"]) / n, 4),
        "json_valid": round(sum(1 for r in results if r["json_ok"]) / n, 4),
        "elapsed_s": round(time.time() - t0, 1),
    }


def eval_agent_bench(
    base_url: str,
    effort: str = "low",
    workers: int = 3,
) -> dict:
    tasks = agent_bench.get_agent_tasks()

    def chat_fn(messages: list[dict], tools: list[dict]) -> dict:
        return chat_completion(
            base_url,
            messages,
            tools=tools,
            max_tokens=2560,
            temperature=0.0,
            reasoning_effort=effort,
        )

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(lambda t: agent_bench.run_agent_task(t, chat_fn), tasks))
    n_pass = sum(1 for r in results if r["passed"])
    return {
        "n": len(results),
        "passed": n_pass,
        "pass_rate": round(n_pass / max(len(results), 1), 4),
        "avg_turns": round(sum(r["turns"] for r in results) / max(len(results), 1), 2),
        "tool_errors": sum(r["tool_errors"] for r in results),
        "elapsed_s": round(time.time() - t0, 1),
        "details": results,
    }


def run_llama_bench(model_path: str) -> dict:
    try:
        r = subprocess.run(
            [LLAMA_BENCH_BIN, "-m", model_path, "-p", "512", "-n", "64", "-r", "1", "-ngl", "99", "-o", "json"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if r.returncode == 0 and r.stdout.strip():
            data = json.loads(r.stdout)
            out = {}
            for row in data:
                if row.get("n_prompt", 0) > 0:
                    out["pp512_tps"] = round(row.get("avg_ts", 0.0), 2)
                elif row.get("n_gen", 0) > 0:
                    out["tg64_tps"] = round(row.get("avg_ts", 0.0), 2)
                out["model_size_gib"] = round(row.get("model_size", 0) / (1 << 30), 3)
            return out
    except Exception as e:
        return {"error": str(e)}
    return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="Short label for this model/variant")
    ap.add_argument("--model", required=True, help="Path to GGUF file")
    ap.add_argument("--effort", default="low", help="Inkling reasoning effort (minimal|low|medium|high)")
    ap.add_argument("--he-limit", type=int, default=64)
    ap.add_argument("--mbpp-limit", type=int, default=48)
    ap.add_argument("--xlam-limit", type=int, default=60)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--skip-agent", action="store_true")
    ap.add_argument("--skip-bench", action="store_true")
    ap.add_argument("--override-kv", action="append", default=[], help="Forwarded --override-kv K=TYPE:VAL to llama-server")
    ap.add_argument("--chat-template-file", default="", help="Optional --chat-template-file PATH for llama-server")
    args = ap.parse_args()

    model_path = str(Path(args.model).resolve())
    file_gib = round(os.path.getsize(model_path) / (1 << 30), 3)
    print(f"=== Evaluating {args.name} ({file_gib} GiB) effort={args.effort} override_kv={args.override_kv} ===", flush=True)

    bench = {} if args.skip_bench else run_llama_bench(model_path)
    print(f"[bench] {bench}", flush=True)

    port = find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    srv_cmd = [
        LLAMA_SERVER_BIN,
        "-m", model_path,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", "99",
        "-c", str(16384 * args.parallel),
        "-np", str(args.parallel),
        "--jinja",
        "--reasoning-effort", args.effort,
        "--no-webui",
    ]
    for kv in args.override_kv:
        srv_cmd.extend(["--override-kv", kv])
    if args.chat_template_file:
        srv_cmd.extend(["--chat-template-file", str(Path(args.chat_template_file).resolve())])
    log_path = RESULTS_DIR / f"{args.name}.server.log"
    with log_path.open("w") as logf:
        proc = subprocess.Popen(srv_cmd, stdout=logf, stderr=subprocess.STDOUT)
    try:
        wait_server_ready(base_url, timeout=180)
        rss_idle = get_rss_gib(proc.pid)
        print(f"[server] ready on :{port} | RSS={rss_idle} GiB", flush=True)

        he = eval_humaneval(base_url, limit=args.he_limit, effort=args.effort, workers=args.parallel)
        print(f"[HumanEval+] {he['passed']}/{he['n']} ({he['pass_at_1']*100:.1f}%) in {he['elapsed_s']}s", flush=True)

        mbpp = eval_mbpp(base_url, limit=args.mbpp_limit, effort=args.effort, workers=args.parallel)
        print(f"[MBPP+]      {mbpp['passed']}/{mbpp['n']} ({mbpp['pass_at_1']*100:.1f}%) in {mbpp['elapsed_s']}s", flush=True)

        xlam = eval_xlam_tools(base_url, limit=args.xlam_limit, effort=args.effort, workers=args.parallel)
        print(
            f"[xLAM-Tools] exact={xlam['exact_acc']*100:.1f}% name={xlam['name_acc']*100:.1f}% "
            f"json={xlam['json_valid']*100:.1f}% in {xlam['elapsed_s']}s",
            flush=True,
        )

        agent = (
            {"skipped": True}
            if args.skip_agent
            else eval_agent_bench(base_url, effort=args.effort, workers=min(12, args.parallel))
        )
        if not args.skip_agent:
            print(
                f"[AgentBench] {agent['passed']}/{agent['n']} ({agent['pass_rate']*100:.1f}%) "
                f"avg_turns={agent['avg_turns']} tool_errs={agent['tool_errors']} in {agent['elapsed_s']}s",
                flush=True,
            )

        rss_peak = get_rss_gib(proc.pid)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    composite_parts = [he["pass_at_1"], mbpp["pass_at_1"], xlam["exact_acc"]]
    if not args.skip_agent:
        composite_parts.append(agent["pass_rate"])
    summary = {
        "name": args.name,
        "model_path": model_path,
        "file_gib": file_gib,
        "effort": args.effort,
        "rss_idle_gib": rss_idle,
        "rss_peak_gib": rss_peak,
        "llama_bench": bench,
        "humaneval_plus": {k: v for k, v in he.items() if k != "details"},
        "mbpp_plus": {k: v for k, v in mbpp.items() if k != "details"},
        "xlam_tools": xlam,
        "agent_bench": {k: v for k, v in agent.items() if k != "details"},
        "composite_avg": round(sum(composite_parts) / len(composite_parts), 4),
        "details": {
            "humaneval_plus": he.get("details", []),
            "mbpp_plus": mbpp.get("details", []),
            "agent_bench": agent.get("details", []),
        },
    }
    out_path = RESULTS_DIR / f"{args.name}.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== SAVED {out_path} | COMPOSITE={summary['composite_avg']*100:.2f}% ===", flush=True)


if __name__ == "__main__":
    main()
