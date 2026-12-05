#!/usr/bin/env python3
"""Vanilla llama-server baseline runner (NO erisinky, NO .ikv) for polyglot SWE-bench tasks.
Uses the EXACT same prompt, 7 tools (list_files, read_file, search_files, edit_file,
write_file, delete_file, run_command), Docker-exec bridge, and official pristine verifiers
as run_swebench_ikv.py so Vanilla Q8_0 is compared 100% apples-to-apples against
erisinky Stock Q4_K_M and Champion Q2_K (Base & .ikv)."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_swebench_ikv as base

LLAMA_SERVER_BIN = "/opt/homebrew/bin/llama-server"

# Exact 7-tool parity with inkling-ikv-bench build_tool_declare_json() (minus .ikv wording)
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "delete_file",
            "description": "Delete a file from disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to delete"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace exact text in an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to edit"},
                    "old_str": {"type": "string", "description": "Exact unique substring to replace"},
                    "new_str": {"type": "string", "description": "Replacement text"},
                    "replace_all": {"type": "boolean", "description": "Replace all matches instead of requiring a single match"},
                },
                "required": ["new_str", "old_str", "path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files and subdirectories in a directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path relative to workspace (default '.')"},
                    "max_depth": {"type": "integer", "description": "Maximum recursion depth (default 6)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file (optionally a 1-based inclusive line range).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to read"},
                    "start_line": {"type": "integer", "description": "Optional 1-based inclusive start line"},
                    "end_line": {"type": "integer", "description": "Optional 1-based inclusive end line"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search files for a text pattern (supports '|' alternation like 'foo|bar').",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Substring or '|'-separated alternation pattern to find"},
                    "path": {"type": "string", "description": "Directory or file path to search (default '.')"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file with the given content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to write"},
                    "content": {"type": "string", "description": "Full file content to write"},
                },
                "required": ["content", "path"],
            },
        },
    },
]

SKIP_DIRS = {".git", "target", "node_modules", ".shadow-ikv", "__pycache__", ".venv", "vendor"}


def safe_resolve(workdir: Path, rel: str) -> Path | None:
    if not rel:
        rel = "."
    # Handle /testbed/... (including /testbed//...) if the model uses absolute container paths
    if rel.startswith("/testbed/"):
        rel = rel[len("/testbed/"):].lstrip("/") or "."
    elif rel == "/testbed":
        rel = "."
    p = (workdir / rel).resolve()
    try:
        p.relative_to(workdir.resolve())
        return p
    except ValueError:
        return None


def exec_tool(workdir: Path, cname: str, exec_prefix: str, name: str, args: dict) -> str:
    if name == "list_files":
        rel = args.get("path") or "."
        max_depth = int(args.get("max_depth") or 6)
        target = safe_resolve(workdir, rel)
        if not target or not target.exists():
            return f"Error: path does not exist: {rel}"
        if target.is_file():
            return str(target.relative_to(workdir.resolve()))
        out = []
        base_depth = len(target.parts)
        for dp, dnames, fnames in os.walk(target):
            cur = Path(dp)
            depth = len(cur.parts) - base_depth
            dnames[:] = sorted(d for d in dnames if d not in SKIP_DIRS)
            if depth >= max_depth:
                dnames[:] = []
            for d in dnames:
                out.append(str((cur / d).relative_to(workdir.resolve())) + "/")
                if len(out) >= 250:
                    return "\n".join(out) + "\n... (truncated at 250 entries)"
            for f in sorted(fnames):
                out.append(str((cur / f).relative_to(workdir.resolve())))
                if len(out) >= 250:
                    return "\n".join(out) + "\n... (truncated at 250 entries)"
        return "\n".join(out) or "(empty directory)"

    if name == "search_files":
        pat = args.get("pattern", "")
        rel = args.get("path") or "."
        target = safe_resolve(workdir, rel)
        if not target or not target.exists():
            return f"Error: path not found: {rel}"
        res = subprocess.run(
            [
                "grep", "-rnE",
                "--exclude-dir=.git", "--exclude-dir=target", "--exclude-dir=vendor",
                "--exclude-dir=__pycache__", "--exclude-dir=node_modules",
                pat, str(target),
            ],
            text=True, errors="replace", capture_output=True, timeout=30,
        )
        out = res.stdout.replace(str(workdir.resolve()) + "/", "")
        lines = out.splitlines()
        if len(lines) > 80:
            out = "\n".join(lines[:80]) + f"\n... ({len(lines) - 80} more matches truncated)"
        return out or "(no matches)"

    if name == "read_file":
        rel = args.get("path", "")
        target = safe_resolve(workdir, rel)
        if not target or not target.is_file():
            return f"Error: file not found: {rel}"
        txt = target.read_text(errors="replace")
        lines = txt.splitlines()
        s = max(1, int(args.get("start_line") or 1))
        e = min(len(lines), int(args.get("end_line") or len(lines)))
        body = "\n".join(f"{i}: {lines[i-1]}" for i in range(s, e + 1))
        cap = 512 * 1024 if (args.get("start_line") is None and args.get("end_line") is None) else 64 * 1024
        if len(body) > cap:
            body = body[:cap] + "\n... [truncated]"
        return body

    if name == "edit_file":
        rel = args.get("path", "")
        old = args.get("old_str") if "old_str" in args else args.get("old_text", "")
        new = args.get("new_str") if "new_str" in args else args.get("new_text", "")
        replace_all = bool(args.get("replace_all", False))
        target = safe_resolve(workdir, rel)
        if not target or not target.is_file():
            return f"Error: file not found: {rel}"
        if not old:
            return "Error: old_str must not be empty"
        src = target.read_text(errors="replace")
        cnt = src.count(old)
        if cnt == 0:
            return f"Error: old_str not found in {rel}"
        if cnt > 1 and not replace_all:
            return f"Error: old_str matched {cnt} times in {rel}; provide more surrounding context or set replace_all=true"
        updated = src.replace(old, new) if replace_all else src.replace(old, new, 1)
        target.write_text(updated)
        return f"OK: edited {rel} ({cnt if replace_all else 1} replacement(s))"

    if name == "write_file":
        rel = args.get("path", "")
        content = args.get("content", "")
        target = safe_resolve(workdir, rel)
        if not target:
            return f"Error: invalid path: {rel}"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        return f"OK: wrote {rel} ({len(content)} bytes)"

    if name == "delete_file":
        rel = args.get("path", "")
        target = safe_resolve(workdir, rel)
        if not target or not target.is_file():
            return f"Error: file not found: {rel}"
        target.unlink()
        return f"OK: deleted {rel}"

    if name in ("run_command", "run_shell"):
        cmd_s = args.get("command", "")
        full_cmd = f"{exec_prefix}{cmd_s}" if exec_prefix else cmd_s
        try:
            res = subprocess.run(
                base.docker_cmd("exec", "-w", "/testbed", cname, "/bin/bash", "-c", full_cmd),
                text=True, errors="replace", capture_output=True, timeout=240,
            )
            out = (res.stdout + ("\n" + res.stderr if res.stderr else "")).strip()
            if len(out) > 16_384:
                out = out[:8_192] + "\n... [middle truncated] ...\n" + out[-8_192:]
            return f"[exit {res.returncode}]\n{out}"
        except subprocess.TimeoutExpired:
            return "[timeout after 240s]"
        except Exception as exc:
            return f"[tool error: {exc}]"

    return f"Error: unknown tool {name}"


def chat_complete(port: int, messages: list, max_tokens: int = 8192, http_timeout: float = 600.0) -> dict:
    payload = json.dumps({
        "model": "inkling2",
        "messages": messages,
        "tools": TOOLS_SCHEMA,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "min_p": 0.0,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=http_timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_task(task: dict, model_tag: str, port: int, effort: float, max_tokens: int, timeout_secs: int, max_turns: int, run_dir: Path) -> dict:
    iid = task["instance_id"]
    repo = task["repo"]
    image = base.swebench_image_for(task)
    base.ensure_image(image)

    out_dir = run_dir / iid
    out_dir.mkdir(parents=True, exist_ok=True)
    workdir = base.WORK_ROOT / f"llama_{run_dir.name}_{iid}"
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.parent.mkdir(parents=True, exist_ok=True)

    create_res = base.run_cmd(base.docker_cmd("create", *base.platform_args_for(image), image))
    if create_res.returncode != 0 or not create_res.stdout.strip():
        raise RuntimeError(f"docker create failed: {create_res.stderr}")
    cid_tmp = create_res.stdout.strip()
    cp_res = base.run_cmd(base.docker_cmd("cp", f"{cid_tmp}:/testbed", str(workdir)))
    base.run_cmd(base.docker_cmd("rm", "-f", cid_tmp))
    if cp_res.returncode != 0:
        raise RuntimeError(f"docker cp failed: {cp_res.stderr}")

    cname = f"llama_swe_{run_dir.name}_{iid.replace('__', '_')}".lower()
    base.run_cmd(base.docker_cmd("rm", "-f", cname))
    start_res = base.run_cmd(
        base.docker_cmd(
            "run", "-d", "--name", cname,
            *base.platform_args_for(image),
            "-v", f"{workdir}:/testbed", "-w", "/testbed",
            image, "sleep", "infinity",
        )
    )
    if start_res.returncode != 0:
        raise RuntimeError(f"failed to start container {cname}: {start_res.stderr}")

    test_hint = base.REPO_TEST_HINTS.get(repo, "Run the repository's relevant unit tests to verify your fix.")
    prompt_text = (
        f"You are solving a real bug in the `{repo}` repository (checked out at `/testbed` in your workspace).\n\n"
        f"## Issue Description\n\n{task['problem_statement']}\n\n"
        f"## Instructions\n"
        f"1. Investigate the codebase using `search_files`, `read_file`, and `run_command` to locate the root cause.\n"
        f"2. Implement a clean, minimal fix directly in the repository files using `edit_file`.\n"
        f"3. {test_hint}\n"
        f"4. Do NOT leave temporary scratch files in the repository. When done, give a brief summary of your fix.\n"
    )
    exec_prefix = base.REPO_EXEC_PREFIX.get(repo, "")
    system_prompt = (
        f"You are Inkling, a precise local software engineering agent operating in workspace `{workdir.name}`.\n"
        "Rules:\n"
        "- Use the declared tools to inspect, create, edit, and test files in the workspace.\n"
        "- Use exact, unique `old_str` context in `edit_file`.\n"
        "- Always wait for tool results before making claims about file contents or command output.\n"
        "- When finished, reply concisely to the user."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt_text},
    ]

    print(f"\n[run-llama] {model_tag} | {iid} (effort={effort})", flush=True)
    t0 = time.monotonic()
    tool_turns = 0
    total_gen = 0
    max_prompt = 0
    last_ct = 0
    sum_prompt = 0
    timed_out = False
    hit_turn_limit = False
    log_lines = []

    try:
        while True:
            elapsed = time.monotonic() - t0
            if elapsed >= timeout_secs:
                timed_out = True
                break
            if tool_turns >= max_turns:
                hit_turn_limit = True
                break
            rem_http = max(30.0, min(1200.0, timeout_secs - elapsed + 15.0))
            resp = chat_complete(port, messages, max_tokens=max_tokens, http_timeout=rem_http)
            usage = resp.get("usage") or {}
            pt = usage.get("prompt_tokens", 0)
            ct = usage.get("completion_tokens", 0)
            max_prompt = max(max_prompt, pt)
            last_ct = ct
            sum_prompt += pt
            total_gen += ct
            msg = resp["choices"][0]["message"]
            asst_entry = {"role": "assistant", "content": msg.get("content") or ""}
            if msg.get("reasoning_content"):
                asst_entry["reasoning_content"] = msg["reasoning_content"]
            tcs = msg.get("tool_calls") or []
            if tcs:
                asst_entry["tool_calls"] = tcs
            messages.append(asst_entry)
            log_lines.append(f"--- TURN {tool_turns+1} pt={pt} ct={ct} tc={len(tcs)} ---")
            if msg.get("content"):
                log_lines.append(msg["content"][:500])
            if not tcs:
                break
            tool_turns += 1
            for tc in tcs:
                fn = tc["function"]["name"]
                raw_args = tc["function"].get("arguments") or "{}"
                parse_err = None
                try:
                    fargs = json.loads(raw_args)
                    if not isinstance(fargs, dict):
                        parse_err = f"Error: tool arguments for {fn} must be a JSON object"
                        fargs = {}
                except Exception as exc:
                    parse_err = f"Error: malformed JSON arguments for {fn}: {exc}"
                    fargs = {}
                log_lines.append(f"  TOOL {fn}({json.dumps(fargs)[:180]})")
                if parse_err:
                    obs = parse_err
                else:
                    try:
                        obs = exec_tool(workdir, cname, exec_prefix, fn, fargs)
                    except Exception as exc:
                        obs = f"Error executing {fn}: {exc}"
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", f"call_{tool_turns}"),
                    "name": fn,
                    "content": obs,
                })
    except Exception as e:
        log_lines.append(f"ERROR: {e}")
        if time.monotonic() - t0 >= timeout_secs:
            timed_out = True
    finally:
        base.run_cmd(base.docker_cmd("rm", "-f", cname))

    wall_total = time.monotonic() - t0
    (out_dir / "agent.log").write_text("\n".join(log_lines))
    try:
        diff_res = base.run_cmd(["git", "-C", str(workdir), "-c", "core.fileMode=false", "diff", "HEAD"])
        patch_text = diff_res.stdout
        (out_dir / "model.patch").write_text(patch_text)
        verdict = base.verify_patch_official(task, image, patch_text, out_dir)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    # max_prompt already includes all prior turns' preserved reasoning_content & responses
    final_ctx_tok = max_prompt + last_ct
    result = {
        "instance_id": iid,
        "repo": repo,
        "difficulty": task.get("difficulty"),
        "model_key": model_tag,
        "mode": "llama_vanilla",
        "effort": effort,
        "wall_total_secs": round(wall_total, 2),
        "patch_bytes": len(patch_text.encode("utf-8")),
        "metrics": {
            "wall_secs": round(wall_total, 2),
            "tool_turns": tool_turns,
            "naive_tok": final_ctx_tok,
            "prefilled_tok": final_ctx_tok,
            "sum_prompt_tok": sum_prompt,
            "mounted_ikv_tok": 0,
            "generated_tok": total_gen,
            "skipped_pct": 0.0,
            "stitch_ms": 0.0,
            "timed_out": timed_out,
            "hit_turn_limit": hit_turn_limit,
        },
        "verdict": verdict,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    status_str = "RESOLVED" if verdict["resolved"] else f"FAIL ({verdict['f2p_passed']}/{verdict['f2p_total']} F2P, {verdict['reason']})"
    print(f"[done-llama] {model_tag} | {iid} => {status_str} | wall={wall_total:.1f}s | turns={tool_turns} | patch={result['patch_bytes']}B", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(base.RESULTS_ROOT / "polyglot_systems_12.json"))
    ap.add_argument("--model-path", required=True, help="Path to GGUF (e.g. Inkling-2-Mini-Q8_0.gguf)")
    ap.add_argument("--model-tag", default="vanilla_q8_0")
    ap.add_argument("--port", type=int, default=18082)
    ap.add_argument("--effort", type=float, default=0.9)
    ap.add_argument("--max-tokens", type=int, default=24576)
    ap.add_argument("--reasoning-budget", type=int, default=-1)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--max-turns", type=int, default=200)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--run-name", default="")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    all_tasks = json.loads(Path(args.dataset).read_text())
    if args.tasks:
        wanted = [t.strip() for t in args.tasks.split(",") if t.strip()]
        by_id = {t["instance_id"]: t for t in all_tasks}
        tasks = [by_id[i] for i in wanted]
    else:
        tasks = all_tasks[: args.limit]

    run_tag = args.run_name or f"polyglot_{args.model_tag}_llama_e{int(round(args.effort*10))}"
    run_dir = base.RESULTS_ROOT / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)

    # Check if all tasks are already completed before even starting llama-server
    pending = [
        t for t in tasks
        if args.no_resume or not (run_dir / t["instance_id"] / "result.json").exists()
    ]
    if not pending:
        results = [json.loads((run_dir / t["instance_id"] / "result.json").read_text()) for t in tasks]
        (run_dir / "summary.json").write_text(json.dumps(results, indent=2))
        n_res = sum(1 for r in results if r["verdict"]["resolved"])
        print(f"[resume] all {len(results)} tasks already done: {n_res}/{len(results)} RESOLVED", flush=True)
        return

    # Start dedicated single-slot llama-server (append log so resumes keep prior timings)
    srv_log = open(run_dir / "llama_server.log", "a")
    srv = subprocess.Popen(
        [
            LLAMA_SERVER_BIN,
            "-m", args.model_path,
            "-ngl", "99", "-c", str(args.ctx), "-np", "1", "-fa", "on", "--jinja",
            "--chat-template-kwargs", json.dumps({"reasoning_effort": args.effort}),
            "--reasoning-budget", str(args.reasoning_budget),
            "--host", "127.0.0.1", "--port", str(args.port), "--alias", "inkling2",
            "--temp", "1.0", "--top-p", "0.95", "--top-k", "64", "--min-p", "0.0", "--seed", "42",
        ],
        stdout=srv_log,
        stderr=subprocess.STDOUT,
    )
    try:
        # Wait for health
        for _ in range(180):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(1)
        else:
            raise RuntimeError("llama-server failed to start cleanly")

        results = []
        for task in tasks:
            res_file = run_dir / task["instance_id"] / "result.json"
            if not args.no_resume and res_file.exists():
                prev = json.loads(res_file.read_text())
                print(f"[resume-llama] skipping completed {task['instance_id']} (resolved={prev.get('verdict', {}).get('resolved')})", flush=True)
                results.append(prev)
                continue
            results.append(run_task(task, args.model_tag, args.port, args.effort, args.max_tokens, args.timeout, args.max_turns, run_dir))
        # Merge all completed result.json files in run_dir (never truncate on partial --tasks!)
        order_idx = {t["instance_id"]: idx for idx, t in enumerate(all_tasks)}
        all_saved = [json.loads(rp.read_text()) for rp in sorted(run_dir.glob("*/result.json"))]
        all_saved.sort(key=lambda r: order_idx.get(r["instance_id"], 999999))
        (run_dir / "summary.json").write_text(json.dumps(all_saved, indent=2))
        n_res = sum(1 for r in results if r["verdict"]["resolved"])
        print(f"\n=== SUMMARY {run_tag}: {n_res}/{len(results)} RESOLVED [run_dir total: {sum(1 for r in all_saved if r['verdict']['resolved'])}/{len(all_saved)}] ===", flush=True)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()
        srv_log.close()


if __name__ == "__main__":
    main()
