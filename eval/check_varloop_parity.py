#!/usr/bin/env python3
"""Stage 0 Gate verification for TML-d24-varloop-research GGUFs:
1. 2-turn native tool-call roundtrip through llama-server (with pinned rev 422ff4f chat template).
2. Same-GGUF greedy parity between erisinky-compress (--loops N) and llama-server (--override-kv inkling2_loop.loop.count=int:N)
   across p = 1..5 (validating 5-pass 72-visit sel_log and KV/conv sizing!).
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

BIN = "/Users/jake/src/open_src/erisinky-compress/target/release/inkling"
TEMPLATE = "/Users/jake/src/open_src/inkling-compress/docs/varloop_chat_template.jinja"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(url: str, payload: dict, timeout: int = 120) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_ready(base: str, timeout: int = 120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"server {base} timed out")


def test_two_turn_tool(base: str) -> dict:
    tools = [
        {"type": "function", "function": {"name": "read_file", "description": "Read a file from disk", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
        {"type": "function", "function": {"name": "write_file", "description": "Write content to a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    ]
    msgs = [
        {"role": "system", "content": "You are a coding assistant. Use tools to inspect and edit files."},
        {"role": "user", "content": "Read `bug.py`, then fix the bug in `bug.py` using `write_file`."},
    ]
    r1 = post(f"{base}/v1/chat/completions", {"model": "m", "messages": msgs, "tools": tools, "temperature": 0.0, "max_tokens": 512, "reasoning_effort": "low"})
    m1 = r1["choices"][0]["message"]
    tc1 = m1.get("tool_calls") or []
    if not tc1:
        return {"ok": False, "stage": "turn1_no_tool_call", "msg1": m1}
    call1 = tc1[0]
    fn1 = call1["function"]
    args1 = json.loads(fn1["arguments"]) if isinstance(fn1["arguments"], str) else fn1["arguments"]
    msgs.append({"role": "assistant", "content": m1.get("content") or "", "tool_calls": tc1})
    msgs.append({"role": "tool", "tool_call_id": call1["id"], "name": fn1["name"], "content": "def add(a, b):\n    return a - b\n"})
    r2 = post(f"{base}/v1/chat/completions", {"model": "m", "messages": msgs, "tools": tools, "temperature": 0.0, "max_tokens": 512, "reasoning_effort": "low"})
    m2 = r2["choices"][0]["message"]
    tc2 = m2.get("tool_calls") or []
    if not tc2:
        return {"ok": False, "stage": "turn2_no_tool_call", "turn1_fn": fn1["name"], "msg2": m2}
    call2 = tc2[0]
    fn2 = call2["function"]
    args2 = json.loads(fn2["arguments"]) if isinstance(fn2["arguments"], str) else fn2["arguments"]
    return {
        "ok": fn1["name"] == "read_file" and fn2["name"] == "write_file" and "a + b" in str(args2.get("content", "")),
        "turn1": {"name": fn1["name"], "args": args1},
        "turn2": {"name": fn2["name"], "args": args2},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--loops", default="1,2,3,4,5")
    ap.add_argument("--n", type=int, default=64)
    args = ap.parse_args()

    prompt = "Write a concise Python function `is_prime(n)` and explain its time complexity."
    for p in [int(x) for x in args.loops.split(",")]:
        print(f"\n=== Testing loops p={p} on {Path(args.model).name} ===", flush=True)
        # 1. erisinky-compress native Metal run
        cmd_e = [BIN, "run", "-m", args.model, "-c", "4096", "--loops", str(p), "--effort", "low", "--greedy", "-n", str(args.n), "--raw", "-p",
                 f"<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>{prompt}<|end_message|>"]
        pe = subprocess.run(cmd_e, capture_output=True, text=True, timeout=180)
        assert pe.returncode == 0, f"erisinky p={p} failed:\n{pe.stderr[-500:]}"
        e_out = pe.stdout
        e_stat = [ln for ln in pe.stderr.splitlines() if "[inkling]" in ln][-1]
        print(f"  [erisinky p={p}] {e_stat}", flush=True)

        # 2. llama-server with --override-kv inkling2_loop.loop.count=int:p
        port = free_port()
        base = f"http://127.0.0.1:{port}"
        srv = subprocess.Popen(
            ["llama-server", "-m", args.model, "--host", "127.0.0.1", "--port", str(port), "-ngl", "99",
             "-c", "4096", "--jinja", "--chat-template-file", TEMPLATE, "--reasoning-effort", "low",
             "--override-kv", f"inkling2_loop.loop.count=int:{p}", "--no-webui"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            wait_ready(base)
            # Raw completion parity on exact same prompt tokens
            rc = post(f"{base}/completion", {
                "prompt": f"<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>{prompt}<|end_message|>",
                "n_predict": args.n, "temperature": 0.0, "top_k": 1, "parse_special": True, "special": True,
            })
            l_out = rc.get("content", "")
            # Strip special-token tags like <|...|> from erisinky --raw output since llama-server /completion strips them
            import re
            e_clean = re.sub(r"<\|[^|]+\|>", "", e_out)
            same = 0
            for a, b in zip(e_clean, l_out):
                if a == b:
                    same += 1
                else:
                    break
            mlen = max(1, min(len(e_clean), len(l_out)))
            print(f"  [parity p={p}] exact_prefix={same}/{mlen} chars ({same/mlen*100:.1f}%) | erisinky_len={len(e_clean)} llama_len={len(l_out)}", flush=True)
            if same < mlen:
                print(f"    erisinky@{same}: {e_clean[max(0,same-15):same+40]!r}", flush=True)
                print(f"    llama   @{same}: {l_out[max(0,same-15):same+40]!r}", flush=True)
            if p in (3, 4):
                t2 = test_two_turn_tool(base)
                print(f"  [2-turn tool p={p}] ok={t2['ok']} | {json.dumps(t2)[:260]}", flush=True)
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=10)
            except Exception:
                srv.kill()


if __name__ == "__main__":
    main()
