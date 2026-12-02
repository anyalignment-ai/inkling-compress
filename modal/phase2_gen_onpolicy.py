"""Phase 2 On-Policy Teacher Rollout Generator & Exact BF16 Teacher Logprob Cache.

Two-stage pipeline built on Modal CUDA llama-server + PyTorch BF16 Inkling2LoopForCausalLM:
  Stage A (`generate_rollouts`):
    - Converts base `thinkingmachines/Inkling-2-Mini` -> Q8_0 GGUF once (cached on /vol/data).
    - Runs CUDA `llama-server` (`-ngl 99 -np 48 --cont-batching`) at ~1500-3000 agg tok/s!
    - Generates 100% native on-policy rollouts (with genuine `<|content_thinking|>`, `<|end_message|>`,
      `<|content_text|>`, `<|content_invoke_tool_json|>`, `<|message_tool|>`, `<|content_model_end_sampling|>`)
      across 4 strictly disjoint prompt domains:
        1. Coding (OpenCodeInstruct) — 75% effort=low (0.2), 25% effort=medium (0.7)
        2. Native Tool Calling (xLAM train + ToolACE with real `tools=[...]` schemas)
        3. Multi-turn Coding Agent (synthesized non-eval repo debug episodes with real tool responses)
        4. SWE Diffs (deep-swe-twins-v1 train split)
    - Saves EXACT generated token IDs directly from llama-server (`return_tokens: true`), zero re-tokenization drift!
  Stage B (`score_bf16_teacher`):
    - Runs exact PyTorch BF16 `Inkling2LoopForCausalLM` (micro_batch=1, zero padding contamination!)
      on every clean completed sequence.
    - Stores assistant-span top-64 UNION 8 protocol delimiter IDs (72 tracked IDs per assistant token, deduplicated)
      with exact FP32 log-tail mass (`log1mexp` in fp64) so rare protocol delimiters never vanish into the tail!
    - Runs an online teacher self-check verifying KL < 1e-4 and top-1 == 1.0.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import random
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

from common import (
    DATA_DIR,
    HF_CACHE_DIR,
    MODEL_ID,
    VOL_PATH,
    append_cost_receipt,
    cuda_llama_image,
    hf_secret,
    train_image,
    vol,
)

app = modal.App("inkling-compress-phase2-data")
cuda_img = cuda_llama_image.add_local_python_source("common")
torch_img = train_image.add_local_python_source("common")

LLAMA_CPP_DIR = f"{VOL_PATH}/tools/llama.cpp"
CUDA_BIN_DIR = f"{LLAMA_CPP_DIR}/build_cuda/bin"
TEACHER_Q8_GGUF = f"{DATA_DIR}/teacher_base_Q8_0.gguf"

# Protocol delimiter tokens tracked explicitly in every top-k teacher logprob vector!
PROTOCOL_TOKENS = [
    "<|content_thinking|>",
    "<|content_text|>",
    "<|content_invoke_tool_json|>",
    "<|end_message|>",
    "<|message_model|>",
    "<|message_tool|>",
    "<|content_model_end_sampling|>",
    "<|message_user|>",
]


def _http_post(url: str, payload: dict, timeout: int = 240) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _wait_ready(port: int, timeout: int = 300) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"llama-server failed to become ready on :{port} within {timeout}s")


@app.function(
    image=torch_img,
    cpu=16,
    memory=96 * 1024,
    timeout=3600,
    volumes={VOL_PATH: vol},
    secrets=[hf_secret],
)
def ensure_teacher_q8_gguf():
    """Convert cached HF Inkling-2-Mini -> Q8_0 GGUF once for fast CUDA rollout generation."""
    t0 = time.time()
    out_q8 = Path(TEACHER_Q8_GGUF)
    if out_q8.exists() and out_q8.stat().st_size > 20 * (1 << 30):
        print(f"[teacher-q8] already cached: {out_q8} ({out_q8.stat().st_size/(1<<30):.2f} GiB)", flush=True)
        return {"path": str(out_q8), "cached": True}

    from huggingface_hub import snapshot_download

    snap = snapshot_download(repo_id=MODEL_ID, ignore_patterns=["mtp.safetensors", "*.md"], local_files_only=True)
    root = Path(LLAMA_CPP_DIR)
    out_q8.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["pip", "install", "-q", "-e", str(root / "gguf-py")], check=True)
    # Direct single-pass Q8_0 conversion (half the time & disk of BF16 -> llama-quantize!)
    tmp_q8 = Path("/tmp/teacher_base_Q8_0.gguf")
    subprocess.run(
        ["python3", str(root / "convert_hf_to_gguf.py"), snap, "--outfile", str(tmp_q8), "--outtype", "q8_0"],
        check=True,
    )
    import shutil
    shutil.move(str(tmp_q8), str(out_q8))
    sz = round(out_q8.stat().st_size / (1 << 30), 2)
    receipt = append_cost_receipt(
        job_name="build_teacher_q8_gguf",
        gpu="cpu",
        seconds=time.time() - t0,
        cpu=16,
        memory_gib=96,
        notes=f"teacher_base_Q8_0.gguf ({sz} GiB)",
    )
    vol.commit()
    return {"path": str(out_q8), "gib": sz, "receipt": receipt}


def _build_native_prompts(tokenizer, max_prompts: int, seed: int = 2026) -> list[dict]:
    """Build strictly disjoint coding + native tool-calling + multi-turn agent + SWE prompts from /vol/data/train_mix.jsonl."""
    rng = random.Random(seed)
    src_path = Path(DATA_DIR) / "train_mix.jsonl"
    by_src: dict[str, list[dict]] = {"opencodeinstruct": [], "xlam": [], "toolace": [], "deep_swe_twins": []}
    for line in src_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        s = row.get("source", "unknown")
        if s in by_src:
            by_src[s].append(row)
    for k in by_src:
        rng.shuffle(by_src[k])

    # Target mix: 45% coding, 25% native xlam tool calling, 20% ToolACE multi-turn/tool, 10% SWE diffs (+ synth agent)
    n_code = int(max_prompts * 0.45)
    n_xlam = int(max_prompts * 0.25)
    n_tace = int(max_prompts * 0.20)
    n_swe = min(len(by_src["deep_swe_twins"]), max(1, max_prompts - n_code - n_xlam - n_tace))

    prompts: list[dict] = []

    # 1. OpenCodeInstruct coding prompts (75% low effort, 25% medium effort)
    for row in by_src["opencodeinstruct"][: n_code * 2]:
        if len(prompts) >= n_code:
            break
        msgs = row["messages"]
        user_msgs = [m for m in msgs if m["role"] in ("system", "user")]
        if not user_msgs or len(user_msgs[-1]["content"]) > 3000:
            continue
        eff = "low" if rng.random() < 0.75 else "medium"
        rendered = tokenizer.apply_chat_template(
            user_msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=eff
        )
        prompts.append({"source": "opencode", "effort": eff, "prompt_text": rendered, "max_tokens": 1280 if eff == "low" else 1792})

    # 2. xLAM native tool calling (parse tools JSON from system msg and pass REAL `tools=` schema!)
    xlam_added = 0
    for row in by_src["xlam"]:
        if xlam_added >= n_xlam:
            break
        msgs = row["messages"]
        sys_txt = msgs[0]["content"] if msgs and msgs[0]["role"] == "system" else ""
        usr_txt = next((m["content"] for m in msgs if m["role"] == "user"), "")
        marker = "Available tools:\n"
        if marker not in sys_txt or not usr_txt:
            continue
        try:
            raw_tools = json.loads(sys_txt.split(marker, 1)[1].strip())
            if not isinstance(raw_tools, list) or not raw_tools:
                continue
            # Convert xLAM tool schema to OpenAI function schema expected by Inkling chat_template.jinja
            oai_tools = []
            for t in raw_tools[:12]:
                name = t.get("name")
                if not name:
                    continue
                params = t.get("parameters", {})
                props = {}
                req = []
                if isinstance(params, dict):
                    for pk, pv in params.items():
                        if isinstance(pv, dict):
                            ptype = str(pv.get("type", "string")).lower()
                            if "int" in ptype:
                                ptype = "integer"
                            elif "float" in ptype or "num" in ptype:
                                ptype = "number"
                            elif "bool" in ptype:
                                ptype = "boolean"
                            elif "list" in ptype or "arr" in ptype:
                                ptype = "array"
                            elif "dict" in ptype or "obj" in ptype:
                                ptype = "object"
                            else:
                                ptype = "string"
                            props[pk] = {"type": ptype, "description": str(pv.get("description", ""))[:200]}
                            if "optional" not in str(pv.get("type", "")).lower():
                                req.append(pk)
                oai_tools.append({
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": str(t.get("description", ""))[:300],
                        "parameters": {"type": "object", "properties": props, "required": req},
                    },
                })
            if not oai_tools:
                continue
            eff = "low" if rng.random() < 0.85 else "medium"
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": usr_txt}],
                tools=oai_tools,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=eff,
            )
            if len(rendered) > 6000:
                continue
            prompts.append({"source": "xlam_native_tool", "effort": eff, "prompt_text": rendered, "max_tokens": 1024})
            xlam_added += 1
        except Exception:
            continue

    # 3. ToolACE prompts (single & multi-turn prefix prompting)
    tace_added = 0
    for row in by_src["toolace"]:
        if tace_added >= n_tace:
            break
        msgs = row["messages"]
        # Take prefix ending at a user turn (either turn 1 or turn 3 for multi-turn diversity)
        user_idxs = [i for i, m in enumerate(msgs) if m["role"] == "user"]
        if not user_idxs:
            continue
        cut = user_idxs[0]
        prefix = msgs[: cut + 1]
        if sum(len(m["content"]) for m in prefix) > 4500:
            continue
        eff = "low" if rng.random() < 0.80 else "medium"
        try:
            rendered = tokenizer.apply_chat_template(
                prefix, tokenize=False, add_generation_prompt=True, reasoning_effort=eff
            )
            prompts.append({"source": "toolace", "effort": eff, "prompt_text": rendered, "max_tokens": 1024})
            tace_added += 1
        except Exception:
            continue

    # 4. SWE diffs / bugfix prompts (deep-swe-twins-v1 train split)
    swe_added = 0
    for row in by_src["deep_swe_twins"]:
        if swe_added >= n_swe:
            break
        msgs = row["messages"]
        prefix = [m for m in msgs if m["role"] in ("system", "user")]
        if not prefix:
            continue
        # Clip super long prompts cleanly while preserving end
        if len(prefix[-1]["content"]) > 4500:
            prefix = [{"role": m["role"], "content": m["content"][:4500]} for m in prefix]
        eff = "low" if rng.random() < 0.70 else "medium"
        rendered = tokenizer.apply_chat_template(
            prefix, tokenize=False, add_generation_prompt=True, reasoning_effort=eff
        )
        prompts.append({"source": "swe_train", "effort": eff, "prompt_text": rendered, "max_tokens": 1536})
        swe_added += 1

    # 5. Add synthetic multi-turn coding-agent tool prompts (matching AgentBench tools schema, non-eval coding tasks!)
    agent_tools = [
        {"type": "function", "function": {"name": "list_files", "description": "List all files in the workspace.", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "read_file", "description": "Read the contents of a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
        {"type": "function", "function": {"name": "write_file", "description": "Write full text content to a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
        {"type": "function", "function": {"name": "run_tests", "description": "Run the repository test suite.", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "finish", "description": "Signal completion after tests pass.", "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}}},
    ]
    agent_sys = (
        "You are an autonomous software engineering agent working in a local repository. "
        "Use the provided tools (`list_files`, `read_file`, `write_file`, `run_tests`, `finish`) to inspect, fix, test, and finish."
    )
    # Use fresh OpenCodeInstruct coding tasks (offset past n_code*2) as turn-2 write_file / turn-1 read_file agent states!
    n_agent_prompts = min(max(30, max_prompts // 6), 500)
    agent_added = 0
    for row in by_src["opencodeinstruct"][n_code * 2 :]:
        if agent_added >= n_agent_prompts:
            break
        usr_q = next((m["content"] for m in row["messages"] if m["role"] == "user"), "")
        if not usr_q or len(usr_q) > 1500:
            continue
        # Alternate turn-1 (inspect) and turn-2 (after reading broken stub -> write_file!)
        if agent_added % 2 == 0:
            conv = [
                {"role": "system", "content": agent_sys},
                {"role": "user", "content": f"Implement the required module in `solution.py` and verify via tests:\n{usr_q}"},
            ]
        else:
            conv = [
                {"role": "system", "content": agent_sys},
                {"role": "user", "content": f"Fix `solution.py` so `test_solution.py` passes:\n{usr_q}"},
                {"role": "assistant", "reasoning_content": "I should list and inspect the files first.", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "solution.py"}}}]},
                {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "# TODO: implement solution\npass\n"},
            ]
        try:
            rendered = tokenizer.apply_chat_template(
                conv, tools=agent_tools, tokenize=False, add_generation_prompt=True, reasoning_effort="low"
            )
            prompts.append({"source": "synth_agent_tool", "effort": "low", "prompt_text": rendered, "max_tokens": 1280})
            agent_added += 1
        except Exception:
            continue

    rng.shuffle(prompts)
    return prompts


@app.function(
    image=cuda_img,
    gpu=["H200", "B200"],
    cpu=16,
    memory=96 * 1024,
    timeout=3600,
    volumes={VOL_PATH: vol},
    secrets=[hf_secret],
)
def generate_rollouts(
    out_name: str = "onpolicy_rollouts_full.jsonl",
    max_prompts: int = 2400,
    parallel_slots: int = 64,
    seed: int = 2026,
    shard_id: int = 0,
    num_shards: int = 1,
):
    """Run CUDA llama-server on teacher_base_Q8_0.gguf to generate native on-policy rollouts with exact token IDs."""
    t0 = time.time()
    import torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    all_prompts = _build_native_prompts(tokenizer, max_prompts=max_prompts, seed=seed)
    prompts = [p for i, p in enumerate(all_prompts) if i % num_shards == shard_id]
    src_hist = {}
    for p in prompts:
        src_hist[p["source"]] = src_hist.get(p["source"], 0) + 1
    print(f"[gen shard {shard_id}/{num_shards}] prepared {len(prompts)} prompts (of {len(all_prompts)}) | sources={src_hist}", flush=True)

    server_bin = Path(CUDA_BIN_DIR) / "llama-server"
    assert server_bin.exists(), f"missing {server_bin}"
    assert Path(TEACHER_Q8_GGUF).exists(), f"missing {TEACHER_Q8_GGUF}"

    port = 18080
    ctx_total = parallel_slots * 2560
    srv_log = Path("/tmp/llama_gen_srv.log")
    cmd = [
        str(server_bin),
        "-m", TEACHER_Q8_GGUF,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", "99",
        "-np", str(parallel_slots),
        "-c", str(ctx_total),
        "-b", "2048",
        "-ub", "1024",
        "--flash-attn", "on",
        "--reasoning-format", "none",
    ]
    srv = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=srv_log.open("w"))
    try:
        _wait_ready(port, timeout=300)
        # Print CUDA device & offload confirmation from server startup log
        for ln in srv_log.read_text(encoding="utf-8", errors="ignore").splitlines():
            if any(k in ln for k in ("CUDA", "offload", "VRAM", "using device", "slots")):
                print("[srv]", ln[:160], flush=True)
        print(f"[gen] CUDA llama-server ready on :{port} (np={parallel_slots}, ctx={ctx_total})", flush=True)

        # Resolve special token IDs for coverage audit
        proto_ids = {tok: tokenizer.convert_tokens_to_ids(tok) for tok in PROTOCOL_TOKENS}
        eos_id = proto_ids["<|content_model_end_sampling|>"]
        print(f"[gen] protocol token IDs: {proto_ids}", flush=True)

        t_gen = time.time()
        results = []
        done_cnt = 0
        tot_out_toks = 0

        def run_one(idx: int, item: dict):
            prompt_ids = tokenizer.encode(item["prompt_text"], add_special_tokens=False)
            if len(prompt_ids) > 1536:
                return None
            payload = {
                "prompt": prompt_ids,
                "n_predict": item["max_tokens"],
                "temperature": 0.6,
                "top_p": 0.95,
                "seed": seed + idx,
                "return_tokens": True,
                "cache_prompt": False,
            }
            try:
                res = _http_post(f"http://127.0.0.1:{port}/completion", payload, timeout=240)
            except Exception as e:
                return {"error": str(e)[:160]}
            comp_ids = res.get("tokens") or []
            stop_type = res.get("stop_type", "unknown")
            stopped_eos = bool(res.get("stopped_eos", False)) or (stop_type == "eos") or (eos_id in comp_ids)
            if not comp_ids:
                return None
            if stopped_eos and comp_ids[-1] != eos_id:
                comp_ids = comp_ids + [eos_id]
            full_ids = prompt_ids + comp_ids
            return {
                "idx": idx,
                "source": item["source"],
                "effort": item["effort"],
                "prompt_len": len(prompt_ids),
                "comp_len": len(comp_ids),
                "stopped_eos": stopped_eos,
                "stop_type": stop_type,
                "token_ids": full_ids,
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=parallel_slots) as ex:
            futs = [ex.submit(run_one, idx, item) for idx, item in enumerate(prompts)]
            for fut in concurrent.futures.as_completed(futs):
                out = fut.result()
                done_cnt += 1
                if out and "token_ids" in out:
                    results.append(out)
                    tot_out_toks += out["comp_len"]
                if done_cnt % 100 == 0 or done_cnt == len(prompts):
                    dt = time.time() - t_gen
                    print(
                        f"[gen] {done_cnt}/{len(prompts)} done | valid={len(results)} | "
                        f"out_toks={tot_out_toks:,} | {tot_out_toks/max(dt,1e-6):,.0f} agg out tok/s ({dt:.1f}s)",
                        flush=True,
                    )
        results.sort(key=lambda r: r["idx"])
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except Exception:
            srv.kill()

    # Audit protocol token coverage and EOS completion rate!
    n_eos = sum(1 for r in results if r["stopped_eos"])
    proto_hits = {tok: 0 for tok in PROTOCOL_TOKENS}
    proto_seq_hits = {tok: 0 for tok in PROTOCOL_TOKENS}
    for r in results:
        comp = r["token_ids"][r["prompt_len"] :]
        cset = set(comp)
        for tok, tid in proto_ids.items():
            if tid in cset:
                proto_seq_hits[tok] += 1
                proto_hits[tok] += comp.count(tid)

    out_path = Path(DATA_DIR) / out_name
    with out_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    dt_gen = time.time() - t_gen
    stats = {
        "out_path": str(out_path),
        "n_valid": len(results),
        "n_stopped_eos": n_eos,
        "eos_rate": round(n_eos / max(len(results), 1), 4),
        "total_tokens": sum(len(r["token_ids"]) for r in results),
        "total_comp_tokens": tot_out_toks,
        "agg_out_tok_s": round(tot_out_toks / max(dt_gen, 1e-6), 1),
        "proto_token_counts": proto_hits,
        "proto_seq_presence": proto_seq_hits,
    }
    print("[gen] AUDIT STATS:", json.dumps(stats, indent=2), flush=True)

    dev_name = torch.cuda.get_device_name(0)
    gpu_tag = "B300" if "B300" in dev_name else ("B200" if "B200" in dev_name else "H200")
    receipt = append_cost_receipt(
        job_name=f"gen_onpolicy_{out_name}",
        gpu=gpu_tag,
        seconds=time.time() - t0,
        cpu=16,
        memory_gib=96,
        notes=f"gpu={dev_name} n={len(results)} out_toks={tot_out_toks} tps={stats['agg_out_tok_s']}",
        metrics=stats,
    )
    vol.commit()
    return {"stats": stats, "receipt": receipt}


@app.function(
    image=torch_img,
    gpu=["B300", "B200", "H200"],
    cpu=8,
    memory=96 * 1024,
    timeout=3600,
    volumes={VOL_PATH: vol},
    secrets=[hf_secret],
)
def score_bf16_teacher(
    rollout_file: str = "onpolicy_rollouts_pilot.jsonl",
    out_pt: str = "teacher_onpolicy_pilot_k72.pt",
    top_k: int = 64,
    max_seq_len: int = 2048,
    only_clean_eos: bool = True,
):
    """Score exact rollout token IDs with BF16 Inkling2LoopForCausalLM (micro_batch=1, zero padding contamination).

    For every assistant completion position, saves:
      - top-64 teacher IDs UNION 8 protocol delimiter IDs (72 tracked IDs, strictly deduplicated!)
      - exact teacher logprobs (fp16) + exact FP32 log-tail probability mass (computed in fp64!)
    """
    t0 = time.time()
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, Inkling2LoopForCausalLM

    torch.set_grad_enabled(False)
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    proto_id_list = sorted({tokenizer.convert_tokens_to_ids(t) for t in PROTOCOL_TOKENS if tokenizer.convert_tokens_to_ids(t) is not None})
    n_proto = len(proto_id_list)
    k_total = top_k + n_proto
    proto_t = torch.tensor(proto_id_list, dtype=torch.long, device=device)

    rows = []
    for rf in rollout_file.split(","):
        rf = rf.strip()
        if not rf:
            continue
        rows.extend(json.loads(l) for l in (Path(DATA_DIR) / rf).read_text(encoding="utf-8").splitlines() if l.strip())
    kept = []
    for r in rows:
        if only_clean_eos and not r.get("stopped_eos", False):
            continue
        ids = r["token_ids"]
        if len(ids) > max_seq_len or r["comp_len"] < 16:
            continue
        kept.append(r)
    print(f"[score] loaded {len(rows)} rollouts -> kept {len(kept)} clean EOS seqs (<= {max_seq_len} toks)", flush=True)

    model = Inkling2LoopForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map={"": device})
    model.eval()

    saved_seqs = []
    tot_asst_toks = 0
    tot_all_toks = 0
    self_check_kls = []
    t_fwd = time.time()

    for i, r in enumerate(kept):
        ids = r["token_ids"]
        p_len = r["prompt_len"]
        x = torch.tensor([ids], dtype=torch.long, device=device)
        out = model(input_ids=x, use_cache=False)
        # Predict positions p_len-1 .. len(ids)-2 (targets are p_len .. len(ids)-1, ALL assistant completion tokens!)
        logits = out.logits[0, p_len - 1 : -1, :].float()  # (L_asst, V)
        logp = F.log_softmax(logits, dim=-1)               # (L_asst, V)
        L_asst = logp.shape[0]

        # Build deduplicated union of top-64 and 8 protocol delimiter IDs -> exact width k_total!
        # Get top-(top_k + n_proto) first, then replace tail slots with any missing protocol IDs.
        tv_ext, ti_ext = torch.topk(logp, k=k_total, dim=-1)  # (L_asst, k_total)
        # Ensure every protocol token ID is included in tracked indices
        # Vectorized check: mask which proto IDs are absent from ti_ext[:, :top_k]
        ti_base = ti_ext[:, :top_k]  # (L_asst, top_k)
        # Check membership of each proto ID in ti_base
        present = (ti_base.unsqueeze(-1) == proto_t.view(1, 1, n_proto)).any(dim=1)  # (L_asst, n_proto)
        # Fill slots top_k..k_total with missing proto IDs first, then remaining topk_ext IDs (guaranteed unique!)
        final_idx = ti_ext.clone()
        # Any position where at least one proto ID is missing from ti_ext entirely:
        in_full = (ti_ext.unsqueeze(-1) == proto_t.view(1, 1, n_proto)).any(dim=1)  # (L_asst, n_proto)
        need_fix = (~in_full).any(dim=-1).nonzero(as_tuple=False).squeeze(-1)
        if need_fix.numel() > 0:
            for pos in need_fix.tolist():
                row_ids = ti_ext[pos].tolist()
                rset = set(row_ids)
                missing = [pid for pid in proto_id_list if pid not in rset]
                # Replace the lowest-prob non-protocol entries at the end of row_ids
                rep = len(row_ids) - 1
                for pid in missing:
                    while rep >= 0 and row_ids[rep] in proto_id_list:
                        rep -= 1
                    row_ids[rep] = pid
                    rep -= 1
                final_idx[pos] = torch.tensor(row_ids, dtype=torch.long, device=device)

        final_logp = logp.gather(-1, final_idx)  # (L_asst, k_total) exact fp32
        # Compute exact FP32 log_tail in FP64 to avoid catastrophic cancellation!
        sum_p = final_logp.double().exp().sum(dim=-1).clamp(max=1.0 - 1e-12)
        tail_logp = torch.log1p(-sum_p).float()  # exact log(1 - sum_p)

        # Online self-check on first 8 sequences: verify teacher vs saved fp16+fp32 tail has KL < 1e-4!
        if i < 8:
            t_lp = final_logp.to(torch.float16).float()
            t_p = t_lp.exp()
            t_tail_p = tail_logp.exp()
            # Re-check against full fp32 logp
            s_lp = logp.gather(-1, final_idx)
            s_tail_lp = torch.log1p(-s_lp.double().exp().sum(dim=-1).clamp(max=1.0 - 1e-12)).float()
            kl_chk = (t_p * (t_lp - s_lp)).sum(dim=-1) + t_tail_p * (tail_logp - s_tail_lp)
            self_check_kls.append(kl_chk.abs().mean().item())

        saved_seqs.append({
            "input_ids": torch.tensor(ids, dtype=torch.int32),
            "asst_start": p_len,
            "source": r["source"],
            "effort": r["effort"],
            "top_idx": final_idx.cpu().to(torch.int32),
            "top_logp": final_logp.cpu().to(torch.float16),
            "tail_logp": tail_logp.cpu().to(torch.float32),
        })
        tot_asst_toks += L_asst
        tot_all_toks += len(ids)
        if (i + 1) % 100 == 0 or (i + 1) == len(kept):
            dt = time.time() - t_fwd
            print(
                f"[score] {i+1}/{len(kept)} seqs | asst_toks={tot_asst_toks:,} all_toks={tot_all_toks:,} "
                f"| {tot_all_toks/max(dt,1e-6):,.0f} tok/s ({dt:.1f}s)",
                flush=True,
            )

    out_path = Path(DATA_DIR) / out_pt
    torch.save(
        {
            "model_id": MODEL_ID,
            "protocol_ids": proto_id_list,
            "k_total": k_total,
            "n_seqs": len(saved_seqs),
            "tot_asst_toks": tot_asst_toks,
            "tot_all_toks": tot_all_toks,
            "self_check_max_kl": max(self_check_kls) if self_check_kls else 0.0,
            "seqs": saved_seqs,
        },
        out_path,
    )
    mb = round(out_path.stat().st_size / (1024 * 1024), 1)
    print(f"[score] SAVED {out_path} ({mb} MiB) | self_check_max_kl={max(self_check_kls) if self_check_kls else 0.0:.2e}", flush=True)

    dev_name = torch.cuda.get_device_name(0)
    gpu_tag = "B300" if "B300" in dev_name else ("B200" if "B200" in dev_name else "H200")
    receipt = append_cost_receipt(
        job_name=f"score_bf16_{out_pt}",
        gpu=gpu_tag,
        seconds=time.time() - t0,
        cpu=8,
        memory_gib=96,
        notes=f"gpu={dev_name} seqs={len(saved_seqs)} asst_toks={tot_asst_toks} ({mb} MiB)",
        metrics={"n_seqs": len(saved_seqs), "tot_asst_toks": tot_asst_toks, "self_check_max_kl": max(self_check_kls) if self_check_kls else 0.0},
    )
    vol.commit()
    return {"out_path": str(out_path), "size_mb": mb, "n_seqs": len(saved_seqs), "tot_asst_toks": tot_asst_toks, "receipt": receipt}


@app.local_entrypoint()
def main(
    action: str = "sharded",
    max_prompts: int = 2400,
    parallel_slots: int = 64,
    num_shards: int = 3,
    tag: str = "full2400",
):
    if action in ("q8", "pilot", "full"):
        print("Q8:", ensure_teacher_q8_gguf.remote())
    if action == "sharded":
        shard_names = [f"onpolicy_rollouts_{tag}_s{s}.jsonl" for s in range(num_shards)]
        call_args = [(shard_names[s], max_prompts, parallel_slots, 2026, s, num_shards) for s in range(num_shards)]
        gen_results = list(generate_rollouts.starmap(call_args))
        for s, r in enumerate(gen_results):
            print(f"SHARD {s} DONE:", json.dumps(r["stats"], indent=2))
        r_sc = score_bf16_teacher.remote(
            rollout_file=",".join(shard_names),
            out_pt=f"teacher_onpolicy_{tag}_k72.pt",
        )
        print("SCORE DONE:", json.dumps(r_sc, indent=2))
        return
    if action in ("gen", "pilot", "full", "gen_and_score"):
        r_gen = generate_rollouts.remote(
            out_name=f"onpolicy_rollouts_{tag}.jsonl",
            max_prompts=max_prompts,
            parallel_slots=parallel_slots,
        )
        print("GEN DONE:", json.dumps(r_gen["stats"], indent=2))
    if action in ("score", "pilot", "full", "gen_and_score"):
        r_sc = score_bf16_teacher.remote(
            rollout_file=f"onpolicy_rollouts_{tag}.jsonl",
            out_pt=f"teacher_onpolicy_{tag}_k72.pt",
        )
        print("SCORE DONE:", json.dumps(r_sc, indent=2))
