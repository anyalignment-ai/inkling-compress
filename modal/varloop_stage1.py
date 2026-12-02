"""Stage 1 & Stage 2 On-Policy Varloop Teacher Cache + Healing Trainer for TML-d24-varloop-research (@422ff4f).

Implements Astra's gated research plan (docs/codex_varloop_plan.md):
  1. `generate_varloop_rollouts`: Generates clean on-policy rollouts with CUDA llama-server using
     TML-d24-varloop-research@422ff4f at p=3 (with pinned rev 422ff4f Jinja template, parsed dict tool args).
  2. `score_varloop_teacher`: Exact BF16 PyTorch TML-d24-varloop-research@422ff4f (p=3, micro_batch=1)
     assistant-span top-64 UNION 8 protocol IDs (k=72) + FP64->FP32 exact log-tail cache.
  3. `train_varloop`: Supports BOTH:
     - Stage 1 20L residual-branch annealing (mask [4,9,14,19], 1->0 over 50% of steps, heal at 0,
       verify alpha=0 vs physical drop parity, preserve is_varloop=True!) at p=4 (400K exposures).
     - Stage 1 96E frozen-dense fallback healing (dense_lr_mult=0.0).
     - Stage 2 fixed-p=4 vs multi-loop (2/3/4 in 1:2:1 ratio) comparison (700K exposures, frozen dense, LR 4e-6).
  4. Logs every job cost receipt to /vol/COST_LEDGER_PHASE3.jsonl.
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
    RUNS_DIR,
    VOL_PATH,
    cuda_llama_image,
    hf_secret,
    train_image,
    vol,
)
from phase2_gen_onpolicy import PROTOCOL_TOKENS, _http_post, _wait_ready
from phase2_train import FP32MasterHybridOptimizer, physically_drop_layers
from varloop_stage0 import VARLOOP_DIR, VARLOOP_ID, VARLOOP_REV, append_phase3_receipt

LLAMA_CPP_DIR = f"{VOL_PATH}/tools/llama.cpp"
CUDA_BIN_DIR = f"{LLAMA_CPP_DIR}/build_cuda/bin"
VARLOOP_TEACHER_Q8 = f"{VARLOOP_DIR}/varloop_teacher_Q8_0.gguf"

app = modal.App("inkling-compress-varloop-stage1")
cuda_img = cuda_llama_image.add_local_python_source("common", "phase2_gen_onpolicy", "phase2_train", "varloop_stage0")
torch_img = train_image.add_local_python_source("common", "phase2_gen_onpolicy", "phase2_train", "varloop_stage0")


def _ensure_parsed_tool_args(msgs: list[dict]) -> list[dict]:
    """Varloop rev 422ff4f Jinja template requires tool_calls[].function.arguments to be a dict, not a JSON string."""
    out = []
    for m in msgs:
        m2 = dict(m)
        if m2.get("tool_calls"):
            tcs = []
            for tc in m2["tool_calls"]:
                tc2 = dict(tc)
                fn = dict(tc2.get("function", {}))
                a = fn.get("arguments")
                if isinstance(a, str):
                    try:
                        fn["arguments"] = json.loads(a)
                    except Exception:
                        fn["arguments"] = {}
                tc2["function"] = fn
                tcs.append(tc2)
            m2["tool_calls"] = tcs
        out.append(m2)
    return out


def _build_varloop_prompts(tokenizer, max_prompts: int, seed: int = 2026, skip_prompts: int = 0) -> list[dict]:
    """Build strictly disjoint coding + native tool + SWE prompts formatted with varloop rev 422ff4f template."""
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

    need_total = skip_prompts + max_prompts
    n_code = int(need_total * 0.45)
    n_xlam = int(need_total * 0.25)
    n_tace = int(need_total * 0.20)
    n_swe = min(len(by_src["deep_swe_twins"]), max(1, need_total - n_code - n_xlam - n_tace))

    prompts: list[dict] = []

    # 1. OpenCodeInstruct (80% low effort, 20% medium effort)
    for row in by_src["opencodeinstruct"][: n_code * 2]:
        if len(prompts) >= n_code:
            break
        msgs = [m for m in row["messages"] if m["role"] in ("system", "user")]
        if not msgs or len(msgs[-1]["content"]) > 3000:
            continue
        eff = "low" if rng.random() < 0.80 else "medium"
        try:
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=eff)
        except Exception:
            continue
        prompts.append({"source": "opencodeinstruct", "effort": eff, "prompt": txt, "max_tokens": 1152})

    # 2. xLAM native tool calling
    c_xlam = 0
    for row in by_src["xlam"]:
        if c_xlam >= n_xlam:
            break
        msgs = row["messages"]
        if len(msgs) < 2:
            continue
        sys_txt = msgs[0]["content"] if msgs[0]["role"] == "system" else ""
        user_txt = next((m["content"] for m in msgs if m["role"] == "user"), "")
        tools = []
        if "[" in sys_txt and "]" in sys_txt:
            try:
                raw_tools = json.loads(sys_txt[sys_txt.find("[") : sys_txt.rfind("]") + 1])
                for t in raw_tools:
                    if isinstance(t, dict) and "name" in t:
                        params = t.get("parameters") or {}
                        props = {}
                        req = []
                        if isinstance(params, dict) and "properties" in params:
                            props = params["properties"]
                            req = params.get("required") or []
                        elif isinstance(params, dict):
                            for pn, pv in params.items():
                                if isinstance(pv, dict):
                                    props[pn] = {"type": pv.get("type", "string"), "description": pv.get("description", "")}
                                    if "optional" not in str(pv.get("type", "")).lower():
                                        req.append(pn)
                        tools.append({
                            "type": "function",
                            "function": {
                                "name": t["name"],
                                "description": t.get("description", ""),
                                "parameters": {"type": "object", "properties": props, "required": req},
                            },
                        })
            except Exception:
                tools = []
        if not tools or not user_txt:
            continue
        m_in = [{"role": "user", "content": user_txt}]
        try:
            txt = tokenizer.apply_chat_template(m_in, tools=tools, tokenize=False, add_generation_prompt=True, reasoning_effort="low")
        except Exception:
            continue
        prompts.append({"source": "xlam_native", "effort": "low", "prompt": txt, "max_tokens": 768})
        c_xlam += 1

    # 3. ToolACE multi-turn
    c_tace = 0
    for row in by_src["toolace"]:
        if c_tace >= n_tace:
            break
        msgs = _ensure_parsed_tool_args([m for m in row["messages"] if m["role"] in ("system", "user", "assistant", "tool")])
        while msgs and msgs[-1]["role"] == "assistant":
            msgs.pop()
        if not msgs or msgs[-1]["role"] not in ("user", "tool"):
            continue
        try:
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="low")
        except Exception:
            continue
        if len(txt) > 5000:
            continue
        prompts.append({"source": "toolace", "effort": "low", "prompt": txt, "max_tokens": 768})
        c_tace += 1

    # 4. SWE diffs
    c_swe = 0
    for row in by_src["deep_swe_twins"]:
        if c_swe >= n_swe:
            break
        msgs = [m for m in row["messages"] if m["role"] in ("system", "user")]
        if not msgs or len(msgs[-1]["content"]) > 4000:
            continue
        try:
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="low")
        except Exception:
            continue
        prompts.append({"source": "deep_swe_twins", "effort": "low", "prompt": txt, "max_tokens": 1152})
        c_swe += 1

    rng.shuffle(prompts)
    return prompts[skip_prompts : skip_prompts + max_prompts]


@app.function(
    image=torch_img,
    cpu=16,
    memory=96 * 1024,
    timeout=3600,
    volumes={VOL_PATH: vol},
    secrets=[hf_secret],
)
def ensure_varloop_q8_gguf():
    """Download official ggml-org Q8_0 varloop GGUF (fast!) or convert cached HF snapshot -> Q8_0 GGUF."""
    t0 = time.time()
    out_q8 = Path(VARLOOP_TEACHER_Q8)
    out_q8.parent.mkdir(parents=True, exist_ok=True)
    if out_q8.exists() and out_q8.stat().st_size > 20 * (1 << 30):
        sz = round(out_q8.stat().st_size / (1 << 30), 2)
        print(f"[varloop-q8] already cached: {out_q8} ({sz} GiB)", flush=True)
        return {"path": str(out_q8), "gib": sz, "cached": True}

    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    try:
        api = HfApi()
        files = [f for f in api.list_repo_files("ggml-org/TML-d24-varloop-research-GGUF") if "Q8_0" in f and f.endswith(".gguf")]
        if len(files) == 1:
            print(f"[varloop-q8] downloading official {files[0]}...", flush=True)
            dl = hf_hub_download("ggml-org/TML-d24-varloop-research-GGUF", filename=files[0], local_dir="/tmp/vl_q8")
            import shutil
            shutil.move(dl, str(out_q8))
        else:
            raise RuntimeError(f"unexpected Q8_0 file list: {files}")
    except Exception as e:
        print(f"[varloop-q8] direct Q8_0 download unavailable ({e}); converting HF@{VARLOOP_REV} -> Q8_0...", flush=True)
        snap = snapshot_download(repo_id=VARLOOP_ID, revision=VARLOOP_REV, ignore_patterns=["mtp.safetensors", "*.md"])
        root = Path(LLAMA_CPP_DIR)
        subprocess.run(["pip", "install", "-q", "-e", str(root / "gguf-py")], check=True)
        tmp_q8 = Path("/tmp/varloop_teacher_Q8_0.gguf")
        subprocess.run(
            ["python3", str(root / "convert_hf_to_gguf.py"), snap, "--outfile", str(tmp_q8), "--outtype", "q8_0"],
            check=True,
        )
        import shutil
        shutil.move(str(tmp_q8), str(out_q8))

    sz = round(out_q8.stat().st_size / (1 << 30), 2)
    rec = append_phase3_receipt("varloop_ensure_q8_gguf", "cpu", time.time() - t0, notes=f"{sz} GiB")
    vol.commit()
    return {"path": str(out_q8), "gib": sz, "receipt": rec}


@app.function(
    image=cuda_img,
    gpu=["H100", "H200"],
    cpu=16,
    memory=96 * 1024,
    timeout=3600,
    volumes={VOL_PATH: vol},
    secrets=[hf_secret],
)
def generate_varloop_rollouts(
    out_name: str = "varloop_rollouts_s1.jsonl",
    max_prompts: int = 900,
    skip_prompts: int = 0,
    parallel_slots: int = 48,
    seed: int = 2026,
):
    """Generate clean p=3 on-policy rollouts from TML-d24-varloop-research Q8_0 via CUDA llama-server."""
    t0 = time.time()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(VARLOOP_ID, revision=VARLOOP_REV)
    prompts = _build_varloop_prompts(tokenizer, max_prompts=max_prompts, seed=seed, skip_prompts=skip_prompts)
    print(f"[varloop-gen] built {len(prompts)} prompts (skip={skip_prompts}) using {VARLOOP_ID}@{VARLOOP_REV}", flush=True)

    port = 18082
    srv_bin = f"{CUDA_BIN_DIR}/llama-server"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{CUDA_BIN_DIR}:{env.get('LD_LIBRARY_PATH', '')}"
    srv = subprocess.Popen(
        [
            srv_bin, "-m", VARLOOP_TEACHER_Q8, "--host", "127.0.0.1", "--port", str(port),
            "-ngl", "99", "-c", str(parallel_slots * 2048), "-np", str(parallel_slots),
            "--cont-batching", "--override-kv", "inkling2_loop.loop.count=int:3", "--no-webui",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    results = []
    try:
        _wait_ready(port, timeout=300)
        print(f"[varloop-gen] CUDA llama-server ready on :{port} ({parallel_slots} slots)", flush=True)

        def run_one(item: dict) -> dict | None:
            p_ids = tokenizer.encode(item["prompt"], add_special_tokens=False)
            if len(p_ids) > 1280 or len(p_ids) < 12:
                return None
            max_new = min(item["max_tokens"], 2048 - len(p_ids) - 4)
            if max_new < 64:
                return None
            try:
                res = _http_post(
                    f"http://127.0.0.1:{port}/completion",
                    {
                        "prompt": p_ids,
                        "n_predict": max_new,
                        "temperature": 0.6,
                        "top_p": 0.95,
                        "return_tokens": True,
                        "stop": [],
                    },
                    timeout=240,
                )
            except Exception:
                return None
            comp_ids = res.get("tokens") or []
            if not comp_ids or len(comp_ids) < 16:
                return None
            stopped_eos = bool(res.get("stopped_eos", False))
            return {
                "source": item["source"],
                "effort": item["effort"],
                "prompt_len": len(p_ids),
                "comp_len": len(comp_ids),
                "stopped_eos": stopped_eos,
                "token_ids": p_ids + comp_ids,
            }

        t_gen = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=parallel_slots) as ex:
            futs = [ex.submit(run_one, it) for it in prompts]
            for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
                r = f.result()
                if r is not None:
                    results.append(r)
                if i % 100 == 0 or i == len(prompts):
                    clean = [x for x in results if x["stopped_eos"]]
                    asst_t = sum(x["comp_len"] for x in clean)
                    dt = time.time() - t_gen
                    print(
                        f"[varloop-gen] {i}/{len(prompts)} | kept={len(results)} clean_eos={len(clean)} "
                        f"clean_asst_toks={asst_t:,} ({asst_t/max(dt,1e-6):,.0f} tok/s)",
                        flush=True,
                    )
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=15)
        except Exception:
            srv.kill()

    out_path = Path(VARLOOP_DIR) / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    clean = [x for x in results if x["stopped_eos"]]
    stats = {
        "total": len(results),
        "clean_eos": len(clean),
        "clean_asst_toks": sum(x["comp_len"] for x in clean),
        "out_path": str(out_path),
    }
    rec = append_phase3_receipt(f"varloop_gen_{out_name}", "H100", time.time() - t0, notes=str(stats), metrics=stats)
    vol.commit()
    return {"stats": stats, "receipt": rec}


@app.function(
    image=torch_img,
    gpu=["H200", "B200", "B300"],
    cpu=8,
    memory=96 * 1024,
    timeout=3600,
    volumes={VOL_PATH: vol},
    secrets=[hf_secret],
)
def score_varloop_teacher(
    rollout_file: str = "varloop_rollouts_s1.jsonl",
    out_pt: str = "varloop_teacher_s1_k72.pt",
    top_k: int = 64,
    max_seq_len: int = 2048,
    target_asst_toks: int = 260_000,
):
    """Score exact varloop rollout IDs with BF16 TML-d24-varloop-research@422ff4f at p=3 (k=72 + FP64->FP32 tail)."""
    t0 = time.time()
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, Inkling2LoopForCausalLM

    torch.set_grad_enabled(False)
    device = torch.device("cuda")
    dev_name = torch.cuda.get_device_name(0)
    tokenizer = AutoTokenizer.from_pretrained(VARLOOP_ID, revision=VARLOOP_REV)
    proto_id_list = sorted({tokenizer.convert_tokens_to_ids(t) for t in PROTOCOL_TOKENS if tokenizer.convert_tokens_to_ids(t) is not None})
    n_proto = len(proto_id_list)
    k_total = top_k + n_proto
    proto_t = torch.tensor(proto_id_list, dtype=torch.long, device=device)

    rows = []
    for rf in rollout_file.split(","):
        rf = rf.strip()
        if rf:
            rows.extend(json.loads(l) for l in (Path(VARLOOP_DIR) / rf).read_text(encoding="utf-8").splitlines() if l.strip())
    kept = []
    acc_toks = 0
    for r in rows:
        if not r.get("stopped_eos", False):
            continue
        ids = r["token_ids"]
        if len(ids) > max_seq_len or r["comp_len"] < 16:
            continue
        kept.append(r)
        acc_toks += r["comp_len"]
        if target_asst_toks > 0 and acc_toks >= target_asst_toks:
            break
    print(f"[varloop-score] kept {len(kept)} clean EOS seqs ({acc_toks:,} asst toks) on {dev_name}", flush=True)

    model = Inkling2LoopForCausalLM.from_pretrained(VARLOOP_ID, revision=VARLOOP_REV, dtype=torch.bfloat16, device_map={"": device})
    model.eval()
    model.config.loop_num_passes = 3
    if getattr(model.config, "loop_config", None):
        model.config.loop_config["num_passes"] = 3

    saved_seqs = []
    tot_asst = 0
    tot_all = 0
    self_kls = []
    t_fwd = time.time()

    for i, r in enumerate(kept):
        ids = r["token_ids"]
        p_len = r["prompt_len"]
        x = torch.tensor([ids], dtype=torch.long, device=device)
        logits = model(input_ids=x, use_cache=False).logits[0, p_len - 1 : -1, :].float()
        logp = F.log_softmax(logits, dim=-1)
        L_asst = logp.shape[0]

        _, ti_ext = torch.topk(logp, k=k_total, dim=-1)
        final_idx = ti_ext.clone()
        in_full = (ti_ext.unsqueeze(-1) == proto_t.view(1, 1, n_proto)).any(dim=1)
        need_fix = (~in_full).any(dim=-1).nonzero(as_tuple=False).squeeze(-1)
        if need_fix.numel() > 0:
            for pos in need_fix.tolist():
                row_ids = ti_ext[pos].tolist()
                rset = set(row_ids)
                missing = [pid for pid in proto_id_list if pid not in rset]
                rep = len(row_ids) - 1
                for pid in missing:
                    while rep >= 0 and row_ids[rep] in proto_id_list:
                        rep -= 1
                    row_ids[rep] = pid
                    rep -= 1
                final_idx[pos] = torch.tensor(row_ids, dtype=torch.long, device=device)

        final_logp = logp.gather(-1, final_idx)
        sum_p = final_logp.double().exp().sum(dim=-1).clamp(max=1.0 - 1e-12)
        tail_logp = torch.log1p(-sum_p).float()

        if i < 8:
            t_lp = final_logp.to(torch.float16).float()
            kl_chk = (t_lp.exp() * (t_lp - final_logp)).sum(dim=-1) + tail_logp.exp() * (tail_logp - tail_logp)
            self_kls.append(kl_chk.abs().mean().item())

        saved_seqs.append({
            "input_ids": torch.tensor(ids, dtype=torch.int32),
            "asst_start": p_len,
            "source": r["source"],
            "effort": r["effort"],
            "top_idx": final_idx.cpu().to(torch.int32),
            "top_logp": final_logp.cpu().to(torch.float16),
            "tail_logp": tail_logp.cpu().to(torch.float32),
        })
        tot_asst += L_asst
        tot_all += len(ids)
        if (i + 1) % 100 == 0 or (i + 1) == len(kept):
            dt = time.time() - t_fwd
            print(f"[varloop-score] {i+1}/{len(kept)} | asst={tot_asst:,} ({tot_all/max(dt,1e-6):,.0f} all tok/s)", flush=True)

    out_path = Path(VARLOOP_DIR) / out_pt
    torch.save({
        "model_id": f"{VARLOOP_ID}@{VARLOOP_REV}",
        "teacher_passes": 3,
        "protocol_ids": proto_id_list,
        "k_total": k_total,
        "n_seqs": len(saved_seqs),
        "tot_asst_toks": tot_asst,
        "self_check_max_kl": max(self_kls) if self_kls else 0.0,
        "seqs": saved_seqs,
    }, out_path)
    mb = round(out_path.stat().st_size / (1024 * 1024), 1)
    gpu_tag = "B300" if "B300" in dev_name else ("B200" if "B200" in dev_name else "H200")
    rec = append_phase3_receipt(
        f"varloop_score_{out_pt}", gpu_tag, time.time() - t0,
        notes=f"gpu={dev_name} seqs={len(saved_seqs)} asst={tot_asst} ({mb} MiB)",
        metrics={"n_seqs": len(saved_seqs), "tot_asst_toks": tot_asst, "self_check_max_kl": max(self_kls) if self_kls else 0.0},
    )
    vol.commit()
    return {"out_path": str(out_path), "size_mb": mb, "tot_asst_toks": tot_asst, "receipt": rec}


@app.function(
    image=torch_img,
    gpu=["H200", "B200", "B300"],
    cpu=8,
    memory=96 * 1024,
    timeout=3600,
    volumes={VOL_PATH: vol},
    secrets=[hf_secret],
)
def train_varloop(
    run_name: str,
    cache_file: str,
    init_from_hf: str,
    pass_schedule: list[int],
    anneal_layers: list[int] | None = None,
    anneal_frac: float = 0.50,
    target_exposures: int = 400_000,
    grad_accum: int = 12,
    lr: float = 1.0e-5,
    dense_lr_mult: float = 0.5,
    wd: float = 0.0,
    proto_weight: float = 2.0,
    val_count: int = 36,
    eval_every: int = 25,
    max_minutes: float = 45.0,
    seed: int = 2026,
):
    """Train varloop student (Stage 1 20L anneal / 96E frozen-dense OR Stage 2 fixed-p4 vs multi-loop 2/3/4)."""
    t0 = time.time()
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, Inkling2LoopForCausalLM

    device = torch.device("cuda")
    dev_name = torch.cuda.get_device_name(0)
    cache = torch.load(Path(VARLOOP_DIR) / cache_file, map_location="cpu", weights_only=False)
    all_seqs = cache["seqs"]
    proto_t = torch.tensor(sorted(cache["protocol_ids"]), dtype=torch.long, device=device)
    val_count = min(val_count, max(16, len(all_seqs) // 10))
    val_seqs = all_seqs[-val_count:]
    train_seqs = all_seqs[:-val_count]
    avg_asst = sum(s["top_idx"].shape[0] for s in train_seqs) / max(len(train_seqs), 1)
    steps = max(20, int(round(target_exposures / max(avg_asst * grad_accum, 1.0))))
    print(
        f"[{run_name}] gpu={dev_name} init={init_from_hf} pass_sched={pass_schedule} anneal={anneal_layers} "
        f"train_seqs={len(train_seqs)} avg_asst={avg_asst:.1f} -> steps={steps} (target~{target_exposures:,})",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(init_from_hf)
    model = Inkling2LoopForCausalLM.from_pretrained(init_from_hf, dtype=torch.bfloat16, device_map={"": device})
    if getattr(model.config, "loop_config", None):
        model.config.loop_config["is_varloop"] = True

    def set_passes(p: int):
        model.config.loop_num_passes = p
        if getattr(model.config, "loop_config", None):
            model.config.loop_config["num_passes"] = p

    model.model.embed_tokens.weight.requires_grad_(False)
    anneal_layers = anneal_layers or []
    for li in anneal_layers:
        for p in model.model.layers[li].parameters():
            p.requires_grad_(False)
    if dense_lr_mult == 0.0:
        for name, p in model.named_parameters():
            if not (p.ndim == 3 and ("gate_up_proj" in name or "down_proj" in name)):
                p.requires_grad_(False)
        model.enable_input_require_grads()
        print(f"[{run_name}] dense_lr_mult=0.0 -> froze all dense params; training 3D experts only!", flush=True)

    alpha_box = {"val": 1.0}
    anneal_hooks = []
    for li in anneal_layers:
        def _scale_hook(mod, inp, out):
            return out * alpha_box["val"]
        anneal_hooks.append(model.model.layers[li].post_attention_convolution.register_forward_hook(_scale_hook))
        anneal_hooks.append(model.model.layers[li].post_mlp_convolution.register_forward_hook(_scale_hook))

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def compute_seq_kl(seq: dict, p: int, return_metrics: bool = False):
        set_passes(p)
        x = seq["input_ids"].unsqueeze(0).to(device=device, dtype=torch.long)
        p_len = int(seq["asst_start"])
        t_idx = seq["top_idx"].to(device=device, dtype=torch.long)
        t_lp = seq["top_logp"].to(device=device, dtype=torch.float32)
        t_tail_lp = seq["tail_logp"].to(device=device, dtype=torch.float32)

        logits = model(input_ids=x, use_cache=False).logits[0, p_len - 1 : -1, :].float()
        logp = F.log_softmax(logits, dim=-1)
        s_lp = logp.gather(-1, t_idx)
        s_sum_p = s_lp.double().exp().sum(dim=-1).clamp(max=1.0 - 1e-12)
        s_tail_lp = torch.log1p(-s_sum_p).float()

        t_p = t_lp.exp()
        t_tail_p = t_tail_lp.exp()
        kl_tok = ((t_p * (t_lp - s_lp)).sum(dim=-1) + t_tail_p * (t_tail_lp - s_tail_lp)).clamp_min(0.0)
        tgt = x[0, p_len:]
        is_proto = (tgt.unsqueeze(-1) == proto_t.unsqueeze(0)).any(dim=-1)
        if proto_weight != 1.0:
            w = torch.where(is_proto, torch.full_like(kl_tok, proto_weight), torch.ones_like(kl_tok))
            loss = (kl_tok * w).sum() / w.sum().clamp_min(1.0)
        else:
            loss = kl_tok.mean()
        if not return_metrics:
            return loss, int(kl_tok.numel())
        with torch.no_grad():
            nll = -logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            top1 = (logits.argmax(dim=-1) == t_idx[:, 0]).float()
            s_ent = -(logp.exp() * logp).sum(dim=-1)
            t_ent = -(t_p * t_lp).sum(dim=-1) - t_tail_p * t_tail_lp
            return {
                "kl_sum": kl_tok.sum().item(),
                "proto_kl_sum": kl_tok[is_proto].sum().item() if is_proto.any() else 0.0,
                "proto_n": int(is_proto.sum().item()),
                "nll_sum": nll.sum().item(),
                "top1_sum": top1.sum().item(),
                "s_ent_sum": s_ent.sum().item(),
                "t_ent_sum": t_ent.sum().item(),
                "n": int(kl_tok.numel()),
            }

    @torch.no_grad()
    def evaluate(tag: str, eval_ps: list[int]) -> dict:
        model.eval()
        out = {"tag": tag, "by_p": {}}
        for ep in eval_ps:
            acc = {k: 0.0 for k in ("kl_sum", "proto_kl_sum", "proto_n", "nll_sum", "top1_sum", "s_ent_sum", "t_ent_sum", "n")}
            for seq in val_seqs:
                m = compute_seq_kl(seq, ep, return_metrics=True)
                for k in acc:
                    acc[k] += m[k]
            n = max(acc["n"], 1.0)
            out["by_p"][str(ep)] = {
                "asst_kl": round(acc["kl_sum"] / n, 5),
                "proto_kl": round(acc["proto_kl_sum"] / max(acc["proto_n"], 1.0), 5),
                "asst_ppl": round(math.exp(min(acc["nll_sum"] / n, 20.0)), 4),
                "top1": round(acc["top1_sum"] / n, 4),
                "s_ent": round(acc["s_ent_sum"] / n, 4),
                "t_ent": round(acc["t_ent_sum"] / n, 4),
            }
            r = out["by_p"][str(ep)]
            print(
                f"[{run_name}] EVAL {tag:14s} p={ep} | asst_KL={r['asst_kl']:.5f} proto_KL={r['proto_kl']:.5f} "
                f"top1={r['top1']:.4f} ppl={r['asst_ppl']:.3f} ent={r['s_ent']:.3f}(T={r['t_ent']:.3f})",
                flush=True,
            )
        model.train()
        return out

    primary_p = max(set(pass_schedule), key=pass_schedule.count)
    all_eval_ps = sorted(set([2, 3, 4] + pass_schedule))

    if anneal_layers:
        alpha_box["val"] = 0.0
        eval_init = evaluate("step0_alpha0", all_eval_ps)
        alpha_box["val"] = 1.0
    else:
        eval_init = evaluate("step0", all_eval_ps)

    opt = FP32MasterHybridOptimizer(model, lr=lr, dense_lr_mult=dense_lr_mult, wd=wd)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_seqs))
    cursor = 0
    seen_unique = set()
    total_asst_toks = 0
    history = [eval_init]
    best_kl = eval_init["by_p"][str(primary_p)]["asst_kl"]

    run_dir = Path(RUNS_DIR) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    hf_best = run_dir / "hf_best"
    hf_final = run_dir / "hf"

    anneal_end = int(steps * anneal_frac) if anneal_layers else 0
    warmup_steps = max(6, steps // 10)
    t_train = time.time()
    model.train()

    for step in range(1, steps + 1):
        if (time.time() - t0) / 60.0 > max_minutes:
            print(f"[{run_name}] hit time cap ({max_minutes}m) cleanly at step {step-1}/{steps}", flush=True)
            break
        if anneal_layers:
            if step <= anneal_end:
                prog = (step - 1) / max(anneal_end - 1, 1)
                alpha_box["val"] = 0.5 * (1.0 + math.cos(math.pi * prog))
            else:
                alpha_box["val"] = 0.0

        if step <= warmup_steps:
            cur_lr = lr * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(steps - warmup_steps, 1)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.set_lr(cur_lr)
        opt.zero_grad()

        step_loss = 0.0
        for g_i in range(grad_accum):
            if cursor >= len(train_seqs):
                perm = rng.permutation(len(train_seqs))
                cursor = 0
            s_idx = int(perm[cursor])
            cursor += 1
            seen_unique.add(s_idx)
            p_cur = pass_schedule[((step - 1) * grad_accum + g_i) % len(pass_schedule)]
            loss, n_tok = compute_seq_kl(train_seqs[s_idx], p_cur, return_metrics=False)
            (loss / grad_accum).backward()
            step_loss += loss.item() / grad_accum
            total_asst_toks += n_tok

        gnorm = opt.clip_grad_norm_(1.0)
        opt.step()

        if step in (1, 10) or step % 20 == 0 or step == steps:
            vram = torch.cuda.max_memory_allocated() / (1 << 30)
            dt = time.time() - t_train
            print(
                f"[{run_name}] step {step:3d}/{steps} | alpha={alpha_box['val']:.3f} lr={cur_lr:.2e} "
                f"kl={step_loss:.4f} gnorm={gnorm:.2f} | asst={total_asst_toks:,} uniq={len(seen_unique)} "
                f"({total_asst_toks/max(dt,1e-6):,.0f} asst tok/s) VRAM={vram:.1f}GiB",
                flush=True,
            )

        if step % eval_every == 0 and step < steps:
            saved_a = alpha_box["val"]
            if anneal_layers:
                alpha_box["val"] = 0.0
            ev = evaluate(f"step{step}", [primary_p])
            history.append(ev)
            cur_kl = ev["by_p"][str(primary_p)]["asst_kl"]
            if (not anneal_layers or saved_a == 0.0) and cur_kl < best_kl:
                best_kl = cur_kl
                print(f"[{run_name}] new best p={primary_p} asst_KL={best_kl:.5f} at step {step}", flush=True)
            alpha_box["val"] = saved_a

    if anneal_layers:
        alpha_box["val"] = 0.0
        history.append(evaluate("pre_drop_a0", [primary_p]))
    for h in anneal_hooks:
        h.remove()
    if anneal_layers:
        physically_drop_layers(model, anneal_layers)
        torch.cuda.empty_cache()

    set_passes(primary_p)
    if getattr(model.config, "loop_config", None):
        model.config.loop_config["is_varloop"] = True
    eval_final = evaluate("final_phys", all_eval_ps)
    history.append(eval_final)

    # Save with default loop_num_passes=3 & is_varloop=True (caller overrides to 2/3/4/5 at runtime!)
    set_passes(3)
    if getattr(model.config, "loop_config", None):
        model.config.loop_config["is_varloop"] = True
    model.gradient_checkpointing_disable()
    model.save_pretrained(hf_final, safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(hf_final)

    n_params_b = round(sum(p.numel() for p in model.parameters()) / 1e9, 3)
    gpu_tag = "B300" if "B300" in dev_name else ("B200" if "B200" in dev_name else "H200")
    rec = append_phase3_receipt(
        f"varloop_train_{run_name}", gpu_tag, time.time() - t0,
        notes=f"gpu={dev_name} params={n_params_b}B sched={pass_schedule} asst={total_asst_toks}",
        metrics={"init": eval_init["by_p"], "final": eval_final["by_p"]},
    )
    res = {
        "run_name": run_name,
        "params_b": n_params_b,
        "pass_schedule": pass_schedule,
        "anneal_layers": anneal_layers,
        "total_asst_toks": total_asst_toks,
        "unique_seqs": len(seen_unique),
        "history": history,
        "hf_dir": str(hf_final),
        "receipt": rec,
    }
    (run_dir / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    vol.commit()
    return res


@app.local_entrypoint()
def main(
    action: str = "data",
    run_name: str = "varloop_s1_20L_p4",
    cache_file: str = "varloop_teacher_s1_k72.pt",
    init_from_hf: str = "/vol/runs/varloop_24L_ff1024/hf",
    pass_schedule: str = "4",
    anneal_layers: str = "4,9,14,19",
    target_exposures: int = 400_000,
    lr: float = 1.0e-5,
    dense_lr_mult: float = 0.5,
    max_prompts: int = 900,
    skip_prompts: int = 0,
    target_asst_toks: int = 260_000,
    rollout_file: str = "varloop_rollouts_s1.jsonl",
):
    if action == "data":
        print("Q8:", ensure_varloop_q8_gguf.remote())
        print("GEN:", generate_varloop_rollouts.remote(out_name=rollout_file, max_prompts=max_prompts, skip_prompts=skip_prompts))
        print("SCORE:", score_varloop_teacher.remote(rollout_file=rollout_file, out_pt=cache_file, target_asst_toks=target_asst_toks))
    elif action == "train":
        ps = [int(x) for x in pass_schedule.split(",") if x.strip()]
        al = [int(x) for x in anneal_layers.split(",") if x.strip()]
        res = train_varloop.remote(
            run_name=run_name,
            cache_file=cache_file,
            init_from_hf=init_from_hf,
            pass_schedule=ps,
            anneal_layers=al,
            target_exposures=target_exposures,
            lr=lr,
            dense_lr_mult=dense_lr_mult,
        )
        out_p = Path(f"/Users/jake/src/open_src/inkling-compress/results/varloop_{run_name}.json")
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("TRAIN DONE ->", out_p, "cost=$", res["receipt"]["estimated_usd"])
