"""Run exact local eval_suite.py (64 HE+ / 48 MBPP+ / 60 xLAM / 12 AgentBench) in parallel across Modal H100s.

Uses the EXACT same eval/eval_suite.py, eval/agent_bench.py, eval/benchmarks/*, and docs/varloop_chat_template.jinja
files as local macOS runs. Fans out 1 model/config per H100 container via `.map()` so all 12 configs finish in ~7 minutes!
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

from common import VOL_PATH, cuda_llama_image, vol
from varloop_stage0 import append_phase3_receipt

CUDA_BIN_DIR = f"{VOL_PATH}/tools/llama.cpp/build_cuda/bin"
REMOTE_EVAL_DIR = f"{VOL_PATH}/evals_p3"

app = modal.App("inkling-compress-eval-remote")
image = (
    cuda_llama_image
    .add_local_python_source("common", "phase2_train", "varloop_stage0")
    .add_local_dir("/Users/jake/src/open_src/inkling-compress/eval", "/app/eval")
    .add_local_file(
        "/Users/jake/src/open_src/inkling-compress/docs/varloop_chat_template.jinja",
        "/app/docs/varloop_chat_template.jinja",
    )
)


@app.function(
    image=image,
    gpu=["H100", "H200"],
    cpu=16,
    memory=64 * 1024,
    timeout=1800,
    volumes={VOL_PATH: vol},
)
def run_eval_one(job: dict) -> dict:
    """Execute one eval_suite.py job on a dedicated Modal H100/H200 and persist result to /vol/evals_p3."""
    t0 = time.time()
    name = job["name"]
    vdir = Path(REMOTE_EVAL_DIR)
    cached = vdir / f"{name}.json"
    if cached.exists() and not job.get("force", False):
        data = json.loads(cached.read_text(encoding="utf-8"))
        print(f"[CACHED] {name} | COMP={data['composite_avg']*100:.2f}%", flush=True)
        return {"name": name, "data": data, "receipt": {"estimated_usd": 0.0, "seconds": 0.0, "cached": True}}
    out_dir = Path("/tmp/eval_results")
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{CUDA_BIN_DIR}:{env.get('LD_LIBRARY_PATH', '')}"
    env["INKLING_EVAL_ROOT"] = "/app"
    env["INKLING_RESULTS_DIR"] = str(out_dir)
    env["LLAMA_SERVER_BIN"] = f"{CUDA_BIN_DIR}/llama-server"
    env["LLAMA_BENCH_BIN"] = f"{CUDA_BIN_DIR}/llama-bench"

    cmd = [
        "python3", "/app/eval/eval_suite.py",
        "--name", name,
        "--model", job["model"],
        "--effort", job.get("effort", "low"),
        "--he-limit", str(job.get("he_limit", 64)),
        "--mbpp-limit", str(job.get("mbpp_limit", 48)),
        "--xlam-limit", str(job.get("xlam_limit", 60)),
        "--parallel", str(job.get("parallel", 16)),
        "--skip-bench",
    ]
    for kv in job.get("override_kv", []):
        cmd.extend(["--override-kv", kv])
    if job.get("use_varloop_template"):
        cmd.extend(["--chat-template-file", "/app/docs/varloop_chat_template.jinja"])

    print(f"\n========== REMOTE EVAL: {name} ==========", flush=True)
    r = subprocess.run(cmd, env=env)
    assert r.returncode == 0, f"eval_suite failed for {name} (rc={r.returncode})"
    data = json.loads((out_dir / f"{name}.json").read_text(encoding="utf-8"))
    slog = (out_dir / f"{name}.server.log").read_text(encoding="utf-8", errors="ignore")
    data["server_cancels"] = slog.count("cancel task")
    data["override_kv"] = job.get("override_kv", [])

    # Save persistently to volume immediately
    vdir = Path(REMOTE_EVAL_DIR)
    vdir.mkdir(parents=True, exist_ok=True)
    (vdir / f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")

    rec = append_phase3_receipt(
        job_name=f"eval_{name}",
        gpu="H100",
        seconds=time.time() - t0,
        notes=f"HE={data['humaneval_plus']['pass_at_1']*100:.1f}% MBPP={data['mbpp_plus']['pass_at_1']*100:.1f}% xLAM={data['xlam_tools']['exact_acc']*100:.1f}% AB={data['agent_bench']['pass_rate']*100:.1f}% COMP={data['composite_avg']*100:.2f}%",
        metrics={"composite_avg": data["composite_avg"], "cancels": data["server_cancels"]},
    )
    vol.commit()
    print(
        f"[DONE] {name:34s} | HE={data['humaneval_plus']['pass_at_1']*100:5.1f}% "
        f"MBPP={data['mbpp_plus']['pass_at_1']*100:5.1f}% "
        f"xLAM={data['xlam_tools']['exact_acc']*100:5.1f}% "
        f"AB={data['agent_bench']['pass_rate']*100:5.1f}% | "
        f"COMP={data['composite_avg']*100:5.2f}% | cancels={data['server_cancels']} | ${rec['estimated_usd']:.2f}",
        flush=True,
    )
    return {"name": name, "data": data, "receipt": rec}


@app.local_entrypoint()
def main(spec_json: str):
    jobs = json.loads(Path(spec_json).read_text(encoding="utf-8"))
    local_dir = Path("/Users/jake/src/open_src/inkling-compress/results/evals")
    local_dir.mkdir(parents=True, exist_ok=True)
    tot_usd = 0.0
    rows = []
    for res in run_eval_one.map(jobs, order_outputs=False):
        name = res["name"]
        data = res["data"]
        rec = res["receipt"]
        tot_usd += rec["estimated_usd"]
        p = local_dir / f"{name}.json"
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        rows.append((name, data, rec["estimated_usd"]))
        print(
            f"[SAVED] {name:34s} | HE={data['humaneval_plus']['pass_at_1']*100:5.1f}% "
            f"MBPP={data['mbpp_plus']['pass_at_1']*100:5.1f}% "
            f"xLAM={data['xlam_tools']['exact_acc']*100:5.1f}% "
            f"AB={data['agent_bench']['pass_rate']*100:5.1f}% | "
            f"COMP={data['composite_avg']*100:5.2f}% | ${rec['estimated_usd']:.2f}",
            flush=True,
        )
    print(f"\n=== ALL {len(rows)} REMOTE EVALS COMPLETE | TOTAL COST: ${tot_usd:.2f} ===", flush=True)
