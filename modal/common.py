"""Shared Modal setup, image, volume, and strict cost-ledger accounting for Inkling 2 Mini compression."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

# Required in jakemannix Modal workspace (legacy image builder fails on modern wheels)
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

VOLUME_NAME = "inkling-compress-vol"
VOL_PATH = "/vol"
HF_CACHE_DIR = f"{VOL_PATH}/hf_cache"
DATA_DIR = f"{VOL_PATH}/data"
DIAG_DIR = f"{VOL_PATH}/diag"
RUNS_DIR = f"{VOL_PATH}/runs"
EXPORTS_DIR = f"{VOL_PATH}/exports"
COST_LEDGER_PATH = f"{VOL_PATH}/COST_LEDGER.jsonl"

MODEL_ID = "thinkingmachines/Inkling-2-Mini"

# Modal list prices (USD/sec, same table as anyalignment-deploy/arete-realignment)
GPU_USD_PER_SEC = {
    "B300": 0.001972,
    "B200": 0.001736,
    "H200": 0.001261,
    "H100": 0.001097,
    "A100-80GB": 0.000694,
    "L4": 0.000222,
    "cpu": 0.0,
}
CPU_USD_PER_SEC = 0.0000131
MEM_USD_PER_SEC = 0.00000222


def estimate_usd(gpu: str, seconds: float, cpu: int = 8, memory_gib: int = 96) -> float:
    rate = GPU_USD_PER_SEC.get(gpu, 0.0015) + cpu * CPU_USD_PER_SEC + memory_gib * MEM_USD_PER_SEC
    return round(rate * seconds, 4)


def append_cost_receipt(
    *,
    job_name: str,
    gpu: str,
    seconds: float,
    cpu: int,
    memory_gib: int,
    notes: str = "",
    metrics: dict | None = None,
) -> dict:
    cost = estimate_usd(gpu, seconds, cpu, memory_gib)
    receipt = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "job_name": job_name,
        "gpu": gpu,
        "cpu": cpu,
        "memory_gib": memory_gib,
        "seconds": round(seconds, 2),
        "estimated_usd": cost,
        "notes": notes,
        "metrics": metrics or {},
    }
    ledger = Path(COST_LEDGER_PATH)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8") as f:
        f.write(json.dumps(receipt) + "\n")
    total_usd = 0.0
    for line in ledger.read_text(encoding="utf-8").splitlines():
        if line.strip():
            total_usd += json.loads(line).get("estimated_usd", 0.0)
    receipt["cumulative_usd"] = round(total_usd, 4)
    print(
        f"[COST RECEIPT] job={job_name} gpu={gpu} elapsed={seconds:.1f}s "
        f"cost=${cost:.4f} cumulative=${total_usd:.4f}",
        flush=True,
    )
    return receipt


vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface")

train_image = (
    modal.Image.from_registry("python:3.12-slim-bookworm")
    .apt_install("git", "build-essential", "cmake", "curl")
    .pip_install("torch==2.15.0")
    .pip_install(
        "transformers==5.24.1",
        "accelerate>=1.6.0",
        "safetensors>=0.5.0",
        "huggingface_hub>=1.0.0",
        "hf_transfer",
        "datasets>=3.0.0",
        "numpy>=2.0.0",
        "scipy",
        "sentencepiece",
        "tiktoken",
        "gguf",
    )
    .env(
        {
            "HF_HOME": HF_CACHE_DIR,
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        }
    )
)

cuda_llama_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .run_commands(
        "sed -i 's|http://archive.ubuntu.com/ubuntu|https://mirrors.kernel.org/ubuntu|g; "
        "s|http://security.ubuntu.com/ubuntu|https://mirrors.kernel.org/ubuntu|g' /etc/apt/sources.list.d/ubuntu.sources"
    )
    .apt_install("git", "build-essential", "cmake", "ninja-build", "curl", "libcurl4-openssl-dev")
    .pip_install(
        "torch==2.15.0",
        "transformers==5.24.1",
        "safetensors>=0.5.0",
        "huggingface_hub>=1.0.0",
        "numpy>=2.0.0",
        "sentencepiece",
        "tiktoken",
        "gguf",
    )
    .env(
        {
            "HF_HOME": HF_CACHE_DIR,
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)
