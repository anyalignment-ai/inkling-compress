"""Build CUDA llama.cpp tools (llama-server, llama-imatrix, llama-quantize) once into /vol/tools/llama.cpp/build_cuda,
and run fast GPU-accelerated imatrix + GGUF quantization (~$0.20-$0.30 per checkpoint instead of 2.75 hours on CPU!).
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

from common import (
    DATA_DIR,
    EXPORTS_DIR,
    VOL_PATH,
    append_cost_receipt,
    cuda_llama_image,
    hf_secret,
    vol,
)
from export_to_gguf import audit_gguf_types, render_imatrix_calib_text

app = modal.App("inkling-compress-cuda-llama")
image = cuda_llama_image.add_local_python_source("common", "export_to_gguf")

LLAMA_CPP_DIR = f"{VOL_PATH}/tools/llama.cpp"
CUDA_BUILD_DIR = f"{LLAMA_CPP_DIR}/build_cuda"


@app.function(
    image=image,
    cpu=16,
    memory=64 * 1024,
    timeout=1800,
    volumes={VOL_PATH: vol},
)
def build_cuda_llama(force: bool = False):
    """Compile llama-quantize, llama-imatrix, and llama-server with CUDA (sm_90 + sm_100) on cheap CPU!"""
    t0 = time.time()
    root = Path(LLAMA_CPP_DIR)
    bdir = Path(CUDA_BUILD_DIR)
    bins = [bdir / "bin" / name for name in ("llama-quantize", "llama-imatrix", "llama-server")]
    if not force and all(b.exists() for b in bins):
        print("[cuda-build] already built:", [str(b) for b in bins], flush=True)
        return {"status": "cached"}

    if not (root / ".git").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(root)],
            check=True,
        )

    env = os.environ.copy()
    stubs = "/usr/local/cuda/lib64/stubs"
    # On CPU build hosts, libcuda.so.1 doesn't exist; symlink stub so ld links cleanly against real driver at GPU runtime!
    stub_dir = Path("/tmp/cuda_stubs")
    stub_dir.mkdir(exist_ok=True)
    for link_name in ("libcuda.so", "libcuda.so.1"):
        p = stub_dir / link_name
        if not p.exists():
            p.symlink_to(f"{stubs}/libcuda.so")
    env["LIBRARY_PATH"] = f"{stub_dir}:{stubs}:{env.get('LIBRARY_PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{stub_dir}:{stubs}:{env.get('LD_LIBRARY_PATH', '')}"

    subprocess.run(
        [
            "cmake",
            "-G", "Ninja",
            "-B", str(bdir),
            "-S", str(root),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DGGML_CUDA=ON",
            "-DCMAKE_CUDA_ARCHITECTURES=90;100",
            "-DGGML_NATIVE=OFF",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_SERVER=ON",
            f"-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,{stub_dir}",
            f"-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-rpath-link,{stub_dir}",
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        ["cmake", "--build", str(bdir), "--target", "llama-quantize", "llama-imatrix", "llama-server", "-j", "16"],
        check=True,
        env=env,
    )
    for b in bins:
        assert b.exists(), f"missing built binary {b}"
    receipt = append_cost_receipt(
        job_name="build_cuda_llama_cpp",
        gpu="cpu",
        seconds=time.time() - t0,
        cpu=16,
        memory_gib=64,
        notes="compiled llama-quantize, llama-imatrix, llama-server for sm_90;sm_100",
    )
    vol.commit()
    return {"status": "built", "receipt": receipt}


@app.function(
    image=image,
    gpu=["H100", "H200"],
    cpu=16,
    memory=96 * 1024,
    timeout=3600,
    volumes={VOL_PATH: vol},
    secrets=[hf_secret],
)
def export_with_cuda_imatrix(
    hf_dir: str,
    out_prefix: str,
    quant_specs: list[str] | None = None,
    imatrix_chunks: int = 96,
    keep_bf16: bool = False,
):
    """Convert HF -> BF16 GGUF, run fast GPU llama-imatrix (~20s!), and quantize all specs with tensor-type assertions."""
    t0 = time.time()
    import torch

    if quant_specs is None:
        quant_specs = ["erisinky_q3k", "imatrix_q3k"]

    root = Path(LLAMA_CPP_DIR)
    bdir = Path(CUDA_BUILD_DIR)
    quant_bin = bdir / "bin" / "llama-quantize"
    imatrix_bin = bdir / "bin" / "llama-imatrix"
    assert quant_bin.exists() and imatrix_bin.exists(), "Run build_cuda_llama first!"

    out_dir = Path(EXPORTS_DIR) / out_prefix
    out_dir.mkdir(parents=True, exist_ok=True)
    bf16_path = Path("/tmp") / f"{out_prefix}-BF16.gguf"

    # Stage config.json in /tmp symlinked HF dir so we never mutate /vol checkpoint in place!
    cfg_path = Path(hf_dir) / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    ff = cfg.get("moe_intermediate_size") or cfg.get("intermediate_size") or 1152
    if "loop_layer_index_start" in cfg:
        prev_lc = cfg.get("loop_config") or {}
        cfg["loop_config"] = {
            "core_start": cfg["loop_layer_index_start"],
            "core_end": cfg["loop_layer_index_end"],
            "num_passes": cfg.get("loop_num_passes", prev_lc.get("num_passes", 3)),
            "gate_rank": cfg.get("loop_gate_rank", prev_lc.get("gate_rank", 64)),
            "is_varloop": bool(prev_lc.get("is_varloop", cfg.get("is_varloop", False))),
        }
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    subprocess.run(["pip", "install", "-q", "-e", str(root / "gguf-py")], check=True)
    t_conv = time.time()
    subprocess.run(
        ["python3", str(root / "convert_hf_to_gguf.py"), hf_dir, "--outfile", str(bf16_path), "--outtype", "bf16"],
        check=True,
    )
    print(f"[gpu-export] BF16 GGUF ready in {time.time()-t_conv:.1f}s ({bf16_path.stat().st_size/(1<<30):.2f} GiB)", flush=True)

    imatrix_file: Path | None = None
    if any(s.startswith("imatrix_") for s in quant_specs):
        calib_txt = render_imatrix_calib_text(hf_dir, Path("/tmp/imatrix_calib.txt"), max_rows=160)
        imatrix_file = out_dir / f"{out_prefix}-imatrix.gguf"
        t_im = time.time()
        im_cmd = [
            str(imatrix_bin),
            "-m", str(bf16_path),
            "-f", str(calib_txt),
            "-o", str(imatrix_file),
            "-c", "512",
            "--chunks", str(imatrix_chunks),
            "--parse-special",
            "-ngl", "99",
            "-t", "16",
        ]
        print(f"[gpu-imatrix] running: {' '.join(im_cmd)}", flush=True)
        subprocess.run(im_cmd, check=True)
        print(f"[gpu-imatrix] DONE in {time.time()-t_im:.1f}s -> {imatrix_file} ({imatrix_file.stat().st_size/1e6:.1f} MB)", flush=True)

    exported = {}
    for spec in quant_specs:
        q_out = out_dir / f"{out_prefix}-{spec}.gguf"
        use_im = spec.startswith("imatrix_")
        base_spec = spec.replace("imatrix_", "erisinky_") if use_im else spec
        cmd = [str(quant_bin)]
        if use_im:
            assert imatrix_file is not None and imatrix_file.exists()
            cmd += ["--imatrix", str(imatrix_file)]
        if base_spec == "erisinky_q4k":
            cmd += [
                "--token-embedding-type", "q4_K",
                "--output-tensor-type", "q6_K",
                "--tensor-type", "attn_v\\.weight=q6_K",
                "--tensor-type", "ffn_gate_up_exps\\.weight=q4_K",
                "--tensor-type", f"ffn_down_exps\\.weight={'q4_K' if ff % 256 == 0 else 'q5_0'}",
                str(bf16_path), str(q_out), "Q4_K_M", "16",
            ]
        elif base_spec == "erisinky_q3k":
            cmd += [
                "--token-embedding-type", "q4_K",
                "--output-tensor-type", "q6_K",
                "--tensor-type", "attn_v\\.weight=q6_K",
                "--tensor-type", "ffn_gate_up_exps\\.weight=q3_K",
                "--tensor-type", f"ffn_down_exps\\.weight={'q3_K' if ff % 256 == 0 else 'q4_0'}",
                str(bf16_path), str(q_out), "Q4_K_M", "16",
            ]
        elif base_spec == "erisinky_q2k":
            cmd += [
                "--token-embedding-type", "q4_K",
                "--output-tensor-type", "q6_K",
                "--tensor-type", "attn_v\\.weight=q6_K",
                "--tensor-type", "ffn_gate_up_exps\\.weight=q2_K",
                "--tensor-type", f"ffn_down_exps\\.weight={'q2_K' if ff % 256 == 0 else 'q4_0'}",
                str(bf16_path), str(q_out), "Q4_K_M", "16",
            ]
        elif base_spec == "erisinky_q3k_mix8":
            # Sensitivity-guided mixed Q4_K / Q3_K: promote the top-8 MLP-bypass-KL layers
            # (L0, L14, L15, L16, L17, L21, L22, L23 = 68.5% of total MLP sensitivity; 4 are 3x-looped!) to Q4_K.
            cmd += [
                "--token-embedding-type", "q4_K",
                "--output-tensor-type", "q6_K",
                "--tensor-type", "attn_v\\.weight=q6_K",
                "--tensor-type", "blk\\.(0|14|15|16|17|21|22|23)\\.ffn_(gate_up|down)_exps\\.weight=q4_K",
                "--tensor-type", "ffn_gate_up_exps\\.weight=q3_K",
                "--tensor-type", f"ffn_down_exps\\.weight={'q3_K' if ff % 256 == 0 else 'q4_0'}",
                str(bf16_path), str(q_out), "Q4_K_M", "16",
            ]
        else:
            cmd += [str(bf16_path), str(q_out), base_spec, "16"]
        print(f"[gpu-export] running: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
        sz = round(q_out.stat().st_size / (1 << 30), 3)
        type_audit = audit_gguf_types(q_out)
        print(f"[gpu-export] -> {q_out.name}: {sz:.3f} GiB | types={type_audit}", flush=True)
        if base_spec in ("erisinky_q4k", "erisinky_q3k", "erisinky_q2k"):
            assert list(type_audit.get("attn_v.weight", {}).keys()) == ["Q6_K"], f"attn_v mismatch: {type_audit}"
            exp_t = "Q2_K" if base_spec == "erisinky_q2k" else ("Q3_K" if base_spec == "erisinky_q3k" else "Q4_K")
            assert list(type_audit.get("ffn_gate_up_exps", {}).keys()) == [exp_t], f"gu mismatch: {type_audit}"
            if ff % 256 == 0:
                assert list(type_audit.get("ffn_down_exps", {}).keys()) == [exp_t], f"dn mismatch: {type_audit}"
        elif base_spec == "erisinky_q3k_mix8":
            assert list(type_audit.get("attn_v.weight", {}).keys()) == ["Q6_K"], f"attn_v mismatch: {type_audit}"
            assert type_audit.get("ffn_gate_up_exps", {}).get("Q4_K") == 8, f"mix8 gu Q4_K count mismatch: {type_audit}"
            assert type_audit.get("ffn_gate_up_exps", {}).get("Q3_K") == 16, f"mix8 gu Q3_K count mismatch: {type_audit}"
            if ff % 256 == 0:
                assert type_audit.get("ffn_down_exps", {}).get("Q4_K") == 8, f"mix8 dn Q4_K count mismatch: {type_audit}"
                assert type_audit.get("ffn_down_exps", {}).get("Q3_K") == 16, f"mix8 dn Q3_K count mismatch: {type_audit}"
        exported[spec] = {"path": str(q_out), "gib": sz, "types": type_audit}

    if keep_bf16:
        bf16_path.replace(out_dir / f"{out_prefix}-BF16.gguf")
    else:
        bf16_path.unlink(missing_ok=True)

    dev_name = torch.cuda.get_device_name(0)
    gpu_tag = "B300" if "B300" in dev_name else ("B200" if "B200" in dev_name else ("H200" if "H200" in dev_name else "H100"))
    receipt = append_cost_receipt(
        job_name=f"gpu_export_{out_prefix}",
        gpu=gpu_tag,
        seconds=time.time() - t0,
        cpu=16,
        memory_gib=96,
        notes=f"gpu={dev_name} specs={quant_specs} imatrix_chunks={imatrix_chunks}",
        metrics=exported,
    )
    vol.commit()
    return {"exported": exported, "receipt": receipt}


@app.local_entrypoint()
def main(
    action: str = "build_and_export",
    hf_dir: str = "/vol/runs/zs_128e_ff1024/hf",
    out_prefix: str = "zs_128e_ff1024",
    specs: str = "erisinky_q3k,imatrix_q3k",
    imatrix_chunks: int = 96,
):
    if action in ("build", "build_and_export"):
        b = build_cuda_llama.remote()
        print("BUILD:", b)
    if action in ("export", "build_and_export"):
        res = export_with_cuda_imatrix.remote(
            hf_dir=hf_dir,
            out_prefix=out_prefix,
            quant_specs=specs.split(","),
            imatrix_chunks=imatrix_chunks,
        )
        print("EXPORT DONE:", json.dumps(res, indent=2))
