"""Convert any compressed HuggingFace Inkling2LoopForCausalLM checkpoint on Modal Volume to GGUF + quantized variants.

Runs on cheap Modal CPU (~$0.05-$0.12 per export) so we only download compact 7-10 GiB GGUF files locally!
Supports:
  - Standard `convert_hf_to_gguf.py` from ggml-org/llama.cpp
  - `llama-quantize` with optional `--imatrix` computed on our coding+agentic calibration text
  - Custom per-tensor quant overrides (`--tensor-type`) e.g. Q4_K for experts (when FF%256==0) + Q6_K dense!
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
    MODEL_ID,
    VOL_PATH,
    append_cost_receipt,
    hf_secret,
    train_image,
    vol,
)

app = modal.App("inkling-compress-export-gguf")
image = train_image.add_local_python_source("common")

LLAMA_CPP_DIR = f"{VOL_PATH}/tools/llama.cpp"


def ensure_llama_cpp():
    """Clone and build llama-quantize and llama-imatrix once into persistent Modal Volume."""
    root = Path(LLAMA_CPP_DIR)
    quant_bin = root / "build" / "bin" / "llama-quantize"
    imatrix_bin = root / "build" / "bin" / "llama-imatrix"
    if quant_bin.exists() and imatrix_bin.exists() and (root / "convert_hf_to_gguf.py").exists():
        return root, quant_bin, imatrix_bin
    root.parent.mkdir(parents=True, exist_ok=True)
    if not (root / ".git").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(root)],
            check=True,
        )
    if not (root / "build" / "CMakeCache.txt").exists():
        subprocess.run(
            [
                "cmake",
                "-B",
                str(root / "build"),
                "-S",
                str(root),
                "-DCMAKE_BUILD_TYPE=Release",
                "-DGGML_NATIVE=OFF",
                "-DLLAMA_BUILD_TESTS=OFF",
                "-DLLAMA_BUILD_EXAMPLES=OFF",
                "-DLLAMA_BUILD_SERVER=OFF",
            ],
            check=True,
        )
    subprocess.run(
        ["cmake", "--build", str(root / "build"), "--target", "llama-quantize", "llama-imatrix", "-j", "16"],
        check=True,
    )
    return root, quant_bin, imatrix_bin


def audit_gguf_types(gguf_path: Path) -> dict:
    """Parse GGUF header and return exact tensor type counts per family (verifies no silent rule overrides)."""
    import struct

    TYPE_NAMES = {
        0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
        8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 30: "BF16",
    }

    def read_str(f):
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    def skip_val(f, vt):
        if vt in (0, 1, 7):
            f.seek(1, 1)
        elif vt in (2, 3):
            f.seek(2, 1)
        elif vt in (4, 5, 6):
            f.seek(4, 1)
        elif vt in (10, 11, 12):
            f.seek(8, 1)
        elif vt == 8:
            read_str(f)
        elif vt == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            if et in (0, 1, 7):
                f.seek(cnt, 1)
            elif et in (2, 3):
                f.seek(2 * cnt, 1)
            elif et in (4, 5, 6):
                f.seek(4 * cnt, 1)
            elif et in (10, 11, 12):
                f.seek(8 * cnt, 1)
            else:
                for _ in range(cnt):
                    skip_val(f, et)

    by_role: dict[str, dict[str, int]] = {}
    with gguf_path.open("rb") as f:
        _, _, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        for _ in range(n_kv):
            _ = read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            skip_val(f, vt)
        for _ in range(n_tensors):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            _ = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, _ = struct.unpack("<IQ", f.read(12))
            role = "other"
            for r in [
                "ffn_gate_up_exps", "ffn_down_exps", "token_embd.weight",
                "output.weight", "attn_v.weight", "attn_q.weight", "attn_k.weight", "attn_output.weight",
            ]:
                if r in name:
                    role = r
                    break
            tname = TYPE_NAMES.get(ttype, f"T{ttype}")
            by_role.setdefault(role, {})
            by_role[role][tname] = by_role[role].get(tname, 0) + 1
    return by_role


def render_imatrix_calib_text(hf_dir: str, out_txt: Path, max_rows: int = 128) -> Path:
    """Render disjoint calib_160.jsonl with native Inkling-2 chat template (low effort 0.2) for llama-imatrix."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_dir)
    calib_jsonl = Path(DATA_DIR) / "calib_160.jsonl"
    parts = []
    for i, line in enumerate(calib_jsonl.read_text(encoding="utf-8").splitlines()):
        if i >= max_rows:
            break
        row = json.loads(line)
        msgs = row["messages"]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, reasoning_effort="low")
        parts.append(text)
    out_txt.write_text("\n".join(parts), encoding="utf-8")
    print(f"[imatrix] rendered {len(parts)} native-template rows -> {out_txt} ({out_txt.stat().st_size/1024:.1f} KiB)", flush=True)
    return out_txt


@app.function(
    image=image,
    cpu=16,
    memory=96 * 1024,
    timeout=3600,
    volumes={VOL_PATH: vol},
    secrets=[hf_secret],
)
def export_hf_to_gguf(
    hf_dir: str,
    out_prefix: str,
    quant_specs: list[str] | None = None,
    keep_bf16: bool = False,
    imatrix_chunks: int = 64,
    imatrix_calib_path: str | None = None,
):
    """Convert HF checkpoint at `hf_dir` (on volume) to BF16 GGUF and quantize each spec in `quant_specs`.

    Supported specs:
      - `erisinky_q4k`  (Q4_K experts/attn/embd + Q6_K attn_v & output; Q5_0 down if ff%256!=0)
      - `erisinky_q3k`  (Q3_K experts + Q4_K attn/embd + Q6_K attn_v & output; Q4_0 down if ff%256!=0)
      - `imatrix_q3k`   (same tensor layout as `erisinky_q3k`, calibrated via `llama-imatrix`)
      - `imatrix_q4k`   (same tensor layout as `erisinky_q4k`, calibrated via `llama-imatrix`)
      - any raw llama-quantize preset like `Q4_K_M`, `Q3_K_M`, `Q2_K`
    """
    t0 = time.time()
    if quant_specs is None:
        quant_specs = ["erisinky_q4k", "Q4_K_M"]

    root, quant_bin, imatrix_bin = ensure_llama_cpp()
    out_dir = Path(EXPORTS_DIR) / out_prefix
    out_dir.mkdir(parents=True, exist_ok=True)
    bf16_path = Path("/tmp") / f"{out_prefix}-BF16.gguf"

    # Sync loop_config metadata cleanly so convert_hf_to_gguf matches sliced layer count
    cfg_path = Path(hf_dir) / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    ff = cfg.get("moe_intermediate_size") or cfg.get("intermediate_size") or cfg.get("text_config", {}).get("intermediate_size", 1152)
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
    print(f"[export] converting {hf_dir} (ff={ff}) -> {bf16_path}", flush=True)

    # Install gguf-py from llama.cpp checkout to guarantee latest Inkling2Loop metadata keys!
    subprocess.run(["pip", "install", "-q", "-e", str(root / "gguf-py")], check=True)
    subprocess.run(
        [
            "python3",
            str(root / "convert_hf_to_gguf.py"),
            hf_dir,
            "--outfile",
            str(bf16_path),
            "--outtype",
            "bf16",
        ],
        check=True,
    )
    print(f"[export] BF16 GGUF created: {bf16_path.stat().st_size / (1<<30):.2f} GiB", flush=True)

    # Compute llama-imatrix once if any requested spec uses imatrix (reuse cached imatrix if already present!)
    imatrix_file: Path | None = None
    if any(s.startswith("imatrix_") for s in quant_specs):
        imatrix_file = out_dir / f"{out_prefix}-imatrix.gguf"
        if imatrix_file.exists() and imatrix_file.stat().st_size > 1_000_000:
            print(f"[imatrix] reusing cached {imatrix_file} ({imatrix_file.stat().st_size/1e6:.1f} MB)", flush=True)
        else:
            calib_txt = Path(imatrix_calib_path) if imatrix_calib_path else render_imatrix_calib_text(hf_dir, Path("/tmp/imatrix_calib.txt"), max_rows=128)
            t_im = time.time()
            im_cmd = [
                str(imatrix_bin),
                "-m", str(bf16_path),
                "-f", str(calib_txt),
                "-o", str(imatrix_file),
                "-c", "512",
                "--chunks", str(imatrix_chunks),
                "--parse-special",
                "-t", "16",
                "-ngl", "0",
            ]
            print(f"[imatrix] running: {' '.join(im_cmd)}", flush=True)
            subprocess.run(im_cmd, check=True)
            print(f"[imatrix] done in {time.time() - t_im:.1f}s -> {imatrix_file} ({imatrix_file.stat().st_size/1e6:.1f} MB)", flush=True)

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
                "--tensor-type", "ffn_gate_up_exps\\.weight=q4_K",
                "--tensor-type", f"ffn_down_exps\\.weight={'q4_K' if ff % 256 == 0 else 'q5_0'}",
                "--tensor-type", "attn_v\\.weight=q6_K",
                str(bf16_path),
                str(q_out),
                "Q4_K_M",
                "16",
            ]
        elif base_spec == "erisinky_q4k_q40":
            cmd += [
                "--token-embedding-type", "q4_K",
                "--output-tensor-type", "q6_K",
                "--tensor-type", "ffn_gate_up_exps\\.weight=q4_K",
                "--tensor-type", "ffn_down_exps\\.weight=q4_0",
                "--tensor-type", "attn_v\\.weight=q6_K",
                str(bf16_path),
                str(q_out),
                "Q4_K_M",
                "16",
            ]
        elif base_spec == "erisinky_q3k":
            # Fixed rule order: Q4_K_M base keeps attn_{q,k,o,gate,rel,sink} at Q4_K, explicit attn_v=q6_K, experts=q3_K!
            cmd += [
                "--token-embedding-type", "q4_K",
                "--output-tensor-type", "q6_K",
                "--tensor-type", "attn_v\\.weight=q6_K",
                "--tensor-type", "ffn_gate_up_exps\\.weight=q3_K",
                "--tensor-type", f"ffn_down_exps\\.weight={'q3_K' if ff % 256 == 0 else 'q4_0'}",
                str(bf16_path),
                str(q_out),
                "Q4_K_M",
                "16",
            ]
        elif base_spec == "erisinky_q2k":
            # Uniform Q2_K on 256-aligned 3D experts (~7.74 GiB total), keeping dense attention Q4_K & attn_v/output Q6_K!
            cmd += [
                "--token-embedding-type", "q4_K",
                "--output-tensor-type", "q6_K",
                "--tensor-type", "attn_v\\.weight=q6_K",
                "--tensor-type", "ffn_gate_up_exps\\.weight=q2_K",
                "--tensor-type", f"ffn_down_exps\\.weight={'q2_K' if ff % 256 == 0 else 'q4_0'}",
                str(bf16_path),
                str(q_out),
                "Q4_K_M",
                "16",
            ]
        else:
            cmd += [str(bf16_path), str(q_out), base_spec, "16"]
        print(f"[export] running: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
        sz = round(q_out.stat().st_size / (1 << 30), 3)
        type_audit = audit_gguf_types(q_out)
        print(f"[export] -> {q_out.name}: {sz:.3f} GiB | types={type_audit}", flush=True)
        if base_spec in ("erisinky_q4k", "erisinky_q3k", "erisinky_q2k"):
            assert list(type_audit.get("attn_v.weight", {}).keys()) == ["Q6_K"], f"attn_v mismatch: {type_audit}"
            exp_t = "Q2_K" if base_spec == "erisinky_q2k" else ("Q3_K" if base_spec == "erisinky_q3k" else "Q4_K")
            assert list(type_audit.get("ffn_gate_up_exps", {}).keys()) == [exp_t], f"gu mismatch: {type_audit}"
            if ff % 256 == 0:
                assert list(type_audit.get("ffn_down_exps", {}).keys()) == [exp_t], f"dn mismatch: {type_audit}"
        exported[spec] = {"path": str(q_out), "gib": sz, "types": type_audit}

    if keep_bf16:
        dst_bf16 = out_dir / f"{out_prefix}-BF16.gguf"
        bf16_path.replace(dst_bf16)
    else:
        bf16_path.unlink(missing_ok=True)

    receipt = append_cost_receipt(
        job_name=f"export_gguf_{out_prefix}",
        gpu="cpu",
        seconds=time.time() - t0,
        cpu=16,
        memory_gib=96,
        notes=f"specs={quant_specs} imatrix_chunks={imatrix_chunks if imatrix_file else 0}",
        metrics=exported,
    )
    vol.commit()
    return {"exported": exported, "receipt": receipt}


@app.local_entrypoint()
def main(
    hf_dir: str,
    out_prefix: str,
    specs: str = "erisinky_q4k,Q4_K_M",
    imatrix_chunks: int = 64,
    keep_bf16: bool = False,
):
    res = export_hf_to_gguf.remote(
        hf_dir=hf_dir,
        out_prefix=out_prefix,
        quant_specs=specs.split(","),
        keep_bf16=keep_bf16,
        imatrix_chunks=imatrix_chunks,
    )
    print("EXPORT DONE:", json.dumps(res, indent=2))
