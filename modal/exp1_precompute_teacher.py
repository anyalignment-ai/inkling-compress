"""Precompute packed training chunks + exact top-64 teacher logprobs on Modal Volume.

Eliminates teacher VRAM (52 GB) and teacher forward FLOPs during all Phase 1 & Phase 2 student
distillation / annealing / healing runs, cutting training cost by >2x and making all method
comparisons strictly apples-to-apples.

Estimated cost: ~$0.35-$0.50 on 1x H200 for ~800K tokens (~800 packed 1024-tok chunks).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

from common import (
    DATA_DIR,
    MODEL_ID,
    VOL_PATH,
    append_cost_receipt,
    hf_secret,
    train_image,
    vol,
)

app = modal.App("inkling-compress-precompute-teacher")
image = train_image.add_local_python_source("common")


@app.function(
    image=image,
    gpu="H200",
    cpu=8,
    memory=96 * 1024,
    timeout=3600,
    volumes={VOL_PATH: vol},
    secrets=[hf_secret],
)
def precompute_teacher_chunks(
    max_chunks: int = 800,
    chunk_len: int = 1024,
    top_k: int = 64,
    out_name: str = "teacher_chunks_800x1024_k64.pt",
):
    t0 = time.time()
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, Inkling2LoopForCausalLM

    torch.set_grad_enabled(False)
    device = torch.device("cuda")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    eos_id = tokenizer.eos_token_id
    src_path = Path(DATA_DIR) / "train_mix.jsonl"

    # Pack tokenized conversations cleanly into fixed chunk_len sequences (zero padding!)
    chunks: list[list[int]] = []
    buf: list[int] = []
    source_counts: dict[str, int] = {}
    for line in src_path.read_text(encoding="utf-8").splitlines():
        if len(chunks) >= max_chunks:
            break
        row = json.loads(line)
        src = row.get("source", "unknown")
        msgs = row["messages"]
        try:
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        except Exception:
            text = "\n\n".join(f"{m['role']}: {m['content']}" for m in msgs)
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) < 32:
            continue
        ids = ids[: chunk_len - 1] + [eos_id]
        source_counts[src] = source_counts.get(src, 0) + 1
        buf.extend(ids)
        while len(buf) >= chunk_len and len(chunks) < max_chunks:
            chunks.append(buf[:chunk_len])
            buf = buf[chunk_len:]

    n_chunks = len(chunks)
    print(f"[precompute] packed {n_chunks} chunks x {chunk_len} = {n_chunks*chunk_len:,} toks | sources={source_counts}", flush=True)

    input_ids = torch.tensor(chunks, dtype=torch.int32)  # (N, L)
    # Predict positions 0..L-2 -> targets 1..L-1
    top_idx = torch.empty((n_chunks, chunk_len - 1, top_k), dtype=torch.int32)
    top_logp = torch.empty((n_chunks, chunk_len - 1, top_k), dtype=torch.float16)

    model = Inkling2LoopForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map={"": device},
    )
    model.eval()

    bs = 4
    t_fwd = time.time()
    for i0 in range(0, n_chunks, bs):
        i1 = min(i0 + bs, n_chunks)
        x = input_ids[i0:i1].to(device=device, dtype=torch.long)
        out = model(input_ids=x, use_cache=False)
        logits = out.logits[:, :-1, :].float()  # (B, L-1, V)
        logp = F.log_softmax(logits, dim=-1)
        tv, ti = torch.topk(logp, k=top_k, dim=-1)
        top_idx[i0:i1] = ti.cpu().to(torch.int32)
        top_logp[i0:i1] = tv.cpu().to(torch.float16)
        if (i0 // bs) % 25 == 0 or i1 == n_chunks:
            dt = time.time() - t_fwd
            tps = (i1 * chunk_len) / max(dt, 1e-6)
            print(f"[precompute] {i1}/{n_chunks} chunks ({tps:,.0f} tok/s, {dt:.1f}s)", flush=True)

    out_path = Path(DATA_DIR) / out_name
    torch.save(
        {
            "input_ids": input_ids,
            "top_idx": top_idx,
            "top_logp": top_logp,
            "chunk_len": chunk_len,
            "top_k": top_k,
            "source_counts": source_counts,
        },
        out_path,
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[precompute] saved {out_path} ({size_mb:.1f} MiB)", flush=True)

    receipt = append_cost_receipt(
        job_name=f"precompute_teacher_{n_chunks}x{chunk_len}",
        gpu="H200",
        seconds=time.time() - t0,
        cpu=8,
        memory_gib=96,
        notes=f"{n_chunks*chunk_len} tokens, top-{top_k}, {size_mb:.1f} MiB",
    )
    vol.commit()
    return {"out_path": str(out_path), "size_mb": round(size_mb, 1), "n_chunks": n_chunks, "receipt": receipt}


@app.local_entrypoint()
def main(max_chunks: int = 800, chunk_len: int = 1024, out_name: str = "teacher_chunks_800x1024_k64.pt"):
    res = precompute_teacher_chunks.remote(max_chunks=max_chunks, chunk_len=chunk_len, out_name=out_name)
    print("PRECOMPUTE DONE:", res)
