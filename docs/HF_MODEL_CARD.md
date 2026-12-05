---
base_model: thinkingmachines/Inkling-2-Mini
tags:
  - gguf
  - inkling2
  - moe
  - quantization
  - pruning
  - apple-silicon
license: apache-2.0
---

# Inkling-2-Mini Compressed GGUFs

Smaller GGUF builds of [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) made by trimming ~11% of each MoE expert's width (`1152 -> 1024`), quantizing experts to uniform `Q2_K` or `Q3_K`, and lightly retuning the model around the quantized weights.

**Hardware target:** 12–16 GB GPUs and 16 GB Apple Silicon Macs. The smallest build is `7.74 GiB` on disk, which is **not** realistically usable on 8 GB cards once KV cache and runtime overhead are counted (`~8.4–11 GiB` total depending on backend and context length).

All files are standard GGUF v3 using stock `llama.cpp` quant types (`Q2_K`/`Q3_K` experts, `Q4_K`/`Q6_K` attention, `F32` norms/routers). They run out of the box in recent `llama.cpp`, and much faster on Apple Silicon via [`jakemannix/erisinky`](https://github.com/jakemannix/erisinky) (`feat/m1-m4-and-compressed-models`).

## Which file to pick

| File | Size | Target memory | SWE-bench (12 tasks) | Loop stress test (28 trials) | M4 Max decode (`erisinky`) |
|---|---:|---|---:|---:|---:|
| **`Inkling-2-Mini-FF1024-Q2_K-v2.gguf`** | `7.74 GiB` | 12–16 GB GPU / 16 GB Mac | **9/12** (`1` loop) | **4/28** (`0/12` clean) | ~64 tok/s |
| **`Inkling-2-Mini-FF1024-Q3_K-v2.gguf`** | `9.80 GiB` | 16 GB GPU or Mac | **8/12** (`0` loops) | **2/28** (`0/12` clean) | ~56 tok/s |

- **Start with `Q2_K-v2`** if you want the smallest footprint and fastest speed (including 12 GB cards).
- **Pick `Q3_K-v2`** if you have 16 GB+ and want extra 3-bit headroom and the lowest repetition-loop rate.

*(Both `v2` models keep the exact 2-bit/3-bit experts frozen and retune only the attention layers and `F32` control weights to recover long-context balance and suppress thinking repetition loops.)*

## How they compare

Evaluated on 12 real-repo GitHub bug-fix tasks across Rust (`tokio`), C (`redis`), Go (`prometheus`), and Python (`sympy`) using official Docker test suites (`effort=0.9`, `temp=1.0`, `-n 24576`, `1800s` cap per task, no runtime loop-breaker). With `n=12`, expect ~1–2 tasks of run-to-run sampling variance.

| Model | Size | Backend / mode | Solved | `-n 24576` loops | Loop test (28) |
|---|---:|---|---:|---:|---:|
| `Inkling-2-Mini-Q8_0` | `25.9 GiB` | `llama-server` | 8/12 | 0/12 | — |
| `Inkling-2-Mini-Q4_K_M` | `16.3 GiB` | `erisinky` base / `--fast` | 8/12 · 9/12 | 0/12 | 12/28 |
| `unsloth UD-Q2_K_XL` | `8.5 GiB` | `llama-server` | 6/12 | 0/12 | 15/28 |
| `FF1024-Q2_K` (`v1`, before retuning) | `7.74 GiB` | `erisinky` base / `--fast` | 6/12 · 7/12 | 1/12 · 2/12 | 15/28 |
| **`FF1024-Q2_K-v2`** | **`7.74 GiB`** | `erisinky` base + lossless DSpark | **9/12** | 1/12 | **4/28** |
| **`FF1024-Q3_K-v2`** | **`9.80 GiB`** | `erisinky` base + lossless DSpark | **8/12** | **0/12** | **2/28** |

Quick coding and tool-use sanity checks (`effort=low`, `llama-server`):
- **`Q2_K-v2`**: `32/32` HumanEval+, `25/32` MBPP+, `85%` xLAM exact (`95%` valid JSON), `11/12` multi-turn AgentBench.
- **`Q3_K-v2`**: `30/32` HumanEval+, `24/32` MBPP+, `90%` xLAM exact (`97.5%` valid JSON), `12/12` multi-turn AgentBench (`0` tool errors).

## How they were built

1. **Width pruning (`1152 -> 1024`):** Dropped the least important 11% of neurons per expert while keeping all 24 layers and 128 experts intact. `1024` also aligns cleanly with `Q2_K`/`Q3_K` 256-weight quantization blocks.
2. **Expert healing & quantization:** Lightly distilled the pruned experts against the original teacher, then quantized with a long-context (`8K`) importance matrix (plus frozen-grid GPTQ rounding on `Q2_K`).
3. **Frozen-expert retuning (`v2`):** Locked all 48 quantized expert tensors byte-for-byte and lightly retuned only the attention projections and `F32` routers/norms on mixed short code/tool and `4K` high-effort traces, followed by a brief penalty on 3+ consecutive verbatim repeats inside thinking blocks. This cuts thinking loops without altering normal output sharpness.

## Running locally

### `llama.cpp` (works out of the box)
Requires a recent build with `inkling2_loop` support (tested with `llama.cpp` `1.1.0`, build `12774`):

```bash
llama-server -m Inkling-2-Mini-FF1024-Q2_K-v2.gguf --jinja -c 16384 -ngl 99
```

*(Note: older Ollama builds without `inkling2_loop` support cannot load `Inkling-2-Mini` yet; nothing in these quants changes compatibility.)*

### `erisinky` (faster on Apple Silicon M1–M5)
Use [`jakemannix/erisinky`](https://github.com/jakemannix/erisinky) branch `feat/m1-m4-and-compressed-models` for native `Q2_K`/`Q3_K` Metal kernels, sparse `256K` KV4 cache, and speculative decoding (`DSpark` reuses the stock `mtp.safetensors` drafter):

```bash
./target/release/inkling run \
  -m Inkling-2-Mini-FF1024-Q2_K-v2.gguf \
  -c 16384 --effort low -p "Write a Rust ring buffer."
```

If you use `.ikv` precomputed KV caches with `v2`, **repack them** — the `v2` builds update attention weights, so `v1` `.ikv` files will not match.

## Caveats

- Because `v2` models resist getting stuck, they tend to explore longer on hard multi-turn tasks when run with unrestricted thinking (`effort=0.9`). Passing `--fast` in `erisinky` cuts thinking length substantially (`~2–3×` faster wall time in spot checks) and works cleanly with the `v2` weights.
- `Q2_K-v2` still hit one `-n 24576` loop at `164K` context on a hard Go task (`prometheus-11859`), while `Q3_K-v2` had zero across all 12 tasks.

<details>
<summary>Earlier builds (v1 — prior to long-context anti-loop retuning)</summary>

| File | Size | Notes | HE+ | MBPP+ | xLAM exact | AgentBench |
|---|---:|---|---:|---:|---:|---:|
| `Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf` | `7.74 GiB` | Superseded by `Q2_K-v2` | 87.5% (64) | 72.9% (48) | 88.3% (60) | 12/12 |
| `Inkling-2-Mini-FF1024-Healed-imatrix-Q3_K.gguf` | `9.80 GiB` | Superseded by `Q3_K-v2` | 89.6% (164) | 79.7% (64) | 80.0% (80) | 11/12 |
| `Inkling-2-Mini-FF1024-ZS-imatrix-Q3_K.gguf` | `9.80 GiB` | Unhealed width-sliced `Q3_K` | 90.8% (164) | 79.7% (64) | 80.0% (80) | 12/12 |
| `Inkling-2-Mini-FF1024-ZS-imatrix-Q2_K.gguf` | `7.74 GiB` | Unhealed width-sliced `Q2_K` | 92.2% (64) | 64.6% (48) | 86.7% (60) | 11/12 |
| `Inkling-2-Mini-FF1024-QAD-Q2_K.gguf` | `7.74 GiB` | Experimental QAD `Q2_K` | 89.1% (64) | 77.1% (48) | 83.3% (60) | 11/12 |
| `Inkling-2-Mini-96E-FF1024-Healed-imatrix-Q3_K.gguf` | `7.62 GiB` | 96-expert `Q3_K` | 85.9% (64) | 60.4% (48) | 81.7% (60) | 12/12 |

</details>
