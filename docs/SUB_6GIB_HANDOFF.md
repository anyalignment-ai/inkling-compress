# Handoff: Sub-6 GiB (`Inkling-2-Mini`) Compression for 8 GB Cards

> **Audience:** Cloud agents and contributors continuing work in `anyalignment-ai/inkling-compress`.
> **Last updated:** 2026-12-05
> **Live HF release (12–16 GB models):** [`jakemannix/Inkling-2-Mini-Compressed-GGUF`](https://huggingface.co/jakemannix/Inkling-2-Mini-Compressed-GGUF)
> **Fast Apple Silicon runtime fork:** [`jakemannix/erisinky`](https://github.com/jakemannix/erisinky) (`feat/m1-m4-and-compressed-models`, at `b103582`)

---

## 1. Mission & Constraints

- **Target:** A **`< 6.0 GiB` portable GGUF** of `thinkingmachines/Inkling-2-Mini` that fits comfortably on **8 GB discrete GPUs** (`~2–2.8 GiB` headroom for KV cache; ideally `~5.2–5.7 GiB`, and note an 8 GB unified-memory Mac sharing RAM with macOS would want `~4.5–5.0 GiB`).
- **Quality over raw speed:** For the 8 GB tier, **slower decode is acceptable** if it preserves intelligence. Running **4 or 5 loop passes** (instead of stock 3) to buy back depth/reasoning accuracy is explicitly desired.
- **Portability:** Improvements (including repetition-loop resistance) must live **inside standard GGUF weights** — not runtime prompt/sampling hacks. Uniform `Q2_K` experts are preferred so existing `erisinky` Metal kernels work directly; `IQ2_XXS` / `IQ1_M` (`llama.cpp`-only) is fine as a secondary comparison.
- **Approved training direction:** **Offline logit distillation + live student-on-policy logit distillation** (Options 1 + 2 below). Hold off on outcome RL (GRPO) unless distillation leaves an obvious gap on an already-capable model.
- **Budget & safety:**
  - Always get an explicit dollar cap from Jake before launching expensive sweeps. Log every job receipt to a dedicated JSONL ledger on `/vol`.
  - Only create, monitor, and stop `inkling-*` Modal apps using the `inkling-compress-vol` volume; stop all ephemeral `inkling-*` apps when done (`modal app list`).
  - **Never commit** `.gguf`, `.pt`, `.safetensors`, or large raw eval logs/transcripts to git.
  - **Naming convention:** Never label a model `"Champion Q2_K"`. Use concise, descriptive names like `Inkling-2-Mini-24L-80E-FF1024-p4-Q2_K.gguf` or `Inkling-2-Mini-20L-96E-FF1024-p4-Q2_K.gguf`.
  - **Leak-free data rule:** Hard-filter all evaluation repos and task IDs (`tokio-rs/tokio`, `redis/redis`, `prometheus/prometheus`, `sympy/sympy`, HumanEval+, MBPP+, xLAM, AgentBench) from every rollout, calibration corpus, `imatrix`, and training cache.

---

## 2. What Already Exists & Works (Verified Baselines)

We just shipped and verified two **`v2`** frozen-expert retuned models on Hugging Face using a `$17.06` Modal budget (full writeups: [ANTILOOP_V2_REPORT.md](../results/antiloop/ANTILOOP_V2_REPORT.md), [POLYGLOT_3TIER_REPORT.md](../results/swebench_ikv/POLYGLOT_3TIER_REPORT.md)):

| Model | Size | 12-Task Polyglot SWE-bench (`effort=0.9`, `-n 24576`) | `-n 24576` Loops | Controlled Loop Test (`n=28`) | Coding/Tool Sanity (`effort=low`) |
|---|---:|---:|---:|---:|---:|
| `Inkling-2-Mini-Q8_0` (`llama-server`) | `25.9 GiB` | `8/12` (`66.7%`) | `0/12` | — | — |
| `Inkling-2-Mini-Q4_K_M` (`erisinky` base / `--fast`) | `16.3 GiB` | `8/12` · `9/12` | `0/12` | `12/28` | — |
| `unsloth UD-Q2_K_XL` (`llama-server`) | `8.5 GiB` | `6/12` (`50.0%`) | `0/12` | `15/28` *(not immune!)* | — |
| `FF1024-Q2_K` `v1` (un-retuned, base / `--fast`) | `7.74 GiB` | `6/12` · `7/12` | `1/12` · `2/12` | `15/28` | `87.2%` |
| **`Inkling-2-Mini-FF1024-Q2_K-v2.gguf`** *(live HF)* | **`7.74 GiB`** | **`9/12` (`75.0%`, `10/12` F2P)** | `1/12` | **`4/28` (`0/12` clean)** | **`88.7%`** (`32/32` HE+, `11/12` AB) |
| **`Inkling-2-Mini-FF1024-Q3_K-v2.gguf`** *(live HF)* | **`9.80 GiB`** | **`8/12` (`66.7%`, `9/12` F2P)** | **`0/12`** | **`2/28` (`0/14` unseeded)** | **`89.7%`** (`12/12` AB, `0` err) |

**Why `v2` jumped from `6/12 -> 9/12` (`base`) for only `~$2.68`:**
Keeping all 48 exact quantized MoE expert tensors **frozen** (dequantized directly from the real target GGUF — zero STE mismatch) and lightly retuning only the `58.1M` unquantized `F32` control knobs (norms, routers, loop controllers, convs) + `624.8M` attention projections (`Q/K/V/O`, gate, rel, sink — re-quantized to official `Q4_K`/`Q6_K`) in two stages:
1. **Stage A (`80` steps):** Top-64 teacher forward-KL on mixed short tool/code + `4K` `effort=0.9` traces (`long_kl` fell `-24%` to `-28%`).
2. **Stage B (`40` steps):** Continued teacher KL + gentle thinking-only unlikelihood (`ul_alpha=0.04`) on synthetic 3rd+ consecutive verbatim repeats from the leak-free calibration corpus (cut sampled loops `15/28 -> 4/28` on `Q2_K` and `15/28 -> 2/28` on `Q3_K` without softening normal predictions).

### Prior pruning & variable-loop findings (from [FINAL_REPORT.md](./FINAL_REPORT.md) & `results/varloop_stage0_summary.json`)
- **Expert pruning beat deep width cuts & cold layer dropping:** At `9.63 GiB` (`Q4_K`), `96E × FF=1024` scored `84.0%` zero-shot (and beat `128E × FF=768` by **`+14.2 pp`** under equal Phase 1 training). `20L × 128E` residual annealing only reached **`60.1%`** after `1.04M` token exposures (`$10.05`) — layer removal needs substantially more healing tokens.
- **Earlier zero-shot `TML-d24-varloop-research` (`Q3_K`, unhealed) screens:**
  - Intact `24L` perplexity improved from `1.937` (`p=3`) → **`1.921` (`p=4`)** and **`1.921` (`p=5`)**. Published DeepSWE scores across `p=1..5` are `0.7 / 28.3 / 47.4 / 46.9 / 48.2%`.
  - Unhealed `24L × FF1024 Q3_K`: `MBPP+` rose `79.2% -> 81.3%` at `p=4` and `p=5`, while `xLAM` tool calling dipped (`61.7% -> 58.3% -> 55.0%`) because the base research checkpoint was only *post-trained* at `p=3` (and starts weaker on `xLAM` than `Inkling-2-Mini`).
  - Best 4-layer removal mask preserving all 4 global-attention layers (`5, 11, 17, 23`) is **`[4, 9, 14, 19]`**, but zero-shot `20L` error is still ~2× worse than `96E` (`KL 0.152` vs `0.074`).

---

## 3. Exact `< 6 GiB` Size Math

From our audited `FF1024-Q2_K` (`7.7416 GiB`, `8,312,450,464 B`):
- **Fixed (`header + token_embd Q4_K + output Q6_K`):** `622.2 MiB` (`0.61 GiB`)
- **Non-expert per layer (`attn Q4_K/Q6_K + F32 norms/routers/convs/loop`):** `20.9 MiB/layer` (`~501 MiB` total for 24L)
- **`Q2_K` experts per layer (`128E × FF=1024`):** `283.5 MiB/layer` (**`6.645 GiB`** = 86% of file)

| Candidate Shape (`L × E × FF`, format) | Exact Est. Size | Logical Passes | Keeps Stock `DSpark`? | Notes |
|---|---:|---:|:---:|---|
| *Baseline `24L × 128E × 1024` (`Q2_K`)* | *`7.74 GiB`* | *48 (`3` loops)* | *Yes* | *Current HF `Q2_K-v2`* |
| `24L × 96E × 1024` (`Q2_K`) | `6.08 GiB` | 48 / 60 / 72 | Yes\* | Just above 6 GiB |
| **`24L × 88E × 1024` (`Q2_K`)** | **`~5.66 GiB`** | 48 / 60 / 72 | **Yes\*** | No layer surgery |
| **`24L × 80E × 1024` (`Q2_K`)** | **`~5.24 GiB`** | 48 / 60 / 72 | **Yes\*** | Strongest clean target w/ `p=4/5`! (`+Q3_K` 12 core `down_exps` = `~5.45 GiB`) |
| `20L × 128E × 1024` (`Q2_K`) | `6.55 GiB` | 50 (`p=4`) / 60 (`p=5`) | No | Still `> 6 GiB` without expert trim |
| **`18L × 128E × 1024` (`Q2_K`)** | **`5.96 GiB`** | 48 (`4+10×4+4`) | No | Keeps all 128 experts, heavy depth cut |
| **`18L × 112E × 1024` (`Q2_K`)** | **`5.34 GiB`** | 48 (`p=4`) / 58 (`p=5`) | No | Balanced depth + slight expert trim |
| **`20L × 96E × 1024` (`Q2_K`)** | **`5.17 GiB`** | 50 (`p=4`) / 60 (`p=5`) | No | Combo: `[4,9,14,19]` drop + `96E` |
| `24L × 96E × 768` (`Q2_K`) | `4.83 GiB` | 48 / 60 / 72 | Yes\* | Risky (`FF=768` hurt coding most) |
| `24L × 128E × 1024` (`IQ2_XXS` ~2.06 bpw) | `~6.32 GiB` | 48 | — | `llama.cpp` only (no pruning) |
| `24L × 128E × 1024` (`IQ1_M` ~1.75 bpw) | `~5.5 GiB` | 48 | — | `llama.cpp` only (aggressive quant) |

*\*`DSpark` note:* Stock `Inkling-2-Mini`'s `mtp.safetensors` works at `24L × p=3`. For `24L` at **`p=4/5`**, `TML-d24-varloop-research` ships its **own** `mtp.safetensors`, and `djkz/erisinky:turbo-varloop` already proves `1..5L` `DSpark` works when physical layer count stays `24L` (see §5). Only removing physical layers (`24L -> 20L/18L`) breaks the fixed tap indices.

*KV cache reminder for extra loops:* Each extra loop pass stores its own KV cache entries for the core layers (`20L × 4` = `+11%` core KV vs. `24L × 3`; `20L × 5` = `+39%`; `24L × 4` = `+33%`; `24L × 5` = `+67%`). Keep long-context VRAM in mind on 8 GB GPUs.

---

## 4. Recommended Plan (Offline + Live On-Policy Logit Distillation)

### Phase A — Cheap `~$2–$4` Scaling Probe (Before Generating New Data)
Using the already-cached teacher targets on `/vol/data/`, run short (~200-step) matched comparisons to see which validation KL curve bends downward fastest:
1. **`24L × 80E × FF1024` at `p=3`** (starting from `Inkling-2-Mini` — baseline control).
2. **`24L × 80E × FF1024` at `p=4` and `p=5`** (starting from `TML-d24-varloop-research@422ff4f` — **no layer surgery**; tests whether extra loop passes buy back dropped expert capacity cleanly!).
3. **`20L × 96E × FF1024` at `p=4` and `p=5`** (from `TML-d24-varloop-research@422ff4f`, annealing mask `[4, 9, 14, 19]` `1.0 -> 0.0`).
4. *(Optional `~$3` `llama.cpp`-only baseline)*: Export `p2_c1b` `24L × 128E × FF1024` to `IQ2_XXS` / `IQ1_M` and run existing `modal/antiloop_tune_dense.py` directly on it (`gguf.quants.dequantize` supports non-`Q2_K` types — verify `IQ*` speed/support first).

### Phase B — Option 1: Offline Logit Distillation (Main Structural Healing)
- **Data target (assistant tokens, NOT prompt padding):**
  - `24L × 80E` / `88E`: **2–5M assistant tokens** (~`3–8K` traces, est. `~$12–$25`).
  - `20L` / `18L` layer removal: **5–20M assistant tokens** (~`8–30K` traces, est. `~$25–$80`).
- **Domain mix:** ~40% short code/math, ~25% tool-calling/multi-turn agent traces, ~35% **long `4K–8K` `effort=0.9` multi-turn debugging traces**.
- **Teacher & targets:** Always save **top-64 logprobs + exact FP64→FP32 leftover tail mass** with exact `final_logit_softcapping = 30.0`.
  - Check whether a larger same-tokenizer Inkling-2 sibling exists; otherwise use unpruned `Inkling-2-Mini` BF16 (verify tokenizer + chat-template compatibility first if the student is `TML-d24-varloop-research@422ff4f`, which uses `tool_call_author_name_mode="independent"` — see [codex_varloop_plan.md](./codex_varloop_plan.md)!).
  - *Tip:* If pulling harder prompts or execution-verified problems, have the teacher (`Q8_0`/`BF16`) generate/score rollouts in Inkling's native thinking + tool format (rejection sampling on unit-test pass is great!).
- **Training:** Keep dense/attention **frozen** while healing experts at the target loop count (`p=4` or `5`). In the final ~20–30% of steps, turn on simulated `Q2_K` rounding (QAD/STE, see `modal/qad_q2k.py`) so weights adapt to 2-bit quantization before freezing.
- **Quantize + round:** Long-context `-c 8192` `llama-imatrix` (`modal/antiloop_imatrix.py`) → real `Q2_K` GGUF → frozen-grid Cholesky GPTQ across all expert tensors (`modal/antiloop_gptq.py`).

### Phase C — Option 2: Live Student On-Policy Logit Distillation *(New Script to Build)*
This is the highest-leverage addition beyond our `v2` pipeline (`~$10–$30`, no Docker RL sandboxes needed):
1. Serve the **actual exported `Q2_K` student GGUF** at the target loop count (`--override-kv inkling2_loop.loop.count=int:4` or baked into GGUF metadata) via CUDA `llama-server` on Modal (`temp=1.0`, `top_p=0.95`, mixed `effort=0.5–0.9`) to generate `~300–500K` assistant tokens of the student's **own** multi-turn coding/tool/long-thinking rollouts (catch its *real* drift, tool formatting errors, and repetition loops!).
2. Score the student's exact generated token sequences with the unpruned `BF16` teacher (`top-64 + exact tail`, `softcap=30.0`).
3. Load the real dequantized `Q2_K` experts **frozen byte-for-byte** (exact pattern in `modal/antiloop_tune_dense.py`), and train **only** `F32` control knobs (including the rank-64 **loop gain/forget controllers**, routers, norms, convs) + `Q4_K`/`Q6_K` attention projections using **reverse-KL or mixed `0.5 * fwd_KL + 0.5 * rev_KL`** (plus gentle thinking-only unlikelihood `ul_alpha=0.04` on `k>=3` verbatim repeats in the tail if loops remain!).
4. Surgically export on CPU (`export_dense_batch_on_cpu`), verifying exact byte size and SHA-256 identity of all frozen expert tensors.
5. Run **1–2 rounds** (re-generating student rollouts from the improved GGUF in round 2).

### Phase D — Verification Gate
1. `scripts/antiloop/audit_gguf_headers.py` (`0` unclassified tensors, exact `erisinky` type contract).
2. `scripts/antiloop/eval_escape_prob.py` (real + neutral `short` probes vs. `Q8_0`).
3. Sampled loop stress test (`inkling-ikv bench-loop` or `llama-server` parity runner via `build_rung0b_manifest.py`).
4. `eval/eval_suite.py` (`HumanEval+`, `MBPP+`, `xLAM`, 12-task `AgentBench` — pragmatic "not broken" check, don't reject over 1–2 noisy flips).
5. Full 12-task Polyglot SWE-bench (`results/swebench_ikv/run_swebench_ikv.py` or `run_swebench_llama.py`, `effort=0.9`, `-n 24576`, `1800s` timeout, verbatim Docker suites).

*(Optional Phase E later: cheap frozen-2-bit outcome RL / KL-GRPO — see `djkz`'s `~$1–$5/run` trainer in §5 — once a `< 6 GiB` candidate already solves `>50%` of tasks, gated against multi-file SWE-bench!)*

---

## 5. Related Work & Cherry-Pick Candidates (`djkz/erisinky:turbo-varloop`)

The community fork [`djkz/erisinky` (`turbo-varloop`, commit `d6827fd`, MIT/Apache-2.0)](https://github.com/djkz/erisinky/tree/turbo-varloop) targets a **48 GB Apple M5 Max** with `16.3–18.3 GiB` weights — the opposite hardware tier from our `< 6 GiB` / 12–16 GB builds — and is a large research branch (`+15K+` LOC). **Do not blindly merge it**, but several isolated primitives are directly complementary and worth cherry-picking.

### Independent validation of our approach
In `tools/varloop/train_varloop_grpo.py`, `djkz` independently landed on the **exact same training principle** as our `v2` models: **freeze the quantized MoE experts**, train **only** attention projections + loop controllers, apply chunked `lm_head` with exact `softcap * tanh(x / softcap)`, and strictly mask out prompt + `<|message_tool|>` spans so gradients only hit model-generated tokens (`~$1/run` on a single 48 GB GPU as a `17.13 MiB` rank-8 `.ilora` adapter).

### How `turbo-varloop` compares to our plan

| Axis | `djkz/erisinky:turbo-varloop` | Our `inkling-compress` / `jakemannix/erisinky` plan |
|---|---|---|
| **Hardware target** | 48 GB M5 Max (`16.3–18.3 GiB` `Q4_K_M` / `Q8_HYBRID`) | 8–16 GB GPUs & 16 GB M1–M5 Macs (`5.2–9.8 GiB` `Q2_K` / `Q3_K`) |
| **Engine kernels** | M5 / Metal 4 + `Q8_HYBRID` (no M1–M4, no `FF=1024`, no `Q2_K`/`Q3_K`) | M1–M5 + Metal 3.2 fallback + dynamic `ModelGeom` + native `Q2_K`/`Q3_K` |
| **Weight packaging** | Hot-swappable `17.13 MiB` `.ilora` adapters (`erisinky`-specific) | Standalone portable GGUF (works in stock `llama.cpp` *and* `erisinky`) |
| **Primary training signal** | Short-horizon KL-GRPO RL on frozen experts + mid-CoT `python_exec` | **Offline + live on-policy top-64 logit distillation** (preserves broad SE skills) |
| **Strengths / Warning** | Huge single-file math/code w/ mid-CoT `python_exec` (`30/30` AIME25, `27/30` LCB v6, `79.3%` LiveBench), **but DeepSWE v1.1 dropped to `15.4%` (`2/13`) vs `48.2%` published base 3L, and Terminal-Bench 4.1 is `0/4`** | `FF1024-Q2_K-v2` (`7.74 GiB`) hits **`9/12` (`75%`)** real multi-file Polyglot SWE-bench without mid-CoT harness tricks |

### Specific items worth cherry-picking (ranked by relevance)
1. **`1..5` variable-loop engine + `varloop` `DSpark` (`src/engine.rs`, `src/dspark.rs`, `src/kv_share.rs`):** `Engine::load_with_passes(..., Some(5))`, dynamic `48/60/72`-slot KV allocation, and `DSpark` verification using `TML-d24-varloop-research`'s bundled `mtp.safetensors`. Lets a `24L × 80E × FF1024` (`5.24 GiB`) model run `4L`/`5L` natively *without* losing speculative decoding.
2. **`LoopCD-Hidden` (`ω = 0.25`):** Zero-VRAM, zero-KV, zero-training inference boost — amplifies the recurrent core's final-pass delta (`b_final ← b_final + 0.25 * (b_final - b_ref)`). Reported `+3.4 to +6.7 pp` on no-tool AIME 2025 (`80–83% -> 86.7%`). Worth a fast ablation on `Q2_K-v2` and any `< 6 GiB` model (verify it doesn't increase repetition loops!).
3. **In-place KV pass mirroring (`mirror_pass_kv_cs_range`) + `L17` Heartbeat (`3L ↔ 4L/5L`) + `1L .zrk` packing:** Packs read-only files at 1 loop (`11×` faster prefill) and mirrors KV passes in `<0.2 ms` (zero KV discard) so `4L`/`5L` bursts fire *only* when Layer-17 logit margin or drift flags uncertainty. High upside if running a `< 6 GiB` model at 4–5 loops feels too slow on boilerplate tokens.
4. **Layer-17 `Basin-Lock` semantic loop detector (`src/varloop_bench.rs`):** Tracks `bcos = cos(EMA_fast, EMA_slow)` on a strided slice of `h_L17` (`<0.5 µs`, `144 KiB` probe). Catches *semantic* spirals that aren't exact token repeats — complementary to our weight-level anti-loop retuning and exact-cycle `--loop-break`.
5. **Lightweight frozen-expert `KL-GRPO` (`tools/varloop/train_varloop_grpo.py`):** Clean reference for optional **Phase E** RL polish (`~$1–$5/run`, Schulman `k3` KL, tool-output regex masking, `softcap=30.0`, optional `ILOR0001` `.ilora` export for multi-role hot-swapping). **Guardrail:** Given `turbo-varloop`'s DeepSWE drop (`48.2% -> 15.4%`), never ship a single-file-coding RL adapter without confirming zero regression on multi-file SWE-bench!
6. **Asymmetric `down_exps` precision (`tools/varloop/make_hybrid_q8_gguf.py`):** Their `Q8_HYBRID` cuts thinking tokens `-51.5%` by keeping `ffn_down_exps` (plus attn/emb/head) higher precision than `gate_up_exps`. Scaled down to our `< 6 GiB` target: upgrading the 12 loop-core `down_exps` (`L6–L17`) from `Q2_K -> Q3_K` on `24L × 80E × FF1024` only costs **`~219 MiB`** (`5.24 -> 5.45 GiB`) and already uses native `erisinky` kernels!

---

## 6. Critical Pitfalls & Guardrails (Do NOT Re-Introduce!)

1. **Final logit softcapping (`30.0 * tanh(x / 30.0)`):** Missing this in our `v1` chunked `lm_head` caused fake `short_kl=0.830` (true was `0.046`) and softened exported logits. Always keep `verify_lm_head_parity` (`max_abs < 0.05` vs `model.forward().logits`; hits `0.00000`). **Do NOT use** the old un-softcapped `/vol/data/teacher_longctx_8e71bf4f0f_L4096_n28_k64.pt` — use `*_sc.pt`!
2. **CPU-only surgical GGUF export:** Prefer `/vol/tools/llama.cpp/build/bin/llama-quantize` (CPU build, zero `libcuda.so.1` dependency!) inside a **single** sequential `gpu=None` Modal worker (`export_dense_batch_on_cpu`). Running two parallel CPU workers causes Modal `vol.commit()` races on the JSONL cost ledger!
3. **`gguf-py` in Modal:** Do `sys.path.insert(0, "/vol/tools/llama.cpp/gguf-py")` directly in-process (calling `pip install -e` in a subprocess won't update the active interpreter's `sys.path`). Pass `raw.copy()` to `gguf.quants.dequantize` so the buffer is writable.
4. **Hard-coded `is_varloop=False` paths:** Check `convert_hf_to_gguf.py` config metadata (`loop_config.is_varloop`) when exporting `TML-d24-varloop-research` (see [codex_varloop_plan.md](./codex_varloop_plan.md#L11)).
5. **No stock `Inkling-2-Mini` zero-shot loop-count changes:** Changing `3 -> 4` passes on stock `Inkling-2-Mini` spikes `KL ~2.2`; use `TML-d24-varloop-research@422ff4f` for `p=4/5`.
6. **Aggressive dense LR during BF16 healing:** Unfreezing dense params at `lr=1.5e-5` hurt `128E` and `96E` on `<1M` tokens. Heal experts frozen-dense first; retune dense gently *only* at the end with frozen quantized experts (`lr_fp32 ~2.5–3e-5, lr_attn ~1–1.2e-5`).
7. **`erisinky` tensor type contract:** `gate_up_exps`: `Q2_K|Q3_K|Q4_K`; `down_exps`: `Q2_K|Q3_K|Q4_K|Q5_0|Q8_0`; non-`V` attn: `Q4_K`; `attn_v`: `Q4_K|Q6_K`; `token_embd`: `Q4_K`; `output`: `Q6_K`. `FF` must stay a multiple of `256`.
8. **Stale `.ikv` cartridges:** Any run that modifies `Q/K/V/O` invalidates prior `.ikv` packs. Always eval `--mode base` (`--no-ikv`) until fresh `.ikv` cartridges are repacked for that exact GGUF.

---

## 7. Key Files & Modal Volume Map

### Repo files (`anyalignment-ai/inkling-compress`)
- **Cloud training & export (`modal/`):**
  - `modal/common.py` — Modal volume `inkling-compress-vol`, image `cuda_llama_image`, pricing `estimate_usd`, secret `huggingface`
  - `modal/antiloop_tune_dense.py` — **Primary `v2` frozen-expert attention/knob + anti-loop trainer** (softcap-exact parity check, `Q2_K` + generic `gguf.quants.dequantize`, deferred CPU batch export)
  - `modal/antiloop_gptq.py` — Frozen-grid Cholesky GPTQ for all 48 `Q2_K` expert tensors (bit-identical `scales`/`d`/`dmin`)
  - `modal/antiloop_imatrix.py` — Leak-free 50/50 long-context calibration builder + CUDA `llama-imatrix -c 8192` + export
  - `modal/varloop_stage0.py` & `modal/varloop_stage1.py` — `TML-d24-varloop-research@422ff4f` probing, rollout generation, teacher scoring, 20L residual annealing (`[4,9,14,19]`) & multi-loop trainer
  - `modal/qad_q2k.py` — Simulated `Q2_K` quantization-aware distillation (STE `Q2KSwapper`)
  - `modal/phase2_gen_onpolicy.py` & `modal/phase2_train.py` — Phase 2 on-policy rollout + expert healing trainer
  - `modal/hf_publish.py` — Fast `hf_xet` upload straight from Modal volume (`huggingface-write-secret`)
- **Zero-GPU GGUF & loop tools (`scripts/antiloop/`):**
  - `gguf_io.py`, `audit_gguf_headers.py`, `transplant_gguf_tensors.py`, `q2k_block_codec.py`, `check_loop_detectors.py`, `eval_escape_prob.py`, `build_rung0b_manifest.py`
- **Evaluators:**
  - `eval/eval_suite.py` & `eval/agent_bench.py` (`HumanEval+`, `MBPP+`, `xLAM`, 12-task `AgentBench` via `llama-server`)
  - `results/swebench_ikv/run_swebench_ikv.py`, `run_swebench_llama.py`, `polyglot_systems_12.json`
- **Docs & reports:**
  - `docs/FINAL_REPORT.md` (Phases 1–2), `docs/codex_varloop_plan.md` (varloop spec & template details), `docs/HF_MODEL_CARD.md` (live HF README), `results/antiloop/ANTILOOP_V2_REPORT.md`, `results/swebench_ikv/POLYGLOT_3TIER_REPORT.md`

### Persistent Modal Volume (`inkling-compress-vol`, mounted at `/vol`)
- **Secrets:** `huggingface` (read), `huggingface-write-secret` (write to `jakemannix/*`)
- **Cached teacher data (`/vol/data/`):**
  - `teacher_onpolicy_full2400_k72.pt` (`2,457` `Inkling-2-Mini` on-policy rollouts, `~716K` assistant tokens, top-64 ∪ 8 protocol IDs, exact tail, softcapped)
  - `teacher_longctx_8e71bf4f0f_L4096_n28_k64_sc.pt` (`28 × 4096` leak-free `effort=0.9` teacher cache, **softcap-exact** — ignore the non-`_sc` sibling!)
  - `antiloop_calib_longctx_v1_8e71bf4f0f.txt` (`1.33 MB`, 50/50 leak-free `effort=0.9` traces + filtered base docs)
  - `teacher_base_Q8_0.gguf` (unpruned `Q8_0` teacher for fast CUDA rollout generation)
- **Cached HF checkpoints (`/vol/runs/`):**
  - `p2_c1b_128e_ff1024_exp/hf` (healed `24L × 128E × FF=1024` BF16)
  - `p2_c2_96e_ff1024`, `p2_c3_anneal_20L_ff1024`, `zs_96e_ff1024`, `zs_128e_ff1024`
  - `varloop_24L_ff1024`, `varloop_20L_ff1024`, `varloop_24L_96e_ff1024`
  - `qad_128e_ff1024_q2k`
- **Prebuilt `llama.cpp` tools (`/vol/tools/llama.cpp/`):**
  - CPU: `build/bin/{llama-quantize,llama-imatrix}` (use for cheap CPU exports!)
  - CUDA (`sm_90`/`sm_100`): `build_cuda/bin/{llama-server,llama-imatrix,llama-quantize}`
  - Python library: `gguf-py/` (add to `sys.path`)
- **Exported `v2` GGUFs (`/vol/exports/antiloop/`):**
  - `ff1024_q2k_gptq_v2-tune_kl_al.gguf` (`7.742 GiB`, live on HF as `Inkling-2-Mini-FF1024-Q2_K-v2.gguf`)
  - `ff1024_q3k_v2-tune_kl_al.gguf` (`9.798 GiB`, live on HF as `Inkling-2-Mini-FF1024-Q3_K-v2.gguf`)
  - `p2_c1b-im_8e71bf4f0f_c8192_n48.imatrix.gguf` (`87.6 MB`)
