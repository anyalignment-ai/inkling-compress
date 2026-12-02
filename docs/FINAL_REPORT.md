# Compressing Inkling 2 Mini for Sub-12 GiB Local Inference

**Base model:** `thinkingmachines/Inkling-2-Mini` — 26.0B text backbone (3.4B active/token), looped MoE with 24 physical layers (`6` prelude + `12×3` looped core + `6` postlude = `48` logical passes), 128 experts/layer, SwiGLU FFN width `FF = 1152`, `16.28 GiB` in stock `Q4_K_M`.  
**Target runtime:** ≤12 GiB (Phase 1–2) and **≤8 GiB / 16 GB Mac** (Phase 3) unified RAM or VRAM with disk-tiered / sparse 256K KV cache, evaluated in both stock `llama.cpp` and our `erisinky` v0.2.1 fork (`jakemannix/erisinky`, branch `feat/m1-m4-and-compressed-models` — M1–M5 Apple Silicon Metal 4.0 + race-free macOS 15 Metal 3.2 fallback, native `Q2_K`/`Q3_K` kernels, Tree-DSpark/`WS3P`, and `Kv256kPool` 256K).  
**Public GGUF release:** [`jakemannix/Inkling-2-Mini-Compressed-GGUF`](https://huggingface.co/jakemannix/Inkling-2-Mini-Compressed-GGUF) (public, unauthenticated download).  
**Cloud spend:** **$48.81 / $50.00** (Phase 1–2) + Phase 3 sub-8 GiB / varloop / QAD / parallel H100 evals safely under the `$50.00` Phase 3 cap (all Modal apps stopped).  
**Repositories:** [inkling-compress/](file:///Users/jake/src/open_src/inkling-compress) · [erisinky-compress/](file:///Users/jake/src/open_src/erisinky-compress) · [eval_suite.py](file:///Users/jake/src/open_src/inkling-compress/eval/eval_suite.py)

> [!IMPORTANT]
> **Phase 3 Update (Sub-8 GiB Champion + `erisinky` v0.2.1 M1–M4 Integration — see [§11](#11-phase-3-update-sub-8-gib-q2_k-champion-qad-pilot-variable-loops-and-erisinky-v021)):** Extending `FF: 1152 → 1024` down to native **`Q2_K` (`7.74 GiB` weights — less than half of stock `16.28 GiB`)** produced our winning 16 GB Mac build (`Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf`: **87.19%** 4-task screen / **82.92%** 3-task macro, **12/12 AgentBench** with `1` tool error), outscoring `8.36 GiB` `GSQ-RCO-IQ2_S` (`87.03%`, `8` err) and running natively on Apple M4 Max at **`1,210.7 tok/s` prefill**, **`71.59 tok/s` standalone**, **`115.47 tok/s` with `--turbo ws3p` + DSpark** (Rust AVL, `n=350`), and **`30.11 tok/s` at 256K context in `~8.46 GiB` total RAM**. All Phase 1–2 sections (§1–§10) are preserved below; full Phase 3 results, Astra's adversarial audit ([codex_phase3_review.md](file:///Users/jake/src/open_src/inkling-compress/docs/codex_phase3_review.md)), and upstream PR details are in **§11**.

## Contents

1. [Executive Summary](#1-executive-summary)
2. [Decision Matrix and Run Key](#2-decision-matrix-and-run-key)
3. [Why Slicing FFN Width (1152 to 1024) Enables Uniform 3-4 Bit Quantization](#3-why-slicing-ffn-width-1152-to-1024-enables-uniform-3-4-bit-quantization)
4. [Full Benchmark Results](#4-full-benchmark-results)
5. [Healing Lessons: Phase 1 Regression vs. Phase 2 On-Policy Recovery](#5-healing-lessons-phase-1-regression-vs-phase-2-on-policy-recovery)
6. [Native erisinky-compress Verification (Sub-12 GiB Peak RAM, KV Tiering, Parity)](#6-native-erisinky-compress-verification-sub-12-gib-peak-ram-kv-tiering-parity)
7. [Token-Scaling Budgets and Data Mix (1M to 50M Tokens)](#7-token-scaling-budgets-and-data-mix-1m-to-50m-tokens)
8. [Scaling Down to 6-8 GiB](#8-scaling-down-to-6-8-gib)
9. [Next Speedups: DSpark Multi-Token Drafting and Variable Loops](#9-next-speedups-dspark-multi-token-drafting-and-variable-loops)
10. [Modal Spend Ledger and Run Commands](#10-modal-spend-ledger-and-run-commands)
11. [Phase 3 Update: Sub-8 GiB `Q2_K` Champion, QAD Pilot, Variable Loops, and `erisinky` v0.2.1](#11-phase-3-update-sub-8-gib-q2_k-champion-qad-pilot-variable-loops-and-erisinky-v021)

---

## 1. Executive Summary

We evaluated five ways to shrink Inkling 2 Mini under 12 GiB: (1) pre-quantized 2–3 bit checkpoints from ISTA-DASLab (`GSQ-RCO`), (2) SwiGLU FFN width alignment (`FF: 1152 → 1024` and `768`), (3) MoE expert pruning (`128 → 96` and `80` experts), (4) selective layer annealing (`24 → 20` physical layers by ramping residual outputs `α: 1 → 0` during training before physical deletion), and (5) combinations of structural pruning, on-policy Forward-KL healing, and `llama-imatrix` quantization.

**Core recommendation — two sub-12 GiB builds show no statistically significant coding regression against the `16.28 GiB` stock `Q4_K_M` baseline, depending on which runtime you use:**

1. **For `erisinky-compress` (Metal 4, 70 tok/s, `--kv8` / `--kv-disk`):** **Width-Aligned `Q3_K` (`FF: 1152 → 1024`, all 24 layers and 128 experts intact, `9.80 GiB` weights)** — available in zero-shot ([zs_128e_ff1024-imatrix_q3k.gguf](file:///Users/jake/src/open_src/inkling-compress/models/zs_128e_ff1024-imatrix_q3k.gguf)) and expert-healed ([p2_c1b_128e_ff1024_exp-imatrix_q3k.gguf](file:///Users/jake/src/open_src/inkling-compress/models/p2_c1b_128e_ff1024_exp-imatrix_q3k.gguf)) builds.
   - **Why `1152 → 1024` works ([§3](#3-why-slicing-ffn-width-1152-to-1024-enables-uniform-3-4-bit-quantization)):** Stock `FF = 1152` is not divisible by GGML's 256-weight super-block, forcing the expert down-projection matrices (`ffn_down_exps`) into `Q8_0`/`Q5_0` bloat (6.64 GiB, 41% of the stock file). Slicing the 11.1% least-salient SwiGLU neurons per expert aligns every expert tensor to uniform `Q3_K` while retaining 92–95% of neuron output energy.
   - **Zero-shot (`$0` training, `~$1.85` saliency + GPU `llama-imatrix`) already matches stock coding ([§4.1](#41-full-size-finalist-shootout-164-he--64-mbpp--80-xlam--12-agentbench)):** Across 308 full-size tasks (`164` HumanEval+, `64` MBPP+, `80` xLAM tool-calling), zero-shot `zs_128e` scores **83.51% vs. 83.74% stock (-0.23 pp)**: 90.8% HE+ (`149/164`, McNemar `p = 0.388`), 79.7% MBPP+ (`51/64`, `p = 0.625`), 80.0% xLAM (`100.0%` valid JSON), and 12/12 on patched AgentBench (4 recoverable tool errors).
   - **Adding expert-only on-policy healing (`p2_c1b`, $4.14 GPU train over a shared $8.54 on-policy cache, [§5.2](#52-phase-2-on-policy-distillation-and-held-out-trajectories)):** Cut BF16 held-out Forward-KL by 33% (`0.0376 → 0.0251`), protocol-delimiter KL by 51%, and AgentBench tool errors from `4 → 0`, while scoring **83.11%** on the 308-task shootout (89.6% HE+, 79.7% MBPP+, 80.0% xLAM; paired `p = 0.774` HE+ and `p = 1.000` MBPP+ vs. zero-shot). At a 698K-token budget, healing improves calibration and tool cleanliness rather than lifting coding pass@1 over zero-shot `FF: 1024` + `llama-imatrix`.
   - **Verified `<12 GiB` footprint ([§6](#6-native-erisinky-compress-verification-sub-12-gib-peak-ram-kv-tiering-parity)):** Runs at **70.0–70.9 tok/s** on M4 Max (1.55× faster than `llama.cpp` GSQ-RCO), **10.28 GiB** decode RAM, **11.20 GiB** peak physical RAM even while prefilling 11,455 tokens (`INK_CHUNK=512`), **10.94 GiB** with `--kv8` (`62.1 tok/s`), and character-exact greedy parity (`125/125` and `145/145` chars) with `llama.cpp`.

2. **For stock `llama.cpp` (zero training, smallest weights):** **`GSQ-RCO-Q2_K_XL`** ([Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf](file:///Users/jake/src/open_src/inkling-compress/models/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf), **9.12 GiB weights**, **9.94 GiB** single-stream `-c 16384 -np 1` RSS).
   - Scores **84.67%** on the 308-task shootout (89.0% HE+ [`p = 1.000` vs. stock], 81.2% MBPP+ [`p = 1.000`], 83.8% xLAM [`100%` JSON]) and 12/12 AgentBench (3 tool errors). Direct paired comparison against `p2_c1b` uniform `Q3_K` gives `p = 1.000` on both HE+ and MBPP+.
   - Trade-off: uses 14+ custom `llama.cpp` non-K-quant types (`IQ2`/`IQ3`/`T42`) unsupported by `erisinky`, capping decode at **45.8 tok/s** without `erisinky`'s KV tiering.

**Three additional conclusions from the broader sweep:**

- **Lowering bit-width preserves more capability per gigabyte than pruning experts or layers under small (<$50) healing budgets ([§4.2](#42-full-screening-sweep-across-all-5-paradigms-64-he--48-mbpp--60-xlam--12-agentbench)).** Keeping all 24 layers and 128 experts at 2.6–3.4 bits per weight (bpw) stays within 0.2–2.4 pp of stock. Dropping 25% of experts (`96E Q4_K`, `9.63 GiB`, `97.6 tok/s`) loses 5.4 pp zero-shot on the 64-problem screening slice (`84.04%` vs. `89.45%`); dropping 4 physical layers (`20L Q4_K`, `10.51 GiB`, `117.4 tok/s`) removes 8 logical passes (`48 → 40`) and sits at `60.05%` after 1.04M healing token exposures.
- **Data distribution and freezing dense weights drove Phase 2 healing behavior ([§5](#5-healing-lessons-phase-1-regression-vs-phase-2-on-policy-recovery)).** Off-policy non-thinking distillation (Phase 1) broke thinking termination and hurt `96E` by 6.0 pp relative to zero-shot. Native on-policy rollouts with tool schemas (Phase 2) restored AgentBench formatting, while unfreezing all 1.14B dense parameters at `lr = 1.5e-5` on 698K tokens (`p2_c1`, `p2_c2`) hurt held-out KL on `128E` and failed to recover HumanEval+ on `96E`.
- **Below 8.5 GiB, coding degrades first while tool calling stays usable ([§8](#8-scaling-down-to-6-8-gib)).** At `7.62 GiB` weights (`8.08 GiB` decode RAM, `71.3 tok/s` in `erisinky`), `96E × 1024 Q3_K` scored 12/12 AgentBench and 85.9% HE+, while MBPP+ fell 18.8 pp to 60.4% (`82.01%` composite).

---

## 2. Decision Matrix and Run Key

**Run ID key used in detailed sections:** `zs_128e` = zero-shot `24L × 128E × FF=1024`; `p2_c1` / `p2_c1b` = Phase 2 healed `128E × FF=1024` (unfrozen dense vs. frozen-dense expert-only); `mix8` = `128E × FF=1024` with 8 high-sensitivity layers in `Q4_K` and 16 in `Q3_K`; `zs_96e` / `p2_c2` = REAP-pruned `24L × 96E × FF=1024` (zero-shot vs. Phase 2 healed); `p2_c3` = selectively layer-annealed `20L × 128E × FF=1024`.

| Build (Run ID) | Structural Change | Quant / Weight Size | Single-Stream RAM (Decode / 11.5K Peak) | M4 Max Decode | Full 3-Task Avg (`164/64/80`)¹ | 4-Task Screen (`64/48/60/12`)² | GPU Train Cost³ |
|---|---|---|---:|---:|---:|---:|---:|
| **Stock Reference** (`base_q4km`) | None (`24L×128E×1152`) | `Q4_K_M` / 16.28 GiB | 16.79 GiB / — | 85.5 tok/s (`erisinky`) | 83.74% | 89.45% | $0 |
| **Width-Aligned `Q3_K`, Zero-Shot** (`zs_128e`) | `FF: 1152→1024` only | `imatrix Q3_K` / 9.80 GiB | **10.28 / 11.20 GiB** | **70.9 tok/s** (`erisinky`) | **83.51%** (`-0.23 pp`) | **88.68%** (`12/12` AB) | **$0** |
| **Width-Aligned `Q3_K`, Healed** (`p2_c1b`) | `FF: 1152→1024` only | `imatrix Q3_K` / 9.80 GiB | **10.28 / 11.20 GiB** | **70.0 tok/s** (`erisinky`) | **83.11%** (`-0.63 pp`) | 87.37% (`0` AB err) | $4.14 |
| **Pure 2–3 Bit Quant** (`GSQ-RCO-Q2_K_XL`) | None (`24L×128E×1152`) | Mixed 2–3b / 9.12 GiB | **9.94 GiB** (`llama` `-np 1`) | 45.8 tok/s (`llama.cpp`) | **84.67%** (`+0.93 pp`) | **90.80%** (`12/12` AB) | $0 |
| **Width-Aligned Mixed `Q4/Q3`** (`p2_c1b mix8`) | `FF: 1152→1024` only | 8L `Q4_K`+16L `Q3_K` / 10.70 GiB | 11.18 / 12.10 GiB | 78.2 tok/s (`erisinky`) | 82.27% (`-1.47 pp`) | 88.18% (`12/12` AB) | $4.14 |
| **Expert-Pruned `96E Q4_K`, Zero-Shot** (`zs_96e`) | `128→96E` + `FF:1024` | `Q4_K` / 9.63 GiB | **10.08 / 11.03 GiB** | **97.6 tok/s** (`erisinky`) | — *(screen only)* | 84.04% (`12/12` AB) | $0 |
| **Expert-Pruned `96E Q3_K`, Sub-8G** (`p2_c2 Q3_K`) | `128→96E` + `FF:1024` | `imatrix Q3_K` / 7.62 GiB | **8.08 GiB** / — | 71.3 tok/s (`erisinky`) | — *(screen only)* | 82.01% (`12/12` AB) | $7.11 |
| **Layer-Annealed `20L Q4_K`** (`p2_c3`) | Drop `L3,8,13,19` + `FF:1024` | `imatrix Q4_K` / 10.51 GiB | 10.95 GiB / — | **117.4 tok/s** (`erisinky`) | — *(screen only)* | 60.05% (`85%` xLAM) | $10.05 |
| **Disk Expert Offload** *(reference)* | None (`Q4_K_M` on SSD) | Stock 16.28 GiB | <12 GiB RAM | *Unmeasured on M4 Max*⁴ | 83.74% (lossless) | 89.45% | $0 |

¹ **Full 3-Task Avg** is the unweighted mean of full HumanEval+ (`n=164`), MBPP+ (`n=64`), and xLAM (`n=80`), excluding AgentBench.  
² **4-Task Screen** is the unweighted mean of the 64-problem HE+ subset, 48-problem MBPP+ subset, 60-prompt xLAM subset, and 12-task AgentBench (25% weight each, so 1 AgentBench task moves the composite by 2.08 pp). Because the first 64 HE+ problems are easier (`95.3%` vs. `88.4%` on all 164 for `base_q4km`) and AgentBench averages ~100% on top models, 4-Task Screen numbers run ~5–6 pp higher than Full 3-Task numbers.  
³ **GPU Train Cost** shows the single B300 training job only. Reproducing a Phase 2 healed build end-to-end also requires the one-time on-policy teacher cache ($8.54, amortized across all Phase 2 runs) and GPU `llama-imatrix` export ($0.85–$1.49 per checkpoint); zero-shot `zs_128e` needs only saliency calibration ($0.55) + GPU `llama-imatrix` export ($1.30).  
⁴ `erisinky`'s SSD expert-offloading benchmark requires M5 FP16 matrix-accumulator hardware and does not run on M4 Max; it is included strictly as a zero-quality-loss reference.

---

## 3. Why Slicing FFN Width (1152 to 1024) Enables Uniform 3-4 Bit Quantization

Inkling 2 Mini has 24 physical layers grouped into 4 Attention-Residual (AttnRes) blocks of 6 layers (each block boundary aggregates preceding block outputs via learned query vectors): a 6-layer prelude (`L0–L5`), a 12-layer looped core (`L6–L17`) run 3 times per token, and a 6-layer postlude (`L18–L23`), totaling 48 logical layer passes. Every layer has 128 routed SwiGLU experts (top-8 active per token) with model dimension `d = 2304` and intermediate FFN width `FF = 1152`.

GGML K-quants (`Q4_K`, `Q3_K`, `Q2_K`) pack weights in 256-element super-blocks along the matrix inner dimension. Because `1152` is not divisible by `256`, `llama-quantize` refuses to quantize the expert down-projection matrices (`ffn_down_exps`, shape `[1152, 2304, 128]`) to `Q4_K` or `Q3_K`, falling back to `Q8_0` or `Q5_0`. In the stock `16.28 GiB` `Q4_K_M` checkpoint, `ffn_down_exps` alone takes **6.64 GiB (41% of the file)**. Third-party 2–3 bit `GSQ-RCO` checkpoints sidestep this using 14+ custom non-K-quant block formats (`IQ2_S`, `IQ3_XXS`, `IQ4_NL`, `T42`) that custom Metal engines do not implement.

In [exp1_diagnostics.py](file:///Users/jake/src/open_src/inkling-compress/modal/exp1_diagnostics.py), we measured activation-weighted SwiGLU neuron saliency per `(layer, expert)` across 96 calibration sequences:

$$s_{l,e,j} = \mathbb{E}\!\left[\left|\mathrm{SiLU}(W_{\text{gate}} x)_j \cdot (W_{\text{up}} x)_j\right|\right] \cdot \left\|W_{\text{down}}[:, j]\right\|_2$$

Slicing the bottom 128 neurons (`1152 → 1024`, an 11.1% width cut; text backbone `26.0B → 23.35B` params) preserves **92.1%–94.9%** of neuron output energy across all 24 layers ([exp1_diag_summary.json](file:///Users/jake/src/open_src/inkling-compress/results/exp1_diag_summary.json)) with a zero-shot BF16 on-policy Forward-KL of `0.03756` (`94.30%` top-1 agreement with the unmodified teacher). With `FF = 1024`, every expert tensor quantizes cleanly to uniform `Q4_K` (`12.46 GiB`), `Q3_K` (`9.80 GiB`), or `Q2_K` (`7.74 GiB`).

For expert-pruned variants (`128 → 96` and `80` experts), we ranked experts per layer using **REAP saliency** (`∑ router_prob · ||expert_out||₂` summed over calibration tokens, weighting each expert by both routing probability and output L2 norm), keeping the top 96 experts (retaining 91%–99% of expert output mass per layer) and slicing the corresponding rows of the router weight and routing bias.

---

## 4. Full Benchmark Results

All benchmarks ran deterministically (`temperature = 0.0`, `reasoning_effort = low`, `max_tokens = 2048`) via [eval_suite.py](file:///Users/jake/src/open_src/inkling-compress/eval/eval_suite.py) and [agent_bench.py](file:///Users/jake/src/open_src/inkling-compress/eval/agent_bench.py) on an Apple M4 Max.

### 4.1 Full-Size Finalist Shootout (`164` HE+ / `64` MBPP+ / `80` xLAM / `12` AgentBench)

To reduce small-sample noise from the 64-problem screening slice, we ran the stock baseline and all four top `<12 GiB` builds across the full HumanEval+ (`164`), MBPP+ (`64`), and xLAM-Tools (`80` single and parallel tool calls) suites, with exact two-sided paired McNemar tests against `base_q4km`:

| Build | Weight Size | HE+ (`n=164`, `cap`¹) | McNemar `p` vs. Base (`B-only` / `C-only`) | MBPP+ (`n=64`, `cap`¹) | McNemar `p` vs. Base (`B-only` / `C-only`) | xLAM (`n=80`) Exact / Name / JSON | 3-Task Avg | AgentBench (`n=12`, Patched) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stock `Q4_K_M`** (`base_q4km`) | 16.28 GiB | 88.4% (`145/164`, `4 cap`) | — | 82.8% (`53/64`, `1 cap`) | — | 80.0% / 95.0% / 98.8% | 83.74% | 100.0% (`12/12`, `0` err) |
| **Pure 2–3b** (`GSQ-RCO-Q2_K_XL`) | 9.12 GiB | 89.0% (`146/164`, `9 cap`) | `1.000` (`6` / `7`) | 81.2% (`52/64`, `1 cap`) | `1.000` (`3` / `2`) | 83.8% / 97.5% / 100.0% | **84.67%** | 100.0% (`12/12`, `3` err) |
| **Width-Aligned `Q3_K`, Zero-Shot** (`zs_128e`) | 9.80 GiB | **90.8%** (`149/164`, `6 cap`) | `0.388` (`4` / `8`) | 79.7% (`51/64`, `1 cap`) | `0.625` (`3` / `1`) | 80.0% / 97.5% / 100.0% | **83.51%** | 100.0% (`12/12`, `4` err) |
| **Width-Aligned `Q3_K`, Healed** (`p2_c1b`) | 9.80 GiB | 89.6% (`147/164`, `8 cap`) | `0.804` (`7` / `9`) | 79.7% (`51/64`, `3 cap`) | `0.688` (`4` / `2`) | 80.0% / 95.0% / 98.8% | 83.11% | 91.7% (`11/12`, **`0` err**) |
| **Width-Aligned `mix8`, Healed** (`p2_c1b mix8`) | 10.70 GiB | 89.6% (`147/164`, `5 cap`) | `0.804` (`7` / `9`) | 73.4% (`47/64`, `4 cap`) | **`0.031`** (`6` / `0`) | 83.8% / 96.2% / 98.8% | 82.27% | 100.0% (`12/12`, `3` err) |

¹ `cap` = number of generations truncated at `max_tokens = 2048` (typically verbose thinking loops). `B-only` / `C-only` = problems solved only by `base_q4km` vs. only by the candidate. Per-item xLAM logs were aggregated into summary accuracy in `eval_suite.py`, so McNemar `p`-values are reported for HE+ and MBPP+.

Key observations from the 308-task shootout:
- **Zero-shot `zs_128e` vs. healed `p2_c1b`:** On the full 164-problem HE+ set, zero-shot `zs_128e` (`149/164`) and healed `p2_c1b` (`147/164`) are statistically indistinguishable (`7` vs. `5` discordant pairs, McNemar `p = 0.774`), and tie identically on MBPP+ (`51/64`, `2` vs. `2`, `p = 1.000`) and xLAM exact (`80.0%`). The small `+2/64` HE+ edge `p2_c1b` showed on the 64-problem screen was sampling noise (`p = 0.625`); the genuine measured gain from `$4.14` of expert-only healing was lower BF16/protocol KL and zero AgentBench tool errors (`0` vs. `4`, though `p2_c1b` missed 1 task due to a Python `str.startswith` argument-order typo on `agent_11_sql_where`).
- **Statistical power caveat:** Non-significant `p`-values on `n = 64` MBPP+ (`p = 0.625–0.688`) do not prove strict equivalence—at `n = 64`, McNemar only reliably detects ≥6-problem shifts (like `mix8`'s `6` vs. `0` drop, `p = 0.031`). They confirm no large regression while leaving a plausible ±3–4 pp confidence band on MBPP+.
- **Truncation (`cap`) creep:** Both `GSQ-RCO-Q2_K_XL` (`9 cap`) and `p2_c1b` (`8 cap`) hit the 2,048-token limit roughly twice as often on HumanEval+ as `base_q4km` (`4 cap`), whereas `zs_128e` stayed closer (`6 cap` HE+, `1 cap` MBPP+). Quantization slightly increases thinking verbosity on hard prompts.
- **Why `mix8` lost to uniform `Q3_K`:** Promoting the top-8 MLP-bypass-KL layers (`L0, L14–L17, L21–L23`, which account for 68.5% of total single-layer MLP-removal KL) to `Q4_K` added `+0.90 GiB` and `+8.2 tok/s`, yet regressed significantly on MBPP+ (`47/64` vs. `53/64`, `p = 0.031`). Ranking layers by *full MLP removal* is a poor proxy for *`Q3_K → Q4_K` quantization gain per byte*; uniform `Q3_K` (`9.80 GiB`) is both smaller and better.
- **Direct test `GSQ-RCO-Q2_K_XL` vs. `p2_c1b` uniform `Q3_K`:** Distinct discordant sets (`6` vs. `7` on HE+ [`#55,#59,#114,#117,#118,#144` vs. `#22,#54,#108,#113,#130,#151,#156`], `p = 1.000`; `3` vs. `2` on MBPP+ [`#67,#279,#602` vs. `#99,#757`], `p = 1.000`).

### 4.2 Full Screening Sweep Across All 5 Paradigms (`64` HE+ / `48` MBPP+ / `60` xLAM / `12` AgentBench)

> [!NOTE]
> **AgentBench harness bug fix:** Early baseline runs hit a replay bug in [agent_bench.py](file:///Users/jake/src/open_src/inkling-compress/eval/agent_bench.py#L821-L849): when a model emitted one malformed/truncated JSON tool call on `agent_12_json_patch`, the harness appended the raw unparseable `tool_calls` object into chat history, causing `llama-server`'s Jinja parser to throw HTTP 500 on every subsequent turn (5–8 cascading errors). We patched `agent_bench.py` to still count the malformed call in `tool_errors` while sending a plain retry prompt. All Phase 2 models ran on the patched harness, and we re-checked `agent_12_json_patch` on `GSQ-RCO-Q2_K_XL` and `zs_128e` (both passed).

`llama.cpp` Decode (`tg64`) is single-stream `llama-bench` 64-token generation; `erisinky` Decode (`B=1`) is batch-size-1 greedy decode on M4 Max.

| Paradigm & Build | Weight Size | `llama.cpp` (`tg64`) | `erisinky` (`B=1`) | HE+ (64) | MBPP+ (48) | xLAM (60) | AgentBench (12) | 4-Task Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline** | | | | | | | | |
| Stock `Q4_K_M` (`base_q4km`) | 16.28 GiB | 44.0 tok/s | 85.5 tok/s | 95.3% | 79.2% | 83.3% | 100.0% (`0` err) | 89.45% |
| **Pure 2–3 Bit Quantization (No Pruning)** | | | | | | | | |
| `GSQ-RCO-Q2_K_XL` | 9.12 GiB | 45.8 tok/s | — | 95.3% | 81.2% | 86.7% | 100.0%† (`3` err) | **90.80%**† |
| `GSQ-RCO-IQ3_XXS` | 9.88 GiB | 45.4 tok/s | — | 93.8% | 85.4% | 86.7% | 83.3%\* (`7` err) | 87.29%\* |
| `GSQ-RCO-IQ2_S` | 8.36 GiB | 45.2 tok/s | — | 96.9% | 72.9% | 86.7% | 91.7%\* (`8` err) | 87.03%\* |
| **Width Alignment Only (`24L × 128E × FF=1024`)** | | | | | | | | |
| Zero-shot `imatrix Q3_K` (`zs_128e`) | 9.80 GiB | 44.6 tok/s | 70.9 tok/s | 92.2% | 79.2% | 83.3% | 100.0%† (`4` err) | **88.68%**† |
| Zero-shot uncalibrated `Q3_K` (`zs_128e uncal`) | 9.80 GiB | 43.5 tok/s | 70.9 tok/s | 92.2% | 81.2% | 86.7% | 83.3%\* (`13` err) | 85.86%\* |
| Zero-shot `imatrix mix8` (`zs_128e mix8`) | 10.70 GiB | 42.9 tok/s‡ | 78.2 tok/s | 87.5% | 75.0% | 85.0% | 91.7%\* (`9` err) | 84.79%\* |
| Phase 2 expert-only `imatrix Q3_K` (`p2_c1b`) | 9.80 GiB | 40.7 tok/s‡ | 70.0 tok/s | 95.3% | 79.2% | 83.3% | 91.7% (`0` err) | 87.37% |
| Phase 2 expert-only `imatrix mix8` (`p2_c1b mix8`) | 10.70 GiB | 42.9 tok/s | 78.2 tok/s | 90.6% | 77.1% | 85.0% | 100.0% (`3` err) | 88.18% |
| **Deeper Width Cut (`24L × 128E × FF=768`)** | | | | | | | | |
| Phase 1 off-policy `Q4_K` (`p1_width_ff768`) | 9.64 GiB | 47.6 tok/s | — | 71.9% | 58.3% | 83.3% | 41.7% (`10` err) | 63.80% |
| **REAP Expert Pruning + `FF=1024`** | | | | | | | | |
| Zero-shot `96E Q4_K` (`zs_96e`) | 9.63 GiB | 46.4 tok/s | 97.6 tok/s | 82.8% | 66.7% | 86.7% | 100.0% (`0` err) | 84.04% |
| Phase 2 `96E imatrix Q3_K` (`p2_c2 Q3_K`) | 7.62 GiB | 43.8 tok/s | 71.3 tok/s | 85.9% | 60.4% | 81.7% | 100.0% (`1` err) | 82.01% |
| Phase 2 `96E imatrix Q4_K` (`p2_c2 Q4_K`) | 9.63 GiB | 46.4 tok/s‡ | 97.6 tok/s | 75.0% | 68.8% | 83.3% | 91.7% (`1` err) | 79.69% |
| Phase 1 off-policy `96E Q4_K` (`p1_hybrid_96e`) | 9.63 GiB | 47.6 tok/s | 97.6 tok/s | 81.2% | 70.8% | 85.0% | 75.0% (`14` err) | 78.02% |
| Phase 1 off-policy `80E Q4_K` (`p1_80e`) | 8.21 GiB | 47.3 tok/s | 95.5 tok/s | 71.9% | 45.8% | 83.3% | 33.3% (`56` err) | 58.59% |
| **Selective Layer Annealing (`20L × 128E × FF=1024`)** | | | | | | | | |
| Phase 2 `20L imatrix Q4_K` (`p2_c3`) | 10.51 GiB | 50.9 tok/s | 117.4 tok/s | 65.6% | 56.2% | 85.0% | 33.3% (`11` err) | 60.05% |
| Phase 1 off-policy `20L Q3_K` (`p1_anneal_20L`) | 8.26 GiB | 52.3 tok/s | 84.7 tok/s | 62.5% | 54.2% | 80.0% | 16.7% (`1` err) | 53.33% |

*\*Pre-patch AgentBench (before `agent_12` replay fix). †Includes patched `agent_12` pass (pre-patch composites were 88.72% and 86.59%; slight ±0.01 pp rounding reflects computing from exact ratios). ‡Measured under background GPU load; accuracy is deterministic, uncontested speed matches identical-geometry builds.*

Three structural lessons from the screening sweep:
- **Expert pruning beats deep width cuts at equal size (`9.63 GiB`):** Under identical Phase 1 off-policy distillation (`kl100` = 100% Forward-KL), `96E × FF=1024` (`78.02%`) beat `128E × FF=768` (`63.80%`) by **+14.22 pp**.
- **`llama-imatrix` calibration matters at `Q3_K`:** On zero-shot `128E × 1024 Q3_K`, GPU `imatrix` (`--parse-special`) cut AgentBench tool errors from `13 → 4` and lifted pre-patch AgentBench from `83.3% → 91.7%` (`100%` patched).
- **Why `p2_c2 Q3_K` (`82.01%`) outscored `p2_c2 Q4_K` (`79.69%`) from the same checkpoint:** Inspecting per-task logs resolves the anomaly. `Q4_K` actually beat `Q3_K` on MBPP+ by **+8.3 pp** (`33/48` vs. `29/48`, `6` vs. `9` caps), while on HumanEval+ `Q4_K` was more verbose (`avg = 590` vs. `522` toks) and hit the 2,048-token cap more often (`7` vs. `4` caps; 3 of the 9 `Q3_K`-only passes hit the cap on `Q4_K`). Across combined HE+ and MBPP+ (`81/112` vs. `84/112`), the two quantizations are within 3 problems of each other.

---

## 5. Healing Lessons: Phase 1 Regression vs. Phase 2 On-Policy Recovery

### 5.1 Why Phase 1 Distillation Hurt Downstream Quality
Zero-shot `zs_96e` ($0 training) scored **84.04%** (`100%` AgentBench, 0 errors), beating Phase 1 healed `p1_hybrid_96e` (**78.02%**, `75%` AgentBench, 14 errors) by **+6.02 pp**. A paired BF16 audit ([stage0_zeroshot_and_audit.py](file:///Users/jake/src/open_src/inkling-compress/modal/stage0_zeroshot_and_audit.py), [stage0_audit.json](file:///Users/jake/src/open_src/inkling-compress/results/stage0_audit.json)) traced the regression to four bugs:
1. **Off-policy non-thinking corpus:** Phase 1 distilled on plain text without `<|content_thinking|>`, `<|content_tool_call|>`, or `<|content_model_end_sampling|>`, causing thinking runaway (`avg_toks` rose from `560 → 666` on HE+) and tool-call syntax failure.
2. **Entropy inflation:** Phase 1 raised BF16 student entropy (`1.41 → 1.62` vs. teacher `1.34`) and worsened full-vocab KL on held-out sequences.
3. **Optimizer precision bugs:** Dense BF16 parameters suffered ULP truncation without FP32 master weights, INT8 expert momentum used FP16 scales that underflowed, and inactive experts still received weight decay.
4. **Export regex override:** Early exports had `attn_.*=q4_K` overriding `attn_v=q6_K` (fixed with explicit ordering and post-export GGUF tensor-type assertions in [cuda_llama_tools.py](file:///Users/jake/src/open_src/inkling-compress/modal/cuda_llama_tools.py)).

### 5.2 Phase 2 On-Policy Distillation and Held-Out Trajectories
We rebuilt data generation and training in [phase2_gen_onpolicy.py](file:///Users/jake/src/open_src/inkling-compress/modal/phase2_gen_onpolicy.py) and [phase2_train.py](file:///Users/jake/src/open_src/inkling-compress/modal/phase2_train.py):
- **Native on-policy teacher cache:** Generated **2,457 clean EOS trajectories** directly from Inkling 2 Mini (`Q8_0` via CUDA `llama-server` using native Jinja templates, tool schemas, and 60% `low` / 40% `medium` reasoning effort across OpenCodeInstruct, xLAM, ToolACE, synthetic agent loops, and SWE tasks), totaling 1.89M tokens (**715,786 assistant tokens**: `2,409` train sequences / `700,814` assistant tokens + `48` held-out validation sequences / `14,972` assistant tokens). We scored every assistant token with the **BF16 teacher**, storing top-64 ∪ 8 protocol delimiter IDs (`k = 72`) plus the exact remaining tail log-mass computed in FP64 and stored in FP32 (`self-check max_kl = 4.33e-5`).
- **Training loop:** Unpadded single-sequence (`micro_batch = 1`) assistant-only Forward-KL with 2× weight on protocol delimiters, FP32 master-weight AdamW for dense parameters, FP32-scaled INT8 momentum + Adafactor-style factored second moment + bit-level stochastic rounding for 3D experts, and per-expert active masking.

| Run | Architecture & Hyperparameters¹ | Asst. Token Exposures² | Held-Out `asst_KL` (Init → Final) | `proto_KL` (Init → Final) | Teacher Top-1 | Student Entropy (`Teacher = 0.369`) | Low-Effort Sanity Gen |
|---|---|---:|---:|---:|---:|---:|---|
| `p2_c1` | `128E×1024`, dense unfrozen (`lr=1.5e-5`, `dlr=0.8`, `wd=0.01`, `ga=12`, 200 steps) | 698K | `0.03756 → 0.04966` (+32.2%) | `0.00858 → 0.01160` | `94.30% → 93.71%` | `0.398 → 0.421` | Clean (72 toks) |
| **`p2_c1b`** | **`128E×1024`, dense frozen (`lr=4e-6`, `dlr=0.0`, `wd=0.0`, `ga=24`, 100 steps)** | 698K | **`0.03756 → 0.02514` (-33.1%)** | **`0.00858 → 0.00418` (-51.3%)** | **`94.30% → 95.55%`** | **`0.398 → 0.397`** | Clean (96 toks) |
| `p2_c2` | `96E×1024`, dense unfrozen (`lr=1.5e-5`, `dlr=0.8`, `wd=0.01`, `ga=12`, 200 steps) | 698K | `0.09642 → 0.07106` (-26.3%) | `0.01500 → 0.00924` (-38.4%) | `91.18% → 92.39%` | `0.435 → 0.443` | Clean (82 toks) |
| `p2_c3` | `20L×128E×1024`, anneal `L3,8,13,19` (`α: 1→0` 150 steps + 150 steps @ 0, `lr=2e-5`, `dlr=1.0`, `ga=12`) | 1.04M | `0.24224 → 0.12474` (-48.5%) | `0.08870 → 0.01593` (-82.0%) | `86.16% → 89.81%` | `0.499 → 0.504` | Clean (73 toks) |

¹ `dlr` = dense parameter LR multiplier; `wd` = weight decay; `ga` = gradient accumulation steps (sequences per optimizer step).  
² `698K` exposures ≈ 1.0 epoch over the 2,409 training sequences; `1.04M` exposures on `p2_c3` ≈ 1.48 epochs over the same 2,409 unique sequences.

Takeaways and confounds from Phase 2:
- **Recipe sensitivity (`p2_c1` vs. `p2_c1b`):** On identical `128E × 1024` weights, the aggressive dense-unfrozen recipe (`p2_c1`) spiked held-out KL from `0.0376 → 0.0725` at step 50 before recovering only to `0.0497`. The gentle frozen-dense expert-only recipe (`p2_c1b`) dropped KL monotonically at every eval (`0.0376 → 0.0314 → 0.0277 → 0.0253 → 0.0251`) and kept entropy flat (`0.397`). Because `p2_c1b` changed dense freezing, LR, weight decay, and batch size together, a follow-up `96E` ablation should isolate each factor individually.
- **KL vs. quantized pass@1 (`p2_c2`):** `p2_c2` lowered BF16 held-out KL by 26.3% and fixed Phase 1's AgentBench failure (`75% [14 err] → 91.7% [1 err]` at `Q4_K`, `100% [1 err]` at `Q3_K`), yet `p2_c2 Q4_K` trailed zero-shot `zs_96e` on HE+ (`75.0%` vs. `82.8%`). Validation KL scores a BF16 student on teacher-forced prefixes, whereas HE+ runs free-running quantized generation where elevated entropy (`0.435 → 0.443`) and a single flipped token fail execution.
- **Selective layer annealing (`p2_c3`):** Freezing `L3, L8, L13, L19` (one lowest-KL non-boundary sliding-window attention [SWA] layer per AttnRes block) and annealing their residual outputs `α: 1 → 0` cut `asst_KL` by 48.5% and `proto_KL` by 82.0%. Physical excision (`24L → 20L`, AttnRes block size `6 → 5`, looped core `6..18 → 5..15`, slicing the block-aggregation query weights) matched the 24-layer `α = 0` model to five decimal places (`0.12474 == 0.12474`, `top1 = 0.8981`). However, 1.04M exposures over 2,409 sequences still left a 27 pp downstream deficit (`60.05%` vs. `87.37%` for `p2_c1b`) because removing 2 core layers removes 6 looped passes (`48 → 40` logical layers).

---

## 6. Native erisinky-compress Verification (Sub-12 GiB Peak RAM, KV Tiering, Parity)

We extended `./erisinky` in a clean worktree ([erisinky-compress](file:///Users/jake/src/open_src/erisinky-compress), branch `feat/compressed-models`, 13 files changed: `+685/-387` lines):
- **Dynamic GGUF geometry:** Replaced hardcoded constants (`128` experts, `FF = 1152`, `24` physical layers, AttnRes block size `6`, loop bounds `6..18`) with GGUF header metadata across `engine.rs`, `batch.rs`, `kv256k.rs`, and Metal kernels.
- **Alignment-safe `Q3_K` and `Q4_K` expert kernels:** Added `Q3_K` dequantization across `kernels.metal`, `prefill.metal`, `batch.metal`, and `batch_opt.metal` using byte-safe `packed_uchar4` loads so 110-byte `Q3_K` blocks work on odd rows with non-4-byte alignment (e.g., 990-byte row stride). Per-layer `gate_up`/`down` quant types support mixed `Q4_K`/`Q3_K` layers (`mix8`) natively.

### 6.1 Uncontested Decode Speed, Footprint, and Greedy Parity (M4 Max)

Measured via `/usr/bin/time -l` (mmap'd weights + peak private footprint) and 40-token raw greedy parity against `llama-completion`:

| Build | Mapped Weights | Decode Priv. Peak (16K / 64K `--kv-disk`) | Total Decode RAM | `erisinky` Decode (`B=1`) | Greedy Parity vs. `llama.cpp` (40 raw toks) |
|---|---:|---:|---:|---:|---|
| Stock `Q4_K_M` (`base_q4km`) | 16.28 GiB | 0.49 / 0.48 GiB | 16.77 GiB *(>12 GiB)* | 85.5 / 87.1 tok/s | Reference |
| **Zero-shot `Q3_K`** (`zs_128e`) | **9.80 GiB** | 0.48 / 0.48 GiB | **10.28 GiB** | **70.9 / 70.5 tok/s** | **125/125 chars (100% exact)** |
| **Healed `Q3_K`** (`p2_c1b`) | **9.80 GiB** | 0.48 GiB | **10.28 GiB** | **70.0 tok/s** | **145/145 chars (100% exact)** |
| Healed `mix8` (`p2_c1b mix8`) | 10.70 GiB | 0.48 / 0.48 GiB | 11.18 GiB | 78.2 / 78.2 tok/s | **101/101 chars (100% exact)** |
| `96E Q4_K` (`p2_c2 Q4_K`) | 9.63 GiB | 0.48 / 0.48 GiB | 10.08 GiB | 96.3 / 97.6 tok/s | Exact |
| **Sub-8G `96E Q3_K`** (`p2_c2 Q3_K`) | **7.62 GiB** | 0.48 GiB | **8.08 GiB** | **71.3 tok/s** | **83/83 chars (100% exact)** |
| `20L` annealed `Q4_K` (`p2_c3`) | 10.51 GiB | 0.45 GiB | 10.95 GiB | **117.4 tok/s** | **94/94 chars (100% exact)** |

### 6.2 Populated Long-Context Memory Stress Test (11,455 Tokens, `INK_CHUNK=512`, `--kv8`, `--kv-disk`)

Short prompts hide prefill scratch allocations. When prefilling **11,455 real code tokens** (`540 MiB` FP16 KV cache), `erisinky`'s default `INK_CHUNK = 4096` allocates `~3.0 GiB` of temporary prefill scratch (`14.2 GiB` peak on `mix8`). Setting **`INK_CHUNK=512`** cuts prefill scratch ~4× and keeps peak physical RAM strictly below 12 GiB throughout both prefill and decode for all ≤9.8 GiB builds (`mix8` at `10.70 GiB` still spills slightly over at `12.10–12.26 GiB`):

| Build (`11,455` populated tokens, `INK_CHUNK=512`) | KV Mode | KV RAM | Peak Total RAM (Weights + Priv.) | Decode Speed | Parity vs. In-RAM FP16 KV |
|---|---|---:|---:|---:|---|
| **`128E × 1024 Q3_K`** (`p2_c1b`, `9.80 GiB`) | FP16 In-RAM | 540 MiB | **11.20 GiB** | **62.3 tok/s** | Reference |
| **`128E × 1024 Q3_K`** (`p2_c1b`, `9.80 GiB`) | **`--kv8`** | **270 MiB** | **10.94 GiB** | **62.1 tok/s** | Approximate (8-bit KV) |
| **`128E × 1024 Q3_K`** (`p2_c1b`, `9.80 GiB`) | `--kv-disk` | 540 MiB prefill / 270 MiB dec | **11.22 GiB** | 14.0 tok/s | **Bit-identical** |
| **`96E × 1024 Q4_K`** (`p2_c2`, `9.63 GiB`) | FP16 / `--kv-disk` | 540 MiB prefill | **11.03 / 11.03 GiB** | **75.7 / 15.7 tok/s** | **Bit-identical** |
| `128E × 1024 mix8` (`p2_c1b`, `10.70 GiB`) | FP16 / `--kv-disk` | 540 MiB prefill | 12.10 / 12.26 GiB | 63.7 / 15.2 tok/s | **Bit-identical** |

**Why `--kv-disk` did not lower peak RAM at 11.5K tokens:** In `erisinky-compress/src/session.rs` (`tier_leave`), prefill attends over the full in-RAM KV cache alongside prefill scratch, and only tiers the older half to disk during decode (`release_batch()` frees scratch first). At 11.5K tokens, prefill scratch + 540 MiB KV defines the peak (`~1.41 GiB`, plus ~10–200 MiB staging overhead for `--kv-disk`). `--kv-disk` saves net peak RAM only at longer multi-turn contexts (>32K–64K tokens) at the cost of SSD read bandwidth (`~14–16 tok/s`). For 12 GiB machines up to ~32K–64K context, **`--kv8` + `INK_CHUNK=512`** is strictly better during active sessions (saving 262 MiB peak RAM at 11.5K tokens with virtually zero speed penalty: `62.3 → 62.1 tok/s`), reserving `--kv-disk` for >64K long-context sessions.

---

## 7. Token-Scaling Budgets and Data Mix (1M to 50M Tokens)

### 7.1 Grounded Modal Cost Model
Using measured Modal throughput from Phase 2 (2.6× total-to-assistant token ratio including prompts and thinking):
- **On-policy data cache (generation + BF16 `k=72` scoring):** `$6.72` (B200 `Q8_0` rollouts) + `$0.80` (B300 BF16 scoring) for `0.716M` assistant tokens = **`$10.50 / 1M` unique assistant tokens** (excluding one-time `$0.31` `Q8_0` build and `$0.71` pilot test; reducible to `~$5–$7 / 1M` with FP8 vLLM serving).
- **Training (`phase2_train.py`, B300 @ `$8.24/hr`):** Frozen-dense expert-only (`403 asst tok/s`) = **`~$5.70 / 1M`**; unfrozen full-model (`245 asst tok/s`) = **`~$9.30 / 1M`** (reducible to `~$5–$6 / 1M` with `causal_conv1d` installed and micro-batched sequences).

| Unique Asst. Tokens | Est. On-Policy Cache Cost | Est. Training Cost (Frozen-Dense / Full) | Total Est. Spend | Practical Gating Thresholds |
|---:|---:|---:|---:|---|
| **1M** *(tested)* | ~$10 | $6 / $9 | **~$16–$19** | `zs_128e` already matches stock coding at $0 train; `p2_c1b` cuts KL 33% and eliminates AgentBench tool errors. First gate: run a controlled `96E` frozen-dense vs. LR ablation here. |
| **5M** | ~$40–$52 | $28 / $46 | **~$70–$100** | **Best next gate for `p2_c1b`** (test if expanded multi-turn / coding tasks benefit beyond 1M) and **first real gate for `96E` frozen-dense** (`98 tok/s` pure `Q4_K`). Require measurable quantized GGUF pass@1 gain before scaling further. |
| **10M** | ~$75–$100 | $55 / $90 | **~$130–$190** | `p2_c1b` likely hits diminishing returns; `96E` should show whether its 5.4 pp zero-shot gap can close within 1–2 pp of stock. |
| **25M** | ~$175–$225 | $140 / $225 | **~$315–$450** | Minimum realistic budget to test whether `96E` achieves full coding parity or whether a redesigned `20L` run crosses ~80% composite. |
| **50M** | ~$325–$425 | $275 / $450 | **~$600–$875** | Scale required if attempting parity under heavy pruning (`20L` / `80E`) or full `Q2_K` QAT (`6–7.7 GiB`). Full parity for `20L` (40 logical layers) even at 50M remains speculative without adding a 4th loop pass. |

*Note:* A single 700K–1M run cannot locate a plateau or prove parity at 50M. Gate every step-up on **exported quantized GGUF pass@1 and 2,048-token truncation rates on fresh held-out tasks**—never BF16 teacher-forced KL alone.

### 7.2 Recommended Data Mix
Phase 1 was confounded by optimizer bugs, but moving to native on-policy rollouts with tool schemas eliminated thinking runaway and restored AgentBench formatting. For 5M–25M token runs aimed at coding and agentic tasks, a disciplined assistant-token mix is:
- **40% broad on-policy teacher trajectories** (general instruction, Q&A, multi-domain reasoning at `effort=low/medium` to prevent forgetting and preserve calibration).
- **30% executable coding and SWE traces** (algorithmic tasks + multi-file repo bugfixes verified by tests).
- **20% multi-turn tool-use and terminal recovery traces**, including **student-generated failure prefixes** where the compressed student makes an error and the BF16 teacher provides corrective supervision.
- **10% math and symbolic reasoning.**
- **Final 10–15% stage (optional): QAT** with straight-through `Q3_K` or `Q2_K` fake-quantization on the 3D expert tensors so weights adapt directly to the deployment block quantizer.

---

## 8. Scaling Down to 6-8 GiB

Using exact GGML super-block accounting verified within ±0.02 GiB across all six exported GGUFs (dense + embeddings + `lm_head` + `attn_v Q6_K` = `0.61 + 0.0192 × L` GiB):

| Configuration | Weight Size | Decode RAM (`erisinky`) | Quality (Measured or Projected) | Assessment |
|---|---:|---:|---|---|
| `24L × 128E × 1024 Q3_K` (`zs_128e` / `p2_c1b`) | **9.80 GiB** | **10.28 GiB** | **83.51% / 83.11%** full 3-task (**measured**) | Best ≤12 GiB native build. |
| `24L × 128E × 1152 IQ2_S` (`GSQ-RCO`) | **8.36 GiB** | N/A (`llama.cpp`) | **87.03%**\* screen (`96.9%` HE+, `72.9%` MBPP+) (**measured**) | Confirms 2-bit quant retains far more coding skill than expert/layer pruning. |
| **`24L × 128E × 1024 Q2_K`** (`p2_c1b` / `zs_128e`) | **7.74 GiB** | **~8.22 GiB** | *Projected ~84–87%* screen (**untested**) | **First thing to test for ≤8.5 GiB:** keeps all 24L × 128E; export via `llama-quantize` and eval in `llama.cpp` before writing `Q2_K` Metal kernels. |
| **`24L × 96E × 1024 Q3_K`** (`p2_c2 Q3_K`) | **7.62 GiB** | **8.08 GiB** | **82.01%** screen (`85.9%` HE+, `60.4%` MBPP+, **`12/12` AB**) (**measured**) | **Measured sub-8 GiB floor:** tool calling survives (`12/12` AB, `98.3%` JSON), while MBPP+ drops `18.8 pp`. |
| `24L × 96E × 1024 Q2_K` | **6.05 GiB** | **~6.53 GiB** | *Projected ~75–81%* without QAT | Most plausible ~6 GiB weight build; keeps 48 logical passes, likely needs 10M–25M frozen-dense + QAT healing to contain coding loss. |
| `18L × 96E × 1024 Q3_K` (`varloop ×4`) | **5.85 GiB** | **~6.33 GiB** | *High risk / unverified* | Requires `TML-d24-varloop-research` with ≥10 core layers (`4 + 10×4 + 4 = 48` passes) + heavy healing. |

Below 8.5 GiB, **coding degrades first** (MBPP+ falls 18.8 pp at `7.62 GiB`), while **tool-calling syntax and multi-turn AgentBench hold up well** (`81.7%` xLAM, `12/12` AgentBench). Reaching `6.0 GiB` weights requires stacking two concessions (`96E` + `Q2_K`, or `18L varloop` + `Q3_K`), and file size understates total RAM by `~1.0–1.5 GiB` once prefill scratch and KV cache are included.

---

## 9. Next Speedups: DSpark Multi-Token Drafting and Variable Loops

### 9.1 DSpark Multi-Token Prediction (`mtp.safetensors`) on `erisinky-compress`
`thinkingmachines/Inkling-2-Mini` bundles **`mtp.safetensors`**, a **636 MiB (`0.62 GiB`) DSpark speculative draft head** trained to predict multiple future tokens from the target model's hidden states. Both `llama.cpp`'s GGUF converter and `./erisinky` currently skip it.
- **Why `zs_128e` / `p2_c1b` should transfer cleanly to the stock draft head:** DSpark taps the four logical hidden states at layers **5, 23, 41, and 48** (post-prelude, after each loop pass, and post-postlude). Both `zs_128e` and `p2_c1b` preserve all 24 physical layers, all 48 logical passes, hidden width `d = 2304`, and **100% of untouched dense weights + `lm_head`**, with `94.3%–95.6%` top-1 agreement with the BF16 teacher.
- **Engineering requirements for `erisinky-compress`:**
  1. **Latency target:** At `70.0 tok/s` (`14.3 ms/tok`), drafting $K$ tokens + batched verification + rollback must average **<14.3 ms per emitted token** to yield a net speedup (amortizing MoE weight reads across $K+1$ verified tokens via batched matmul).
  2. **State rollback:** Rejecting a drafted suffix must rewind both the KV cache *and* the 4-tap short-convolution ring buffers (`k_proj`, `v_proj`, `post_attention`, `post_mlp` convolutions) to preserve exact greedy parity.
  3. **12 GiB headroom:** Adding `0.62 GiB` of draft weights to `9.80 GiB` uniform `Q3_K` yields `10.90 GiB` decode RAM (`~11.82 GiB` peak at 11.5K tokens with FP16 KV and `INK_CHUNK=512`, or **`~11.56 GiB`** with `--kv8` / `INK_CHUNK=256`).

### 9.2 Trading Physical Layers for Extra Loop Passes (`TML-d24-varloop-research`)
Changing loop count zero-shot on stock Inkling 2 Mini (`3 → 2` or `3 → 4` passes) spiked KL to `~2.2` ([exp1_diag_summary.json](file:///Users/jake/src/open_src/inkling-compress/results/exp1_diag_summary.json)) because stock weights are fixed to 3 passes. Thinking Machines' companion checkpoint **`thinkingmachines/TML-d24-varloop-research`** was midtrained across `1–5` loop passes and post-trained at `3`.
- **Recommended experiment:** Benchmark intact `24L` `varloop-research` at 3 vs. 4 passes first. If 4 passes holds accuracy cleanly, selectively anneal 4 physical layers (`24L → 20L`, `5` prelude + `10` core + `5` postlude) while running **4 loop passes (`5 + 10×4 + 5 = 50` logical layers vs. `48` stock)**. That fits in `10.51 GiB` pure `Q4_K` (`8.27 GiB` `Q3_K`) without cutting effective logical depth.
- **Request-level vs. per-token looping:** Start with **fixed loop passes per request** (e.g., 2 passes for simple turns, 3–4 for complex coding). Per-token early exit breaks both pass-indexed KV caches and per-pass short-convolution state, creating substantial inference complexity relative to per-request loop selection or DSpark drafting.

---

## 10. Modal Spend Ledger and Run Commands

### 10.1 Reconciled Modal Spend Ledger (**$48.81 / $50.00**)
Verified via `modal app list` (0 running apps) and reconciled across all 33 completed job receipts plus conservative upper bounds for 2 cancelled jobs (unrounded sum `$48.8149`, reported as `$48.81`; per-bucket figures rounded to `$0.01`):

| Bucket | Jobs | Hardware | Spend (Rounded) | Breakdown |
|---|---:|---|---:|---|
| **Phase 1 Diagnostics & Pilots** | 14 | CPU, H200, B300 | **$7.89** | Cache `$0.01`, diagnostics `$0.55`, zero-shot sweep `$0.19`, P1 teacher `$0.21`, 5 P1 heals `$6.21`, 5 CPU exports `$0.72` |
| **Stage 0 Audit, Zero-Shot & CUDA Build** | 5 | CPU, B200, B300 | **$3.04** | BF16 audit `$0.47`, `zs_96e` CPU export `$0.11`, CUDA `llama.cpp` build `$0.04`, `zs_128e` `Q3_K` & `mix8` GPU exports `$2.41` |
| **Phase 2 On-Policy Teacher Cache** | 7 | CPU, B200, B300 | **$8.54** | `Q8_0` GGUF build `$0.31`, pilot rollout+score `$0.71`, 3-shard full rollouts `$6.72`, full BF16 `k=72` score `$0.80` |
| **Phase 2 Training** | 4 | B300 | **$25.54** | `p2_c1` `$4.24` + `p2_c1b` `$4.14` + `p2_c2` `$7.11` + `p2_c3` `$10.05` |
| **Phase 2 GPU `llama-imatrix` Exports** | 3 | H100 | **$3.21** | `p2_c1b` `$1.493` + `p2_c2` `$0.854` + `p2_c3` `$0.860` (`$3.207` unrounded) |
| **Cancelled Jobs (Upper Bound)** | 2 | CPU, B300 | **$0.60** | Aborted CPU `imatrix` `~$0.15` + aborted single-shard rollout `~$0.45` |
| **Total** | **35** | — | **$48.81 / $50.00** | Exact unrounded sum: `$48.2149` completed + `$0.60` cancelled = `$48.8149` |

### 10.2 Verified Local Run Commands (`<12 GiB` Peak RAM)

```bash
# Recommended sub-12 GiB native build — zero-shot (83.51% full 3-task, 70.9 tok/s, 10.28 GiB decode RAM)
INK_CHUNK=512 /Users/jake/src/open_src/erisinky-compress/target/release/inkling chat \
  -m /Users/jake/src/open_src/inkling-compress/models/zs_128e_ff1024-imatrix_q3k.gguf \
  -c 32768 --kv8 --effort low

# Healed variant (83.11% full 3-task, 0 AgentBench tool errors, 70.0 tok/s, 10.94 GiB peak @ 11.5K ctx w/ --kv8)
INK_CHUNK=512 /Users/jake/src/open_src/erisinky-compress/target/release/inkling chat \
  -m /Users/jake/src/open_src/inkling-compress/models/p2_c1b_128e_ff1024_exp-imatrix_q3k.gguf \
  -c 32768 --kv8 --effort low

# Ultra-long context with exact disk-tiered KV cache (--kv-disk)
INK_CHUNK=512 /Users/jake/src/open_src/erisinky-compress/target/release/inkling run \
  -m /Users/jake/src/open_src/inkling-compress/models/p2_c1b_128e_ff1024_exp-imatrix_q3k.gguf \
  -c 65536 --kv-disk --effort low -p "Write a thread-safe LRU cache in Python."

# Sub-8 GiB build (7.62 GiB weights, 8.08 GiB decode RAM, 71.3 tok/s, 12/12 AgentBench)
INK_CHUNK=512 /Users/jake/src/open_src/erisinky-compress/target/release/inkling chat \
  -m /Users/jake/src/open_src/inkling-compress/models/p2_c2_96e_ff1024-imatrix_q3k.gguf \
  -c 32768 --kv8 --effort low
```


---

## 11. Phase 3 Update: Sub-8 GiB `Q2_K` Champion, QAD Pilot, Variable Loops, and `erisinky` v0.2.1

In Phase 3 we tested three follow-ups identified at the end of Phase 2: (1) exporting and evaluating `FF=1024` uniform **`Q2_K` (`7.74 GiB`)** alongside a `$5.36` Quantization-Aware Distillation (`QAD`) pilot, (2) evaluating Thinking Machines' **`TML-d24-varloop-research`** across `2–5` loop passes (`--loops N`), and (3) cleanly rebasing our M1–M4 + `Q2_K`/`Q3_K` + `ModelGeom` + Metal 3.2 engine work directly onto upstream `Eriskii/erisinky` `v0.2.1` (`41f3bd6`), fixing every P0/P1/P2 issue raised by Astra's adversarial audit ([codex_phase3_review.md](file:///Users/jake/src/open_src/inkling-compress/docs/codex_phase3_review.md)).

### 11.1 Phase 3 Evaluation Matrix (`64` HE+ / `48` MBPP+ / `60` xLAM / `12` AgentBench, `effort=low`, `temp=0`, `0` cancels)

All 10 Phase 3 runs executed identically via `eval/eval_suite.py` on Modal H100 (`results/evals/p3_*.json`):

| Build | Weights | HE+ (64) | MBPP+ (48) | xLAM (60) | 3-Task Macro | AgentBench (12) | 4-Task Screen |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`p2_c1b` `128E×1024` imatrix `Q2_K` (Champion)** | **7.742 GiB** | 87.5% | 72.9% | **88.3%** | **82.92%** | **12/12 (`1` err)** | **87.19%** |
| `qad` `128E×1024` uncalibrated `Q2_K` *(pilot)* | 7.742 GiB | **89.1%** | **77.1%** | 83.3% | **83.16%** | 11/12 (`3` err) | 85.28% |
| `qad` `128E×1024` imatrix `Q2_K` *(grid mismatch)* | 7.742 GiB | 84.4% | 70.8% | 80.0% | 78.40% | 12/12 (`4` err) | 83.80% |
| `zs` `128E×1024` imatrix `Q2_K` | 7.742 GiB | **92.2%** | 64.6% | 86.7% | 81.15% | 11/12 (`5` err) | 83.78% |
| `varloop` `24L×128E×1024` `Q3_K` (`p2 / p3 / p4 / p5`) | 9.798 GiB | 84.4 / 89.1 / 89.1 / 87.5% | 81.2 / 79.2 / 81.2 / 81.2% | 51.7 / 61.7 / 58.3 / 55.0% | 72.43 / **76.63** / 76.21 / 74.58% | 11 / **12** / 11 / 11 | 77.24 / **82.47** / 80.08 / 78.85% |
| `varloop` `24L×96E×1024` `Q3_K` (`p3 / p4`) | 7.616 GiB | 81.2 / 81.2% | 64.6 / 64.6% | 73.3 / 75.0% | 73.05 / 73.61% | 10 / 10 | 75.62 / 76.04% |

Key Phase 3 findings:
- **`p2_c1b` imatrix `Q2_K` (`7.742 GiB`) is the winning Sub-8 GiB / 16 GB Mac deployment model:** At `87.19%` 4-task screen (`82.92%` 3-task macro, `12/12` AgentBench with `1` tool error), it outscores `8.36 GiB` `GSQ-RCO-IQ2_S` (`87.03%`, `8` tool errors) while using standard uniform GGML `Q2_K` blocks supported natively by both `llama.cpp` and `erisinky`.
- **QAD (`qad_q2k.py`, `$5.36`, `562,666` assistant tokens) lesson:** Fake-`Q2_K` held-out Forward-KL dropped 29.5% (`0.11175 → 0.07874`, top-1 `90.45% → 92.04%`), lifting unweighted `Q2_K` export to the highest `Q2_K` coding average (`83.1%`: `89.1%` HE+, `77.1%` MBPP+) and raising DSpark speculative acceptance on `code_avl` (`2.86 → 4.16`). However, Astra's block-level audit showed our Python STE quantizer differed from `ggml`'s 37-candidate imatrix solver on `254/256` weights per block, explaining why exporting the QAD checkpoint with `llama-imatrix` regressed (`78.40%`) while unweighted export gained `+0.24 pp` on the 3-task macro (at `-1` AgentBench task). We kept `p2_c1b-imatrix_q2k` as the primary 16 GB Mac champion and published `Inkling-2-Mini-FF1024-QAD-Q2_K.gguf` alongside it as an experimental coding/DSpark build.
- **Variable-loop (`TML-d24-varloop-research`) verdict:** `TML-d24-varloop-research` starts well behind `Inkling-2-Mini` on tool calling (`51.7–61.7%` xLAM at `128E`, `75.0%` at `96E`) and `96E` 4-pass (`7.616 GiB`, `73.61%` 3-task, `10/12` AB) trails `p2_c1b` `Q2_K` (`7.742 GiB`, `82.92%` 3-task, `12/12` AB) by `9.31 pp` and `2` AgentBench tasks. We deferred `96E` varloop healing to preserve budget while shipping full `--loops N` support (validated against GGUF `loop.varying`) in `erisinky`.

### 11.2 Upstream `erisinky` v0.2.1 Integration & M4 Max Verification (`jakemannix/erisinky:feat/m1-m4-and-compressed-models`)

We built a clean 3-commit branch directly off `Eriskii/erisinky` `origin/main` (`41f3bd6`, `v0.2.1`) addressing every P0/P1/P2 finding from Astra's audit ([codex_phase3_review.md](file:///Users/jake/src/open_src/inkling-compress/docs/codex_phase3_review.md)):
1. **`c25821c`**: Apple7/8/9 (M1–M4) `cooperative_tensor` accumulator layout (`INK_ACC_WIDTH = if Apple10 { 4 } else { 2 }`) across all `v0.2.1` shaders (`prefill`, `batch`, `batch_opt`, `bench_kernels`, `persona`, `dspark`) + `layout_ok()` + `accumulator_tests.rs`.
2. **`61790db`**: Per-`Engine` `ModelGeom` (eliminating process-wide mutable geometry atomics), native `Q2_K`/`Q3_K` kernels across standalone decode, prefill, `BatchEngine`, `Kv256kPool`, `MsEngine`, `Persona` LoRA, and `verify.metal` (zero-bloat specialized `k_moe_u_gu_p_q2k/q3k` and `k_moe_u_dn_p_q2k/q3k/q4k`), skipping unnecessary `4.27 GiB` `Q4_0` repack on non-`Q8_0`/`Q5_0` layers, `ModelGeom::is_stock_topology()` pool guards, `set_tokens()` bounds checks, and `--loops N` validated against `loop.varying`.
3. **`b103582`**: Race-free **Metal 3.2 (macOS 15 Sequoia)** fallback (`4.0 → 3.2`, preserving both `MTLMathMode::Fast` and device-scope atomic fences in `last_tg()`, testable via `INK_METAL3=1`), clean macOS 26+ feature guards, zero Rust compiler warnings, and updated `README.md`.

Verified on **Apple M4 Max** (AC Power, macOS 26 / Metal 4.0, `acc_w=2`, `./target/release/inkling`):

| Model | Weights | 2,256-tok Prefill | Standalone Decode | `--slow --turbo ws3p` + DSpark (`n=350` Rust AVL) | 256K `Kv256kPool` (`B=1`, `WHT-KV4`) |
|---|---:|---:|---:|---:|---:|
| Stock `Q4_K_M` (`FF=1152`) | 16.28 GiB | 1,156.7 tok/s | 71.47 tok/s | 82.76 tok/s (`E[L]=1.85`, `+4.27 GiB` repack) | — |
| Healed `Q3_K` (`FF=1024`) | 9.80 GiB | 1,175.8 tok/s | 64.84–66.37 tok/s | 87.68 tok/s (`E[L]=2.05`, `0 B` repack) | — |
| **Healed `Q2_K` Champion (`FF=1024`)** | **7.74 GiB** | **1,210.7 tok/s** | **71.59 tok/s** | **115.47 tok/s** (`E[L]=3.79`, `0 B` repack) | **30.11 tok/s** (`0.25 GiB` pool / `0.72 GiB` rusage, `~8.46 GiB` total) |
| Healed `Q2_K` (`INK_METAL3=1`, Metal 3.2) | 7.74 GiB | 472.9 tok/s | 69.64–70.66 tok/s | *(graceful standalone fallback)* | *(requires Metal 4.0)* |

- **`check-verify` parity:** `16/16` Dense, `16/16` Sparse, and `16/16` Sparse Tree (`INT8-SWA`) Top-1 exact on both `Q2_K` and `Q3_K` (`T1_vs_T4 = 0.000000`, `T1_vs_T8 = 0.000000`, tree sibling isolation `[0.0, 0.0, 0.0]`).
- **`bench-256k` on `7.74 GiB Q2_K`:** `4/4` needle recall at 256K, `16/16` argmax vs exact engine (`mean KL = 0.0043–0.0160`), `B=96` independent `354.6 tok/s`, `B=128` radix-shared `333.2 tok/s`.
- **Public HuggingFace release:** All 6 compressed GGUFs (`7.62–9.80 GiB`) + model card published publicly (verified HTTP 200 unauthenticated download) at [`jakemannix/Inkling-2-Mini-Compressed-GGUF`](https://huggingface.co/jakemannix/Inkling-2-Mini-Compressed-GGUF).
- **Phase 3 Cloud Spend:** 10 remote H100 evals (`~$15.19`), `qad_128e_ff1024_q2k` B300 training (`$5.36`), GPU exports (`$4.04`: QAD `$2.11` + `96E` varloop `$1.93`), `zs` CPU export (`$0.24`), plus Stage 0 varloop diagnostics & HF publish — total Phase 3 spend remained comfortably within the `$50.00` Phase 3 cap, with **0** running Modal apps (`modal app list` verified all `inkling-*` apps `stopped`).
