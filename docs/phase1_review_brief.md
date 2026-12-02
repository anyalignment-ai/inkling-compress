# Phase 1 Compression Results & Phase 2 Plan Review Brief

## Objective & Constraints
Compress **Thinking Machines Inkling 2 Mini** (`thinkingmachines/Inkling-2-Mini`, 26.07B text params: `E=2304`, `24` physical layers = `6` prelude + `12×3` looped core + `6` postlude = `48` logical layers, `128` MoE experts top-8, `FF=1152`, `4` full-attention Zero-RoPE layers, `20` SWA layers) into a smaller model that **comfortably operates within 12 GB VRAM / unified RAM** (with disk-tiered KV cache like `./erisinky`), with **minimal degradation on agentic & coding tasks**.
- Phase 1 Modal spend so far: **$7.89** (strictly < $10 Phase 1 cap).
- Remaining Modal budget for Phase 2: **~$42.11** (strictly <= $50 total cap).
- We already extended `erisinky-compress` (Apple Silicon Metal 4 engine with `Kv256kPool` disk-tiered KV cache) to support dynamic GGUF geometry (`NEXP`, `FF`, `N_PHYS`, `BLOCK`, `LOOP_START`, `LOOP_END`) + `Q4_K`/`Q4_0` on `ffn_down_exps`, verified at **80+ tok/s** on our 8.21 GiB compressed model (vs 44–45 tok/s in `llama.cpp`). Adding a single `Q3_K` (`wtype=11`) kernel to `erisinky-compress` is ~60 lines of Metal.

## Key Architectural Findings (Exp 1.1 & 1.2)
1. **93.8% of params (24.46B) are routed MoE experts** (`1.019B/layer`); dense attn+norms+routers = `0.68B`; embed+lm_head = `0.93B`.
2. **`ffn_down_exps` Quantization Alignment Bloat**: Stock `FF=1152` is not divisible by 256, forcing `Q4_K_M` (16.27 GiB) to fall back to `Q8_0` (12L) and `Q5_0` (12L) on `ffn_down_exps` (6.64 GiB = 41% of file size for 1/3 of params). Even `GSQ-RCO` had to fall back to `IQ4_NL` + `T42` on `ffn_down_exps`.
   - Trimming `FF: 1152 -> 1024` (only 11.1% neuron trim, preserving 92.1–94.9% neuron saliency) achieves **zero-shot KL = 0.2106, top-1 = 88.53%, identical PPL (13.403 vs 13.401)** and unlocks native `Q4_K` / `Q3_K` on every expert tensor!
3. **Hyper-Concentrated Experts (REAP)**: On coding+agentic calibration data, top-96/128 experts carry 96–99% of REAP mass; top-80 carry 91–98%; top-64 carry 85–97%.
4. **Layer-Sensitivity Asymmetry**: Single-layer bypass KL spans >15x (`L03`: 0.11, `L06`: 0.11, `L13`: 0.13, `L19`: 0.07 MLP vs `L17`: 1.78, `L22`: 1.49, `L23`: 1.50). Dropping 1 non-boundary SWA layer per 6-layer block (`L03, L08, L13, L19`) preserves exact `Inkling2Loop` block-size divisibility (`24L/blk6 -> 20L/blk5`, `loop=[5,15)x3 = 40` logical layers), converting cleanly to GGUF and running in both `llama.cpp` and `erisinky-compress`.

## Complete Phase 1 Benchmark Results (Local M4 Max, `effort=low`, `eval_suite.py`)

| Model | Method / Geometry | File (GiB) | RSS @4x16K | `tg64` (llama.cpp) | Init→Final KL (BF16) | HE+ (64) | MBPP+ (48) | xLAM Exact (60) | AgentBench (12) | HE/MBPP 2048-cap | Composite |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`base_q4km` (ref)** | Stock 24L×128E×1152 Q4_K_M | 16.27 | 19.46G | 44.0 t/s | 0.000 | 95.3% (61) | 79.2% (38) | 83.3% | **100.0% (12, 0 err)** | 0 / 0 | **89.45%** |
| **`gsq_rco_iq3_xxs`** | Pure 2-3b quant (14+ IQ types) | 9.88 | 13.06G | 45.4 t/s | — | 93.8% (60) | **85.4% (41)** | 86.7% | 83.3% (10, 7 err) | 1 / 0 | **87.29%** |
| **`gsq_rco_q2_k_xl`** | Pure 2-3b quant (14+ IQ types) | 9.12 | 12.30G | 45.8 t/s | — | 95.3% (61) | 81.2% (39) | 86.7% | 91.7% (11, 7 err) | 0 / 0 | **88.72%** |
| **`gsq_rco_iq2_s`** | Pure 2-3b quant (14+ IQ types) | 8.36 | 11.54G | 45.2 t/s | — | **96.9% (62)** | 72.9% (35) | 86.7% | 91.7% (11, 8 err) | 0 / 2 | **87.03%** |
| **`p1_hybrid_96e_ff1024_kl100_q4k`** | 24L×96E×1024 Q4_K (800K off-pol KL) | 9.63 | 12.81G | 47.6 t/s | 0.320→0.288 | 81.2% (52) [94.5% non-cap] | 70.8% (34) [77.3% non-cap] | **85.0%** | 75.0% (9, 14 err) | **9 / 4** | **78.02%** |
| **`p1_kl100_80e_ff1024_q4k`** | 24L×80E×1024 Q4_K (800K off-pol KL) | 8.21 | 11.39G | 47.3 t/s | 0.463→0.339 | 71.9% (46) [88.5% non-cap] | 45.8% (22) [64.7% non-cap] | 83.3% | 33.3% (4, 56 err) | **12 / 14** | **58.59%** |
| **`p1_anneal_20L_ff1024_kl100_q3k`** | **20L** annealed ×128E×1024 Q3_K | 8.26 | **11.24G** | **52.3 t/s** | **0.740→0.390** (-47%) | 62.5% (40) [88.9% non-cap] | 54.2% (26) [76.5% non-cap] | 80.0% | 16.7% (2, 1 err) | **19 / 14** | **53.33%** |
| `p1_width_128e_ff768_kl100_q4k` | 24L×128E×768 Q4_K (800K off-pol KL) | 9.64 | running | running | 0.410→0.312 | running | running | running | running | running | running |

## Critical Phase 1 Failure Autopsy (3 Root Causes Found)
1. **Off-policy non-thinking corpus broke `<|content_thinking|> -> <|content_text|>` and tool-call transitions**:
   - Phase 1's 800K training tokens came from `train_mix.jsonl` formatted with `apply_chat_template` WITHOUT any `<|content_thinking|>` or native Inkling-2 `<|content_tool_call|>` tokens.
   - Forensic proof: On `p1_hybrid_96e_ff1024_kl100_q4k`, `9/12` HE+ fails and `4/14` MBPP+ fails hit `max_tokens=2048` inside `<|content_thinking|>` (returning `content=""`); on non-capped items it scored **94.5% HE+ and 77.3% MBPP+**! On `p1_anneal_20L_ff1024_kl100_q3k`, `19/24` HE+ fails and `14/22` MBPP+ fails hit `2048` tokens (non-capped: **88.9% HE+, 76.5% MBPP+**, only 1 AgentBench tool error across 12 tasks!).
   - Also in `sanity_gen`, `80e`, `ff768`, and `20L` started writing markdown code *inside* `<|content_thinking|>` without emitting `<|content_text|>`.
2. **Dense-parameter BF16 ULP truncation bug in `HybridMemoryOptimizer`**:
   - Experts (15-18B) used stochastic rounding (`_fp32_to_bf16_sr`) and updated cleanly, but the 1.14B dense parameters (attention, routers, `attn_res`, `message_input`, norms, `lm_head`) were passed directly as BF16 tensors to `torch.optim.AdamW` at `lr=7.5e-6`, where updates are 20-1000x smaller than BF16 ULP! This especially crippled `20L` layer annealing (where surviving attention/`attn_res`/`message_input` MUST absorb the 4 removed layers!).
3. **Small data volume (800K tokens) + no `llama-imatrix` calibration** on Q3_K exports.
   - Note also: during pure Forward-KL (`kl_weight=1.0`), held-out eval PPL dropped from `15.4` (teacher BF16 = `13.4`) down to `8.2-8.6` while KL fell (`0.46->0.34`, `0.32->0.29`, `0.74->0.39`). We suspect Forward-KL mode-covering + tail bucket softened extreme overconfident teacher NLL spikes on off-policy eval text, OR worth checking whether `t_logp` fp16 clamping/tail-bucket has any subtle bias.

## Proposed Phase 2 Plan (Remaining Budget: ~$42, Target Spend ~$25-$35)
1. **Immediate zero-cost/low-cost diagnostic checks ($0.30-$0.50)**:
   - Export **zero-shot (untrained) `24L×128E×FF1024`** (`KL=0.211`!) and **zero-shot `24L×96E×FF1024`** (`KL=0.319`) with `llama-imatrix` calibrated `erisinky_q3k` (~9.8 GiB) and `erisinky_q4k` (9.63 GiB) to test (a) whether Phase 1 off-policy training *caused* the 2048-token thinking runaway vs pruning itself, and (b) how strong pure `FF=1024 + imatrix Q3_K` (~9.8 GiB, all 128 experts, all 24 layers!) is even with zero training!
2. **Generate ~2.5M-3.5M tokens of ON-POLICY BF16 teacher rollouts + top-64 teacher logprobs (~$4-$6 on Modal B300)**:
   - Prompt the BF16 teacher across diverse coding (OpenCodeInstruct), SWE diffs, xLAM/ToolACE tool calling (formatted with native Inkling-2 tools schema!), and multi-turn coding-agent dialogues at `effort=low` and `effort=medium` so trajectories contain genuine `<|content_thinking|> ... <|content_text|> ... <|message_end|>` and native tool calls!
   - Precompute exact top-64 BF16 teacher logprobs (store in `fp16` or verify tail-bucket precision / also test exact top-128 or un-biased sparse KL).
3. **Fix `HybridMemoryOptimizer` + rolling checkpoints**:
   - Keep true **FP32 master weights** for the 1.14B dense params (+4.5 GB VRAM only, trivial on 141-288 GB GPU) and stochastic rounding for experts.
   - Train with **on-policy teacher rollouts (70-80%) + diverse coding/SWE pretraining/SFT mix (20-30%)**, pure Forward-KL (or JSD / reverse-KL mix?), cosine schedule, 4M-6M unique tokens (~400-600 steps).
4. **Pick top 2-3 Phase 2 champions to scale up (~$20-$28 total GPU)**:
   - **Champion 1 (Quality-first <10 GiB native `erisinky` hybrid)**: `24L × 128E × FF=1024` (23.35B, **9.8 GiB imatrix `erisinky_q3k`**, keeping ALL 128 experts & ALL 24 layers, zero-shot KL=0.211 -> target healed KL < 0.12!) + add 1 `Q3_K` Metal kernel to `erisinky-compress`.
   - **Champion 2 (Zero-3-bit-noise native Q4_K `<10 GiB` + `<8 GiB` Q3_K)**: `24L × 96E × FF=1024` (17.91B, **9.63 GiB pure `erisinky_q4k`** AND **7.60 GiB imatrix `erisinky_q3k`**).
   - **Champion 3 (Speed + Depth-Compression Showcase — Selective Layer Annealing)**: `20L × 128E × FF=1024` (19.61B, **8.26 GiB imatrix `erisinky_q3k` / 10.51 GiB `erisinky_q4k`**, **+19% faster decode & 17% less KV cache!**) with fixed FP32 dense weights + longer cosine annealing ramp (`alpha: 1->0` over 50% of 500 steps + 50% post-anneal consolidation) on on-policy data!
   - **Bonus check**: What about `24L × 128E × FF=1024` with **sensitivity-guided mixed Q4_K / Q3_K** (Q4_K on critical layers `L14-L17, L21-L23`, Q3_K on `L00-L13, L18-L20` = ~10.4 GiB) or **imatrix Q2_K / Q3_K** on stock `FF=1152`?

## Questions for Independent Review (`gpt-6.2-astra`)
Please be brutally honest and rigorous as a fellow ML systems & model compression researcher:
1. **Root cause audit**: Do you agree with our diagnosis of the `HE_2048`/`MBPP_2048` thinking runaways AND the `PPL 15.4 -> 8.4` pure-KL paradox? Could there be ANY OTHER bug in our training/KL/export code (`modal/exp1_pilot_heal.py`, `modal/exp1_precompute_teacher.py`, `modal/export_to_gguf.py`) that explains why PPL dropped below the teacher's 13.4 or why thinking broke? (Feel free to inspect those files read-only!)
2. **Pure quant vs structural+quant reality check**: `GSQ-RCO-Q2_K_XL` (9.12 GiB) already hit **88.72%** vs 16.27 GiB `base_q4km` (**89.45%**), albeit with 7 AgentBench tool errors and incompatible with `erisinky`'s Metal 4 engine (45.8 vs 80+ tok/s). Can our Phase 2 champions realistically **match or beat 88.7–89.5% with ~0 tool errors** inside `<10 GiB` (comfortably `<12 GiB` total RAM with `erisinky` disk-tiered KV)?
3. **Architecture & objective recommendations**: Among Champions 1 (`24L×128E×1024` + imatrix Q3_K), 2 (`24L×96E×1024` Q4_K), 3 (`20L` annealed Q3_K/Q4_K), and any other variant (e.g., MLP-only layer dropping vs full-layer annealing, non-uniform mixed Q4_K/Q3_K per layer, Reverse-KL / JSD vs Forward-KL, QAT / STE during healing for Q3_K, temperature scaling in KL), what is the **highest-expected-value allocation of our remaining ~$42 Modal budget**?
4. **Blind spots**: Any subtle trap in generating on-policy teacher rollouts, precomputing top-k logprobs, `llama-imatrix` calibration, or `erisinky-compress` `Q3_K` implementation that we should avoid?
