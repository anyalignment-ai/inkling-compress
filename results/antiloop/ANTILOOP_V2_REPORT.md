# Weight-Level Anti-Loop Investigation & Frozen-Expert Retuning Report (`Inkling-2-Mini-FF1024`)

> **Date:** 2026-12-05
> **Status:** Complete (all Modal jobs finished & stopped; all local evals + two full 12-task Polyglot SWE-bench confirmation runs complete). Held locally — **not posted to any GitHub PR**.
> **Total Cloud Spend:** **`$17.0646 / $20.00`** logged in [COST_LEDGER_ANTILOOP.jsonl](./COST_LEDGER_ANTILOOP.jsonl) (`+$0.03` unlogged ~20s failed `gguf` import boot ≈ **`$17.09 / $20.00`**, **`~$2.91` under cap**).

---

## Executive Summary

We set out to eliminate long-context thinking repetition loops **inside portable GGUF weights** (so the fix works automatically across `erisinky`, `inkling-ikv`, `llama.cpp`, LM Studio, and Ollama — no runtime hack required), while staying anchored on compact sizes for **12–16 GB cards**: **`FF1024-Q2_K` (`7.74 GiB`)** and **`FF1024-Q3_K` (`9.80 GiB`)**.

**What worked:** Freezing all 48 exact quantized MoE expert tensors (byte-for-byte SHA-256 identical to the target `Q2_K` / `Q3_K` GGUF) and lightly retuning **only** the unquantized `F32` control knobs (`58.1M` params: norms, expert routers, loop gates, convs) and attention projections (`624.8M` params: `Q/K/V/O`, gate, rel, sink — re-quantized to official `Q4_K` / `Q6_K`) in two quick stages:
1. **Stage A (`tune_kl`, 80 steps):** Match the unpruned `Inkling-2-Mini` teacher on mixed short tool/code + long `4K` `effort=0.9` reasoning traces (leak-free calibration corpus; zero overlap with SWE-bench eval repos). Restores balance between attention and the quantized/pruned experts.
2. **Stage B (`tune_kl_al`, 40 steps):** Continue teacher matching with a gentle penalty (`alpha=0.04`) on verbatim 3rd+ consecutive repeats inside `<|content_thinking|>` blocks only (built synthetically from non-eval traces).

### Bottom-Line Results

| Model | Size | Sampled Loop Stress Test (28 trials) ↓ | Clean Unseeded (12) ↓ | Coding/Tool Composite ↑ | 12-Task Polyglot SWE-bench (`base` + lossless `DSpark`) ↑ | `-n 24576` SWE-bench Loops ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `Inkling-2-Mini-Q8_0` (`llama-server`) | `25.91 GiB` | — | — | — | `8/12` (`66.7%`) | `0/12` |
| `Inkling-2-Mini-Q4_K_M` (`base` / `.ikv --fast`) | `16.28 GiB` | `12/28` (`42.9%`) | `0/12` | — | `8/12` / `9/12` (`75.0%`) | `0/12` (`0/36` all) |
| `unsloth UD-Q2_K_XL` (`llama-server`) | `8.51 GiB` | `15/28` (`53.6%`) | `1/12` | — | `6/12` (`50.0%`) | `0/12` |
| Un-tuned `FF1024-Q2_K` (`base` / `.ikv --fast`) | `7.74 GiB` | `15/28` (`53.6%`) | `1/12` | `87.2%` | `6/12` / `7/12` (`58.3%`) | `1/12` / `2/12` |
| **`FF1024-Q2_K-v2-tune_kl_al`** | **`7.74 GiB`** | **`4/28` (`14.3%`)** | **`0/12`** | **`88.7%` (`+1.5`)** | **`9/12` (`75.0%`, `10/12` F2P)** | **`1/12`** (`prom-11859`) |
| Un-tuned `FF1024-Q3_K` | `9.80 GiB` | `15/28` (`53.6%`) | `1/12` | `87.4%` | — | — |
| **`FF1024-Q3_K-v2-tune_kl_al`** | **`9.80 GiB`** | **`2/28` (`7.1%`)** | **`0/12`** (`0/14` all!) | **`89.7%` (`+2.3`)** | **`8/12` (`66.7%`, `9/12` F2P)** | **`0/12`** |

- Combined across both retuned `v2` models (**24 SWE-bench tasks**, `1,633` tool turns, `832,840` generated tokens): **`17/24` (`70.8%`) strict resolved**, **`19/24` F2P**, **`236/238` (`99.2%`) P2P**, **`6/6` Redis resolved**, **`2/2` on `tokio-rs__tokio-4384`** (which failed `0/8` on every prior model including `Q8_0` and `Q4_K_M`), **`1/24` `-n 24576` loop**, **`0` crashes**, **`0` `AUTO-DENIED`**, and **`0` 200-turn caps**.

---

## 1. Root-Cause Diagnosis

1. **Why loops happen:** Intact 4-bit/6-bit attention copy heads overpower MoE feed-forward layers that were slightly weakened by width pruning (`FF: 1152 → 1024`) and 2-bit/3-bit quantization. On unbiased neutral repeat probes (built from passing `Q4_K_M` thinking blocks — zero self-generation bias), 8th-repeat escape probability stepped down cleanly with both compression steps: `2.5%` (`Q8_0`/`Q4_K_M`) → `1.7%` (`FF1024-Q3_K`) → `1.3%` (`FF1024-Q2_K`).
2. **`unsloth UD-Q2_K_XL` (`8.51 GiB`) is NOT loop-immune:** Under our controlled 28-trial sampled stress test (`llama-server`), `unsloth` looped **`15/28` (`53.6%`, `1/12` clean unseeded)** — slightly higher than un-tuned `FF1024-Q2_K` (`14/28` on `llama-server`, `15/28` on `erisinky`). Its `0/12` in the earlier SWE-bench run reflected lucky sampling on `n=12`.
3. **Runtime flag isolation (`erisinky`):**
   - **Sparse KV (`Kv256k` KV4 + top-128) is innocent:** `15/28` loops vs. `17/28` on dense KV.
   - **Exact lossless `DSpark` (`--turbo lossless`) is neutral and fast:** `15/28` loops at **`85.6 tok/s`**.
   - **`--turbo ws3p` and `L17-Coda=5.0` nudged unseeded loops up:** Both scored `18/28` (`4/12` and `3/12` clean unseeded vs. `1/12` baseline). Both confirmation runs therefore used `--turbo lossless` without `ws3p` or `L17-Coda`.
4. **Long-context `imatrix` + frozen-grid rounding (`GPTQ`) improved calibration, not loops alone:** On `FF1024-Q2_K`, long-context `-c 8192` `imatrix` + frozen-grid rounding across all 48 `Q2_K` expert tensors lowered pre-loop prediction mismatch on normal tokens (`-16%` real, `-11%` neutral — matching a `9.32 GiB` 4-bit `down` upgrade on neutral `pre_256 = 0.318`), but sampled loops remained `15–16/28`.
5. **Bug caught & fixed between `v1` and `v2` tuning:** Our first tuning pilot (`v1`) skipped Inkling-2-Mini's built-in final logit softcapping (`30.0 * tanh(x / 30.0)`) in the chunked output-layer shortcut. Local checks caught immediately that `v1` had softened its predictions slightly (`KL_k` rose from `0.0186 → 0.0832` on Stage A). In `v2` ([antiloop_tune_dense.py](../../modal/antiloop_tune_dense.py)), we added exact softcapping + a hard startup parity check (`max_abs=0.00000` vs. `model.forward().logits`), output-entropy tracking, a fresh `_sc` teacher cache key, gentler learning rates, and offloaded CPU-only GGUF packaging off the H200 (saving `~$1.50` across both models).

---

## 2. Training Progression (`v2`, Softcap-Exact)

| Model | Stage | Short Code/Tool KL ↓ | Long 4K Thinking KL ↓ | Student Entropy (`T=0.368`) | Held-Out Repeat Escape `P(esc)` ↑ |
|---|---|---:|---:|---:|---:|
| **`FF1024-Q2_K v2`** (`7.74 GiB`, from GPTQ template) | `init` (frozen `Q2_K`) | `0.04601` | `0.14447` | `0.416` | `5.1%` |
| | Stage A (`tune_kl`, 80s) | `0.04993` | **`0.10945` (`-24.2%`)** | `0.436` | `7.3%` |
| | Stage B (`tune_kl_al`, +40s) | **`0.04576`** | **`0.11040` (`-23.6%`)** | **`0.436`** | **`36.0%` (`7.0×`)** |
| **`FF1024-Q3_K v2`** (`9.80 GiB`, from `lcim` template) | `init` (frozen `Q3_K`) | `0.02988` | `0.14945` | `0.401` | `5.2%` |
| | Stage A (`tune_kl`, 80s) | `0.03660` | **`0.10714` (`-28.3%`)** | `0.404` | `7.2%` |
| | Stage B (`tune_kl_al`, +40s) | **`0.03152`** | **`0.11032` (`-26.2%`)** | **`0.417`** | **`36.5%` (`7.1×`)** |

*Hard export checks verified on every GGUF:* exact template byte size (`8,312,450,464 B` for `Q2_K`; `10,520,751,520 B` for `Q3_K`), `654` tuned dense tensors transplanted, all `50` frozen tensors (`48` MoE expert tensors + `token_embd` + `output`) **SHA-256 identical**, `0` unclassified tensors in [audit_gguf_headers.py](../../scripts/antiloop/audit_gguf_headers.py).

---

## 3. Full 18-Arm Sampled Loop Stress Test (`28` Paired Rollouts Each = `504` Total Rollouts)

Prompts come from 7 real truncated long-context transcript locations (`14` `pre256` unseeded cuts — 2 of which on `v3_fast__redis-10068` start *already mid-loop*, leaving **`12` clean unseeded trials** — plus `14` `seed_k2` cuts where we forcibly inject 2 repetitions of the loop phrase), `temp=1.0`, `top_p=0.95`. Decode `tok/s` excludes `gen < 8` tokens to avoid `1`-token timer-clamp spikes.

| # | Arm | Loops (`n=28`) ↓ | `pre256` (`n=14`, clean `n=12`) ↓ | `seed_k2` (`n=14`) ↓ | Clean `end_think` ↑ | `tok/s` (`gen≥8`) | `DSpark E[L]` |
|---:|---|---:|---:|---:|---:|---:|---:|
| 01 | `ff1024_q2k` · `erisinky` dense | `17/28` (`60.7%`) | `3/14` (`1/12`) | `14/14` | `7` | `60.7` | — |
| 02 | `ff1024_q2k` · `erisinky` sparse | `15/28` (`53.6%`) | `3/14` (`1/12`) | `12/14` | `10` | `34.0` | — |
| 03 | `ff1024_q2k` · `DSpark lossless` | `15/28` (`53.6%`) | `3/14` (`1/12`) | `12/14` | `8` | `85.6` | `4.44` |
| 04 | `ff1024_q2k` · `DSpark ws3p` | `18/28` (`64.3%`) | `6/14` (`4/12`) | `12/14` | `7` | `103.4` | `4.61` |
| 05 | `ff1024_q2k` · `L17-Coda=5.0` | `18/28` (`64.3%`) | `5/14` (`3/12`) | `13/14` | `6` | `33.8` | — |
| 06 | `ff1024_q3k` · `erisinky` sparse | `15/28` (`53.6%`) | `3/14` (`1/12`) | `12/14` | `6` | `32.7` | — |
| 07 | `q4_k_m` (`16.28 GiB`) · sparse | `12/28` (`42.9%`) | `2/14` (`0/12`) | `10/14` | `6` | `33.4` | — |
| 08 | `ff1024_q2k` · `llama-server` dense | `14/28` (`50.0%`) | `2/14` (`0/12`) | `12/14` | `8` | `25.0` | — |
| 09 | `unsloth UD-Q2_K_XL` · `llama-server` | `15/28` (`53.6%`) | `3/14` (`1/12`) | `12/14` | `7` | `21.3` | — |
| 10 | `ff1024_q2k_gptq` · `DSpark lossless` | `16/28` (`57.1%`) | `5/14` (`3/12`) | `11/14` | `6` | `84.8` | `4.48` |
| 11 | `ff1024_q2k_lcim` · `DSpark lossless` | `15/28` (`53.6%`) | `2/14` (`1/12`) | `13/14` | `4` | `88.5` | `4.80` |
| 12 | `ff1024_q2k_v1_tune_kl` *(pre-softcap fix)* | `11/28` (`39.3%`) | `2/14` (`0/12`) | `9/14` | `13` | `74.1` | `3.86` |
| 13 | `ff1024_q2k_v1_tune_kl_al` *(pre-softcap fix)* | `0/28` (`0.0%`) | `0/14` (`0/12`) | `0/14` | `22` | `67.3` | `2.76` |
| 14 | `ff1024_q3k_lcim` · `DSpark lossless` | `15/28` (`53.6%`) | `3/14` (`1/12`) | `12/14` | `8` | `80.6` | `4.52` |
| 15 | `ff1024_q2k_v2_tune_kl` · `DSpark lossless` | `14/28` (`50.0%`) | `3/14` (`1/12`) | `11/14` | `9` | **`95.4`** | `4.53` |
| **16** | **`ff1024_q2k_v2_tune_kl_al` · `DSpark lossless`** | **`4/28` (`14.3%`)** | **`1/14` (`0/12`)** | **`3/14`** | **`15`** | **`80.6`** | `3.54` |
| 17 | `ff1024_q3k_v2_tune_kl` · `DSpark lossless` | `15/28` (`53.6%`) | `4/14` (`2/12`) | `11/14` | `9` | `75.3` | `4.25` |
| **18** | **`ff1024_q3k_v2_tune_kl_al` · `DSpark lossless`** | **`2/28` (`7.1%`)** | **`0/14` (`0/12`)** | **`2/14`** | **`20`** | **`64.2`** | `3.17` |

**Deterministic normal-text calibration check (`short` context vs. `Q8_0`):**
- Stage A `tune_kl` lowered real-loop `KL_k` below un-tuned on **both** models (`Q2_K: 0.0180 → 0.0169`; `Q3_K: 0.0107 → 0.0094`) and boosted neutral `k8` escape right onto `Q8_0`/`Q4_K_M` (`2.7%` vs. `2.5%`), while boosting `Q2_K` lossless `DSpark` decode speed from `85.6 → 95.4 tok/s`.
- Stage B `tune_kl_al` kept normal non-repeating neutral `pre_256` sharp (`Q2_K: 0.319` vs. `0.336` un-tuned; `Q3_K: 0.305` vs. `0.304` un-tuned) while raising repeat-cycle `k4` escape to `0.91` (real) / `1.00` (neutral).

---

## 4. Coding & Tool-Use Sanity Screens (`effort=low`)

| Model | `HumanEval+` | `MBPP+` | `xLAM` Tools (exact / name / JSON) | `AgentBench` (12 multi-turn tasks) | Composite |
|---|---:|---:|---:|---:|---:|
| Un-tuned `FF1024-Q2_K` | `87.5%` (`56/64`) | `72.9%` (`35/48`) | `88.3% / 96.7% / 100%` (`n=60`) | `12/12` (`100%`, `1` tool err) | `87.2%` |
| **`FF1024-Q2_K-v2-tune_kl_al`** | **`100.0%` (`32/32`)** | **`78.1%` (`25/32`)** | `85.0% / 95.0% / 95.0%` (`n=40`) | `11/12` (`91.7%`, `5.8` turns) | **`88.7%`** |
| Un-tuned `FF1024-Q3_K` | `95.3%` (`61/64`) | `79.2%` (`38/48`) | `83.3% / 96.7% / 100%` (`n=60`) | `11/12` (`91.7%`, `0` tool errs) | `87.4%` |
| **`FF1024-Q3_K-v2-tune_kl_al`** | `93.8%` (`30/32`) | `75.0%` (`24/32`) | **`90.0% / 97.5% / 97.5%`** (`n=40`) | **`12/12` (`100%`, `5.3` turns, `0` tool errs)** | **`89.7%`** |

---

## 5. Exact Modal Cost Ledger (`< $20.00` Hard Cap)

All `inkling-*` Modal apps are verified **`stopped`** (`0` active tasks).

| Timestamp (UTC) | Job | Compute | Elapsed | Cost (USD) |
|---|---|---|---:|---:|
| `2026-12-05T05:19:46Z` | `build_longctx_calib_8e71bf4f0f` | H100 | `200.5s` | `$0.3046` |
| `2026-12-05T05:58:29Z` | `imatrix_export_im_8e71bf4f0f_c8192_n48` | H100 | `2317.1s` | `$3.5214` |
| `2026-12-05T06:38:09Z` | `antiloop_gptq_all24_c8192` | H200 | `2264.8s` | `$3.9742` |
| `2026-12-05T07:52:46Z` | `antiloop_tune_dense_pilot` (`v1`, pre-softcap fix) | H200 | `2360.7s` | `$4.1425` |
| `2026-12-05T08:53:23Z` | `antiloop_tune_ff1024_q2k_gptq_v2` | H200 | `1310.6s` | `$2.2998` |
| `2026-12-05T09:07:11Z` | `antiloop_export_ff1024_q2k_gptq_v2` (2 GGUFs) | CPU | `760.9s` | `$0.3757` |
| `2026-12-05T09:34:58Z` | `antiloop_tune_ff1024_q3k_v2` | H200 | `1252.0s` | `$2.1970` |
| `2026-12-05T09:43:27Z` | `antiloop_export_ff1024_q3k_v2` (2 GGUFs) | CPU | `505.1s` | `$0.2494` |
| **Ledger Total** | | | | **`$17.0646 / $20.00`** |

*(Plus `~$0.03` for one ~20s failed `gguf-py` `sys.path` boot before `FF1024-Q2_K v2` relaunched → `~$17.09` true total; **`~$2.91` remaining**.)*

---

## 6. Saved Model Artifacts & Honest Caveats

**Recommended portable GGUFs (`models/antiloop/`):**
- **`ff1024_q2k_gptq_v2-tune_kl_al.gguf`** (`7.7416 GiB`, `9/12` SWE-bench, `4/28` loops, `88.7%` sanity composite, `65.7 tok/s` tok-wt)
- **`ff1024_q3k_v2-tune_kl_al.gguf`** (`9.7982 GiB`, `8/12` SWE-bench, `0/12` SWE-bench loops, `2/28` loops, `89.7%` sanity composite, `56.4 tok/s` tok-wt)
- *(Pure balance-only Stage A checkpoints `ff1024_q2k_gptq_v2-tune_kl.gguf` and `ff1024_q3k_v2-tune_kl.gguf` are also kept in case you ever want the lowest-`KL` variant without Stage B anti-loop.)*
- *(Superseded `v1` pre-softcap-fix files `p2_c1b-gptq-tune_kl-q2k.gguf` and `p2_c1b-gptq-tune_kl_al-q2k.gguf`, `~15.5 GiB` combined, were left on disk rather than auto-deleted; safe to remove anytime. `/` has `820 GiB` free.)*

**Caveats & Next Directions:**
1. **Small-sample variance:** `n=12` SWE-bench has `~1–2` task single-run stochastic variance. What makes the signal strong is consistency across *four* independent measures: held-out long-context KL (`-24%` to `-26%`), 504 controlled sampled rollouts (`15/28 → 4/28` and `2/28`), coding/tool-use composite (`+1.5` and `+2.3` pts), and back-to-back SWE-bench runs (`9/12` and `8/12`, `6/6` Redis, `2/2` `tokio-4384`).
2. **One extreme-context loop remained on `Q2_K v2`:** `prometheus-11859` still hit `-n 24576` at turn 90 / `164K` context (`Q3_K v2` had `0/12`). For production safety, our opt-in exact suffix-cycle `--loop-break` flag in `inkling-ikv-bench` can catch that rare tail case without affecting normal turns.
3. **Longer exploration in `base` mode:** Both retuned models generated more total tokens (`389K–444K` vs. `183K` `Q4_K_M` Base) because they stayed coherent and kept debugging instead of stalling. That caused `3` `1800s` timeouts on the slightly slower `Q3_K v2` (`tokio-4867` still passed!). Repacking `.ikv` cartridges for the retuned attention weights would speed up prefill cleanly (**do not** reuse old `.ikv` packs with retuned attention).
4. **Future `< 6 GiB` (8 GB card) direction:** This exact `~$2.50` frozen-2-bit recipe directly enables the 8 GB card target (e.g., `20L × 96E × FF=1024` in `Q2_K` `~5.2 GiB` + optional 4th loop pass + frozen-grid rounding + frozen-2-bit attention/knob retuning).
