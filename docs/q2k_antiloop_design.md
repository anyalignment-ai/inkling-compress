# Design Doc (v2): Eliminating Long-Context Thinking Loops in Sub-8 GiB `Q2_K` Inkling-2-Mini

- **Status:** `v2` — Revised incorporating independent adversarial reviews from **Codex Astra 6.2** ([q2k_antiloop_review_astra.md](./q2k_antiloop_review_astra.md)) and **Claude Fable 5.2** ([q2k_antiloop_review_fable.md](./q2k_antiloop_review_fable.md))
- **Date:** 2026-12-04
- **Target model:** `Inkling-2-Mini-FF1024-Q2_K` (short: **`FF1024-Q2_K`**, `p2_c1b_128e_ff1024_exp-imatrix_q2k.gguf`, `7.742 GiB`; `24L × 3p × 128E × FF=1024`, pruned + on-policy healed, residual `E=2304` unchanged)
- **Target hardware envelope:** **12–16 GB VRAM cards / 16 GB unified-memory Macs** (no artificial `8.000 GiB` cutoff — explore the `7.74 → ~8.5 GiB` Pareto curve and justify any size bump by measured anti-loop + coding gains).
- **Primary goal:** Reduce/eliminate long-context, high-effort (`effort=0.9`, `temp=1.0`) thinking repetition loops **in the portable GGUF weights themselves** so our ~8 GiB build stays reliable for everyday local coding across *all* runtimes (`erisinky`, `inkling-ikv`, `llama.cpp`, LM Studio, Ollama) — not merely patching benchmarks.
- **Budget cap:** Steps 1–4 are **`$0` local** (Apple M4 Max). Modal cloud spend for Steps 5–6 is strictly capped at **`< $20.00` total** (all Modal apps stopped immediately after each run). Rungs 2–3 held pending gate results.

---

## Key Corrections from v1 → v2 (Peer-Review Findings)

1. **P0 — Runtime thinking-cut boundary (`worker.rs:1065-1106`, `tui.rs:850`):** `v1` proposed `<|end_message|><|content_text|>`, which skipped `<|message_model|>` and forced prose (blocking tool calls). Native Inkling-2-Mini post-thinking transition is **`<|end_message|><|message_model|>`** followed by either `<|content_text|>` or `<tool_name><|content_invoke_tool_json|>` (or `_text|>`). Inject **`<|end_message|><|message_model|>`** only and mask `<|content_thinking|>` for the immediately following content-type choice so the model can still invoke tools.
2. **P0 — Exact transcript replay (`tui.rs:911`, `worker.rs:1201,1440`):** Saved `.md` transcripts keep full `<|content_thinking|>` **but truncate shell outputs to 110 chars**, store decoded/trimmed text rather than token IDs, include wall-clock `elapsed: N ms`, and sample with wall-clock nanosecond seeds. Fix: add `--seed` + a token-ID sidecar log for future exact replay; treat historical reconstructions as approximate until a positive-control replay reproduces looping.
3. **P0 — Near-cycle metric invalidated by CPU re-tokenization (Astra):** On the non-exact Prometheus failure (`session_1796285159.md`), minimum unique 24-gram ratio per 1,024-token window is **`0.794`** (`<0.50` misses it), while a *passing* Stock `Q4_K_M` Redis turn quoting C code scores **`0.788`** (false positive). Keep exact-cycle and near-cycle metrics separate; validate an ID-normalized detector before gating on it.
4. **P0 — `--fast` is not an unperturbed baseline (`worker.rs:578-623`, `dspark.rs:2371`):** `ws3p` uses exact rejection sampling *against a perturbed MoE verify target* (including a top-2 middle stage), and `v3` also turned on `L17-Coda=5.0` and removed the whole-file prompt nudge. `v2_base` proves loops occur *without* `.ikv`/`--fast`; it does *not* prove `--fast` is neutral.
5. **P1 — Stress-bench runtime & statistics:** `160` rollouts × `4096` tok @ `30 tok/s` is `~6.1 decode hours` if capped (not 15 min!). Start with a **deterministic zero-seed metric** (Fable: teacher-forced escape probability mass `P(non-copy)` at cycle boundaries — 1 prefill per model per transcript!), then tight sampled controls with early stop on loop detection, 3 cut points (`turn start`, `-2K`, `-256` tok), and bootstrap uncertainty by issue.
6. **P1 — Sparse KV bundles 3 approximations (`kv256k.rs:27-35`):** `top-128` far-page retrieval (`8,192` far tok), `WHT-KV4` on the 8 full-attention slots, and **tiered SWA** on the 40 local slots (`int8` newest ~288 tok + **`2-bit WHT-K2V2`** next ~750 tok). Dense FP16 KV easily fits in M4 Max RAM (`~4.6 GiB` at 100K, no `65K` limit!).
7. **P1 — Tensor types & `mix8` precedent (`export_to_gguf.py:292-317`, `FINAL_REPORT.md:113`):** Only the **48 expert tensors** (`24` `ffn_gate_up_exps` + `24` `ffn_down_exps`) are `Q2_K` (`Q/K/O` & embd are `Q4_K`, `V` & `output` are `Q6_K`, routers/norms/loop gates are `F32`). Prior `mix8` layer promotion (`L0, L14–17, L21–23`) regressed MBPP+ (`53 → 47/64`, `p=0.031`). Rank swaps strictly by measured escape-prob gain per byte, starting with loop-core `L6–L17` `down_exps` (`29.25 MiB` each; applied 3× per token!).
8. **P1 — Grid-mismatch correction (`codex_phase3_review.md` item 12):** Phase 3 Python STE differed from `ggml` on `254/256` weights *without* imatrix and `250/256` with all-ones imatrix (on the audited block). Use a **bit-exact frozen-grid `Q2_K` block codec** (quantize once with `llama-quantize --imatrix`, read `d/dmin/scales`, update only 2-bit `qs` codes, verify 0-byte diff on round-trip — never re-run `llama-quantize`!).
9. **P1 — High-leverage shortcuts ahead of QAD:**
   - **`$0` local tensor transplant (Astra):** Directly copy packed `Q3_K` expert tensors from on-disk `FF1024-Q3_K` (`p2_c1b_128e_ff1024_exp-imatrix_q3k.gguf`) into `FF1024-Q2_K` (and `Q4_K` donors from `p2_c1b` `q3k_mix8`; zero Modal, zero BF16!).
   - **`~few $` frozen-grid GPTQ rounding (Fable):** Error-feedback rounding using Hessians from `8–32K` `effort=0.9` activations on the exact frozen `Q2_K` grid (no backprop; reuses the exact same `Q2_K` block codec!).

---

## 1. Observed Evidence (Saved Truncated `Q2_K` Transcripts)

- **Stock `Q4_K_M` (`16.28 GiB`):** `0/36` `-n 24576` truncations across `v2` Base/`.ikv` and `v3` `.ikv --fast` (`9/12` resolved). `unsloth UD-Q2_K_XL` (`8.51 GiB`, `llama-server`): `0/12` truncations (`6/12` resolved, max turn `6,227` tok).
- **`FF1024-Q2_K` (`7.742 GiB`):** `1/12` `v2` Base (`tokio-4867`), `3/12` `v2` `.ikv` (`redis-10095`, `redis-10764`, `prom-11859`), `2/12` `v3 --fast` (`redis-10068` [lone gap vs `Q8_0` `8/12`], `redis-10764` [passed before wrap-up loop]).
- **8 saved truncated transcripts (`v1`/`v2`/`v3`, 5 distinct issues):** **7/8** end in exact verbatim periodic cycles (`3–120` tokens / `6–342` chars); **1/8** (`v1_ikv prom-11859`) has non-exact drifting snapshot chunk IDs.
- **Confirmed calibration/healing blind spot (S3):** Phase 2 teacher scoring caps at **`2,048` tokens** (`modal/phase2_gen_onpolicy.py:513,546`) with 60% `low` / 40% `medium` effort; `llama-imatrix` uses hardcoded **`512`-token** low-effort windows (`modal/cuda_llama_tools.py:164-174`).

---

## 2. Revised Execution Plan (Steps 1 → 6 Active Scope, `< $20` Modal Cap)

### Step 0 — Zero-GPU Prep (`$0`, runs during `task-4950`)
- `scripts/antiloop/audit_gguf_headers.py`: exhaustive tensor-type audit (zero unasserted `"other"` bucket) + exact headroom below `8.000 GiB`.
- `scripts/antiloop/transplant_gguf_tensors.py`: exact GGUF packer transplanting chosen `Q3_K`/`Q4_K` expert tensors from `FF1024-Q3_K` / `mix8` into `FF1024-Q2_K` with optional `--max-gib` guard & SHA-256 verification of every untouched & swapped tensor.
- `scripts/antiloop/q2k_block_codec.py`: bit-exact GGML `Q2_K` (84 B / 256 weights) pack/unpack verified on `>= 10,000` real `FF1024-Q2_K` blocks (`0` byte mismatches).
- `scripts/antiloop/check_loop_detectors.py` & `scripts/antiloop/extract_loop_texts.py`: validate exact-cycle & ID-normalized detectors against all 8 truncated transcripts + passing `Q4_K_M` controls (`0` false positives), and extract clean pre-onset/cycle windows for deterministic escape-probability testing.

### Step 1 — Harness Prep (`$0`, compile *after* `Stock Q4_K_M --fast` finishes)
- Add `--seed <u64>` to `inkling-ikv-bench` (`worker.rs`, deterministic PRNG).
- Add opt-in `INK_LOG_TOKEN_IDS=<path>` JSONL/binary sidecar recording exact prefilled/generated token IDs, mount hashes/ranges/order, and thinking boundaries for future 100%-exact replay.
- Add **opt-in** `--loop-break` runtime safety net (`TokenSam`-backed / exact suffix detector inside `<|content_thinking|>` only; off during weight-ablation measurements) injecting native **`<|end_message|><|message_model|>`** with `<|content_thinking|>` masked for 1 content-type step, re-ingesting via `fg_prefill` so `DSpark` taps/`f_rnn` stay synchronized, capped at 3 re-entries per prompt.

### Step 2 — Rung 0a: Deterministic Escape-Probability Diagnostics (`$0`, ~25–40 min local GPU)
- Teacher-force the recorded loop transcripts through each local checkpoint (1 single prefill/eval pass per model per transcript — **zero seed noise**!) and measure:
  - Mean probability mass on **non-copy ("escape") tokens** `P(escape) = 1 - P(tok_copy)` across cycle repetitions `k = 1, 2, 3, 4, 8` and pre-onset filler windows (`-2K`, `-256` tok).
  - Logit margin & KL vs. `Q8_0` (`llama-server`) / `Stock Q4_K_M`.
- Models compared: `Inkling-2-Mini-Q8_0`, `Inkling-2-Mini-Q4_K_M`, `FF1024-Q3_K` (`9.80 GiB`), `96E-FF1024-Q3_K` (`7.62 GiB`), `FF1024-Q2_K` (`7.74 GiB`), `zs-FF1024-Q2_K` (unhealed), `qad-FF1024-Q2_K` (unweighted & imatrix), `unsloth UD-Q2_K_XL`, `GSQ-RCO-IQ2_S`.
- **Answers immediately:** whether `Q8_0`/`Q4_K_M`/`FF1024-Q3_K` escape where `FF1024-Q2_K` locks in, whether Phase 2 healing helped or hurt vs. `zs-FF1024-Q2_K`, and whether `qad-FF1024-Q2_K` unweighted already improves escape mass.

### Step 3 — Rung 0b: Sampled Dense / Sparse / Runtime Controls (`$0`, ~1–2h local GPU)
- Using the exact-cycle early-stop harness (terminating immediately on 4× repeat rather than running to 4K/24K!), compare on `FF1024-Q2_K` (plus `FF1024-Q3_K` `9.80 GiB` reference!):
  1. **Dense FP16 KV** (`erisinky --dense`) vs. **Sparse `Kv256k`** (`KV4` + `K2V2` tiered SWA + `top-128`) vs. **Dense FP16 in `llama-server`** (exact same GGUF!).
  2. **Decode mode isolation:** standalone `step_one` vs. `DSpark --turbo lossless` vs. `DSpark --turbo ws3p` vs. `L17-Coda=5.0`.
- Test 3 cut points (`turn start`, `-2K`, `-256` tok) with paired fixed seeds; report cluster-level outcomes by issue.

### Step 4 — Rung 1a: `$0` Local Packed `Q3_K` / `Q4_K → Q2_K` Tensor Transplant (`$0`, ~30–60 min local GPU)
- Test whether promoting expert tensors genuinely raises `P(escape)` and reduces looping across the **12–16 GB card footprint (`7.74 → ~8.5 GiB`)** — no rigid `8.000 GiB` cutoff (`erisinky` natively supports per-layer mixed `Q2_K|Q3_K|Q4_K` on `gate_up_exps` and `Q2_K|Q3_K|Q4_K|Q5_0|Q8_0` on `down_exps`, `engine.rs:823-824`; `attn_rel`/`attn_sink` are currently asserted `Q4_K` at `engine.rs:828`, though testable on `llama-server`).
- Screen **single-tensor** swaps on loop-core `L6–L17` (plus prelude/coda controls `L0, L5, L18, L23`) via fast deterministic `P(escape)` gain per MiB, using both `p2_c1b Q3_K` (`+29.25 MiB/down_exps`) and `p2_c1b Q3_K_mix8` (`Q4_K` donors on `L0, L14–17, L21–23`).
- Evaluate key Pareto points: **9 `down_exps` `Q3_K` (`8.00 GiB`)**, **all 12 loop-core `L6–L17` `down_exps` `Q3_K` (`8.08 GiB`)**, **all 24 `down_exps` `Q3_K` (`8.43 GiB` — still below `unsloth UD-Q2_K_XL` `8.51 GiB`)**, plus top `Q4_K` `down_exps` / `gate_up_exps` mixes if measured effective. Verify `0` byte corruption + `erisinky` & `llama-server` load parity, and check coding sanity (no `mix8`-style MBPP+ drop!).

### Step 5 — Rung 1b: Long-Context `effort=0.9` `imatrix` Recalibration (`~$2–$4` Modal)
- *Requires BF16 reconversion from `/vol/runs/p2_c1b_128e_ff1024_exp/hf` (deleted post-export unless `keep_bf16`, `export_to_gguf.py:320-324`).*
- Fix hardcoded `512`-token context (`cuda_llama_tools.py:164-174`) → `4K–16K` chunks, and key the `imatrix` cache path by corpus hash + chunk length (`export_to_gguf.py:222`).
- Calibration corpus: ~50% original coding/tool/wiki calibration + ~50% real `effort=0.9` long-context debugging traces (independently sourced / non-eval-leaking + messy C/Rust/Go/Python tool transcripts).
- Export at exact **`7.742 GiB`** `Q2_K` (`FF1024-Q2_K-lcim`) and compare deterministic `P(escape)` + sampled loop rate vs. `FF1024-Q2_K` (`7.742 GiB`). *(Also test combining Step 4 top `down_exps` swaps with Step 5 imatrix!)*

### Step 6 — Rung 1c: Frozen-Grid GPTQ Error-Feedback Rounding (`~$5–$12` Modal)
- Accumulate layerwise activation Hessians `H = X^T X + λI` over the same long-context `8–16K` `effort=0.9` calibration set for the 48 MoE expert tensors (loop-core `L6–L17` prioritized first if runtime-constrained; `down_exps` `FF=1024` Hessians are tiny `[1024, 1024]` per expert!).
- Run Cholesky GPTQ error-feedback column rounding **directly onto the frozen Step 5 `llama-quantize --imatrix` block grid** (fixed `d`, `dmin`, `scales`, updating only 2-bit `qs` codes using `q2k_block_codec.py`, bit-exact verified!).
- Export new `7.742 GiB` GGUF by rewriting only packed `qs` bytes in the template GGUF — **zero `llama-quantize` re-run, 100% grid fidelity, portable to every GGUF runtime.**
- **Total Modal budget envelope (Steps 5 + 6):** target **`$7–$15`**, hard stop at **`< $20.00`**.

### Deferred (Hold Pending Steps 4–6 Results)
- **Rung 2 — Frozen-Grid QAD** (pre-onset states only, chunked top-72 KL loss fixing `qad_q2k.py:218` OOM, tested against an equal-token teacher-only arm, only after verifying teacher escapes!).
- **Rung 3 — Anti-Loop Unlikelihood / DPO** on residual in-loop states.

---

## 3. Promotion Criteria (Strict No-Regression Gate)

Any candidate claiming to replace `FF1024-Q2_K` (`7.742 GiB`) must:
1. Fit cleanly on **12–16 GB cards** (report exact byte/GiB size and justify any increase above `7.742 GiB` with measured anti-loop and quality gains).
2. Improve **deterministic `P(escape)`** AND reduce **sampled exact-cycle loop rate** on **held-out** long-context prefixes (not only the 8 recorded failure issues).
3. Match or beat `FF1024-Q2_K`'s **`87.19%`** 4-task screen baseline (`12/12` AgentBench, no `mix8`-style MBPP+ drop; track exact paired McNemar flips).
4. Pass full `12`-task polyglot SWE-bench confirmation (`effort=0.9`, `1800s`, paired task outcomes, valid tool calls, empty patches, `0` loop-aborted empty patches) + clean load in both `erisinky` and stock `llama-server`.

---

## 4. Reference Pointers
- Peer reviews: [q2k_antiloop_review_astra.md](./q2k_antiloop_review_astra.md) · [q2k_antiloop_review_fable.md](./q2k_antiloop_review_fable.md)
- Prior reports: [FINAL_REPORT.md](./FINAL_REPORT.md) (§11) · [codex_phase3_review.md](./codex_phase3_review.md) · [POLYGLOT_3TIER_REPORT.md](../results/swebench_ikv/POLYGLOT_3TIER_REPORT.md)
- Pipelines: `modal/export_to_gguf.py`, `modal/cuda_llama_tools.py`, `modal/qad_q2k.py`, `modal/phase2_gen_onpolicy.py`
- Engine & harness forks: `/Users/jake/src/open_src/erisinky-compress` · `/Users/jake/src/open_src/inkling-ikv-bench`
