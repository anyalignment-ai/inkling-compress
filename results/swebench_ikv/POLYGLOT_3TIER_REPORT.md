# 12-Task Polyglot SWE-bench Evaluation: `Inkling-2-Mini` (`Q8_0`, `Q4_K_M`, `FF1024-Q2_K`, and `unsloth UD-Q2_K_XL`)

> **Status:** Complete **4-row headline comparison** (`48 / 48` clean runs) + **frozen-expert retuned `v2` confirmation runs** (`24 / 24` clean runs) + archived **`v2` non-`--fast` baseline** (`60 / 60` clean runs; `0` missing, `0` crashes, `0` `AUTO-DENIED`, `0` prompt leaks). Held locally pending PR target selection.
>
> **Hardware & Cost:** Apple M4 Max (`128 GiB` unified memory, Metal 4, sequential uncontended GPU), `colima-deepswe` Docker (`x86_64` Multilingual via Rosetta + native `arm64` SymPy), **`$0` eval cloud spend** (Modal weight-retuning ledger: `$17.0646 / $20.00`; see [ANTILOOP_V2_REPORT.md](../antiloop/ANTILOOP_V2_REPORT.md)).
>
> **Naming:** **`Inkling-2-Mini-FF1024-Q2_K`** (short: **`FF1024-Q2_K`**, `7.74 GiB`, file `p2_c1b_128e_ff1024_exp-imatrix_q2k.gguf`) is our pruned + on-policy healed `24L × 128E × FF=1024` checkpoint quantized with `imatrix` to uniform `Q2_K` on all 48 MoE expert tensors (attention `Q/K/O`/embd `Q4_K`, `V`/output `Q6_K`, routers/norms/loop gates `F32`). **`FF1024-Q2_K-v2-tune_kl_al`** (`7.74 GiB`) and **`FF1024-Q3_K-v2-tune_kl_al`** (`9.80 GiB`) freeze all 48 exact `Q2_K`/`Q3_K` expert tensors (SHA-256 identical) and retune only the unquantized control knobs and attention projections with exact `30.0` output score capping plus light thinking-only anti-repeat training.
>
> **Artifacts:** Raw summary [SWEBENCH_IKV_SUMMARY.md](./SWEBENCH_IKV_SUMMARY.md) / [SWEBENCH_IKV_SUMMARY.json](./SWEBENCH_IKV_SUMMARY.json) · Dataset [polyglot_systems_12.json](./polyglot_systems_12.json) · Anti-loop report [ANTILOOP_V2_REPORT.md](../antiloop/ANTILOOP_V2_REPORT.md) · Follow-ups [INKLING_IKV_FOLLOWUPS.md](./INKLING_IKV_FOLLOWUPS.md) · Anti-loop design [q2k_antiloop_design.md](../../docs/q2k_antiloop_design.md) · Release [`jakemannix/Inkling-2-Mini-Compressed-GGUF`](https://huggingface.co/jakemannix/Inkling-2-Mini-Compressed-GGUF).

---

## Executive Summary

Across **12 real-world GitHub bug-fix tasks** spanning **4 languages** (`3` each from `tokio-rs/tokio` [Rust], `redis/redis` [C], `prometheus/prometheus` [Go], and `sympy/sympy` [Python]), evaluated with verbatim official SWE-bench Docker test suites (`effort=0.9`, `temp=1.0`, `top_p=0.95`, `top_k=64`, `-n 24576`, `200` max turns, `1800s` timeout):

1. **`Inkling-2-Mini-Q4_K_M` on `erisinky` (`.ikv --fast`, `16.28 GiB`) solves `9/12` (`75.0%`) strict (`10/12` F2P) in `389.3s` mean** — **`+1` solve above `Inkling-2-Mini-Q8_0`** (`8/12`, `25.91 GiB` on `llama-server`) and **`2.22×` faster end-to-end** (`2.03×` on the 8 shared passes), with `0` empty patches, `0` timeouts, and `0` `-n 24576` truncations (`0/36` across all `Q4_K_M` runs).
2. **`FF1024-Q2_K` on `erisinky` (`.ikv --fast`, `7.74 GiB`) solves `7/12` (`58.3%`) strict (`8/12` F2P) in `515.6s` mean** — **`1.68×` faster than `Q8_0`** (`1.49×` shared-pass) at **`3.35×` smaller weights**, and beats community **`unsloth UD-Q2_K_XL`** (`8.51 GiB`, `6/12` strict, `888.9s` mean on `llama-server`) by **`+1` solve** and **`1.72×` wall-clock speed** (`1.55×` shared-pass) while being **`0.77 GiB` smaller**.
3. **Why `--fast` + dedup + neutral slice prompt doubled throughput over `v2`:** At `effort=0.9`, decode is `76–84%` of wall time while prefill (`TTFT`) is only `9%`. Enabling `DSpark` (`ws3p`) + `L17-Coda=5.0`, deduplicating whole-file `.ikv` mounts, and dropping the whole-file prompt nudge cut mean wall time **`2.19×` on `Q4_K_M`** (`852.6s → 389.3s`) and **`2.07×` on `FF1024-Q2_K`** (`1068.5s → 515.6s`, lifting solves `5/12 → 7/12`).
4. **Remaining gap on un-tuned `FF1024-Q2_K` (now largely resolved in §1b):** Its lone strict loss vs. `Q8_0` (`redis-10068`, `0B` empty patch) ended in a verbatim thinking repetition loop hitting `-n 24576` (a second loop hit `redis-10764` *after* writing a passing patch). Neither `Q8_0` (`0/12`, max turn `2,655` tok), `Q4_K_M` (`0/36`), nor `unsloth UD-Q2_K_XL` (`0/12`, max turn `6,227` tok — `sympy-23950` timed out from wandering at `127K` ctx) hit `-n 24576`.
5. **Follow-up weight-level retuning (§1b, `base` mode, no `.ikv`, exact lossless `DSpark`, no runtime loop-breaker):** Keeping all 48 quantized experts frozen and lightly retuning the unquantized control knobs + attention projections lifted **`FF1024-Q2_K-v2-tune_kl_al` (`7.74 GiB`) to `9/12` (`75.0%`) strict (`10/12` F2P, `0` timeouts)** — `+3` over matching un-tuned `base` (`6/12`), `+2` over un-tuned `.ikv --fast` (`7/12`), `+3` over `unsloth` (`6/12`), `+1` over `Q8_0` (`8/12`), and tied with `16.28 GiB` `Q4_K_M` `.ikv --fast` (`9/12`). The matching **`FF1024-Q3_K-v2-tune_kl_al` (`9.80 GiB`) scored `8/12` (`66.7%`) strict (`9/12` F2P) with `0/12` `-n 24576` loops**. Both retuned models swept `redis` (`6/6` combined) and were the only two runs out of 10 to solve `tokio-rs__tokio-4384` (`2/2` F2P). See [ANTILOOP_V2_REPORT.md](../antiloop/ANTILOOP_V2_REPORT.md).

---

## 1. Headline 4-Row Comparison (`12` Tasks, `48/48` Clean Runs)

| Model & Engine | Weight Size | KV Window / Mode | Strict Resolved | Task F2P | Tested P2P | Empty / Timeout | `-n 24576` Loops | Mean Wall (Median) | Mean Turns | Decode tok/s (mean / med) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Inkling-2-Mini-Q8_0`** (`llama-server`) | 25.91 GiB | `131K` dense FP16 | **8/12 (66.7%)** | 9/12 | 99.2% | 0 / 1 | 0/12 | 865.5s (845.9s) | 39.1 | 27.8 / 27.4\* |
| **`Inkling-2-Mini-Q4_K_M`** (`erisinky`, `.ikv --fast`) | 16.28 GiB | `262K` sparse KV4 | **9/12 (75.0%)** | 10/12 | 99.2% | 0 / 0 | 0/12 | **389.3s (225.4s)** | **33.0** | 55.5 / 55.1 (`E[L]=2.48`) |
| **`FF1024-Q2_K`** (`erisinky`, `.ikv --fast`) | **7.74 GiB** | `262K` sparse KV4 | **7/12 (58.3%)** | 8/12 | 99.0% | 2 / 0 | 2/12 | 515.6s (508.8s) | 60.8 | **58.2 / 60.8 (`E[L]=3.00`)** |
| **`unsloth UD-Q2_K_XL`** (`llama-server`) | 8.51 GiB | `131K` dense FP16 | **6/12 (50.0%)** | 8/12 | 97.5% | 1 / 1 | 0/12 | 888.9s (766.6s) | 42.8 | 28.1 / 27.9 |

\*`Q8_0` decode speed is averaged over `n=302` turns in `llama_server.log` (prompt eval `146.3` tok/s); `unsloth UD-Q2_K_XL` covers `n=524` turns (prompt eval `124.4` tok/s); `erisinky` `--fast` covers `n=408` (`Q4_K_M`, `48.3%` spec acc, `604 ms` med TTFT, `6.1% / 9.2%` skip, `22.5K` `.ikv` tok stitched at `66.3K tok/s`) and `n=740` (`FF1024-Q2_K`, `54.0%` spec acc, `582 ms` med TTFT, `11.6% / 19.1%` skip, `72.8K` `.ikv` tok stitched at `69.0K tok/s`, `1` live dedup hit saving `2,214` tok). `FF1024-Q2_K` hit the `200`-turn cap on `prometheus-11859`. **Tested P2P** averages pass-to-pass rates across non-empty applied patches (`SWEBENCH_IKV_SUMMARY.md`).

### Shared-Pass Speedups (Headline)
- `Q4_K_M .ikv --fast` vs. `Q8_0`: **`2.22×`** all (`865.5s → 389.3s`) · **`2.03×`** resolved-on-both (`n=8`, `800.4s → 393.8s`)
- `FF1024-Q2_K .ikv --fast` vs. `Q8_0`: **`1.68×`** all (`865.5s → 515.6s`) · **`1.49×`** resolved-on-both (`n=7`, `772.2s → 519.7s`)
- `FF1024-Q2_K .ikv --fast` vs. `unsloth UD-Q2_K_XL`: **`1.72×`** all (`888.9s → 515.6s`) · **`1.55×`** resolved-on-both (`n=6`, `829.2s → 533.4s`)
- `unsloth UD-Q2_K_XL` vs. `Q8_0`: `0.97×` all (`865.5s → 888.9s`) · `0.92×` resolved-on-both (`n=6`, `764.9s → 829.2s`)

### Headline By Repository (Strict Resolved & Mean Wall)

| Repository (Language) | `Q8_0` (`llama`) | `Q4_K_M` (`.ikv --fast`) | `FF1024-Q2_K` (`.ikv --fast`) | `unsloth UD-Q2_K_XL` (`llama`) |
|---|---:|---:|---:|---:|
| `tokio-rs/tokio` (Rust) | **1/3** (959s) | **1/3** (460s) | **1/3** (686s) | **1/3** (**397s**) |
| `redis/redis` (C) | **3/3** (1299s) | **3/3** (**474s**) | **2/3** (720s) | **2/3** (1527s) |
| `prometheus/prometheus` (Go) | **1/3** (759s) | **2/3** (**416s**) | **1/3** (431s) | **1/3** (673s) |
| `sympy/sympy` (Python) | **3/3** (444s) | **3/3** (**207s**) | **3/3** (226s) | **2/3** (959s) |

### Headline Per-Task Matrix

| Task | `Q8_0` (`llama`) | `Q4_K_M` (`.ikv --fast`) | `FF1024-Q2_K` (`.ikv --fast`) | `unsloth UD-Q2_K_XL` (`llama`) |
|---|---:|---:|---:|---:|
| `tokio-rs__tokio-4384` | FAIL (0/2) · 1822s | FAIL (0/2) · 300s | FAIL (0/2) · 680s | FAIL (0/2) · 430s |
| `tokio-rs__tokio-4867` | **PASS** · 876s | **PASS** · 914s | **PASS** · 1222s | **PASS** · 572s |
| `tokio-rs__tokio-4898`† | FAIL (1/1) · 180s | FAIL (1/1) · 167s | FAIL (1/1) · 157s | FAIL (1/1) · 189s |
| `redis__redis-10068` | **PASS** · 998s | **PASS** · 165s | FAIL (0/1, 0B‡) · 580s | FAIL (1/1 F2P, 6/7 P2P) · 1746s |
| `redis__redis-10095` | **PASS** · 1722s | **PASS** · 1085s | **PASS** · 746s | **PASS** · 1207s |
| `redis__redis-10764` | **PASS** · 1177s | **PASS** · 170s | **PASS**‡ · 832s | **PASS** · 1628s |
| `prometheus__prometheus-10633` | FAIL (0/1) · 402s | FAIL (0/1) · 129s | FAIL (0/1) · 128s | FAIL (0/1) · 374s |
| `prometheus__prometheus-10720` | **PASS** · 298s | **PASS** · 195s | **PASS** · 160s | **PASS** · 507s |
| `prometheus__prometheus-11859` | FAIL (0/1) · 1579s | **PASS** · 925s | FAIL (0/1, 0B) · 1005s | FAIL (0/1) · 1138s |
| `sympy__sympy-23824` | **PASS** · 120s | **PASS** · 76s | **PASS** · 127s | **PASS** · 100s |
| `sympy__sympy-23950` | **PASS** · 816s | **PASS** · 256s | **PASS** · 438s | FAIL (0/1, 0B TO) · 1815s |
| `sympy__sympy-24066` | **PASS** · 397s | **PASS** · 289s | **PASS** · 114s | **PASS** · 961s |

†On `tokio-rs__tokio-4898`, **every tested arm (8/8 across headline + `v2`) produced the byte-identical `508B` patch (`sha256: 888570b59430`)**, passing `1/1` F2P and `11/12` P2P (`worker_noop_count` fails `5/5` on the unpatched image under Apple `vz`/Rosetta timing emulation). Strict verbatim scores are kept unadjusted.
‡Hit a verbatim thinking repetition loop (`-n 24576`): aborted `redis-10068` before writing a patch (`163.1 tok/s`); occurred after writing the passing `1485B` patch on `redis-10764` (`141.8 tok/s`).

*Note on engine compatibility:* `unsloth UD-Q2_K_XL` mixes `IQ1_S`/`IQ2_*`/`MXFP4`/`T40`/`T42` tensors (`llama-server` only; `erisinky` requires `Q2_K`/`Q3_K`/`Q4_K` on `gate_up_exps` and `Q2_K`/`Q3_K`/`Q4_K`/`Q5_0`/`Q8_0` on `down_exps`, `Q4_K` on non-`V` attention). Both `Q4_K_M` and all `FF1024-Q2_K` / `FF1024-Q3_K` variants run natively in both `erisinky` and `llama-server`.

---

## 1b. Follow-Up: Frozen-Expert Anti-Loop Retuned `v2` Models (`24/24` Clean Runs)

Because retuning updates `Q/K/V/O` attention projections, old `.ikv` cartridges cannot be reused. Both retuned portable GGUFs were evaluated in clean **`--mode base`** (`--no-ikv`, `262K` sparse KV4, exact lossless `DSpark` `--turbo lossless`, **no** `ws3p`, **no** `L17-Coda`, **no** runtime `--loop-break`) using the exact same `effort=0.9`, `-n 24576`, `1800s` timeout, and `200`-turn limit (`0` crashes, `0` `AUTO-DENIED`, `0` turn-limit caps):

| Retuned Model (`erisinky`, `base` + lossless `DSpark`) | Weight Size | Strict Resolved | Task F2P | Aggregate P2P (Tested Mean) | Empty / Timeout | `-n 24576` Loops (Max Turn) | Mean Wall (Median) | Mean Turns | Gen Tokens | Decode tok/s (turn mean / med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`FF1024-Q2_K-v2-tune_kl_al`** (`ff1024_q2k_gptq_v2-tune_kl_al.gguf`) | **7.74 GiB** | **9/12 (75.0%)** | **10/12** | 118/119 (**99.2%**; 99.1% `n=9`) | 1 / **0** | 1/12 (`24,576`) | **767.9s (761.9s)** | 74.8 | 443,695 | **63.7 / 62.3** (`E[L]=2.50`, `49.2%`, `65.7` tok-wt) |
| **`FF1024-Q3_K-v2-tune_kl_al`** (`ff1024_q3k_v2-tune_kl_al.gguf`) | 9.80 GiB | **8/12 (66.7%)** | 9/12 | 118/119 (**99.2%**; 99.1% `n=9`) | 1 / 3 | **0/12 (`10,186`)** | 860.9s (773.1s) | **61.2** | 389,145 | 55.8 / 55.0 (`E[L]=2.58`, `49.9%`, `56.4` tok-wt) |

### Retuned `v2` Per-Task Matrix (`10/10` Total Runs Identical `508B` Patch on `tokio-4898`)

| Task | `FF1024-Q2_K-v2-tune_kl_al` (`7.74 GiB`) | `FF1024-Q3_K-v2-tune_kl_al` (`9.80 GiB`) | Un-tuned `FF1024-Q2_K` Base (`7.74 GiB`) |
|---|---:|---:|---:|
| `tokio-rs__tokio-4384` | **PASS** · 1152s (`4395B`, 84t) | **PASS** · 1012s (`3255B`, 63t) | FAIL (0/2) · 802s |
| `tokio-rs__tokio-4867` | **PASS** · 1455s (`2614B`, 59t) | **PASS** (TO) · 1801s (`630B`, 40t) | FAIL (0/1) · 1071s |
| `tokio-rs__tokio-4898`† | FAIL (1/1 F2P) · 166s (`508B`, `888570b59430`) | FAIL (1/1 F2P) · 171s (`508B`, `888570b59430`) | FAIL (1/1 F2P) · 202s (`508B`) |
| `redis__redis-10068` | **PASS** · 1658s (`1792B`, 173t) | **PASS** · 1192s (`863B`, 96t) | FAIL (0/1, TO) · 1801s |
| `redis__redis-10095` | **PASS** · 871s (`1126B`, 97t) | **PASS** · 690s (`501B`, 61t) | **PASS** (TO) · 1801s |
| `redis__redis-10764` | **PASS** · 884s (`1291B`, 133t) | **PASS** · 856s (`1169B`, 92t) | **PASS** · 1268s |
| `prometheus__prometheus-10633` | FAIL (0/1) · 123s (`2805B`, 23t) | FAIL (0/1) · 203s (`4694B`, 19t) | FAIL (0/1) · 312s |
| `prometheus__prometheus-10720` | **PASS** · 265s (`3223B`, 49t) | **PASS** · 274s (`5474B`, 53t) | **PASS** · 679s |
| `prometheus__prometheus-11859` | FAIL (0/1, 0B, `-n 24576`) · 1432s (90t) | FAIL (0/1, TO) · 1801s (`2530B`, 116t) | FAIL (0/1, TO) · 1801s |
| `sympy__sympy-23824` | **PASS** · 136s (`929B`, 27t) | **PASS** · 67s (`701B`, 14t) | **PASS** · 112s |
| `sympy__sympy-23950` | **PASS** · 420s (`1263B`, 83t) | FAIL (0/1, 0B, TO) · 1801s (130t) | **PASS** · 1004s |
| `sympy__sympy-24066` | **PASS** · 652s (`3918B`, 66t) | **PASS** · 462s (`1471B`, 36t) | **PASS** · 1330s |

*Key observations:* (1) Across all 10 Polyglot runs conducted in this study, `FF1024-Q2_K-v2-tune_kl_al` and `FF1024-Q3_K-v2-tune_kl_al` are the **only two runs** to solve `tokio-rs__tokio-4384`. (2) `FF1024-Q2_K-v2-tune_kl_al` beat matching un-tuned `FF1024-Q2_K` Base by **`+3` solves (`6/12 → 9/12`)** and **`247.3s` mean wall time (`1015.2s → 767.9s`)**, with `1` remaining `-n 24576` loop (`prometheus-11859`, turn 90 at `164K` ctx). (3) `FF1024-Q3_K-v2-tune_kl_al` had **`0/12` `-n 24576` loops** across `735` tool turns (`389K` gen tokens); its 3 timeouts were un-looped deep exploration at `79K–183K` context (`tokio-4867` still passed all tests at the `1800s` wire; `prometheus-11859` wrote a `2530B` patch). (4) Single-run `n=12` carries `~1–2` task sampling variance, and both retuned models produced more total generated tokens (`389K–444K` vs. `183K` `Q4_K_M` Base) because they kept investigating rather than aborting early. Repacking `.ikv` cartridges for the retuned weights would further lower prefill latency (`med TTFT` was `546 ms` / `659 ms`).

---

## 2. Baseline Context: `v2` Non-`--fast` Runs (`60/60` Clean Runs)

Prior to adding `--fast` (`DSpark` `ws3p` + `L17-Coda=5.0`), whole-file mount deduplication, and neutral slice prompting, we ran all 5 non-`--fast` baseline arms (`Q8_0`, `Q4_K_M` Base/`.ikv`, `FF1024-Q2_K` Base/`.ikv`) across the same 12 tasks:

| `v2` Arm (No `--fast`, No Dedup) | Weight Size | Strict Resolved | Task F2P | Tested P2P | Empty / Timeout | Mean Wall (Median) | Mean Turns | Decode tok/s | Skip % (micro / of-input) | Total Stitch (Rate) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Inkling-2-Mini-Q8_0` (`llama-server`) | 25.91 GiB | **8/12 (66.7%)** | 9/12 | 99.2% (n=10) | 0 / 1 | 865.5s (845.9s) | 39.1 | 27.8 / 27.4 | — | — |
| `Inkling-2-Mini-Q4_K_M` (`erisinky`, Base) | 16.28 GiB | **8/12 (66.7%)** | 9/12 | 99.2% (n=10) | 0 / 0 | **652.0s (576.3s)** | 39.5 | **31.4 / 30.2** | — | — |
| `Inkling-2-Mini-Q4_K_M` (`erisinky` + `.ikv`) | 16.28 GiB | **8/12 (66.7%)** | 9/12 | 99.2% (n=10) | 0 / 0 | 852.6s (815.1s) | 46.8 | 30.5 / 29.7 | 19.1% / 30.3% | 1.79s (`68.3K tok/s`) |
| `FF1024-Q2_K` (`erisinky`, Base) | 7.74 GiB | **6/12 (50.0%)** | 7/12 | 98.8% (n=7) | 3 / 3 | 1015.2s (1037.6s) | 53.2 | 30.2 / 29.5 | — | — |
| `FF1024-Q2_K` (`erisinky` + `.ikv`) | 7.74 GiB | **5/12 (41.7%)** | 6/12 | 98.6% (n=6) | 5 / 3 | 1068.5s (1163.3s) | 46.7 | 29.7 / 29.3 | **37.3% / 54.8%** | 4.79s (`76.7K tok/s`) |

<details><summary>Detailed v2 per-task matrix & wall-clock telemetry</summary>

### `v2` Per-Task Matrix

| Task | `Q8_0` | `Q4_K_M` Base | `Q4_K_M` + `.ikv` | `FF1024-Q2_K` Base | `FF1024-Q2_K` + `.ikv` |
|---|---:|---:|---:|---:|---:|
| `tokio-rs__tokio-4384` | FAIL (0/2) · 1822s | FAIL (0/2) · 570s | FAIL (0/2) · 532s · 45% skip | FAIL (0/2) · 802s | FAIL (0/2) · 1803s · 58% skip |
| `tokio-rs__tokio-4867` | **PASS** · 876s | **PASS** · 1484s | **PASS** · 1290s · 22% skip | FAIL (0/1) · 1071s | **PASS** · 895s · 23% skip |
| `tokio-rs__tokio-4898`† | FAIL (1/1) · 180s | FAIL (1/1) · 162s | FAIL (1/1) · 200s · 19% skip | FAIL (1/1) · 202s | FAIL (1/1) · 199s · 52% skip |
| `redis__redis-10068` | **PASS** · 998s | **PASS** · 582s | **PASS** · 1578s · 14% skip | FAIL (0/1) · 1801s | FAIL (0/1) · 1803s · 14% skip |
| `redis__redis-10095` | **PASS** · 1722s | **PASS** · 748s | **PASS** · 1153s · 17% skip | **PASS** · 1801s | **PASS** · 1755s · 37% skip |
| `redis__redis-10764` | **PASS** · 1177s | **PASS** · 774s | **PASS** · 931s · 9% skip | **PASS** · 1268s | FAIL (0/1) · 1648s · 30% skip |
| `prometheus__prometheus-10633` | FAIL (0/1) · 402s | FAIL (0/1) · 342s | FAIL (0/1) · 400s · 11% skip | FAIL (0/1) · 312s | FAIL (0/1) · 308s · 11% skip |
| `prometheus__prometheus-10720` | **PASS** · 298s | **PASS** · 430s | **PASS** · 699s · 0% skip | **PASS** · 679s | **PASS** · 304s · 1% skip |
| `prometheus__prometheus-11859` | FAIL (0/1) · 1579s | FAIL (0/1) · 1553s | FAIL (0/1) · 1309s · 12% skip | FAIL (0/1) · 1801s | FAIL (0/1) · 1432s · 19% skip |
| `sympy__sympy-23824` | **PASS** · 120s | **PASS** · 116s | **PASS** · 183s · 47% skip | **PASS** · 112s | **PASS** · 186s · 43% skip |
| `sympy__sympy-23950` | **PASS** · 816s | **PASS** · 319s | **PASS** · 297s · 45% skip | **PASS** · 1004s | FAIL (0/1) · 1801s · 57% skip |
| `sympy__sympy-24066` | **PASS** · 397s | **PASS** · 743s | **PASS** · 1660s · 23% skip | **PASS** · 1330s | **PASS** · 688s · 11% skip |

### `v2` Wall-Clock & Token Telemetry (`12`-Task Sum)

| `v2` Arm | Total Wall | TTFT Sum (% Wall) | Mean / Med TTFT | Decode Time (% Wall) | Stitch Time | Raw Text Tok | Mounted `.ikv` Tok | Generated Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q4_K_M` Base | 7,823.9s | 737.4s (9.4%) | 1,517 / 794 ms | 6,067.8s (77.6%) | 0.00s | 306,133 | 0 | 182,838 |
| `Q4_K_M` + `.ikv` | 10,231.1s | **698.2s (6.8%)** | **1,216 / 592 ms** | 8,025.6s (78.4%) | 1.79s | **269,105** | 122,603 (`1` dup: `5.7K`) | 235,912 (`+29.0%`) |
| `FF1024-Q2_K` Base | 12,182.7s | 1,123.3s (9.2%) | 1,739 / 758 ms | ~9,249.9s (75.9%) | 0.00s | 505,641 | 0 | 274,753 |
| `FF1024-Q2_K` + `.ikv` | 12,821.6s | **723.1s (5.6%)** | **1,278 / 616 ms** | ~10,767.6s (84.0%) | 4.79s | **289,339** | 367,022 (`12` dup: `116.3K`) | 314,634 (`+14.5%`) |

*Key `v2` diagnosis:* Without deduplication and with the whole-file prompt nudge, `FF1024-Q2_K` `.ikv` re-mounted `116,333` duplicate `.ikv` tokens (`31.7%`), and extra chain-of-thought verbosity outweighed the `400s` TTFT savings. `-n 24576` single-turn loops hit `0/24` on `Q4_K_M`, `1/12` on `FF1024-Q2_K` Base (`tokio-4867`), and `3/12` on `FF1024-Q2_K` `.ikv` (`redis-10095`, `redis-10764`, `prom-11859`).

*Key `v3` (`--fast`) telemetry improvement:* Removing the whole-file nudge, enabling mount dedup, and adding `DSpark` (`ws3p`) + `L17-Coda=5.0` cut generated tokens to `123,930` (`Q4_K_M`, `-47.5%` vs `v2` `.ikv`) and `248,267` (`FF1024-Q2_K`, `-21.1%`), cut naive prefill on `FF1024-Q2_K` `-36%` (`984K → 630K`), and nearly doubled decode `tok/s` (`30.5 → 55.5` on `Q4_K_M`; `29.7 → 58.2` on `FF1024-Q2_K`).

*Shared-pass speedups for `FF1024-Q2_K .ikv --fast` vs `v2`:* `1.62×` vs `v2` `FF1024-Q2_K .ikv` (`n=5`), `2.56×` vs `v2` `FF1024-Q2_K` Base (`n=6`), `1.27×` vs `v2` `Q4_K_M` Base (`n=7`).

</details>

---

## 3. Experimental Controls & Disclosures

- **Decoding (all runs):** `effort=0.9` (`high`), `temp=1.0`, `top_p=0.95`, `top_k=64`, `min_p=0.0`, `--max-tokens 24576`, `--reasoning-budget -1` (`llama-server`), `--max-turns 200`, `--timeout 1800` (`30m`/task), `240s` per-command timeout.
- **Headline `--fast` settings (`erisinky`):** Identical frozen release binary for both `Q4_K_M` and `FF1024-Q2_K` (`DSpark` `mtp.safetensors` `691.1 MiB`, `--turbo ws3p`, `L17-Coda=5.0`, whole-file `.ikv` mount dedup, neutral slice-friendly prompt). Both share exact `E=2304` residual geometry with the `Inkling-2-Mini` teacher.
- **`.ikv` cartridge packs (`WHT_KV4`, `>=4 KiB` non-test source files, `0` errors, 100% FNV-1a parity with Docker `/testbed`):** `tokio` (`264` files, `22 GiB`/model) · `prometheus` (`304`, `28 GiB`) · `redis` (`211`, `41 GiB`) · `sympy` (`624` top-level + `9` `parts/` chunks, `97 GiB`).
- **Pre-audit archived `v1` systems runs (`9` tasks, prior to `/testbed/` path remap & prompt-leak fix):** `ff1024_q2k` Base `2/9` (`1194s`) / `.ikv` `5/9` (`1168s`, `8.5%` skip); `Q4_K_M` Base `5/9` (`575s`) / `.ikv` `5/9` (`745s`, `5.2%` skip); `Q8_0` `v1` `1` crashed task (`prom-10633`, `UnicodeDecodeError`, fixed with `errors="replace"`).
