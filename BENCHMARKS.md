# `blearn` Benchmarks

Reproducible head-to-head benchmarks comparing pure Blood (`blearn`, `--release`, zero `unsafe`) against pinned Python `scikit-learn` / NumPy / SciPy on **identical shared binary & CSV datasets** generated once by [`bench/gen_datasets.py`](bench/gen_datasets.py) and orchestrated by [`bench/run_all.py`](bench/run_all.py).

> **Benchmark Integrity Policy:**
> 1. **Identical inputs:** Blood and Python load the exact same little-endian `.f64`/`.i64`/`.u64` and `.csv` files from `bench/tmp/data/`.
> 2. **Strict pre-timing equivalence gate:**
>    - Every matrix, rank vector, and parsed CSV table (`3.2M` `take_rows`, `4.0M` `transpose`, `4 × 100k` `rankdata`, `2 × 1.0M` `parse_csv`) is verified **bit-for-bit across 100% of elements** via streaming SHA-256 (0 heap allocation).
>    - Every fold splitter is verified bit-for-bit across 100% of samples via 64-bit FNV-1a hash (including full train+val fold hashes).
>    - Every scalar metric rejects `NaN`/`Inf` explicitly (`math.isfinite`) and enforces `abs(blood - py) <= 1e-12 + 1e-10 * abs(py)` (`< 1e-10` relative error).
> 3. **Clean memory accounting:** Both Blood (lexical scopes) and Python (`del` + `gc.collect()`) release verification outputs immediately after hashing so verification buffers never inflate working-set RSS.
> 4. **Comparable timing boundaries:** Dataset disk I/O (`setup_ms`) is timed separately from compute trials (`3` warmups + `15` measured trials; `5` trials for slow Python CSV), reporting **median**, **IQR (Q3−Q1)**, and **min–max**.
> 5. **Honest variance & loss reporting:** Any workload where Blood loses, regresses on a specific distribution, or is within noise is retained, profiled, and explained transparently.

---

## Test Environment & Provenance

| Parameter | Value |
| --- | --- |
| **CPU** | `13th Gen Intel(R) Core(TM) i7-13700H` (20 logical cores) |
| **OS** | `Linux 7.3.11-2-omarchy (x86_64)` |
| **Blood Toolchain** | `blood 0.0.25` (store vintage `#e480e909`), `--release` (`x86-64-v3` default, overflow & bounds checks **ON**, single-threaded) |
| **Python Oracle (pinned via `uv.lock`)** | `Python 3.14.10`, `NumPy 2.5.5`, `SciPy 1.18.1`, `scikit-learn 1.10.0` |
| **Primary Thread Baseline** | `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` (matches single-threaded Phase 1 Blood kernels; default multi-thread Python comparison noted below) |
| **WASM Runtime** | Node.js `v26.13.1` (V8), `wasm32-unknown-unknown --emit cdylib` (`--opt 3` / `--opt z`, `+simd128`) |

---

## Phase 1 — `blearn.core` (`100k × 40` / `100k` / `100k × 10` CSV)

Setup (disk load): Blood **25.2 ms** vs. Python **47.6 ms**.

| Workload | Blood Median (ms) | Blood IQR / Range | Python Median (ms) | Python IQR / Range | Speedup (Blood vs. Py) | Notes |
| --- | ---: | --- | ---: | --- | ---: | --- |
| `col_means_and_vars` (`100k × 40`) | **3.533** | `0.248` (`3.20–4.02`) | 13.190 (`np.mean+var`) | `0.276` (`12.96–14.11`) | **3.73×** | `f64x4` SIMD Chan 2-pass |
| `col_means_and_vars` vs. `sklearn` | **3.533** | `0.248` (`3.20–4.02`) | 19.698 (`_incremental_mean_and_var`) | `0.510` (`19.38–23.98`) | **5.58×** | `sklearn` StandardScaler stats path |
| `take_rows` (`80k` from `100k × 40`, alloc) | 4.351 | `0.110` (`4.28–5.08`) | 4.674 (`X[idx]`) | `0.110` (`4.58–4.91`) | **1.07×** *(~parity)* | *Near parity* (`0.86×–1.14×` across runs): safe `Vec.filled` zero-inits 25.6 MB vs. NumPy's uninitialized `PyArray_Empty` C `malloc` |
| `take_rows_into` (`80k` from `100k × 40`, reuse) | **3.735** | `0.114` (`3.64–4.33`) | 4.674 (`X[idx]`) | `0.110` (`4.58–4.91`) | **1.25×** | Caller-owned buffer preserves capacity with 0 reallocations across uneven CV folds |
| `transpose` (`100k × 40`) | **5.120** | `0.156` (`5.03–5.43`) | 8.568 (`ascontiguousarray(X.T)`) | `0.342` (`7.94–8.83`) | **1.67×** | 32×32 cache-blocked; 100% SHA-256 verified |
| `rankdata` — normal (`100k`) | **2.137** | `0.086` (`2.09–2.28`) | 7.611 (`scipy.stats.rankdata`) | `0.098` (`7.43–7.86`) | **3.56×** | Stable 8-bit LSD radix sort (improved from `3.172 ms` pre-`aa83fad`) |
| `rankdata` — heavy ties (`100k`, 20 vals) | **1.042** | `0.016` (`1.03–1.06`) | 3.360 (`scipy.stats.rankdata`) | `0.065` (`3.16–3.49`) | **3.22×** | *Slower than pre-radix `0.899 ms`* (see sorting trade-offs below) |
| `rankdata` — already sorted (`100k`) | **0.583** | `0.017` (`0.54–0.61`) | 0.766 (`scipy.stats.rankdata`) | `0.042` (`0.74–0.82`) | **1.31×** | *Slower than pre-radix `0.440 ms`* (initial pass fills histograms before sorted exit) |
| `rankdata` — reverse sorted (`100k`) | **0.592** | `0.018` (`0.58–0.63`) | 0.747 (`scipy.stats.rankdata`) | `0.058` (`0.72–0.82`) | **1.26×** | *Slower than pre-radix `0.477 ms`* (initial pass fills histograms before reversed exit) |
| `parse_csv_bytes` — plain (`100k × 10`) | **11.438** | `0.113` (`11.25–11.59`) | 69.277 (`np.loadtxt`) | `0.890` (`68.16–70.52`) | **6.06×** | Zero-copy `pkg/csv` cursor; 100% 1M-float SHA-256 exact |
| `parse_csv_bytes` — quoted+CRLF (`100k × 10`) | **15.303** | `0.171` (`15.02–15.53`) | 230.281 (`csv.reader` + float) | `2.997` (`228.95–234.16`) | **15.05×** | Adversarial RFC 4180 quotes + CRLF; 100% SHA-256 exact |

*Default multi-threaded Python note:* With `OMP_NUM_THREADS` unset on `core`, Python's medians shift only slightly on single-core-dominated kernels (`col_means_and_vars`: ~12.5 ms, `transpose`: ~7.5 ms, `rankdata_normal`: ~7.6 ms, `parse_csv_plain`: ~68.5 ms); relative rankings remain unchanged.

---

## Phase 1 — `blearn.metrics` (`100k` / `20k × 5`)

Setup (disk load): Blood **5.3 ms** vs. Python **4.4 ms**.

| Workload | Blood Median (ms) | Blood IQR / Range | Python Median (ms) | Python IQR / Range | Speedup (Blood vs. Py) | Notes |
| --- | ---: | --- | ---: | --- | ---: | --- |
| `r2_score` (`100k`) | **0.042** | `0.000` (`0.042–0.046`) | 0.498 (`sklearn.metrics.r2_score`) | `0.020` (`0.452–0.531`) | **11.89×** | Fused `f64x4` SIMD Chan 2-pass |
| `r2_score_weighted` (`100k`, 10% zero wts) | **0.047** | `0.003` (`0.047–0.053`) | 0.712 (`r2_score(sample_weight=...)`) | `0.101` (`0.672–0.858`) | **15.14×** | 2-pass `f64x4` SIMD + exact constant guard |
| `roc_auc_score` — normal (`100k`) | **2.348** | `0.126` (`2.15–2.50`) | 21.296 (`sklearn.metrics.roc_auc_score`) | `0.925` (`20.97–22.86`) | **9.07×** | Split pos/neg sort + integer concordance merge (was `3.480 ms`) |
| `roc_auc_score` — heavy ties (`100k`, 5% pos) | **0.359** | `0.008` (`0.345–0.389`) | 15.306 (`roc_auc_score`) | `0.551` (`14.77–16.00`) | **42.62×** | Split pos/neg bounded counting sort (was `1.034 ms`) |
| `roc_auc_score_weighted` (`100k`, 10% zero wts) | **4.326** | `0.044` (`4.28–4.42`) | 20.649 (`roc_auc_score(sample_weight=...)`) | `0.757` (`19.66–21.32`) | **4.77×** | Independent pos/neg max-weight scaled (immune to `1e±200`) |
| `roc_auc_score_multiclass` (`20k × 5`, OvR macro) | **1.871** | `0.227` (`1.84–2.14`) | 17.337 (`roc_auc_score(multi_class='ovr')`) | `0.395` (`16.77–18.02`) | **9.27×** | 5-class OvR macro using fast unweighted binary ROC (was `3.404 ms`) |
| `pearsonr` — normal (`100k`) | **0.043** | `0.001` (`0.042–0.046`) | 1.213 (`scipy.stats.pearsonr`) | `0.046` (`1.13–1.28`) | **28.54×** | Fused `f64x4` SIMD fast path |
| `pearsonr` — extreme `1e100` (`100k`) | **0.913** | `0.022` (`0.894–0.937`) | 1.206 (`scipy.stats.pearsonr`) | `0.033` (`1.15–1.26`) | **1.32×** | L∞-scaled overflow-safe fallback path |
| `spearmanr` — normal (`100k`) | **4.335** | `0.076` (`4.23–4.41`) | 20.201 (`scipy.stats.spearmanr`) | `0.537` (`18.87–20.61`) | **4.66×** | 2× 100k radix rank + Pearson (was `12.059 ms`) |
| `spearmanr` — heavy ties (`100k`) | **2.642** | `0.046` (`2.55–2.72`) | 10.809 (`scipy.stats.spearmanr`) | `0.290` (`10.49–11.06`) | **4.09×** | Sign-aware byte-skipping radix rank + Pearson |

---

## Phase 1 — `blearn.split` (`100k` rows, full fold materialization)

Setup (disk load): Blood **1.7 ms** vs. Python **1.2 ms**.

| Workload | Blood Median (ms) | Blood IQR / Range | Python Median (ms) | Python IQR / Range | Speedup (Blood vs. Py) | Notes |
| --- | ---: | --- | ---: | --- | ---: | --- |
| `KFold(5)` (`fill_fold` / `split`) | **0.168** / **0.168** | `0.003` / `0.002` | 0.551 (`sklearn.model_selection.KFold`) | `0.035` (`0.52–0.58`) | **3.28× / 3.28×** | Exact index parity verified via 64-bit hash |
| `StratifiedKFold(5)` (`fill_fold` / `split`) | **0.504** / **0.587** | `0.018` / `0.015` | 5.891 (`StratifiedKFold`) | `0.063` (`5.81–6.01`) | **11.68× / 10.04×** | O(n) CSR class grouping + round-robin |
| `GroupKFold(5)` balanced (`fill_fold` / `split`) | **1.244** / **1.216** | `0.031` / `0.041` | 6.279 (`GroupKFold`, 500 groups) | `1.054` (`5.95–9.59`) | **5.05× / 5.16×** | Hash + O(G log G) group sort |
| `GroupKFold(5)` Zipfian (`split`) | **1.289** | `0.023` (`1.27–1.35`) | 5.702 (`GroupKFold`, max group 26,658) | `0.113` (`5.59–6.26`) | **4.42×** | Adversarial heavy-tailed groups |
| `LeaveOneGroupOut` (`fill_fold` / `split`, 20 groups) | **2.059** / **2.060** | `0.053` / `0.066` | 8.552 (`LeaveOneGroupOut`) | `0.118` (`8.21–9.30`) | **4.15× / 4.15×** | 20 full train/val partitions |

---

## Sorting, Quantile Selection & Unweighted ROC (`aa83fad` vs. `c2c910b`)

Interleaved before/after comparison on an Intel Core i7-13700H pinned to logical CPU 4 (Blood `0.0.25` `--release`). Each value is the median of 3 alternating round medians (`100` & `1,000`: 25 trials after 5 warmups; `100,000`: 11 after 3; `1,000,000`: 5 after 1). Inputs are deterministic random `f64`s, with 64 distinct values for tie workloads and alternating binary labels for ROC. All outputs matched bit-for-bit (`0` differing bits across sizes `0..5,000` natively and `864` extra WASM cases).

### Time per Call (old → new, milliseconds)

| Operation | 100 | 1,000 | 100,000 | 1,000,000 |
| --- | ---: | ---: | ---: | ---: |
| `argsort_f64` | `0.002125 → 0.002206` *(0.96×)* | `0.03631 → 0.01936` (**1.87×**) | `9.580 → 2.380` (**4.03×**) | `118.3 → 27.40` (**4.32×**) |
| `argsort_f64` (ties) | `0.002125 → 0.002207` *(0.96×)* | `0.03455 → 0.00939` (**3.68×**) | `8.599 → 1.259` (**6.83×**) | `94.37 → 14.86` (**6.35×**) |
| `rankdata_average` | `0.002387 → 0.002447` *(0.98×)* | `0.02601 → 0.01959` (**1.33×**) | `5.845 → 2.357` (**2.48×**) | `68.27 → 37.19` (**1.84×**) |
| `spearmanr` | `0.004952 → 0.005049` *(0.98×)* | `0.06653 → 0.03777` (**1.76×**) | `11.66 → 4.884` (**2.39×**) | `145.6 → 67.14` (**2.17×**) |
| `quantile` (median) | `0.002164 → 0.000318` (**6.81×**) | `0.02038 → 0.002143` (**9.51×**) | `1.820 → 0.2486` (**7.32×**) | `21.14 → 2.871` (**7.36×**) |
| `quantiles` (4) | `0.002171 → 0.000577` (**3.76×**) | `0.02026 → 0.003935` (**5.15×**) | `1.883 → 0.5259` (**3.58×**) | `20.71 → 4.749` (**4.36×**) |
| `quantiles` (16) | `0.002233 → 0.000645` (**3.46×**) | `0.02063 → 0.005727` (**3.60×**) | `1.863 → 0.7201` (**2.59×**) | `21.59 → 7.258` (**2.97×**) |
| `quantiles` (64) | `0.002461 → 0.001081` (**2.28×**) | `0.02066 → 0.01717` (**1.20×**) | `1.829 → 0.9759` (**1.87×**) | `20.32 → 9.554` (**2.13×**) |
| `roc_auc_score` | `0.001265 → 0.000652` (**1.94×**) | `0.01704 → 0.01107` (**1.54×**) | `3.112 → 2.468` (**1.26×**) | `36.69 → 26.75` (**1.37×**) |
| `roc_auc_score` (ties) | `0.001210 → 0.000600` (**2.02×**) | `0.01336 → 0.008379` (**1.59×**) | `1.038 → 0.3783` (**2.74×**) | `13.90 → 4.114` (**3.38×**) |
| `roc_curve` (unweighted) | `0.002253 → 0.000982` (**2.29×**) | `0.04227 → 0.01233` (**3.43×**) | `6.519 → 2.767` (**2.36×**) | `85.49 → 32.54` (**2.63×**) |

**Honest trade-offs & slower `rankdata` cases:**
- **100-row `argsort_f64` / `rankdata_average` / `spearmanr` (`0.96×–0.98×`):** Below the 256-row radix threshold the original comparison-sort path executes unchanged; the ~2–4% delta at `2–5 µs` is measurement noise.
- **Degenerate & low-cardinality `rankdata_average` on `bench/run_all.py` (`100k` rows):**
  - `rankdata_heavy_ties_100k` (20 distinct values): **`0.899 ms → 1.042 ms`** (slower than pre-radix, still **3.22×** faster than SciPy `3.360 ms`).
  - `rankdata_sorted_100k` (already sorted): **`0.440 ms → 0.583 ms`** (slower than pre-radix, still **1.31×** faster than SciPy `0.766 ms`).
  - `rankdata_reversed_100k` (reverse sorted): **`0.477 ms → 0.592 ms`** (slower than pre-radix, still **1.26×** faster than SciPy `0.747 ms`).
  - *Root cause:* The single initial scan in `radix_sort_key_idx` populates all 8 byte histograms (2,048 `u64` counters) while checking monotonicity, adding ~0.12–0.15 ms before taking the `sorted`/`rev_weak` early exit or handling 20-value discrete ties. Normal `rankdata_normal_100k` improved from `3.172 ms → 2.137 ms` (**3.56×** vs. SciPy) and `spearmanr_normal_100k` improved from `12.059 ms → 4.335 ms` (**4.66×** vs. SciPy).
- **Measured switch thresholds:**
  - `argsort_f64` / `rankdata_average`: switches to stable 8-bit LSD radix sort at **`n >= 256`** (forced-radix sweep: `0.92×` at 128, `1.07×` at 160, `1.42×` at 256).
  - `quantiles`: uses Block-Hoare multi-select for `m <= 8` (`n <= 64`), `m <= 64` (`65 <= n < 256`), and `m <= 16 || (m <= 128 && m * 1024 <= n)` (`n >= 256`), falling back to `std.slice.sort_f64` for denser requests.
  - Unweighted ROC: splits positive/negative scores (`quicksort` below `1,024`, bounded counting sort for repeated scores at `>= 4,096`, `std.slice.sort_f64` otherwise); mixed `-0.0/+0.0` curves keep the joint sort to preserve exact threshold sign bits.

### Peak Memory at 1,000,000 Rows (Isolated Processes, Linux `VmHWM`)

| Operation | Old MiB | New MiB | Change MiB | Notes |
| --- | ---: | ---: | ---: | --- |
| `argsort_f64` | 32.61 | 40.29 | **+7.67** | Auxiliary radix ping-pong buffer |
| `rankdata_average` | 32.62 | 40.28 | **+7.65** | Auxiliary radix ping-pong buffer |
| `spearmanr` | 47.89 | 55.55 | **+7.66** | Auxiliary radix ping-pong buffer |
| `quantile` (median) | 25.00 | **17.38** | **−7.63** | In-place Block-Hoare selection avoids `sort_f64` scratch |
| `roc_auc_score` | 32.62 | **28.86** | **−3.76** | Flat `f64` pos/neg vectors replace 16 B `ScoreLabel` |
| `roc_curve` (unweighted) | 71.53 | **56.31** | **−15.21** | Flat `f64` pos/neg vectors replace 24 B `WeightedScoreLabel` + `raw_fp`/`raw_tp` |

### Audit WASM Size Impact (`blearn.audit`, 0 Host Imports)

| Build | Old Raw | New Raw | Old `gzip -9` | New `gzip -9` |
| --- | ---: | ---: | ---: | ---: |
| `--opt 3` | 336,146 B | 359,000 B (+6.8%) | 114,726 B | 125,131 B (+9.1%) |
| `--opt z` | 238,145 B | 256,165 B (+7.6%) | 87,465 B | 95,189 B (+8.8%) |

---

## Memory Breakdown (Shared Suites, Peak RSS via Linux `VmHWM`)

Separating **runtime/import baseline** from **dataset load** and **algorithmic working set** (`peak - after_load`), with verification outputs explicitly released immediately after hashing in both Blood and Python:

| Suite | Runtime | Baseline (MiB) | After Dataset Load (MiB) | Peak RSS (MiB) | Incremental Total (`peak − base`) | Algo Working Set (`peak − load`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `core` (`100k × 40` + CSVs) | **Blood** | 2.2 | 63.3 | **93.2** | **91.1 MiB** | **30.0 MiB** |
| `core` (`100k × 40` + CSVs) | Python | 115.8 | 196.6 | 257.2 | 141.4 MiB | 60.6 MiB |
| `metrics` (`100k` vectors + `20k × 5`) | **Blood** | 2.2 | 14.5 | **16.6** | **14.4 MiB** | **2.1 MiB** |
| `metrics` (`100k` vectors + `20k × 5`) | Python | 115.7 | 126.6 | 138.9 | 23.2 MiB | 12.4 MiB |
| `split` (`100k` labels/groups) | **Blood** | 2.1 | 6.0 | **18.7** | **16.6 MiB** | **12.8 MiB** |
| `split` (`100k` labels/groups) | Python | 115.9 | 118.9 | 143.1 | 27.2 MiB | 24.1 MiB |

After subtracting Python's ~116 MiB import baseline and releasing verification arrays cleanly, Blood's **algorithmic working set** is **2.0× smaller on `core`**, **5.9× smaller on `metrics`**, and **1.9× smaller on `split`**.

---

## WebAssembly (`wasm32-unknown-unknown`) Feasibility Probe

Empirically measured via [`bench/wasm_probe/verify_wasm.mjs`](bench/wasm_probe/verify_wasm.mjs) on Node `v26.13.1` (V8), **0 host imports**, **bit-for-bit (`0.0` diff + exact 1M-float CSV SHA-256 + exact fold hashes) equivalence** against native Blood across all 8 verified 100k comparisons:

- **Bundle size & startup:** `--opt 3`: **160.1 KiB raw / 63.6 KiB `gzip -9`** (`4.56 ms` compile, `0.08 ms` instantiate); `--opt z`: **134.5 KiB raw / 56.8 KiB `gzip -9`** (`1.17 ms` compile, `0.08 ms` instantiate).
- **Memory leak check:** 100 consecutive `allocCopy(100k) × 2 → pearsonr → free` cycles held linear memory flat at **76.50 → 76.50 MiB**.
- **Transfer overhead:** `800 KiB` (100k `f64`) = **0.031 ms** (~25.8 GB/s); `32 MiB` (`100k × 40`) = **2.318 ms** (~13.8 GB/s).
- **Apples-to-apples WASM compute (`--opt 3`):**
  - `group_kfold5_full_split_100k` (all 5 materialized train/val folds): **2.31 ms** (**3.51× faster in WASM than native Python `8.11 ms`**; compact `assign`-only is `0.75 ms`).
  - `roc_auc_100k`: **8.84 ms** (**2.95× faster than native Python**).
  - `parse_csv_plain_100kx10`: **19.73 ms** (**3.63× faster than native NumPy**).
  - `spearmanr_100k`: **24.23 ms** (vs. `21.52 ms` native SciPy).
- **FMA lowering & cancellation safeguard:** `r2_score` (`4.99 ms`), `pearsonr` (`7.60 ms`), and `col_means_and_vars` (`105.13 ms`) incur a ~60× software-`fma` penalty under baseline `simd128` (`2.55 ms` vs. `0.043 ms` micro-probe). Because naive separate `mul+add` fails under signed cancellation (`verify_wasm.mjs` reproduces `exact = -1`, `fma = -1`, `mul_add = 0`), FMA codegen is intentionally left untouched to preserve bit-for-bit native/WASM parity.

---

## Reproducing All Benchmarks

```bash
# 1. Generate shared datasets, run 100% SHA-256 + <1e-10 equivalence gate + full Blood vs. Python suite
.venv/bin/python bench/run_all.py

# 2. Build & verify freestanding WASM probe (--opt 3 and --opt z)
blood build blearn.wasm_probe.root --target wasm32-unknown-unknown --emit cdylib --opt 3 -o bench/tmp/blearn_probe_o3.wasm
blood build blearn.wasm_probe.root --target wasm32-unknown-unknown --emit cdylib --opt z -o bench/tmp/blearn_probe_oz.wasm
node bench/wasm_probe/verify_wasm.mjs bench/tmp/blearn_probe_o3.wasm
```
