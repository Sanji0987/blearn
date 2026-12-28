# `blearn` Benchmarks

Reproducible head-to-head benchmarks comparing pure Blood (`blearn`, `--release`, zero `unsafe`) against pinned Python `scikit-learn` / NumPy / SciPy on **identical shared binary & CSV datasets** generated once by [`bench/gen_datasets.py`](bench/gen_datasets.py) and orchestrated by [`bench/run_all.py`](bench/run_all.py).

> **Benchmark Integrity Policy:**
> 1. **Identical inputs:** Blood and Python load the exact same little-endian `.f64`/`.i64`/`.u64` and `.csv` files from `bench/tmp/data/`.
> 2. **Strict pre-timing equivalence gate:**
>    - Every matrix, rank vector, and parsed CSV table (`3.2M` `take_rows`, `4.0M` `transpose`, `4 × 100k` `rankdata`, `2 × 1.0M` `parse_csv`) is verified **bit-for-bit across 100% of elements** via streaming SHA-256 (0 heap allocation).
>    - Every fold splitter is verified bit-for-bit across 100% of samples via 64-bit FNV-1a hash.
>    - Every scalar metric rejects `NaN`/`Inf` explicitly (`math.isfinite`) and enforces `abs(blood - py) <= 1e-12 + 1e-10 * abs(py)` (`< 1e-10` relative error).
> 3. **Clean memory accounting:** Both Blood (lexical scopes) and Python (`del` + `gc.collect()`) release verification outputs immediately after hashing so verification buffers never inflate working-set RSS.
> 4. **Comparable timing boundaries:** Dataset disk I/O (`setup_ms`) is timed separately from compute trials (`3` warmups + `15` measured trials; `5` trials for slow Python CSV), reporting **median**, **IQR (Q3−Q1)**, and **min–max**.
> 5. **Honest variance & loss reporting:** Any workload where Blood loses or is within noise is retained, profiled, and explained transparently.

---

## Test Environment & Provenance

| Parameter | Value |
| --- | --- |
| **CPU** | `13th Gen Intel(R) Core(TM) i7-13700H` (20 logical cores) |
| **OS** | `Linux 7.3.10-5-omarchy (x86_64)` |
| **Blood Toolchain** | `blood 0.0.25` (store vintage `#e480e909`), `--release` (`x86-64-v3` default, overflow & bounds checks **ON**, single-threaded) |
| **Python Oracle (pinned via `uv.lock`)** | `Python 3.14.10`, `NumPy 2.5.5`, `SciPy 1.18.1`, `scikit-learn 1.10.0` |
| **Primary Thread Baseline** | `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` (matches single-threaded Phase 1 Blood kernels; default multi-thread Python comparison noted below) |
| **WASM Runtime** | Node.js `v26.13.1` (V8), `wasm32-unknown-unknown --emit cdylib` (`--opt 3` / `--opt z`, `+simd128`) |

---

## Phase 0a — `blearn.core` (`100k × 40` / `100k` / `100k × 10` CSV)

Setup (disk load): Blood **34.6 ms** vs. Python **53.8 ms**.

| Workload | Blood Median (ms) | Blood IQR / Range | Python Median (ms) | Python IQR / Range | Speedup (Blood vs. Py) | Notes |
| --- | ---: | --- | ---: | --- | ---: | --- |
| `col_means_and_vars` (`100k × 40`) | **4.626** | `0.323` (`4.54–5.51`) | 17.442 (`np.mean+var`) | `1.598` (`14.98–19.13`) | **3.77×** | `f64x4` SIMD Chan 2-pass |
| `col_means_and_vars` vs. `sklearn` | **4.626** | `0.323` (`4.54–5.51`) | 25.875 (`_incremental_mean_and_var`) | `3.950` (`21.74–33.43`) | **5.59×** | `sklearn` StandardScaler stats path |
| `take_rows` (`80k` from `100k × 40`, alloc) | 6.458 | `0.653` (`5.93–7.78`) | 7.354 (`X[idx]`) | `0.798` (`6.80–9.94`) | **1.14×** *(~parity)* | *High variance / near parity* (`0.86×–1.14×` across pinned/unpinned runs): safe `Vec.filled` zero-inits 25.6 MB vs. NumPy's uninitialized `PyArray_Empty` C `malloc` |
| `take_rows_into` (`80k` from `100k × 40`, reuse) | **5.692** | `0.697` (`5.08–8.92`) | 7.354 (`X[idx]`) | `0.798` (`6.80–9.94`) | **1.29×** | Caller-owned buffer preserves capacity with 0 reallocations across uneven CV folds |
| `transpose` (`100k × 40`) | **6.736** | `0.555` (`6.04–8.26`) | 10.429 (`ascontiguousarray(X.T)`) | `1.533` (`9.36–14.38`) | **1.55×** | 32×32 cache-blocked; 100% SHA-256 verified |
| `rankdata` — normal (`100k`) | **3.172** | `0.096` (`3.10–3.32`) | 7.998 (`scipy.stats.rankdata`) | `0.880` (`7.57–9.44`) | **2.52×** | Zero-alloc pair sort + tie-group sweep |
| `rankdata` — heavy ties (`100k`, 20 vals) | **0.899** | `0.020` (`0.87–1.04`) | 3.223 (`scipy.stats.rankdata`) | `0.188` (`2.97–3.99`) | **3.58×** | Adversarial tie distribution |
| `rankdata` — already sorted (`100k`) | **0.440** | `0.011` (`0.43–0.46`) | 0.776 (`scipy.stats.rankdata`) | `0.036` (`0.75–0.86`) | **1.77×** | Degenerate pre-sorted input |
| `rankdata` — reverse sorted (`100k`) | **0.477** | `0.008` (`0.47–0.49`) | 0.824 (`scipy.stats.rankdata`) | `0.069` (`0.76–0.96`) | **1.73×** | Degenerate reversed input |
| `parse_csv_bytes` — plain (`100k × 10`) | **12.746** | `0.229` (`12.43–13.15`) | 71.705 (`np.loadtxt`) | `0.306` (`70.85–76.10`) | **5.63×** | Zero-copy `pkg/csv` cursor; 100% 1M-float SHA-256 exact |
| `parse_csv_bytes` — quoted+CRLF (`100k × 10`) | **16.800** | `0.626` (`15.08–17.55`) | 250.518 (`csv.reader` + float) | `4.492` (`244.71–270.21`) | **14.91×** | Adversarial RFC 4180 quotes + CRLF; 100% SHA-256 exact |

*Default multi-threaded Python note:* With `OMP_NUM_THREADS` unset on `core`, Python's medians shift only slightly on single-core-dominated kernels (`col_means_and_vars`: ~12.5 ms, `transpose`: ~7.5 ms, `rankdata_normal`: ~7.8 ms, `parse_csv_plain`: ~68.5 ms); relative rankings remain unchanged.

---

## Phase 1a — `blearn.metrics` (`100k` / `20k × 5`)

Setup (disk load): Blood **5.9 ms** vs. Python **6.5 ms**.

| Workload | Blood Median (ms) | Blood IQR / Range | Python Median (ms) | Python IQR / Range | Speedup (Blood vs. Py) | Notes |
| --- | ---: | --- | ---: | --- | ---: | --- |
| `r2_score` (`100k`) | **0.039** | `0.0001` (`0.039–0.044`) | 0.584 (`sklearn.metrics.r2_score`) | `0.056` (`0.531–0.809`) | **14.84×** | Fused `f64x4` SIMD Chan 2-pass |
| `r2_score_weighted` (`100k`, 10% zero wts) | **0.067** | `0.005` (`0.065–0.082`) | 0.935 (`r2_score(sample_weight=...)`) | `0.038` (`0.889–0.971`) | **14.00×** | 2-pass `f64x4` SIMD + exact constant guard |
| `roc_auc_score` — normal (`100k`) | **3.480** | `0.070` (`3.39–3.58`) | 26.032 (`sklearn.metrics.roc_auc_score`) | `2.644` (`22.35–29.30`) | **7.48×** | Single-pass tie-grouped trapezoid |
| `roc_auc_score` — heavy ties (`100k`, 5% pos) | **1.034** | `0.046` (`1.01–1.09`) | 17.401 (`roc_auc_score`) | `0.593` (`16.11–19.02`) | **16.83×** | Imbalanced + discrete scores |
| `roc_auc_score_weighted` (`100k`, 10% zero wts) | **4.231** | `0.112` (`4.15–4.46`) | 24.497 (`roc_auc_score(sample_weight=...)`) | `1.862` (`22.41–25.95`) | **5.79×** | Independent pos/neg max-weight scaled (immune to `1e±200`) |
| `roc_auc_score_multiclass` (`20k × 5`, OvR macro) | **3.404** | `0.266` (`2.90–4.03`) | 18.497 (`roc_auc_score(multi_class='ovr')`) | `0.548` (`16.64–19.09`) | **5.43×** | 5-class OvR macro + probability row-sum validation |
| `pearsonr` — normal (`100k`) | **0.054** | `0.001` (`0.053–0.059`) | 1.153 (`scipy.stats.pearsonr`) | `0.095` (`1.11–1.35`) | **21.52×** | Fused `f64x4` SIMD fast path |
| `pearsonr` — extreme `1e100` (`100k`) | **0.521** | `0.020` (`0.482–0.539`) | 1.191 (`scipy.stats.pearsonr`) | `0.076` (`1.16–1.46`) | **2.29×** | L∞-scaled overflow-safe fallback path |
| `spearmanr` — normal (`100k`) | **12.059** | `0.218` (`11.83–12.49`) | 21.522 (`scipy.stats.spearmanr`) | `0.437` (`20.98–24.20`) | **1.78×** | 2× 100k rank + Pearson |
| `spearmanr` — heavy ties (`100k`) | **2.822** | `0.108` (`2.67–3.04`) | 11.624 (`scipy.stats.spearmanr`) | `0.352` (`10.99–12.31`) | **4.12×** | Adversarial tie distribution |

---

## Phase 1b — `blearn.split` (`100k` rows, full fold materialization)

Setup (disk load): Blood **1.4 ms** vs. Python **1.3 ms**.

| Workload | Blood Median (ms) | Blood IQR / Range | Python Median (ms) | Python IQR / Range | Speedup (Blood vs. Py) | Notes |
| --- | ---: | --- | ---: | --- | ---: | --- |
| `KFold(5)` (`fill_fold` / `split`) | **0.170** / **0.169** | `0.010` / `0.011` | 1.656 (`sklearn.model_selection.KFold`) | `0.125` (`1.53–1.75`) | **9.75× / 9.78×** | Exact index parity verified via 64-bit hash |
| `StratifiedKFold(5)` (`fill_fold` / `split`) | **0.685** / **0.621** | `0.050` / `0.018` | 7.986 (`StratifiedKFold`) | `0.280` (`7.72–8.49`) | **11.66× / 12.86×** | O(n) CSR class grouping + round-robin |
| `GroupKFold(5)` balanced (`fill_fold` / `split`) | **1.445** / **1.314** | `0.032` / `0.023` | 8.108 (`GroupKFold`, 500 groups) | `0.200` (`7.87–8.42`) | **5.61× / 6.17×** | Hash + O(G log G) group sort |
| `GroupKFold(5)` Zipfian (`split`) | **1.289** | `0.027` (`1.26–1.35`) | 7.124 (`GroupKFold`, max group 26,658) | `0.223` (`7.04–7.48`) | **5.53×** | Adversarial heavy-tailed groups |
| `LeaveOneGroupOut` (`fill_fold` / `split`, 20 groups) | **2.006** / **2.129** | `0.016` / `0.065` | 10.167 (`LeaveOneGroupOut`) | `0.487` (`9.79–10.79`) | **5.07× / 4.78×** | 20 full train/val partitions |

---

## Memory Breakdown (Peak RSS via Linux `VmHWM`)

Separating **runtime/import baseline** from **dataset load** and **algorithmic working set** (`peak - after_load`), with verification outputs explicitly released immediately after hashing in both Blood and Python:

| Suite | Runtime | Baseline (MiB) | After Dataset Load (MiB) | Peak RSS (MiB) | Incremental Total (`peak − base`) | Algo Working Set (`peak − load`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `core` (`100k × 40` + CSVs) | **Blood** | 2.2 | 63.3 | **93.6** | **91.4 MiB** | **30.3 MiB** |
| `core` (`100k × 40` + CSVs) | Python | 116.0 | 198.6 | 259.0 | 143.0 MiB | 60.4 MiB |
| `metrics` (`100k` vectors + `20k × 5`) | **Blood** | 2.2 | 14.4 | **16.5** | **14.4 MiB** | **2.1 MiB** |
| `metrics` (`100k` vectors + `20k × 5`) | Python | 115.9 | 126.7 | 138.9 | 23.1 MiB | 12.2 MiB |
| `split` (`100k` labels/groups) | **Blood** | 2.1 | 6.0 | **18.7** | **16.6 MiB** | **12.8 MiB** |
| `split` (`100k` labels/groups) | Python | 116.0 | 119.1 | 137.3 | 21.3 MiB | 18.2 MiB |

After subtracting Python's ~116 MiB import baseline and releasing verification arrays cleanly, Blood's **algorithmic working set** is **2.0× smaller on `core`**, **5.8× smaller on `metrics`**, and **1.4× smaller on `split`**.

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
- **FMA lowering & cancellation safeguard:** `r2_score` (`4.99 ms`), `pearsonr` (`7.60 ms`), and `col_means_and_vars` (`105.13 ms`) incur a ~60× software-`fma` penalty under baseline `simd128` (`2.55 ms` vs. `0.043 ms` micro-probe). Because naive separate `mul+add` fails under signed cancellation (`verify_wasm.mjs` reproduces `exact = -1`, `fma = -1`, `mul_add = 0`), Phase 1.5 will follow the two-class Numerical Safeguard Policy in [`docs/WASM_FEASIBILITY.md`](docs/WASM_FEASIBILITY.md).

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
