# `blearn` Benchmarks

Reproducible head-to-head benchmarks comparing pure Blood (`blearn`, `--release`, zero `unsafe`) against pinned Python `scikit-learn` / NumPy / SciPy on **identical shared binary & CSV datasets** generated once by [`bench/gen_datasets.py`](bench/gen_datasets.py) and orchestrated by [`bench/run_all.py`](bench/run_all.py).

> **Benchmark Integrity Policy:**
> 1. **Identical inputs:** Blood and Python load the exact same little-endian `.f64`/`.i64`/`.u64` and `.csv` files from `bench/tmp/data/`.
> 2. **Pre-timing equivalence gate:** Every benchmark asserts scalar (`rel < 1e-10`) and exact 64-bit FNV-1a fold-hash equivalence between Blood and Python **before** reporting timings.
> 3. **Comparable timing boundaries:** Dataset disk I/O (`setup_ms`) is timed separately from compute trials (`3` warmups + `15` measured trials; `5` trials for slow Python CSV), reporting **median**, **IQR (Q3−Q1)**, and **min–max**.
> 4. **Representative + adversarial + degenerate distributions:** Includes normal data, heavy ties, already-sorted/reversed inputs, extreme `1e100` scaling, 10% zero weights, 5-class multiclass, Zipfian skewed groups, and quoted+CRLF CSV.
> 5. **Honest loss reporting:** Any workload where Blood loses or ties is retained, profiled, and explained transparently.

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

Setup (disk load): Blood **22.5 ms** vs. Python **44.7 ms**.

| Workload | Blood Median (ms) | Blood IQR / Range | Python Median (ms) | Python IQR / Range | Speedup (Blood vs. Py) | Notes |
| --- | ---: | --- | ---: | --- | ---: | --- |
| `col_means_and_vars` (`100k × 40`) | **3.063** | `0.123` (`2.96–3.24`) | 12.843 (`np.mean+var`) | `0.148` (`12.60–18.57`) | **4.19×** | `f64x4` SIMD Chan 2-pass |
| `col_means_and_vars` vs. `sklearn` | **3.063** | `0.123` (`2.96–3.24`) | 19.688 (`_incremental_mean_and_var`) | `3.018` (`18.00–23.22`) | **6.43×** | `sklearn` StandardScaler stats path |
| `take_rows` (`80k` from `100k × 40`, alloc) | 4.403 | `0.164` (`4.25–4.61`) | **4.272** (`X[idx]`) | `0.138` (`4.18–5.40`) | **0.97×** | *Blood loses by ~3%*: safe `Vec.filled` zero-inits 25.6 MB before copy vs. NumPy's uninitialized `PyArray_Empty` C `malloc` |
| `take_rows_into` (`80k` from `100k × 40`, reuse) | **3.789** | `0.113` (`3.66–4.04`) | 4.272 (`X[idx]`) | `0.138` (`4.18–5.40`) | **1.13×** | Caller-owned buffer eliminates zero-init/alloc cost in CV loops |
| `transpose` (`100k × 40`) | **5.327** | `0.117` (`5.14–5.59`) | 10.993 (`ascontiguousarray(X.T)`) | `0.934` (`10.17–16.15`) | **2.06×** | 32×32 cache-blocked |
| `rankdata` — normal (`100k`) | **2.855** | `0.111` (`2.80–3.04`) | 9.301 (`scipy.stats.rankdata`) | `0.302` (`8.90–9.91`) | **3.26×** | Zero-alloc pair sort + tie-group sweep |
| `rankdata` — heavy ties (`100k`, 20 vals) | **0.821** | `0.033` (`0.78–0.95`) | 3.821 (`scipy.stats.rankdata`) | `0.173` (`3.70–4.19`) | **4.65×** | Adversarial tie distribution |
| `rankdata` — already sorted (`100k`) | **0.408** | `0.014` (`0.39–0.53`) | 0.876 (`scipy.stats.rankdata`) | `0.071` (`0.85–1.03`) | **2.15×** | Degenerate pre-sorted input |
| `rankdata` — reverse sorted (`100k`) | **0.443** | `0.005` (`0.44–0.54`) | 0.975 (`scipy.stats.rankdata`) | `0.026` (`0.92–1.01`) | **2.20×** | Degenerate reversed input |
| `parse_csv_bytes` — plain (`100k × 10`) | **11.594** | `0.310` (`11.24–11.81`) | 77.242 (`np.loadtxt`) | `2.028` (`75.47–78.97`) | **6.66×** | Zero-copy `pkg/csv` cursor |
| `parse_csv_bytes` — quoted+CRLF (`100k × 10`) | **15.027** | `0.137` (`14.83–15.21`) | 256.110 (`csv.reader` + float) | `1.137` (`254.13–265.68`) | **17.04×** | Adversarial RFC 4180 quotes + CRLF |

*Default multi-threaded Python note:* With `OMP_NUM_THREADS` unset on `core`, Python's medians shift only slightly (`col_means_and_vars`: `12.50 ms`, `take_rows`: `4.22 ms`, `transpose`: `7.50 ms`, `rankdata_normal`: `7.78 ms`, `parse_csv_plain`: `68.52 ms`); all relative rankings remain identical.

---

## Phase 1a — `blearn.metrics` (`100k` / `20k × 5`)

Setup (disk load): Blood **6.1 ms** vs. Python **5.0 ms**.

| Workload | Blood Median (ms) | Blood IQR / Range | Python Median (ms) | Python IQR / Range | Speedup (Blood vs. Py) | Notes |
| --- | ---: | --- | ---: | --- | ---: | --- |
| `r2_score` (`100k`) | **0.037** | `0.003` (`0.035–0.042`) | 0.520 (`sklearn.metrics.r2_score`) | `0.028` (`0.475–0.655`) | **14.17×** | Fused `f64x4` SIMD Chan 2-pass |
| `r2_score_weighted` (`100k`, 10% zero wts) | **0.065** | `0.003` (`0.063–0.070`) | 0.772 (`r2_score(sample_weight=...)`) | `0.062` (`0.725–0.827`) | **11.96×** | 2-pass `f64x4` SIMD + exact constant guard |
| `roc_auc_score` — normal (`100k`) | **3.582** | `0.189` (`3.31–3.82`) | 24.794 (`sklearn.metrics.roc_auc_score`) | `0.398` (`24.24–25.73`) | **6.92×** | Single-pass tie-grouped trapezoid |
| `roc_auc_score` — heavy ties (`100k`, 5% pos) | **1.065** | `0.020` (`1.03–1.10`) | 16.254 (`roc_auc_score`) | `0.605` (`15.34–17.79`) | **15.26×** | Imbalanced + discrete scores |
| `roc_auc_score_weighted` (`100k`, 10% zero wts) | **3.931** | `0.050` (`3.81–4.03`) | 23.738 (`roc_auc_score(sample_weight=...)`) | `1.228` (`22.21–25.67`) | **6.04×** | Weighted tie-grouped trapezoid |
| `roc_auc_score_multiclass` (`20k × 5`, OvR macro) | **3.635** | `0.057` (`3.54–3.77`) | 19.432 (`roc_auc_score(multi_class='ovr')`) | `1.711` (`17.77–21.00`) | **5.35×** | 5-class OvR macro average |
| `pearsonr` — normal (`100k`) | **0.059** | `0.0004` (`0.059–0.071`) | 1.161 (`scipy.stats.pearsonr`) | `0.029` (`1.11–1.23`) | **19.81×** | Fused `f64x4` SIMD fast path |
| `pearsonr` — extreme `1e100` (`100k`) | **0.554** | `0.018` (`0.537–0.596`) | 1.193 (`scipy.stats.pearsonr`) | `0.039` (`1.16–1.25`) | **2.15×** | L∞-scaled overflow-safe fallback path |
| `spearmanr` — normal (`100k`) | **12.327** | `0.164` (`12.05–12.54`) | 20.721 (`scipy.stats.spearmanr`) | `0.329` (`20.31–22.85`) | **1.68×** | 2× 100k rank + Pearson |
| `spearmanr` — heavy ties (`100k`) | **2.822** | `0.079` (`2.71–2.96`) | 11.091 (`scipy.stats.spearmanr`) | `0.144` (`10.97–11.49`) | **3.93×** | Adversarial tie distribution |

---

## Phase 1b — `blearn.split` (`100k` rows, full fold materialization)

Setup (disk load): Blood **1.8 ms** vs. Python **1.6 ms**.

| Workload | Blood Median (ms) | Blood IQR / Range | Python Median (ms) | Python IQR / Range | Speedup (Blood vs. Py) | Notes |
| --- | ---: | --- | ---: | --- | ---: | --- |
| `KFold(5)` (`fill_fold` / `split`) | **0.168** / **0.169** | `0.002` (`0.168–0.177`) | 1.659 (`sklearn.model_selection.KFold`) | `0.136` (`1.53–2.07`) | **9.88× / 9.82×** | Exact index parity verified via hash |
| `StratifiedKFold(5)` (`fill_fold` / `split`) | **0.520** / **0.589** | `0.009` / `0.018` | 8.346 (`StratifiedKFold`) | `0.347` (`8.22–9.34`) | **16.04× / 14.16×** | O(n) CSR class grouping + round-robin |
| `GroupKFold(5)` balanced (`fill_fold` / `split`) | **1.322** / **1.272** | `0.059` / `0.027` | 8.452 (`GroupKFold`, 500 groups) | `0.319` (`8.30–9.01`) | **6.40× / 6.65×** | Hash + O(G log G) group sort |
| `GroupKFold(5)` Zipfian (`split`) | **1.254** | `0.031` (`1.23–1.38`) | 7.588 (`GroupKFold`, max group 26,658) | `0.092` (`7.41–8.10`) | **6.05×** | Adversarial heavy-tailed groups |
| `LeaveOneGroupOut` (`fill_fold` / `split`, 20 groups) | **1.966** / **2.086** | `0.035` / `0.051` | 10.972 (`LeaveOneGroupOut`) | `0.370` (`10.57–11.35`) | **5.58× / 5.26×** | 20 full train/val partitions |

---

## Memory Breakdown (Peak RSS via Linux `VmHWM`)

Separating **runtime/import baseline** from **dataset load** and **algorithmic working set** (`peak - after_load`):

| Suite | Runtime | Baseline (MiB) | After Dataset Load (MiB) | Peak RSS (MiB) | Incremental Total (`peak − base`) | Algo Working Set (`peak − load`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `core` (`100k × 40` + CSVs) | **Blood** | 2.2 | 63.3 | **93.6** | **91.4 MiB** | **30.3 MiB** |
| `core` (`100k × 40` + CSVs) | Python | 115.5 | 197.6 | 335.9 | 220.4 MiB | 138.3 MiB |
| `metrics` (`100k` vectors + `20k × 5`) | **Blood** | 2.1 | 14.4 | **16.5** | **14.4 MiB** | **2.1 MiB** |
| `metrics` (`100k` vectors + `20k × 5`) | Python | 115.8 | 126.6 | 139.0 | 23.2 MiB | 12.3 MiB |
| `split` (`100k` labels/groups) | **Blood** | 2.1 | 6.0 | **18.7** | **16.6 MiB** | **12.8 MiB** |
| `split` (`100k` labels/groups) | Python | 115.9 | 119.0 | 137.0 | 21.2 MiB | 18.1 MiB |

Even after subtracting Python's ~115 MiB import footprint, Blood's **incremental algorithmic working set** is **4.6× smaller on `core`**, **5.9× smaller on `metrics`**, and **1.4× smaller on `split`**.

---

## WebAssembly (`wasm32-unknown-unknown`) Feasibility Probe

Empirically measured via [`bench/wasm_probe/verify_wasm.mjs`](bench/wasm_probe/verify_wasm.mjs) on Node `v26.13.1` (V8), **0 host imports**, **bit-for-bit (`0.0` diff) equivalence** against native Blood across all 7 verified 100k outputs:

- **Bundle size & startup:** `--opt 3`: **147.1 KiB raw / 58.5 KiB `gzip -9`** (`4.07 ms` compile, `0.05 ms` instantiate); `--opt z`: **122.8 KiB raw / 52.2 KiB `gzip -9`** (`4.04 ms` compile, `0.06 ms` instantiate).
- **Memory leak check:** 100 consecutive `allocCopy(100k) × 2 → pearsonr → free` cycles held linear memory flat at **76.50 → 76.50 MiB**.
- **Transfer overhead:** `800 KiB` (100k `f64`) = **0.030 ms** (~26.7 GB/s); `32 MiB` (`100k × 40`) = **1.679 ms** (~19.1 GB/s).
- **Compute (`--opt 3`):** `group_kfold5_100k` **0.78 ms** (10.8× faster in WASM than native Python), `roc_auc_100k` **8.39 ms** (3.0× faster), `parse_csv_plain_100kx10` **18.31 ms** (4.2× faster), `spearmanr_100k` **22.07 ms**.
- **Identified Phase 1.5 optimization:** `r2_score` (`4.31 ms`), `pearsonr` (`6.56 ms`), and `col_means_and_vars` (`91.21 ms`) are currently slowed ~65× in WASM because baseline `simd128` lacks hardware `f64x2.fma` (confirmed via `llvm-objdump` and `0.036 ms` vs. `2.350 ms` micro-probe). See [`docs/WASM_FEASIBILITY.md`](docs/WASM_FEASIBILITY.md) for the compile-time target-aware `mul_add_f64x4` fix planned for Phase 1.5.

---

## Reproducing All Benchmarks

```bash
# 1. Generate shared datasets, run equivalence gate + full Blood vs. Python suite
.venv/bin/python bench/run_all.py

# 2. Build & verify freestanding WASM probe (--opt 3 and --opt z)
blood build blearn.wasm_probe.root --target wasm32-unknown-unknown --emit cdylib --opt 3 -o bench/tmp/blearn_probe_o3.wasm
blood build blearn.wasm_probe.root --target wasm32-unknown-unknown --emit cdylib --opt z -o bench/tmp/blearn_probe_oz.wasm
node bench/wasm_probe/verify_wasm.mjs bench/tmp/blearn_probe_o3.wasm
```
