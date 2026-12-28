# `blearn` Benchmarks

Head-to-head benchmarks comparing pure Blood (`blearn`, `--release`, zero `unsafe`) against Python `scikit-learn` / NumPy / SciPy on identical datasets and hardware (Linux `x86_64`, `intel-f6m186`, Blood `v0.0.25`, Python `3.14.10`, NumPy `2.5.5`, SciPy `1.18.1`, `scikit-learn 1.10.0`).

> Entries are added only after a module's clean rewrite passes both Gate 1 (correctness + `std.Tape` property tests) and Gate 2 (benchmark verification).

| Phase | Module | Workload | Blood (`blearn`) | Python (NumPy/SciPy/sklearn) | Speedup / Notes |
| --- | --- | --- | ---: | ---: | --- |
| **Phase 0a** | `blearn.core` | `col_means_and_vars` (`100k × 40`, `f64`) | **3.32 ms** | 13.43 ms (`np.mean` + `np.var`) | **4.0× faster** (`f64x4` SIMD Chan 2-pass) |
| **Phase 0a** | `blearn.core` | `transpose` (`100k × 40`, `f64`) | **5.09 ms** | 12.27 ms (`ascontiguousarray(X.T)`) | **2.4× faster** (32×32 cache-blocked) |
| **Phase 0a** | `blearn.core` | `rankdata_average` (`100k`, `f64`) | **6.92 ms** | 10.72 ms (`scipy.stats.rankdata`) | **1.5× faster** |
| **Phase 0a** | `blearn.core` | `parse_csv_bytes` (`100k × 10`, `f64`) | **11.01 ms** | 84.13 ms (`np.loadtxt`) / 205.29 ms (`csv`) | **7.6×–18.6× faster** (via `pkg/csv`, 0 buf copies) |
| **Phase 0a** | `blearn.core` | `take_rows` (`80k` from `100k × 40`) | **4.66 ms** | 4.60 ms (`X[idx]`) | **1.0× parity** |
| **Phase 0a** | `blearn.core` | Peak RSS RAM (full 100k suite) | **73.4 MiB** | 220.9 MiB | **3.0× less RAM** (`blood profile`: 0 findings) |
| **Phase 1a** | `blearn.metrics` | `r2_score` (`100k`, `f64`) | **0.048 ms** | 0.506 ms (`sklearn.metrics.r2_score`) | **10.5× faster** (`f64x4` fused SIMD) |
| **Phase 1a** | `blearn.metrics` | `roc_auc_score` (`100k`, binary) | **5.28 ms** | 22.73 ms (`sklearn.metrics.roc_auc_score`) | **4.3× faster** (single-pass tie-grouped) |
| **Phase 1a** | `blearn.metrics` | `spearmanr` (`100k`, `f64`) | **9.25 ms** | 20.88 ms (`scipy.stats.spearmanr`) | **2.3× faster** |
| **Phase 1a** | `blearn.metrics` | Peak RSS RAM (100k metrics suite) | **6.4 MiB** | 128.7 MiB | **20.1× less RAM** (`blood profile`: 0 findings) |
| **Phase 1b** | `blearn.split` | `KFold(5)` (`100k` rows, 5-fold iter) | **0.179 ms** | 1.181 ms (`sklearn.model_selection.KFold`) | **6.6× faster** (0 allocs per fold via `fill_fold`) |
| **Phase 1b** | `blearn.split` | `StratifiedKFold(5)` (`100k` rows, 4 classes) | **0.545 ms** | 7.322 ms (`sklearn.model_selection.StratifiedKFold`) | **13.4× faster** (O(n) CSR grouping + O(1) round-robin) |
| **Phase 1b** | `blearn.split` | `GroupKFold(5)` (`100k` rows, 500 groups) | **1.15 ms** (`fill_fold`) / **1.19 ms** (`split`) | 7.249 ms (`sklearn.model_selection.GroupKFold`) | **6.1×–6.3× faster** (hash + O(G log G) group sort) |
| **Phase 1b** | `blearn.split` | `LeaveOneGroupOut` (`100k` rows, 20 groups) | **1.91 ms** | 6.632 ms (`sklearn.model_selection.LeaveOneGroupOut`) | **3.5× faster** |
| **Phase 1b** | `blearn.split` | Peak RSS RAM (100k split suite) | **8.4 MiB** | 122.8 MiB | **14.6× less RAM** (`blood profile`: 0 findings) |
