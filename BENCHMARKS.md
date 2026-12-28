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
