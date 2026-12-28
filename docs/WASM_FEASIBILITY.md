# `blearn` WebAssembly (`wasm32`) Technical Feasibility Assessment

> Measured empirically on **Blood `v0.0.25`** (store vintage `#e480e909`), target `wasm32-unknown-unknown --emit cdylib`, Node.js `v26.13.1` (V8), `13th Gen Intel Core i7-13700H`, `Linux 7.3.10-5-omarchy (x86_64)`.
> Reproducible probe: [`bench/wasm_probe/src/lib.blood`](../bench/wasm_probe/src/lib.blood) and [`bench/wasm_probe/verify_wasm.mjs`](../bench/wasm_probe/verify_wasm.mjs).
> *Note: Execution so far is verified in Node.js (V8). Real multi-engine browser verification (Chromium, Firefox, WebKit/Safari) is a mandatory Gate 4 deliverable in Phase 1.5.*

---

## Executive Summary

**Compiling the exact same zero-`unsafe` Blood `blearn` library to freestanding WebAssembly works today with zero host imports, ~57–64 KiB gzipped probe bundle size, sub-5 ms startup, flat memory across repeated calls, and bit-for-bit (`0` ULP + full-output SHA-256) numerical agreement with native `x86_64` across all tested Phase 1 kernels.**

One critical performance-vs-accuracy trade-off was uncovered empirically by inspecting the generated WASM bytecode (`llvm-objdump -d`) and independently stress-tested for catastrophic cancellation:
- Blood `v0.0.25` targets standard W3C WebAssembly **`+simd128`** (universal browser support) rather than `relaxed-simd`.
- Because baseline `simd128` has no hardware `f64x2.fma`, LLVM lowers `std.simd.f64x4.fma` to **four scalar calls to software IEEE-754 `fma()` per vector step**, causing a **~60–66× slowdown** in WASM (`2.55 ms` vs. `0.043 ms` for a 100k `f64` dot product).
- **Critical numerical safeguard:** Replacing `fma` with naive separate `a * b + acc` is **NOT universally accuracy-preserving**. On signed cancellation inputs (reproduced directly in `verify_wasm.mjs`: `dot([1e8, 0, 0, 0, 1e8+1, 0, 0, 0], [-1e8, 0, 0, 0, 1e8-1, 0, 0, 0])`), exact math and FMA return **`-1`**, whereas separate `mul + add` loses every significant digit and returns **`0`**. Therefore, `blearn` adopts a strict two-class **WASM FMA Numerical Safeguard Policy** (detailed below) rather than blindly replacing `fma` across all kernels.

---

## Classification Matrix

| Capability / Concern | Status | Summary |
| --- | --- | --- |
| Freestanding `wasm32-unknown-unknown --emit cdylib` | **Currently Supported** | Zero host imports, auto-exported `memory`, `blood_alloc`, `blood_free`, `__wasm_call_ctors`, `__blood_last_trap_ptr`. |
| `blearn` (`caps: []`), `pkg/csv`, `pkg/blas` (`blas.Ref`), `std.json`, `bind.Pack` | **Currently Supported** | All compile unchanged into the same `wasm32` `cdylib` with zero `unsafe`. |
| Native vs. WASM IEEE-754 numerical parity | **Currently Supported** | **Bit-for-bit (`0.0` abs/rel diff + exact full 1M-float CSV SHA-256 + exact fold hashes)** verified on all 8 shared 100k comparisons + edge cases. |
| Baseline W3C WebAssembly SIMD (`+simd128`) | **Currently Supported** | Enabled by default (`-msimd128`); `f64x2.add/sub/mul` runs at ~native speed (`0.043 ms` / 100k `f64` dot). |
| `std.simd.f64x4.fma` fast lowering on `wasm32` | **Requires Careful Engineering** *(Safeguard policy below)* | Baseline `simd128` lacks hardware `f64x2.fma`. Separate `mul+add` is safe **only** for strictly non-negative sums of squares; signed dot products / linear algebra require exact FMA, cancellation guards, or SIMD `TwoProd`/`Dot2` compensation. |
| Typed-array zero-leak ABI, structured error decoding, opaque handles | **Requires Engineering** *(Phase 1.5)* | Build thin TS/JS wrapper over `blood_alloc`/`blood_free` + `std.hot` handle table (1,024 slots on freestanding `wasm32`) + view re-acquisition after `memory.grow`. |
| Non-blocking UI via Web Workers + cancellation/progress | **Requires Engineering** *(Phase 1.5)* | Dedicated Web Worker hosts the WASM module; transferable `ArrayBuffer`s keep main-thread frame budget `<16 ms` with zero COOP/COEP headers required. |
| Multi-core browser parallelism (`RandomForest`, CV folds) | **Requires Engineering** *(Worker pool)* / **Blocked by Blood** *(WASM threads)* | Blood `v0.0.25` does not emit `+atomics`/WASM shared-memory threads (`PoolTasks` runs inline with `width() == 1`). Embarrassingly parallel workloads scale across a JS Web Worker pool with independent WASM instances on any static host. |
| Native `blas.cblas` (OpenBLAS/Accelerate) inside WASM | **Blocked by Target** *(Expected)* | Browser WASM has no OS shared BLAS library; `blearn` uses pure-Blood `blas.Ref` (`+simd128`) in WASM and optionally native BLAS on desktop. |
| `wasm32` 4 GiB address space (practical 256 MiB–2 GiB) | **Fundamentally Constrained by Browsers** | 32-bit linear memory cap; mobile Safari often enforces ~256–512 MiB per tab. No `memory64` target in Blood `v0.0.25`. |
| Browser hardware access, unbounded disk, background daemon compute | **Fundamentally Constrained by Browsers** | Persistent storage is bounded by Origin Private File System (OPFS) / IndexedDB quotas; tabs can be throttled when backgrounded. |

---

## Empirical Measurements (`bench/wasm_probe/`)

### 1. Binary Size, Imports & Startup Latency

Probe module includes `blearn.core` (`MatView`, `col_means_and_vars`, `parse_csv_bytes`), `blearn.metrics` (`r2_score`, `pearsonr`, `spearmanr`, `roc_auc_score`), `blearn.split` (`GroupKFold.assign` & `GroupKFold.split`), `blas.Ref` (`ddot`), and `std.crypto.Sha256` (for full-output verification).

| Build Flag | Host Imports | Raw Size | `gzip -9` Size | `WebAssembly.compile` | `WebAssembly.instantiate` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `--opt 3` | **0** | 163,895 B (160.1 KiB) | **65,154 B (63.6 KiB)** | 4.56 ms | 0.08 ms |
| `--opt z` | **0** | 137,715 B (134.5 KiB) | **58,123 B (56.8 KiB)** | 1.17 ms | 0.08 ms |

### 2. Native vs. WASM Output Equivalence (Shared 100k Datasets)

Verified directly against `./bench/tmp/{core,metrics,split}_bench` (`--release`, `x86-64-v3`):

| Workload (Shared Dataset) | Native vs. WASM (`--opt 3` & `--opt z`) |
| --- | --- |
| `r2_score` (`100k`) | `abs_diff = 0`, `rel_diff = 0` (**bit-for-bit exact**) |
| `roc_auc_score` (`100k`) | `abs_diff = 0`, `rel_diff = 0` (**bit-for-bit exact**) |
| `pearsonr` (`100k`) | `abs_diff = 0`, `rel_diff = 0` (**bit-for-bit exact**) |
| `spearmanr` (`100k`) | `abs_diff = 0`, `rel_diff = 0` (**bit-for-bit exact**) |
| `col_means_and_vars` (`100k × 40` weighted check) | `abs_diff = 0`, `rel_diff = 0` (**bit-for-bit exact**) |
| `parse_csv_bytes` (`100k × 10`, **all 1,000,000 floats**) | **EXACT FULL SHA-256 MATCH** |
| `GroupKFold(5).assign` & `.split` (`100k` FNV-1a fold hash) | **EXACT MATCH** (`10624466615394091071`) |
| Edge cases (`1e100`, `1e-100`, `1e16+2`, `[2, 4]`, `blas.ddot`) | All passed (`rel < 1e-10`) |

### 3. Compute Throughput, Transfer Overhead & FMA Micro-Probes

Medians across 15 runs (5 for CSV/matrix) in Node `v26.13.1` (`--opt 3`), compared with single-threaded native Blood and native Python `scikit-learn`/NumPy/SciPy on **identical workloads**:

| Workload | WASM (`--opt 3`) | Native Blood | Native Python (`sklearn`/SciPy) | Notes |
| --- | ---: | ---: | ---: | --- |
| `group_kfold5_full_split` (`100k`, all 5 folds) | **2.31 ms** | 1.31 ms | 8.11 ms | **3.51× faster in WASM than native Python** (apples-to-apples full `split`) |
| `group_kfold5_assign_only` (`100k`, compact IDs) | **0.75 ms** | — | *(n/a)* | Compact `fold_of` assignment only (does not materialize index vectors) |
| `roc_auc_score` (`100k`) | **8.84 ms** | 3.48 ms | 26.03 ms | **2.95× faster in WASM than native Python** |
| `parse_csv_bytes` (`100k × 10`) | **19.73 ms** | 12.75 ms | 71.71 ms (`loadtxt`) | **3.63× faster in WASM than native NumPy** |
| `spearmanr` (`100k`) | **24.23 ms** | 12.06 ms | 21.52 ms | Includes 2× 100k sorts + `pearsonr` (~7.6 ms software-`fma` drag) |
| `r2_score` (`100k`) | 4.99 ms | 0.039 ms | 0.584 ms | Impacted by software `fma` lowering |
| `pearsonr` (`100k`) | 7.60 ms | 0.054 ms | 1.153 ms | Impacted by software `fma` lowering |
| `col_means_and_vars` (`100k × 40`) | 105.13 ms | 4.63 ms | 17.44 ms | Impacted by software `fma` lowering (4M elements × `fma`) |
| **Micro-probe: `f64x4` `acc + a * b` (`100k`)** | **0.043 ms** | ~0.04 ms | — | Native `f64x2.mul` + `f64x2.add` (59.6× faster than `fma` on `--opt 3`, 61.5× on `--opt z`) |
| **Micro-probe: `f64x4.fma(a, b, acc)` (`100k`)** | **2.546 ms** | ~0.04 ms | — | 4× software `call <fma>`/iter (LLVM baseline `simd128` lowering) |
| **Cancellation probe (`exact = -1`)** | `fma = -1`, **`mul_add = 0`** | `fma = -1` | — | Proves naive `mul+add` fails under signed cancellation (see policy below) |
| **JS↔WASM copy (`800 KiB`, 100k `f64`)** | **0.031 ms** | — | — | `blood_alloc` + `TypedArray.set` + `blood_free` (~25.8 GB/s) |
| **JS↔WASM copy (`32 MiB`, `100k × 40` `f64`)** | **2.318 ms** | — | — | `blood_alloc` + `TypedArray.set` + `blood_free` (~13.8 GB/s) |

**Repeated-Execution Memory Stability:** 100 sequential `allocCopy(100k) × 2 → bp_pearsonr → free` cycles kept WASM linear memory flat at **76.50 MiB → 76.50 MiB** (0 pages grown, 0 leaks).

---

## Numerical Safeguard Policy for WASM `fma` Optimization

An independent review demonstrated — and `verify_wasm.mjs` now reproduces continuously — that replacing `std.simd.f64x4.fma(a, b, acc)` with separate `acc + a * b` does **not** merely incur 1–4 ULPs of error in general:

```
x = [1e8, 0, 0, 0, 1e8 + 1, 0, 0, 0]
y = [-1e8, 0, 0, 0, 1e8 - 1, 0, 0, 0]
Exact dot product:         -1e16 + (1e16 - 1) = -1.0
WASM f64x4.fma:            -1.0   (106-bit intermediate product preserved)
WASM separate mul + add:    0.0   (fl((1e8+1)*(1e8-1)) rounds to 1e16, total loss of precision)
```

Accordingly, **no WASM `fma` optimization will be adopted in `blearn` without obeying this two-class numerical policy**:

1. **Class 1 — Strictly Non-Negative Sums of Squares (`sum(d * d)`, `sum(w * d * d)` with `w >= 0`):**
   - Applies to: `variance`, `std_dev`, `col_means_and_vars`, `mean_squared_error`, and the `ss_res` / `ss_tot` accumulators of `r2_score` and `s_xx` / `s_yy` of `pearsonr`.
   - Mathematical property: every product `d_i^2 >= 0` has the **same sign**, so cross-term catastrophic cancellation between `acc` and `d_i * d_i` is **mathematically impossible**; forward relative error is strictly bounded by $(n + 1)\varepsilon$ (with Chan-Golub-LeVeque's `- sum(dev)^2 / n` computed separately from `sum(dev)`).
   - Safeguard: allowed to use compile-time `std.os.target_os() == 3u8` `acc + a * b` in Phase 1.5 **only after** passing a dedicated native-vs-WASM adversarial test suite (including `1e16+2`, extreme scales, weighted constant targets, and near-constant variance).
2. **Class 2 — Signed Dot Products, Cross-Products, Linear Algebra & Optimization (`sum(a_i * b_i)`):**
   - Applies to: `pearsonr` cross-product `sum(dx * dy)`, `r2_score_weighted` `sum(w * y)` / `sum(w * dev)`, `blas.Ref` (`ddot`/`dgemv`/`dgemm`), Phase 0b `linalg` (QR, Cholesky, SVD, `lstsq`), and Phase 3 L-BFGS inner products.
   - **Hard rule:** **NEVER** blindly substitute naive `acc + a * b` for `fma` in Class 2 kernels.
   - Approved engineering strategies (to be benchmarked and verified on adversarial cancellation suites before adoption):
     - **Option A (Cancellation-guarded fast path):** Accumulate `sum_xy` and `sum_abs_xy = sum(|a_i * b_i|)` using `+simd128` `f64x2.mul` + `f64x2.add`; if `|sum_xy| < 1e-4 * sum_abs_xy` (cancellation detected — condition number `> 1e4`), fall back to exact software `fma` or compensated `Dot2`. Preserves full accuracy on `[1e8, 1e8+1] · [-1e8, 1e8-1]` while delivering ~50× speedup on well-conditioned data!
     - **Option B (Error-free `TwoProd` + Ogita-Rump-Oishi `Dot2` in `+simd128`):** Uses Veltkamp splitting (`f64x2.mul`/`sub`/`add`) to compute exact products without software `fma()` calls, giving **106-bit effective precision** (strictly *more* accurate than hardware FMA!) for Phase 0b `linalg` inner products.
     - **Option C (Keep exact `fma`):** Retain `std.simd.f64x4.fma` wherever accuracy dominates and runtime is already interactive (`< 16 ms`).

---

## Detailed 12-Point Feasibility Analysis

### 1. Blood WASM Compiler Maturity & Supported Features
- **Supported today:** `blood build <entry> --target wasm32-unknown-unknown --emit cdylib --opt 3|z` produces a self-contained, zero-import `.wasm` module via LLVM's WebAssembly backend.
- **Standard library behavior on `wasm32`:**
  - `std.simd`, `std.vec`, `std.map`, `std.slice`, `std.json`, `bind.Pack`, `std.crypto.Sha256`, `std.hash.Blake3`, and `std.math` work unchanged.
  - `std.os.target_os()` returns `3u8` on `wasm32` and is folded at BIR compile time by `prune_target_blocks` (zero runtime branch cost).
  - `std.hot` opaque handle tables fall back automatically from `mmap` (65,536 slots) to a 64 KiB heap-backed table (**1,024 slots**) on freestanding `wasm32`.
  - Freestanding `wasm32` has no OS `Fs`/`Net`/`Stdio`/`Clock` capabilities — enforcing `caps: []` on `blearn` guarantees clean compilation to WASM by construction.
- **Not yet in Blood `v0.0.25`:** WebAssembly threads (`+atomics`, `SharedArrayBuffer`), `wasm64` (`memory64`), and `--target-feature=+relaxed-simd` CLI switches.

### 2. Compatibility of Existing Blood Packages & SIMD Implementations
- **`pkg/csv` (`0.1.0`):** Compiles cleanly and parses `100k × 10` CSV in **19.7 ms** in WASM (3.6× faster than native NumPy `loadtxt`, bit-for-bit exact SHA-256 across all 1,000,000 floats).
- **`pkg/blas` (`0.1.0`):** Pure-Blood `blas.Ref` compiles and verifies cleanly inside WASM (`ddot` verified). Native `blas.cblas` is intentionally native-only.
- **`std.simd`:** Blood sets `-msimd128` on `wasm32` (universal browser support: Chrome 91+, Firefox 89+, Safari 16.4+, Edge 91+). Any WASM optimization around `f64x4.fma` must follow the **Numerical Safeguard Policy** above.

### 3. WASM Memory Management, Allocation Limits & Memory Growth
- Blood's freestanding WASM allocator exports `blood_alloc(size, align) -> ptr` and `blood_free(ptr, size)` and grows linear memory via `memory.grow` as needed, with a 1 MiB explicit call stack.
- **Zero-leak requirement:** Every `blood_alloc` from JS must be paired with `blood_free` (via `try/finally` or dataset/model handle lifecycle `destroy()`). Verified flat (`76.50 → 76.50 MiB`) across 100 × 100k cycles.
- **Detached `ArrayBuffer` hazard:** Whenever WASM executes `memory.grow`, JS engines detach all existing `TypedArray` views over `instance.exports.memory.buffer`. The JS bridge must **never cache `Float64Array`/`Uint8Array` views across calls**.
- **Hard limits:** `wasm32` linear memory cannot exceed 4 GiB; in practice, browsers cap single-tab WASM allocations around **1–2 GiB on desktop** and **256–512 MiB on iOS Safari**. Large working sets must return explicit OOM errors cleanly.

### 4. Efficient Typed-Array Interoperability & Minimizing Copies
- Measured transfer cost is low (`0.031 ms` for 800 KiB; `2.32 ms` for 32 MiB), making one-time ingestion negligible compared to model training.
- **Avoiding redundant copies in interactive workflows:**
  1. **Resident dataset handles:** Upload a CSV or `Float64Array` once into a Blood-owned `Matrix` stored in a handle table; interactive slider drags pass only scalar parameters or small delta patches (**zero re-copying per frame**).
  2. **Direct-view output reading:** Return `(ptr, len)` to a WASM-owned result buffer; JS reads `new Float64Array(memory.buffer, ptr, len)` directly into Canvas/WebGL without serialization.
  3. **64-bit integer precision:** Pass `[i64]` labels/groups via `BigInt64Array` and return `u64` hashes/handles as `BigInt` directly from WASM exports, never via unquoted JSON numbers (which JS `JSON.parse` truncates above `2^53`).

### 5. Web Workers & Parallel Execution Mechanisms
- **Dedicated Web Worker (Phase 1.5 baseline):** Works on **every static host** (GitHub Pages, Cloudflare Pages, plain HTTP) with **zero special COOP/COEP headers**.
- **Multi-core parallelism (Phase 4+):**
  - **Worker Pool with independent WASM instances (Primary):** Split CV folds, `RandomForest` trees, hyperparameter search, and `permutation_importance` repeats across `min(navigator.hardwareConcurrency, k)` Web Workers using transferable `ArrayBuffer`s — zero COOP/COEP requirement.
  - **`SharedArrayBuffer` read-only dataset sharing (Optional progressive enhancement):** Only when `crossOriginIsolated === true`; never required for core functionality.

### 6. Browser Responsiveness During Expensive Computations
- **Strict rule:** Never run `blearn` training/parsing on the browser main thread. All WASM execution lives in a Web Worker communicating via structured async RPC messages.
- **Interactive latency targets:** `< 16 ms` end-to-end for interactive drag/slider demos (`n ≤ 5,000`); chunked iteration APIs with progress reporting and hard worker `terminate()` + instant restart (`~4 ms` compile cache) for multi-second trainings.

### 7. Model & Dataset Serialization
- Blood `std` ships **`@derive(bind.Pack)`** (compact binary serialization) and **`@derive(std.Json)`** (structured metadata/config).
- **Recommended bundle format (Phase 5):** Versioned envelope combining `manifest.json` (`blearn` version, algorithm options, seed, dataset BLAKE3 hash via `std.hash.Blake3`, metrics, report layout) and `model.bpack` (`bind.Pack` binary weights/trees/histograms) — identically loadable in both native Blood and browser WASM.

### 8. Browser-Local Persistence & Offline Execution
- **Storage:** **IndexedDB** for experiment metadata/configs/small models and **OPFS (Origin Private File System)** for multi-megabyte datasets and model snapshots (synchronous `FileSystemSyncAccessHandle` inside Web Workers).
- **Offline / Static Hosting:** Zero host imports and zero backend servers enable pure static hosting and offline Service Worker caching (`CacheStorage`). User data never leaves the local device.

### 9. Visualization Computation & Rendering Options (Canvas / WebGL / WebGPU)
- **Compute in Blood, render in thin JS:** Histograms, quantile/boxplot summaries, ROC curves (`roc_curve`), confusion matrices, residual diagnostics, CV fold matrices, and 2D decision-boundary grid predictions execute in Blood WASM and return flat typed arrays.
- **2D Canvas / SVG:** Primary renderer for statistical charts, ROC curves, trees, CV grids, and draggable scatter plots (`≤ 10k` points).
- **WebGL2 (optional Phase 5):** For `50k–200k` point scatter plots or dense decision-boundary heatmaps.
- **WebGPU:** Not relied upon for core compute or rendering due to uneven browser/OS coverage and deterministic pure-CPU Blood parity goals.

### 10. Native vs. WASM Numerical Consistency
- IEEE-754 `f64` arithmetic is identical between `x86_64` and `wasm32` (**`0` ULP difference** verified on all 8 shared 100k probe comparisons when both execute identical operations).
- **Guarded divergence points:**
  1. Any Class 1 WASM `mul+add` path (if adopted in Phase 1.5) must stay within `rel_diff ≤ 1e-12` on both well-conditioned and adversarial tests, while Class 2 kernels preserve full cancellation safety.
  2. Transcendentals (`exp`, `log` in Phase 0b/3) may differ by 1–2 ULPs between host `libm` and WASM `libm`; Gate 3 will test `expit`/`logsumexp`/L-BFGS convergence across both targets.
  3. Discrete algorithms (sorting, ranking, splitters, CART trees) must match bit-for-bit across native and WASM.

### 11. Browser Compatibility, Deployment & Portability
- **Target feature set (`wasm32` + `simd128` + `bulk-memory`):** Supported across Chrome 91+, Edge 91+, Firefox 89+, Safari 16.4+ (iOS & macOS), and Node.js 16+.
- **Verification gap to close in Phase 1.5:** Node.js (V8) is empirically verified today; real browser testing (Chromium/Firefox/WebKit) with Web Workers and DOM rendering is mandatory before marking Phase 1.5 complete.

### 12. Practical Dataset & Training Limits in the Browser

Honest engineering envelope (desktop browser with ~1–2 GiB tab budget; divide row budgets by ~4× on mobile Safari):

| Workload Class | Comfortable Interactive (`<100 ms`) | Practical Browser Limit (Worker, `1–15 s`) | Hard Ceiling / Move to Native |
| --- | --- | --- | --- |
| CSV Parse + Summary Stats | up to `50k × 20` (~10–25 ms) | up to `500k × 40` (~160 MiB `f64`) | `> 1M × 100` (`> 800 MiB` RAM) |
| Metrics & CV Splitters | up to `100k` rows (`2–25 ms`) | up to `2M` rows | `> 10M` rows |
| OLS / Ridge / Logistic (`Phase 3`) | `10k × 50` | `100k × 200` (dense `X`: 160 MiB; Gram `200×200`: tiny) | `p > 2,000` dense SVD (`O(p^3)`) |
| Decision Tree / Random Forest (`Phase 4a`) | `5k × 20` (live demo) | `50k × 50`, 100 trees (via Worker pool) | `> 200k` rows × 500 deep trees |
| `HistGradientBoosting` (`Phase 4b`) | `10k × 30` (binned `u8` is 8× smaller) | `250k × 50`, 100–300 iters (`u8` matrix only 12.5 MiB) | `> 1M` rows × 1,000 iters |

---

## Potential Conflicts & Recommended Architectural Decisions

1. **Conflict — `f64x4.fma` native speed vs. WASM software fallback (~60–66× penalty) vs. cancellation accuracy:**
   - *Decision:* Enforce the two-class **Numerical Safeguard Policy** above: validate Class 1 (non-negative sums of squares) separately from Class 2 (signed dot products / linear algebra), where cancellation-guarded fast paths or SIMD `TwoProd`/`Dot2` are mandatory.
2. **Conflict — Static generic `Pipeline<A, B>` vs. dynamic browser pipeline builder:**
   - *Decision:* Keep zero-overhead generic combinators in the core `blearn` library and expose a thin closed-enum `DynamicStep` / `DynamicPipeline` adapter in `wasm/` for dynamic browser pipelines.
3. **Conflict — Workspace bloat polluting the core ML library:**
   - *Decision:* Keep `blearn/` strictly `caps: []` with zero web/UI/WASM-ABI boilerplate. Isolate WASM C-ABI bindings in `wasm/` and browser UI/demos/workspace in `web/`.
4. **Conflict — Synchronous long training freezing interactive demos:**
   - *Decision:* Every interactive demo runs `blearn` inside a Web Worker from Day 1 (Phase 1.5), using resident WASM dataset handles so UI controls remain responsive without re-uploading data.
