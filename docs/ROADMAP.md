# `blearn` Roadmap — Native + WASM-First Interactive ML

> Governing principles: [README.md](../README.md) · Feasibility assessment: [WASM_FEASIBILITY.md](WASM_FEASIBILITY.md) · Verified benchmarks: [BENCHMARKS.md](../BENCHMARKS.md)

## Phase Index

| Phase | Name | Scope & Primary Deliverables | Gates | Status |
| :---: | --- | --- | --- | --- |
| **1** | Core, CSV, Metrics & CV Splitters | `blearn.core` (`Matrix`/`MatView`, stats/ranking, CSV), `blearn.metrics`, `blearn.split`, differential oracle, shared benchmarks, WASM feasibility probe | 1, 2, 3 (probe) | **Complete *(Pending Approval)*** |
| **2** | WASM Foundation & First Interactive Demos | `wasm/` freestanding ABI/handle bridge, Web Worker runtime, Blood visualization primitives, WASM FMA safeguard suite, Stats & CV interactive browser demos | 1, 2, 3, 4 | Pending Phase 1 Approval |
| **3** | Preprocessing & Type-Safe Pipeline | `StandardScaler`, `PolynomialFeatures`, `LabelEncoder`, static `Pipeline` + browser `DynamicPipeline`, interactive preprocessing demo | 1, 2, 3, 4 | Planned |
| **4** | Pure-Blood Linear Algebra, `_loss` & Optimizers | `blearn.linalg` (`service Lapack`: Cholesky, QR, SVD/`lstsq`), `blearn.loss` (`expit`, `logsumexp`, `softmax`, losses), `blearn.optim` (L-BFGS + Wolfe) | 1, 2, 3 | Planned |
| **5** | Linear Models | `LinearRegression`, `Ridge`, `LogisticRegression` (binary + multinomial) + interactive OLS, Ridge shrinkage & 2D classification demos | 1, 2, 3, 4 | Planned |
| **6** | Trees, Random Forests & Permutation Importance | `DecisionTreeClassifier`, `DecisionTreeRegressor`, `RandomForestClassifier`, `permutation_importance` + interactive tree/split & importance demos | 1, 2, 3, 4 | Planned |
| **7** | `HistGradientBoostingRegressor` & Optimization | Quantile `_BinMapper`, `u8` histograms, histogram subtraction, best-first growth, native missing-value bins, `std.simd`/`PoolTasks`, `bind.Pack` + boosting demo | 1, 2, 3, 4 | Planned |
| **8** | Browser ML Experimentation Workspace & Reporting | Modular static `web/` workspace: dataset import, EDA, visual pipeline builder, model comparison, CV, IndexedDB/OPFS persistence, reproducible report export | 1, 2, 3, 4 | Planned |

*Note on historical commit traceability: Earlier drafts numbered these stages `0a/1`, `1.5`, `2`, `0b`, `3`, `4a`, `4b`, `5`; they are now indexed strictly sequentially as **Phase 1 – Phase 8** in execution order.*

---

## Continuous Quality Gates (Required From Phase 2 Onward)

Every completed module must pass **all four gate families** before commit:

1. **Gate 1 — Correctness & Differential Parity:**
   - `oracle/check_all.sh` must pass before every commit (ending with `ALL CHECKS PASSED`), covering `blood check`, `blood lint` (`0 findings`), `blood test`, `blood test --release --skip-tag prop`, `blood test --tag prop --seeds 0:128` (≥128 seeds per suite), `oracle/diff_verify.py`, native/WASM audit builds, `oracle/fuzz.py`, and `oracle/edge.py`.
   - Every new feature must be added to `oracle/fuzz.py` and `oracle/edge.py`.
   - Required edge and metamorphic tests as features land:
     - `StandardScaler`: nearly constant columns, at averages of `1e-10`, `1` and `1e10`.
     - `LinearRegression`: duplicate columns, and columns with very different scales.
     - `LogisticRegression`: data far from `0`.
     - All models: weight `3` equals repeating a row `3` times, weight `0` equals removing it.
2. **Gate 2 — Native Performance & Memory:**
   - Shared binary/CSV datasets consumed identically by Blood and Python (`bench/run_all.py`).
   - Strict pre-timing equivalence gate (100% full-output SHA-256 + `NaN`-rejecting `< 1e-10` relative scalar checks + exact 64-bit fold hashes).
   - Warmups + repeated trials reporting median, IQR, min, max on representative, adversarial, and degenerate workloads.
   - Clean RSS breakdown (baseline runtime, after-load, peak, working set with verification buffers released).
   - Profile and explain transparently whenever Blood loses on any workload.
3. **Gate 3 — WebAssembly Parity, Size & Hygiene:**
   - Freestanding `wasm32-unknown-unknown --emit cdylib` compiles with **0 host imports** and **0 `unsafe`**.
   - **Native vs. WASM output equivalence** verified on shared datasets and adversarial numerical edge cases (obeying the two-class FMA Safeguard Policy).
   - Tracked WASM binary size (raw & `gzip -9`), compile/instantiate latency, apples-to-apples compute throughput, transfer overhead, and repeated-execution memory leak check (flat linear memory across ≥100 cycles).
4. **Gate 4 — Interactive Demonstration (Browser):**
   - Live browser demo powered by the real `blearn` WASM module running genuine computation on user-modifiable inputs (zero prerecorded outputs or JS algorithm duplicates).
   - Computation offloaded to a Web Worker so UI stays responsive (`<16 ms` main-thread frame budget).
   - Verified in real browsers across representative workloads without narrowing functionality.

---

## Detailed Phase Breakdown

### Phase 1 — Core, CSV, Metrics & CV Splitters *(Complete — Pending Approval)*
- **`blearn.core`:** Row-major `Matrix`/`MatView`, overflow/finiteness validation, `take_rows`/`take_rows_into` (capacity-reusing zero-reallocation gather), cache-blocked `transpose`, overflow/underflow-safe `mean`/`variance`/`std_dev`/`col_means_and_vars`/`is_constant_feature`/`quantile`/`quantiles`/`argsort_f64`/`rankdata_average`, RFC 4180 strict + permissive `pkg/csv` loader.
- **`blearn.metrics`:** `r2_score`, `mean_squared_error`, `mean_absolute_error` (unweighted, `sample_weight`, `multioutput`, `force_finite`), `roc_curve`, `roc_auc_score` (arbitrary signed binary labels, scale-invariant `sample_weight`, `max_fpr` partial AUC with McClish correction, multiclass `ovr`/`ovo` with probability row-sum validation), `pearsonr`, `spearmanr`.
- **`blearn.split`:** `KFold`, `StratifiedKFold`, `GroupKFold`, `LeaveOneGroupOut` over `[i64]` labels/groups with zero-allocation `FoldAssignment.fill_fold` and exact `scikit-learn` index parity.
- **Verification & WASM Probe:** 1,080-case scale-aware differential verifier, shared-dataset benchmark suite with 100% SHA-256 verification, empirical WASM feasibility probe (`bench/wasm_probe/`), and [WASM_FEASIBILITY.md](WASM_FEASIBILITY.md).

### Phase 2 — WASM Foundation & First Interactive Demos *(Next — After Phase 1 Approval)*
- Create modular `wasm/` workspace member (`caps: []`, freestanding `wasm32-unknown-unknown --emit cdylib`) with:
  - Versioned binary ABI / handle table (`std.hot` opaque `u64` handles for resident datasets & models) + structured error reporting (error code + line/col/index metadata, never silent `NaN`).
  - Reusable TypeScript/JS bridge (`wasm/web/blearn-client.ts` + Web Worker host `blearn-worker.ts`) managing `blood_alloc`/`blood_free`, typed-array transfer accounting, `memory.grow` view refresh, and cancellation UX.
  - Blood-side visualization primitives (`blearn.viz` or `wasm` helpers): histogram binning, quantile/boxplot summaries, ROC curve coordinates (`roc_curve`), and fold-matrix grids computed directly in Blood.
  - Validated WASM FMA optimization obeying the two-class Numerical Safeguard Policy in [WASM_FEASIBILITY.md](WASM_FEASIBILITY.md).
- **First Interactive Demos (powered by Phase 1 Blood WASM, static-hostable & offline-ready):**
  1. **Interactive Statistics & Correlation Explorer:** draggable points / live CSV upload → live mean/std/quantiles, Pearson vs. Spearman correlation, outlier sensitivity, and histogram computed in Blood WASM.
  2. **Interactive Cross-Validation & Leakage Visualizer:** toggle `KFold`, `StratifiedKFold`, `GroupKFold`, `LeaveOneGroupOut` on editable grouped/imbalanced data → inspect live fold assignments, class balance, and group leakage detection computed in Blood WASM.
- Automated WASM Gate 3 harness + real browser verification (Gate 4).

### Phase 3 — Preprocessing & Type-Safe Pipeline *(Gates 1–4)*
- `StandardScaler`, `PolynomialFeatures`, `LabelEncoder` (string → `i64` for browser CSV categorical columns), and type-safe `Unfitted` → `Fitted` `Pipeline` (static generic combinators in `blearn` + closed-enum `DynamicPipeline` adapter in `wasm/`).
- Interactive demo: feature scaling & polynomial expansion visualizer (including zero-variance columns and feature explosion inspection).

### Phase 4 — Pure-Blood Linear Algebra, Unified `_loss`, & Optimizers *(Gates 1–3)*
- `blearn.linalg`: `service Lapack` with pure-Blood `Lapack.Ref` (Cholesky `potrf`/`potrs`, Householder QR, thin-QR + Jacobi/Golub-Kahan SVD + `lstsq` with `rcond` cutoff) built over `blas.Blas` (`blas.Ref` everywhere, optional native `blas.cblas` comparison).
- `blearn.loss` & `blearn.optim`: `expit`, `log_expit`, `logsumexp`, `softmax`, `HalfSquaredError`, `HalfBinomialLoss`, `HalfMultinomialLoss`, and pure-Blood L-BFGS with strong Wolfe line search.
- Verify native vs. WASM numerical equivalence (including cancellation-safe Class 2 inner products) and latency before Phase 5 estimators.

### Phase 5 — Linear Models *(Gates 1–4)*
- `LinearRegression` (SVD/QR `lstsq` handling exact collinearity), `Ridge` (Cholesky + SVD fallback), `LogisticRegression` (binary + multinomial L-BFGS).
- Interactive demos:
  - Draggable regression points with live OLS line, residuals, coefficients, and R².
  - Interactive Ridge `alpha` slider showing live coefficient shrinkage paths and collinearity stabilization.
  - 2D classification playground with live decision boundary grid, probability contours, confusion matrix, and ROC curve computed in Blood WASM.

### Phase 6 — CART Decision Trees, Random Forests & Permutation Importance *(Gates 1–4)*
- Flat-array `Vec<Node>` CART `DecisionTreeClassifier` & `DecisionTreeRegressor`, `RandomForestClassifier` (parallelized via `std.tasks.Tasks` natively / Web Worker pool in browser), `permutation_importance`.
- Interactive demos: live tree structure + split-region partition visualization, depth/leaf-size controls, and permutation feature importance chart.

### Phase 7 — `HistGradientBoostingRegressor` & Optimization *(Gates 1–4)*
- Quantile `_BinMapper`, column-major `u8` binned representation, histogram subtraction trick, `std.BinaryHeap` best-first `max_leaf_nodes` growth, L2 Newton leaf values, native missing-value bins (`NaN`-tolerant path), `std.simd` + `PoolTasks` optimization, `@derive(bind.Pack)` compact model serialization.
- Interactive demo: boosting-iteration slider visualizing successive trees, cumulative predictions, and shrinking residual curves computed live in Blood WASM.

### Phase 8 — Browser ML Experimentation Workspace & Reporting *(Gates 1–4)*
- Modular static web workspace (`web/` — separate from core `blearn` library):
  - Local CSV/Parquet dataset import, interactive EDA & visualization (Canvas/WebGL), visual pipeline builder, model training/comparison/CV in Web Workers, IndexedDB/OPFS local persistence, reproducible experiment bundle save/load (pinned config + serialized Blood models via `bind.Pack` + BLAKE3 dataset hash + metrics), and customizable static report/chart/prediction export.
