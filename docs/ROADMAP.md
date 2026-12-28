# `blearn` Revised Roadmap — Native + WASM-First Interactive ML

> Governing principles: [README.md](../README.md) · Feasibility assessment: [WASM_FEASIBILITY.md](WASM_FEASIBILITY.md) · Verified benchmarks: [BENCHMARKS.md](../BENCHMARKS.md)

## Continuous Quality Gates (Required From Phase 1.5 Onward)

Every completed module must pass **all four gate families** before commit:

1. **Gate 1 — Correctness & Differential Parity:**
   - `blood check` + `blood lint` (`0 findings`).
   - All native `--release` tests (`blood test --release --skip-tag prop`) passing against pinned Python `scikit-learn`/`NumPy`/`SciPy` fixtures.
   - VM property tests (`blood test --tag prop --seeds 0:128`, ≥128 seeds per suite).
   - Expanded randomized live differential verification (`oracle/diff_verify.py`).
2. **Gate 2 — Native Performance & Memory:**
   - Shared binary/CSV datasets consumed identically by Blood and Python (`bench/run_all.py`).
   - Pre-timing output equivalence verification (scalars + exact fold hashes).
   - Warmups + repeated trials reporting median, IQR, min, max on representative, adversarial, and degenerate workloads.
   - Honest RSS breakdown (baseline runtime, after-load, peak, incremental working set).
   - Profile and explain transparently whenever Blood loses on any workload.
3. **Gate 3 — WebAssembly Parity, Size & Hygiene:**
   - Freestanding `wasm32-unknown-unknown --emit cdylib` compiles with **0 host imports** and **0 `unsafe`**.
   - **Native vs. WASM output equivalence** verified on shared datasets and edge cases.
   - Tracked WASM binary size (raw & `gzip -9`), compile/instantiate latency, compute throughput, transfer overhead, and repeated-execution memory leak check (flat linear memory across ≥100 cycles).
4. **Gate 4 — Interactive Demonstration (Browser):**
   - Live browser demo powered by the real `blearn` WASM module running genuine computation on user-modifiable inputs (zero prerecorded outputs or JS algorithm duplicates).
   - Computation offloaded to a Web Worker so UI stays responsive (`<16ms` main-thread frame budget).
   - Verified in a real browser environment on representative workloads without narrowing functionality.

---

## Phased Delivery Plan

### Phase 0a & Phase 1 — Core, CSV, Metrics & CV Splitters *(Remediated — Pending Approval)*
- `blearn.core`: Row-major `Matrix`/`MatView`, overflow/finiteness validation, `take_rows`/`take_rows_into`, cache-blocked `transpose`, overflow/underflow-safe `mean`/`variance`/`std_dev`/`col_means_and_vars`/`is_constant_feature`/`quantile`/`quantiles`/`argsort_f64`/`rankdata_average`, RFC 4180 strict + permissive `pkg/csv` loader.
- `blearn.metrics`: `r2_score`, `mean_squared_error`, `mean_absolute_error` (unweighted, `sample_weight`, `multioutput`, `force_finite`), `roc_curve`, `roc_auc_score` (arbitrary signed binary labels, `sample_weight`, `max_fpr` partial AUC with McClish correction, multiclass `ovr`/`ovo` across `macro`/`weighted`/`micro`), `pearsonr`, `spearmanr`.
- `blearn.split`: `KFold`, `StratifiedKFold`, `GroupKFold`, `LeaveOneGroupOut` over `[i64]` labels/groups with zero-allocation `FoldAssignment.fill_fold` and exact `scikit-learn` index parity.
- Empirical WASM feasibility probe (`bench/wasm_probe/`) & report ([WASM_FEASIBILITY.md](WASM_FEASIBILITY.md)).

### Phase 1.5 — Reusable WASM Foundation & First Interactive Demo *(After Phase 1 Approval)*
- Create modular `wasm/` workspace member (`caps: []`, freestanding `wasm32-unknown-unknown --emit cdylib`) with:
  - Versioned binary ABI / handle table (`std.hot` opaque `u64` handles for datasets & fitted models) + structured error reporting (error code + line/col/index metadata, never silent `NaN`).
  - Reusable TypeScript/JS bridge (`wasm/web/blearn-client.ts` + Web Worker host `blearn-worker.ts`) managing `blood_alloc`/`blood_free`, typed-array transfer/copy accounting, memory-growth view refresh, and cancellation/timeout UX.
  - Blood-side visualization primitives (`blearn.viz` or `wasm` helpers): histogram binning, quantile/boxplot summaries, ROC curve coordinates (`roc_curve`), and fold-matrix visualization grids computed directly in Blood.
- **First Interactive Demos (powered by Phase 1 Blood WASM, static-hostable & offline-ready):**
  1. **Interactive Statistics & Correlation Explorer:** draggable points / live CSV upload → live mean/std/quantiles, Pearson vs. Spearman correlation, outlier sensitivity, and histogram computed in Blood WASM.
  2. **Interactive Cross-Validation & Leakage Visualizer:** toggle `KFold`, `StratifiedKFold`, `GroupKFold`, `LeaveOneGroupOut` on editable grouped/imbalanced data → inspect live fold assignments, class balance, and group leakage detection computed in Blood WASM.
- Automated WASM Gate 3 harness + headless/real browser verification.

### Phase 2 — Preprocessing & Type-Safe Pipeline *(+ WASM Gate & Demo)*
- `StandardScaler`, `PolynomialFeatures`, `LabelEncoder` (string → `i64` for browser CSV categorical columns), and type-safe `Unfitted` → `Fitted` `Pipeline` (static generic combinators + closed `enum Step` for dynamic browser pipeline builder).
- Interactive demo: feature scaling & polynomial expansion visualizer (including zero-variance columns and feature explosion inspection).

### Phase 0b — Pure-Blood Linear Algebra, Unified `_loss`, & Optimizers *(+ WASM Gate)*
- `blearn.linalg`: `service Lapack` with pure-Blood `Lapack.Ref` (Cholesky `potrf`/`potrs`, Householder QR, thin-QR + Jacobi/Golub-Kahan SVD + `lstsq` with `rcond` cutoff) built over `blas.Blas` (`blas.Ref` everywhere, optional native `blas.cblas` comparison).
- `blearn.loss` & `blearn.optim`: `expit`, `log_expit`, `logsumexp`, `softmax`, `HalfSquaredError`, `HalfBinomialLoss`, `HalfMultinomialLoss`, and pure-Blood L-BFGS with strong Wolfe line search.
- Verify native vs. WASM numerical equivalence and latency on dense linear algebra before building Phase 3 estimators.

### Phase 3 — Linear Models *(+ WASM Gate & Interactive Demos)*
- `LinearRegression` (SVD/QR `lstsq` handling exact collinearity), `Ridge` (Cholesky + SVD fallback), `LogisticRegression` (binary + multinomial L-BFGS).
- Interactive demos:
  - Draggable regression points with live OLS line, residuals, coefficients, and R².
  - Interactive Ridge `alpha` slider showing live coefficient shrinkage paths and collinearity stabilization.
  - 2D classification playground with live decision boundary grid, probability contours, confusion matrix, and ROC curve computed in Blood WASM.

### Phase 4a — CART Decision Trees, Random Forests & Permutation Importance *(+ WASM Gate & Demos)*
- Flat-array `Vec<Node>` CART `DecisionTreeClassifier` & `DecisionTreeRegressor`, `RandomForestClassifier` (parallelized via `std.tasks.Tasks` natively / worker-parallelizable or chunked in browser), `permutation_importance`.
- Interactive demos: live tree structure + split-region partition visualization, depth/leaf-size controls, and permutation feature importance chart.

### Phase 4b — `HistGradientBoostingRegressor` & Optimization *(+ WASM Gate & Demo)*
- Quantile `_BinMapper`, column-major `u8` binned representation, histogram subtraction trick, `std.BinaryHeap` best-first `max_leaf_nodes` growth, L2 Newton leaf values, native missing-value bins (`NaN`-tolerant path), `std.simd` + `PoolTasks` optimization, `@derive(bind.Pack)` compact model serialization.
- Interactive demo: boosting-iteration slider visualizing successive trees, cumulative predictions, and shrinking residual curves computed live in Blood WASM.

### Phase 5 — Browser ML Experimentation Workspace & Reporting
- Modular static web workspace (`web/` — separate from core `blearn` library):
  - Local CSV/Parquet dataset import, interactive EDA & visualization (Canvas/WebGL), visual pipeline builder, model training/comparison/CV in Web Workers, IndexedDB/OPFS local persistence, reproducible experiment bundle save/load (pinned config + serialized Blood models via `bind.Pack` + metrics), and customizable static report/chart/prediction export.
