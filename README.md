# `blearn`

Pure-CPU, zero-`unsafe`, `scikit-learn`-compatible machine learning library written in the [Blood](https://github.com/anomalyco/blood) programming language (`v0.0.25`), targeting both native binaries and WebAssembly (`wasm32`).

## Architecture Principles

- **`scikit-learn`-level fidelity first (no silent narrowing):** Target real, general `scikit-learn` semantics, edge cases, and workloads. If any upstream feature, solver, or performance bar cannot be matched cleanly in Blood `v0.0.25`, document **why** explicitly rather than silently narrowing scope or inventing favorable test cases.
- **Type-safe `Options` / fitted `Model` split:** calling `transform()` or `predict()` on an unfitted estimator is a compile-time error.
- **Explicit typed failures (`fails { Error }`):** shape mismatches, `NaN`/`Inf`, singular matrices, and bad hyperparameters return structured errors rather than trapping.
- **Zero `unsafe` & portable parallelism:** uses Blood's `std.simd`, `std.tasks.Tasks` (`PoolTasks` natively, `Tasks.Deterministic` on the VM, single-threaded on `wasm32`), and first-party Blood packages (`blas`, `csv`, `verify`).
- **Dual verification:** every submodule is verified against ground-truth Python `scikit-learn` fixtures (`fixtures/`) and property-based tests (`std.Tape` / `verify`).

## Development

```bash
# Typecheck, lint, and test
blood check
blood test
blood lint

# Run Python oracle fixture generators (using local uv venv)
.venv/bin/python oracle/gen_<module>.py
```

## Roadmap

- [x] **Phase 0a:** Core `Matrix`/`MatView`, validation, stats/quantiles/ranking (`rankdata_average`, `argsort_f64`), and CSV loader (via `pkg/csv`)
- [x] **Phase 1:** Metrics (`r2_score`, `roc_auc_score`, `spearmanr`) and CV splitters (`KFold`, `StratifiedKFold`, `GroupKFold`, `LeaveOneGroupOut`)
- [ ] **Phase 2:** Preprocessing (`StandardScaler`, `PolynomialFeatures`) and type-safe `Pipeline`
- [ ] **Phase 0b:** Pure-Blood `linalg` (`service Lapack`: Cholesky, QR, SVD/`lstsq`), `_loss`, and L-BFGS foundations
- [ ] **Phase 3:** Linear models (`LinearRegression`, `Ridge`, `LogisticRegression`)
- [ ] **Phase 4a:** CART `DecisionTree`, `RandomForestClassifier`, and `permutation_importance`
- [ ] **Phase 4b:** `HistGradientBoostingRegressor` + `std.simd` / `PoolTasks` optimization
- [ ] **Phase 5:** WebAssembly (`wasm32`) inference build & end-to-end showcase

See [BENCHMARKS.md](BENCHMARKS.md) for head-to-head Blood vs. Python `scikit-learn` measurements and [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) for `scikit-learn` BSD-3-Clause attribution.
