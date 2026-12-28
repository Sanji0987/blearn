# `blearn`

**One Blood implementation. Native performance. Browser accessibility. Interactive experimentation. Reproducible results.**

`blearn` is a pure-CPU, zero-`unsafe`, `scikit-learn`-compatible machine learning library written in the [Blood](https://github.com/anomalyco/blood) programming language (`v0.0.25`), compiling the **exact same Blood implementations** to both high-performance **native binaries** and freestanding **WebAssembly (`wasm32-unknown-unknown`)** for interactive, local-first, offline browser ML workflows.

## Architecture Principles

- **`scikit-learn`-level fidelity first (no silent narrowing):** Target real, general `scikit-learn` semantics, edge cases, and representative/adversarial workloads. Any feature that cannot be matched cleanly — or intentional mathematical improvements (such as Chan-Golub-LeVeque corrected `r2_score` on catastrophic-cancellation inputs) — is documented explicitly rather than silently narrowed.
- **One Blood implementation across Native & WASM:** All numerical computation, data processing, statistics, preprocessing, training, inference, evaluation, and visualization coordinates are written in Blood (`caps: []` on the core library). JavaScript/TypeScript is kept strictly to browser UI, Web Worker orchestration, and rendering.
- **Type-safe `Options` / fitted `Model` split & typed failures:** Calling `transform()` or `predict()` on an unfitted estimator is a compile-time error; invalid inputs, shape mismatches, `NaN`/`Inf`, and CSV syntax errors return structured `fails { Error }` values rather than trapping.
- **Zero `unsafe` & portable parallelism:** Uses Blood's `std.simd`, `std.tasks.Tasks` (`PoolTasks` natively, `Tasks.Deterministic` on VM, single-threaded inline / Web Worker pools in browsers), and first-party Blood packages (`blas`, `csv`, `verify`).
- **Four-gate continuous verification:** Every module passes Gate 1 (fixtures, ≥128-seed `std.Tape` property tests, live randomized differential oracle against pinned `scikit-learn`/`NumPy`/`SciPy`), Gate 2 (shared-dataset native benchmarks with pre-timing equivalence & RSS breakdown), Gate 3 (freestanding WASM parity, size & leak checks), and Gate 4 (interactive browser demo from Phase 1.5 onward).

## Documentation

- [**Revised Roadmap (`docs/ROADMAP.md`)**](docs/ROADMAP.md) — Phased plan from Phase 1 remediation through Phase 1.5 WASM foundation, Phase 2–4b estimators + demos, and Phase 5 browser experimentation workspace.
- [**WASM Technical Feasibility Report (`docs/WASM_FEASIBILITY.md`)**](docs/WASM_FEASIBILITY.md) — 12-point empirical assessment of Blood `v0.0.25` WASM maturity, binary sizes, `simd128` `fma` lowering, memory management, Web Workers, serialization, and honest browser limits.
- [**Reproducible Benchmarks (`BENCHMARKS.md`)**](BENCHMARKS.md) — Shared-dataset Blood vs. pinned `scikit-learn`/NumPy/SciPy timings, RSS breakdowns, and WASM probe results.
- [**Third-Party Notices (`THIRD-PARTY-NOTICES.md`)**](THIRD-PARTY-NOTICES.md) — `scikit-learn` BSD-3-Clause attribution.

## Verification & Benchmarking Commands

```bash
# Typecheck and lint (must report 0 findings)
blood check
blood lint

# Run all native --release tests (fixtures + regressions)
blood test --release --skip-tag prop

# Run VM property tests (128 seeds per suite = 1,024 randomized cases)
blood test --tag prop --seeds 0:128

# Run live randomized differential verifier (1,080 cases vs pinned sklearn/NumPy/SciPy)
.venv/bin/python oracle/diff_verify.py

# Run full shared-dataset Blood vs. Python benchmark suite (with pre-timing equivalence gate)
.venv/bin/python bench/run_all.py

# Build & verify freestanding WASM feasibility probe (0 imports, bit-for-bit native parity, leak test)
blood build blearn.wasm_probe.root --target wasm32-unknown-unknown --emit cdylib --opt 3 -o bench/tmp/blearn_probe_o3.wasm
node bench/wasm_probe/verify_wasm.mjs bench/tmp/blearn_probe_o3.wasm
```

## Current Status

- [x] **Phase 0a & Phase 1 (Remediated — Pending Approval):** Core `Matrix`/`MatView` (`take_rows`, `take_rows_into`, `transpose`), overflow/underflow-safe stats & ranking, RFC 4180 strict + permissive CSV loader, full `r2_score`/`MSE`/`MAE`/`roc_curve`/`roc_auc_score` (weighted, multioutput, partial `max_fpr`, multiclass `ovr`/`ovo`)/`pearsonr`/`spearmanr`, CV splitters (`KFold`, `StratifiedKFold`, `GroupKFold`, `LeaveOneGroupOut`), 1,080-case differential verifier, shared-dataset benchmark suite, and empirical WASM feasibility probe.
- [ ] **Phase 1.5:** Reusable `wasm/` bridge + Web Worker host + Blood-side visualization primitives + first interactive Phase 1 browser demos.
- [ ] **Phase 2 – Phase 4b:** Preprocessing & `Pipeline`, pure-Blood `linalg`/`_loss`/L-BFGS, Linear Models, CART/RandomForest, `HistGradientBoostingRegressor` (each with WASM parity + interactive demo).
- [ ] **Phase 5:** Modular static browser ML experimentation workspace & reproducible report exporter.
