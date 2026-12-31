#!/usr/bin/env python3
"""Isolated Python benchmark worker reading identical shared datasets as Blood benchmarks."""

import argparse
import csv
import gc
import hashlib
import io
import json
import time
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut, StratifiedKFold
from sklearn.utils.extmath import _incremental_mean_and_var


def read_vm_hwm_kb() -> int:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def fnv_fold_assignment(n_splits: int, splits, n: int) -> int:
    fold_of = np.empty(n, dtype=np.uint64)
    for f, (_, te) in enumerate(splits):
        fold_of[te] = f
    h = 0xCBF29CE484222325
    mask = (1 << 64) - 1
    p = 0x100000001B3
    h = ((h ^ n_splits) * p) & mask
    for x in fold_of.tolist():
        h = ((h ^ x) * p) & mask
    return h


def fnv_full_split(splits) -> int:
    h = 0xCBF29CE484222325
    mask = (1 << 64) - 1
    p = 0x100000001B3
    h = ((h ^ len(splits)) * p) & mask
    for tr, te in splits:
        tr_list = tr.tolist()
        h = ((h ^ len(tr_list)) * p) & mask
        for idx in tr_list:
            h = ((h ^ int(idx)) * p) & mask
        te_list = te.tolist()
        h = ((h ^ len(te_list)) * p) & mask
        for idx in te_list:
            h = ((h ^ int(idx)) * p) & mask
    return h


def sum_weighted_f64(arr: np.ndarray) -> float:
    flat = np.asarray(arr, dtype=np.float64).ravel()
    weights = ((np.arange(len(flat), dtype=np.uint64) % 17) + 1).astype(np.float64) * 0.125
    return float(np.sum(flat * weights))


def sha256_f64_u64(arr: np.ndarray) -> int:
    """Streaming SHA-256 (first 8 LE bytes as u64) over 100% of elements (canonicalizing -0.0)."""
    flat = np.ascontiguousarray(arr, dtype="<f8").ravel()
    h = hashlib.sha256()
    chunk = 8192
    for start in range(0, len(flat), chunk):
        sl = flat[start : start + chunk]
        if np.any(sl == 0.0):
            sl = sl + 0.0
        h.update(memoryview(sl).cast("B"))
    return int.from_bytes(h.digest()[:8], "little")


def bench_trials(fn, warmups=3, runs=15):
    for _ in range(warmups):
        fn()
    trials = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        trials.append((time.perf_counter() - t0) * 1000.0)
    return trials


def run_core(data_dir: Path, warmups: int, runs: int):
    baseline_rss = read_vm_hwm_kb()
    t0 = time.perf_counter()
    X = np.fromfile(data_dir / "X_100kx40.f64", dtype="<f8").reshape(100_000, 40)
    idx = np.fromfile(data_dir / "take_idx_80k.u64", dtype="<u8").astype(np.intp)
    v_norm = np.fromfile(data_dir / "v_normal_100k.f64", dtype="<f8")
    v_ties = np.fromfile(data_dir / "v_ties_100k.f64", dtype="<f8")
    v_sorted = np.fromfile(data_dir / "v_sorted_100k.f64", dtype="<f8")
    v_rev = np.fromfile(data_dir / "v_reversed_100k.f64", dtype="<f8")
    csv_plain = (data_dir / "csv_plain_100kx10.csv").read_text(encoding="utf-8")
    csv_quoted = (data_dir / "csv_quoted_crlf_100kx10.csv").read_text(encoding="utf-8")
    setup_ms = (time.perf_counter() - t0) * 1000.0
    after_load_rss = read_vm_hwm_kb()

    def parse_quoted():
        reader = csv.reader(io.StringIO(csv_quoted))
        next(reader)
        return np.fromiter((float(cell.strip()) for row in reader for cell in row), dtype=np.float64, count=1_000_000).reshape(100_000, 10)

    def sklearn_cmv():
        z = np.zeros(40, dtype=np.float64)
        return _incremental_mean_and_var(X, z, z, z)

    # Verify each output across 100% of elements and immediately release it so verification
    # arrays never accumulate in RAM across subsequent workloads.
    verify_scalars = []
    verify_hashes = []

    mu, vr = np.mean(X, axis=0), np.var(X, axis=0, ddof=0)
    verify_scalars.append({"name": "cmv_mean_sum", "value": sum_weighted_f64(mu)})
    verify_scalars.append({"name": "cmv_var_sum", "value": sum_weighted_f64(vr)})
    del mu, vr

    sub = X[idx]
    take_h = sha256_f64_u64(sub)
    verify_hashes.append({"name": "take_rows_sha256", "hash": take_h})
    verify_hashes.append({"name": "take_rows_into_sha256", "hash": take_h})
    del sub

    tr = np.ascontiguousarray(X.T)
    verify_hashes.append({"name": "transpose_sha256", "hash": sha256_f64_u64(tr)})
    del tr

    for name, vec in [
        ("rank_normal_sha256", v_norm),
        ("rank_ties_sha256", v_ties),
        ("rank_sorted_sha256", v_sorted),
        ("rank_reversed_sha256", v_rev),
    ]:
        rk = rankdata(vec, method="average")
        verify_hashes.append({"name": name, "hash": sha256_f64_u64(rk)})
        del rk

    cp = np.loadtxt(io.StringIO(csv_plain), delimiter=",", skiprows=1)
    verify_hashes.append({"name": "csv_plain_sha256", "hash": sha256_f64_u64(cp)})
    del cp

    cq = parse_quoted()
    verify_hashes.append({"name": "csv_quoted_sha256", "hash": sha256_f64_u64(cq)})
    del cq
    gc.collect()

    workloads = [
        {"name": "col_means_and_vars_100kx40", "trials_ms": bench_trials(lambda: (np.mean(X, axis=0), np.var(X, axis=0, ddof=0)), warmups, runs)},
        {"name": "col_means_and_vars_sklearn_incr_100kx40", "trials_ms": bench_trials(sklearn_cmv, warmups, runs)},
        {"name": "take_rows_80kx40", "trials_ms": bench_trials(lambda: X[idx], warmups, runs)},
        {"name": "transpose_100kx40", "trials_ms": bench_trials(lambda: np.ascontiguousarray(X.T), warmups, runs)},
        {"name": "rankdata_normal_100k", "trials_ms": bench_trials(lambda: rankdata(v_norm, method="average"), warmups, runs)},
        {"name": "rankdata_heavy_ties_100k", "trials_ms": bench_trials(lambda: rankdata(v_ties, method="average"), warmups, runs)},
        {"name": "rankdata_sorted_100k", "trials_ms": bench_trials(lambda: rankdata(v_sorted, method="average"), warmups, runs)},
        {"name": "rankdata_reversed_100k", "trials_ms": bench_trials(lambda: rankdata(v_rev, method="average"), warmups, runs)},
        {"name": "parse_csv_plain_100kx10", "trials_ms": bench_trials(lambda: np.loadtxt(io.StringIO(csv_plain), delimiter=",", skiprows=1), 1, 5)},
        {"name": "parse_csv_quoted_crlf_100kx10", "trials_ms": bench_trials(parse_quoted, 1, 5)},
    ]

    return {
        "suite": "core",
        "warmups": warmups,
        "runs": runs,
        "setup_ms": setup_ms,
        "baseline_rss_kb": baseline_rss,
        "after_load_rss_kb": after_load_rss,
        "peak_rss_kb": read_vm_hwm_kb(),
        "verify_scalars": verify_scalars,
        "verify_hashes": verify_hashes,
        "workloads": workloads,
    }


def run_metrics(data_dir: Path, warmups: int, runs: int):
    baseline_rss = read_vm_hwm_kb()
    t0 = time.perf_counter()
    y_reg_t = np.fromfile(data_dir / "y_reg_true_100k.f64", dtype="<f8")
    y_reg_p = np.fromfile(data_dir / "y_reg_pred_100k.f64", dtype="<f8")
    y_bin = np.fromfile(data_dir / "y_bin_100k.i64", dtype="<i8")
    s_bin = np.fromfile(data_dir / "s_bin_100k.f64", dtype="<f8")
    y_imb = np.fromfile(data_dir / "y_imb_100k.i64", dtype="<i8")
    s_ties = np.fromfile(data_dir / "s_ties_100k.f64", dtype="<f8")
    sw = np.fromfile(data_dir / "sw_100k.f64", dtype="<f8")
    y_mc = np.fromfile(data_dir / "y_mc_20k.i64", dtype="<i8")
    s_mc = np.fromfile(data_dir / "s_mc_20kx5.f64", dtype="<f8").reshape(20_000, 5)
    x_corr = np.fromfile(data_dir / "x_corr_100k.f64", dtype="<f8")
    y_corr = np.fromfile(data_dir / "y_corr_100k.f64", dtype="<f8")
    x_ties = np.fromfile(data_dir / "x_ties_100k.f64", dtype="<f8")
    y_ties = np.fromfile(data_dir / "y_ties_100k.f64", dtype="<f8")
    x_1e100 = np.fromfile(data_dir / "x_1e100_100k.f64", dtype="<f8")
    y_1e100 = np.fromfile(data_dir / "y_1e100_100k.f64", dtype="<f8")
    setup_ms = (time.perf_counter() - t0) * 1000.0
    after_load_rss = read_vm_hwm_kb()

    verify_scalars = [
        {"name": "r2_normal", "value": float(r2_score(y_reg_t, y_reg_p))},
        {"name": "r2_weighted", "value": float(r2_score(y_reg_t, y_reg_p, sample_weight=sw))},
        {"name": "roc_normal", "value": float(roc_auc_score(y_bin, s_bin))},
        {"name": "roc_heavy_ties", "value": float(roc_auc_score(y_imb, s_ties))},
        {"name": "roc_weighted", "value": float(roc_auc_score(y_bin, s_bin, sample_weight=sw))},
        {"name": "roc_mc_ovr", "value": float(roc_auc_score(y_mc, s_mc, multi_class="ovr", average="macro"))},
        {"name": "pearson_normal", "value": float(pearsonr(x_corr, y_corr).statistic)},
        {"name": "pearson_1e100", "value": float(pearsonr(x_1e100, y_1e100).statistic)},
        {"name": "spearman_normal", "value": float(spearmanr(x_corr, y_corr).statistic)},
        {"name": "spearman_ties", "value": float(spearmanr(x_ties, y_ties).statistic)},
    ]

    workloads = [
        {"name": "r2_score_100k", "trials_ms": bench_trials(lambda: r2_score(y_reg_t, y_reg_p), warmups, runs)},
        {"name": "r2_score_weighted_100k", "trials_ms": bench_trials(lambda: r2_score(y_reg_t, y_reg_p, sample_weight=sw), warmups, runs)},
        {"name": "roc_auc_normal_100k", "trials_ms": bench_trials(lambda: roc_auc_score(y_bin, s_bin), warmups, runs)},
        {"name": "roc_auc_heavy_ties_100k", "trials_ms": bench_trials(lambda: roc_auc_score(y_imb, s_ties), warmups, runs)},
        {"name": "roc_auc_weighted_100k", "trials_ms": bench_trials(lambda: roc_auc_score(y_bin, s_bin, sample_weight=sw), warmups, runs)},
        {"name": "roc_auc_multiclass_ovr_20kx5", "trials_ms": bench_trials(lambda: roc_auc_score(y_mc, s_mc, multi_class="ovr", average="macro"), warmups, runs)},
        {"name": "pearsonr_normal_100k", "trials_ms": bench_trials(lambda: pearsonr(x_corr, y_corr).statistic, warmups, runs)},
        {"name": "pearsonr_extreme_1e100_100k", "trials_ms": bench_trials(lambda: pearsonr(x_1e100, y_1e100).statistic, warmups, runs)},
        {"name": "spearmanr_normal_100k", "trials_ms": bench_trials(lambda: spearmanr(x_corr, y_corr).statistic, warmups, runs)},
        {"name": "spearmanr_heavy_ties_100k", "trials_ms": bench_trials(lambda: spearmanr(x_ties, y_ties).statistic, warmups, runs)},
    ]

    return {
        "suite": "metrics",
        "warmups": warmups,
        "runs": runs,
        "setup_ms": setup_ms,
        "baseline_rss_kb": baseline_rss,
        "after_load_rss_kb": after_load_rss,
        "peak_rss_kb": read_vm_hwm_kb(),
        "verify_scalars": verify_scalars,
        "verify_hashes": [],
        "workloads": workloads,
    }


def run_split(data_dir: Path, warmups: int, runs: int):
    baseline_rss = read_vm_hwm_kb()
    t0 = time.perf_counter()
    n = 100_000
    X_dummy = np.empty((n, 1), dtype=np.float64)
    y_strat = np.fromfile(data_dir / "y_strat_100k.i64", dtype="<i8")
    g_bal = np.fromfile(data_dir / "g_bal_500_100k.i64", dtype="<i8")
    g_zipf = np.fromfile(data_dir / "g_zipf_500_100k.i64", dtype="<i8")
    g_logo = np.fromfile(data_dir / "g_logo_20_100k.i64", dtype="<i8")
    setup_ms = (time.perf_counter() - t0) * 1000.0
    after_load_rss = read_vm_hwm_kb()

    g_bal_splits = list(GroupKFold(5).split(X_dummy, groups=g_bal))
    verify_hashes = [
        {"name": "kfold5_hash", "hash": fnv_fold_assignment(5, list(KFold(5).split(X_dummy)), n)},
        {"name": "stratified5_hash", "hash": fnv_fold_assignment(5, list(StratifiedKFold(5).split(X_dummy, y_strat)), n)},
        {"name": "group5_bal_hash", "hash": fnv_fold_assignment(5, g_bal_splits, n)},
        {"name": "group5_bal_full_split_hash", "hash": fnv_full_split(g_bal_splits)},
        {"name": "group5_zipf_hash", "hash": fnv_fold_assignment(5, list(GroupKFold(5).split(X_dummy, groups=g_zipf)), n)},
        {"name": "logo20_hash", "hash": fnv_fold_assignment(20, list(LeaveOneGroupOut().split(X_dummy, groups=g_logo)), n)},
    ]
    del g_bal_splits

    workloads = [
        {"name": "kfold5_split_100k", "trials_ms": bench_trials(lambda: list(KFold(5).split(X_dummy)), warmups, runs)},
        {"name": "stratified5_split_100k", "trials_ms": bench_trials(lambda: list(StratifiedKFold(5).split(X_dummy, y_strat)), warmups, runs)},
        {"name": "group5_bal_split_100k", "trials_ms": bench_trials(lambda: list(GroupKFold(5).split(X_dummy, groups=g_bal)), warmups, runs)},
        {"name": "group5_zipf_split_100k", "trials_ms": bench_trials(lambda: list(GroupKFold(5).split(X_dummy, groups=g_zipf)), warmups, runs)},
        {"name": "logo20_split_100k", "trials_ms": bench_trials(lambda: list(LeaveOneGroupOut().split(X_dummy, groups=g_logo)), warmups, runs)},
    ]

    return {
        "suite": "split",
        "warmups": warmups,
        "runs": runs,
        "setup_ms": setup_ms,
        "baseline_rss_kb": baseline_rss,
        "after_load_rss_kb": after_load_rss,
        "peak_rss_kb": read_vm_hwm_kb(),
        "verify_scalars": [],
        "verify_hashes": verify_hashes,
        "workloads": workloads,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["core", "metrics", "split"], required=True)
    ap.add_argument("--warmups", type=int, default=3)
    ap.add_argument("--runs", type=int, default=15)
    args = ap.parse_args()

    data_dir = Path(__file__).resolve().parent / "tmp" / "data"
    if args.suite == "core":
        rep = run_core(data_dir, args.warmups, args.runs)
    elif args.suite == "metrics":
        rep = run_metrics(data_dir, args.warmups, args.runs)
    else:
        rep = run_split(data_dir, args.warmups, args.runs)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
