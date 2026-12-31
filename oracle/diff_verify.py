#!/usr/bin/env python3
"""Randomized differential verifier: 1,000+ cases comparing blearn (--release) vs live sklearn/NumPy/SciPy."""

import json
import math
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut, StratifiedKFold


def close(a, b, atol=1e-12, rtol=1e-10):
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= atol + rtol * abs(b)


def close_scale_aware(a, b, rtol=1e-10, zero_atol=1e-12):
    """Strict scale-aware comparator: rejects NaN/Inf and uses pure relative tolerance when b != 0."""
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    if b == 0.0:
        return abs(a) <= zero_atol
    return abs(a - b) <= rtol * abs(b)


class CheckFailed(Exception):
    """A result is missing, has the wrong length, or differs from the reference."""


def check(ok, msg):
    """Like `assert`, but still runs under `python -O` / `PYTHONOPTIMIZE`."""
    if not ok:
        raise CheckFailed(msg)


def paired(got, want, name):
    """Pair results with references, failing on a length mismatch (plain `zip` stops at the shorter one)."""
    check(len(got) == len(want), f"{name}: got {len(got)} values, expected {len(want)}")
    return zip(got, want)


def main():
    root = Path(__file__).resolve().parent.parent
    tmp = root / "bench" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261228)

    stats_cases = []
    reg_cases = []
    multi_reg_cases = []
    roc_cases = []
    multi_roc_cases = []
    corr_cases = []
    split_cases = []

    # 1. 200 randomized stats cases (normal, heavy ties, shifted, extreme scales)
    for i in range(200):
        n = int(rng.integers(2, 120))
        mode = i % 5
        if mode == 0:
            x = rng.normal(0.0, 10.0, size=n)
        elif mode == 1:
            x = rng.choice([-5.0, -1.0, 0.0, 1.0, 5.0], size=n)
        elif mode == 2:
            x = 1e7 + rng.normal(0.0, 1.0, size=n)
        elif mode == 3:
            x = rng.normal(0.0, 1.0, size=n) * 1e-80
        else:
            x = rng.normal(0.0, 1.0, size=n) * 1e80
        ddof = int(rng.integers(0, 2))
        qs = [0.0, 0.17, 0.5, 0.83, 1.0]
        stats_cases.append({"x": x.tolist(), "ddof": ddof, "qs": qs})

    # 2. 200 regression cases (unweighted + weighted with zeros + constant y_true)
    for i in range(200):
        n = int(rng.integers(2, 120))
        if i % 15 == 0:
            yt = np.full(n, float(rng.integers(-5, 6)))
            yp = yt.copy() if (i % 30 == 0) else yt + rng.normal(0.0, 0.5, size=n)
        else:
            yt = rng.normal(loc=rng.uniform(-50, 50), scale=rng.uniform(0.1, 20.0), size=n)
            yp = yt + rng.normal(0.0, rng.uniform(0.0, 10.0), size=n)
        sw = None
        if i % 2 == 1:
            sw = rng.uniform(0.0, 5.0, size=n)
            if i % 6 == 1 and n >= 4:
                sw[rng.choice(n, size=n // 3, replace=False)] = 0.0
            if sw.sum() == 0.0:
                sw[0] = 1.0
        reg_cases.append({"y_true": yt.tolist(), "y_pred": yp.tolist(), "sample_weight": None if sw is None else sw.tolist()})

    # 3. 100 multioutput regression cases
    for i in range(100):
        n = int(rng.integers(3, 60))
        c = int(rng.integers(2, 6))
        yt = rng.normal(size=(n, c))
        if i % 10 == 0:
            yt[:, 0] = 3.0  # constant column mixed with non-constant
        yp = yt + rng.normal(0.0, 0.4, size=(n, c))
        sw = None if i % 2 == 0 else rng.uniform(0.1, 3.0, size=n)
        multi_reg_cases.append(
            {
                "rows": n,
                "cols": c,
                "y_true": yt.ravel().tolist(),
                "y_pred": yp.ravel().tolist(),
                "sample_weight": None if sw is None else sw.tolist(),
            }
        )

    # 4. 200 binary ROC AUC cases (arbitrary signed/unsigned labels, ties, weights, max_fpr)
    for i in range(200):
        n = int(rng.integers(4, 150))
        lo = int(rng.integers(-100, 50))
        hi = lo + int(rng.integers(1, 100))
        yt = rng.choice([lo, hi], size=n)
        yt[0], yt[1] = lo, hi
        if i % 3 == 0:
            ys = np.round(rng.uniform(-2.0, 2.0, size=n), 1)  # heavy ties
        else:
            ys = rng.normal(size=n)
        sw = None
        if i % 2 == 1:
            sw = rng.uniform(0.1, 4.0, size=n)
            if i % 20 == 1:
                sw = sw * 1e200  # extreme large weights (must match sklearn without NaN)
            elif i % 20 == 3:
                sw = sw * 1e-200  # extreme small weights (must match sklearn without NaN)
            elif i % 20 == 5:
                sw = np.where(yt == hi, sw * 1e200, sw * 1e-200)  # mixed-scale weights
            if n >= 6:
                sw[2] = 0.0  # keep indices 0,1 positive-weighted so both classes survive
        max_fpr = None if i % 3 != 0 else float(rng.choice([0.1, 0.25, 0.5, 0.8, 1.0]))
        roc_cases.append(
            {
                "y_true": yt.tolist(),
                "y_score": ys.tolist(),
                "sample_weight": None if sw is None else sw.tolist(),
                "max_fpr": max_fpr,
            }
        )

    # 5. 80 multiclass ROC AUC cases (3 to 5 signed classes, ovr + ovo, weighted & unweighted)
    for i in range(80):
        k = int(rng.integers(3, 6))
        n = int(rng.integers(k * 4, 80))
        cls_vals = np.sort(rng.choice(np.arange(-30, 30), size=k, replace=False))
        yt = np.concatenate([cls_vals, rng.choice(cls_vals, size=n - k)])
        rng.shuffle(yt)
        logits = rng.normal(size=(n, k))
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        sw = None if i % 2 == 0 else rng.uniform(0.1, 3.0, size=n)
        multi_roc_cases.append(
            {
                "rows": n,
                "cols": k,
                "y_true": yt.tolist(),
                "y_score": probs.ravel().tolist(),
                "sample_weight": None if sw is None else sw.tolist(),
            }
        )

    # 6. 150 correlation cases (normal, ties, extreme scales 1e100 / 1e-100 / 1e200 / 1e-200)
    scales = [1.0, 1e50, 1e-50, 1e100, 1e-100, 1e200, 1e-200]
    for i in range(150):
        n = int(rng.integers(3, 120))
        sc_x = scales[i % len(scales)]
        sc_y = scales[(i // len(scales)) % len(scales)]
        if i % 4 == 0:
            x = rng.choice([-2.0, -1.0, 0.0, 1.0, 2.0], size=n) * sc_x
            y = rng.choice([-2.0, -1.0, 0.0, 1.0, 2.0], size=n) * sc_y
        else:
            x = rng.normal(size=n) * sc_x
            y = (0.5 * (x / sc_x) + rng.normal(size=n)) * sc_y
        if np.ptp(x) == 0.0:
            x[0] += sc_x
        if np.ptp(y) == 0.0:
            y[0] += sc_y
        corr_cases.append({"x": x.tolist(), "y": y.tolist()})

    # 7. 150 splitter cases (KFold, StratifiedKFold, GroupKFold, LeaveOneGroupOut with signed IDs)
    for i in range(150):
        kind = ["kfold", "stratified", "group", "logo"][i % 4]
        n = int(rng.integers(10, 120))
        if kind == "kfold":
            n_splits = int(rng.integers(2, min(10, n) + 1))
            split_cases.append({"kind": kind, "n_samples": n, "n_splits": n_splits, "labels": []})
        elif kind == "stratified":
            k = int(rng.integers(2, 6))
            n_splits = int(rng.integers(2, 7))
            cls = rng.choice(np.arange(-20, 20), size=k, replace=False)
            y = np.concatenate([np.repeat(cls[0], n_splits), rng.choice(cls, size=n - n_splits)])
            rng.shuffle(y)
            split_cases.append({"kind": kind, "n_samples": n, "n_splits": n_splits, "labels": y.tolist()})
        elif kind == "group":
            g_cnt = int(rng.integers(3, 18))
            n_splits = int(rng.integers(2, min(8, g_cnt) + 1))
            g_ids = rng.choice(np.arange(-50, 50), size=g_cnt, replace=False)
            groups = np.concatenate([g_ids, rng.choice(g_ids, size=max(0, n - g_cnt))])
            rng.shuffle(groups)
            split_cases.append({"kind": kind, "n_samples": len(groups), "n_splits": n_splits, "labels": groups.tolist()})
        else:
            g_cnt = int(rng.integers(2, 12))
            g_ids = rng.choice(np.arange(-50, 50), size=g_cnt, replace=False)
            groups = np.concatenate([g_ids, rng.choice(g_ids, size=max(0, n - g_cnt))])
            rng.shuffle(groups)
            split_cases.append({"kind": kind, "n_samples": len(groups), "n_splits": g_cnt, "labels": groups.tolist()})

    total_cases = (
        len(stats_cases) + len(reg_cases) + len(multi_reg_cases)
        + len(roc_cases) + len(multi_roc_cases) + len(corr_cases) + len(split_cases)
    )
    cases = {
        "stats_cases": stats_cases,
        "reg_cases": reg_cases,
        "multi_reg_cases": multi_reg_cases,
        "roc_cases": roc_cases,
        "multi_roc_cases": multi_roc_cases,
        "corr_cases": corr_cases,
        "split_cases": split_cases,
    }
    (tmp / "diff_cases.json").write_text(json.dumps(cases), encoding="utf-8")

    subprocess.run(
        ["blood", "build", "bench.diff.main", "--release", "-o", str(tmp / "diff_runner")],
        cwd=root,
        check=True,
    )
    results_path = tmp / "diff_results.json"
    results_path.unlink(missing_ok=True)  # never compare against a previous run's results
    subprocess.run([str(tmp / "diff_runner")], cwd=root, check=True)
    check(results_path.exists(), "diff_runner exited successfully but wrote no diff_results.json")
    res = json.loads(results_path.read_text(encoding="utf-8"))

    # Every group must have one result per case before any values are compared.
    want_groups = {name.replace("_cases", "_out"): len(group) for name, group in cases.items()}
    check(set(res) == set(want_groups), f"result groups: got {sorted(res)}, expected {sorted(want_groups)}")
    for name, want_len in want_groups.items():
        check(len(res[name]) == want_len, f"{name}: got {len(res[name])} results, expected {want_len}")
    checked = 0

    # Verify all 1,080 cases against live Python NumPy / SciPy / scikit-learn with scale-aware checks
    for i, (sc, got) in enumerate(zip(stats_cases, res["stats_out"])):
        x = np.array(sc["x"], dtype=np.float64)
        ddof = sc["ddof"]
        want_mean = float(np.mean(x))
        want_var = float(np.var(x, ddof=ddof))
        want_std = float(np.std(x, ddof=ddof))
        x_scale = float(np.max(np.abs(x))) if len(x) else 1.0
        # Mean can suffer small cancellation around 0 relative to x_scale; var/std use strict relative error!
        check(close(got["mean"], want_mean, atol=1e-12 * max(x_scale, 1e-300), rtol=1e-11), f"stats[{i}] mean")
        check(close_scale_aware(got["var"], want_var, rtol=1e-9, zero_atol=1e-12 * x_scale * x_scale), f"stats[{i}] var: {got['var']} vs {want_var}")
        check(close_scale_aware(got["std"], want_std, rtol=1e-9, zero_atol=1e-12 * x_scale), f"stats[{i}] std: {got['std']} vs {want_std}")
        want_qs = np.quantile(x, sc["qs"], method="linear")
        for j, (gq, wq) in enumerate(paired(got["qs"], want_qs, f"stats[{i}] qs")):
            check(close_scale_aware(gq, float(wq), rtol=1e-11, zero_atol=1e-12 * x_scale), f"stats[{i}] q[{j}]")
        check(got["argsort"] == np.argsort(x, kind="stable").tolist(), f"stats[{i}] argsort")
        want_rk = rankdata(x, method="average")
        for j, (gr, wr) in enumerate(paired(got["ranks"], want_rk, f"stats[{i}] ranks")):
            check(close_scale_aware(gr, float(wr), rtol=1e-12), f"stats[{i}] rank[{j}]")
        checked += 1

    for i, (rc, got) in enumerate(zip(reg_cases, res["reg_out"])):
        yt = np.array(rc["y_true"], dtype=np.float64)
        yp = np.array(rc["y_pred"], dtype=np.float64)
        sw = None if rc["sample_weight"] is None else np.array(rc["sample_weight"], dtype=np.float64)
        check(close(got["r2"], float(r2_score(yt, yp, sample_weight=sw)), atol=1e-10, rtol=1e-10), f"reg[{i}] r2")
        check(close_scale_aware(got["mse"], float(mean_squared_error(yt, yp, sample_weight=sw)), rtol=1e-10), f"reg[{i}] mse")
        check(close_scale_aware(got["mae"], float(mean_absolute_error(yt, yp, sample_weight=sw)), rtol=1e-10), f"reg[{i}] mae")
        checked += 1

    for i, (mc, got) in enumerate(zip(multi_reg_cases, res["multi_reg_out"])):
        yt = np.array(mc["y_true"], dtype=np.float64).reshape(mc["rows"], mc["cols"])
        yp = np.array(mc["y_pred"], dtype=np.float64).reshape(mc["rows"], mc["cols"])
        sw = None if mc["sample_weight"] is None else np.array(mc["sample_weight"], dtype=np.float64)
        want_raw = r2_score(yt, yp, sample_weight=sw, multioutput="raw_values")
        for j, (gr, wr) in enumerate(paired(got["r2_raw"], want_raw, f"multi_reg[{i}] r2_raw")):
            check(close(gr, float(wr), atol=1e-10, rtol=1e-10), f"multi_reg[{i}] r2_raw[{j}]")
        check(close(got["r2_uniform"], float(r2_score(yt, yp, sample_weight=sw, multioutput="uniform_average")), atol=1e-10, rtol=1e-10), f"multi_reg[{i}] r2_uniform")
        check(close(got["r2_var_weighted"], float(r2_score(yt, yp, sample_weight=sw, multioutput="variance_weighted")), atol=1e-10, rtol=1e-10), f"multi_reg[{i}] r2_var_weighted")
        check(close_scale_aware(got["mse_uniform"], float(mean_squared_error(yt, yp, sample_weight=sw)), rtol=1e-10), f"multi_reg[{i}] mse_uniform")
        check(close_scale_aware(got["mae_uniform"], float(mean_absolute_error(yt, yp, sample_weight=sw)), rtol=1e-10), f"multi_reg[{i}] mae_uniform")
        checked += 1

    for i, (oc, got) in enumerate(zip(roc_cases, res["roc_out"])):
        yt = np.array(oc["y_true"], dtype=np.int64)
        ys = np.array(oc["y_score"], dtype=np.float64)
        sw = None if oc["sample_weight"] is None else np.array(oc["sample_weight"], dtype=np.float64)
        check(close(got["auc"], float(roc_auc_score(yt, ys, sample_weight=sw)), atol=1e-12, rtol=1e-12), f"roc[{i}] auc")
        if oc["max_fpr"] is not None:
            want_p = float(roc_auc_score(yt, ys, sample_weight=sw, max_fpr=oc["max_fpr"]))
            check(close(got["partial_auc"], want_p, atol=1e-10, rtol=1e-10), f"roc[{i}] partial")
        checked += 1

    for i, (mc, got) in enumerate(zip(multi_roc_cases, res["multi_roc_out"])):
        yt = np.array(mc["y_true"], dtype=np.int64)
        ys = np.array(mc["y_score"], dtype=np.float64).reshape(mc["rows"], mc["cols"])
        sw = None if mc["sample_weight"] is None else np.array(mc["sample_weight"], dtype=np.float64)
        check(close(got["ovr_macro"], float(roc_auc_score(yt, ys, multi_class="ovr", average="macro", sample_weight=sw)), atol=1e-11, rtol=1e-11), f"multi_roc[{i}] ovr_macro")
        check(close(got["ovr_weighted"], float(roc_auc_score(yt, ys, multi_class="ovr", average="weighted", sample_weight=sw)), atol=1e-11, rtol=1e-11), f"multi_roc[{i}] ovr_weighted")
        check(close(got["ovr_micro"], float(roc_auc_score(yt, ys, multi_class="ovr", average="micro", sample_weight=sw)), atol=1e-11, rtol=1e-11), f"multi_roc[{i}] ovr_micro")
        if sw is None:
            check(close(got["ovo_macro"], float(roc_auc_score(yt, ys, multi_class="ovo", average="macro")), atol=1e-11, rtol=1e-11), f"multi_roc[{i}] ovo_macro")
            check(close(got["ovo_weighted"], float(roc_auc_score(yt, ys, multi_class="ovo", average="weighted")), atol=1e-11, rtol=1e-11), f"multi_roc[{i}] ovo_weighted")
        checked += 1

    for i, (cc, got) in enumerate(zip(corr_cases, res["corr_out"])):
        x = np.array(cc["x"], dtype=np.float64)
        y = np.array(cc["y"], dtype=np.float64)
        check(close(got["pearson"], float(pearsonr(x, y).statistic), atol=1e-11, rtol=1e-11), f"corr[{i}] pearson")
        check(close(got["spearman"], float(spearmanr(x, y).statistic), atol=1e-11, rtol=1e-11), f"corr[{i}] spearman")
        checked += 1

    for i, (sp, got) in enumerate(zip(split_cases, res["split_out"])):
        n = sp["n_samples"]
        X_dummy = np.zeros(n)
        lbl = np.array(sp["labels"], dtype=np.int64)
        if sp["kind"] == "kfold":
            splits = list(KFold(n_splits=sp["n_splits"], shuffle=False).split(X_dummy))
        elif sp["kind"] == "stratified":
            splits = list(StratifiedKFold(n_splits=sp["n_splits"], shuffle=False).split(X_dummy, lbl))
        elif sp["kind"] == "group":
            splits = list(GroupKFold(n_splits=sp["n_splits"], shuffle=False).split(X_dummy, groups=lbl))
        else:
            splits = list(LeaveOneGroupOut().split(X_dummy, groups=lbl))
        want_fold_of = np.empty(n, dtype=np.int64)
        for f, (_, te) in enumerate(splits):
            want_fold_of[te] = f
        check(got["fold_of"] == want_fold_of.tolist(), f"split[{i}] ({sp['kind']}) mismatch")
        checked += 1

    check(checked == total_cases, f"checked {checked} cases, expected {total_cases}")
    print(f"PASS: all {checked} randomized differential cases matched sklearn/NumPy/SciPy!")


if __name__ == "__main__":
    try:
        main()
    except CheckFailed as e:
        sys.exit(f"FAIL: {e}")
