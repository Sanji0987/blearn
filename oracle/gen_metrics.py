#!/usr/bin/env python3
"""Generate ground-truth JSON fixtures for blearn.metrics using scikit-learn and SciPy."""

import json
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    roc_curve,
)


def to_f64(arr):
    return [float(x) for x in np.asarray(arr, dtype=np.float64).ravel()]


def to_i64(arr):
    return [int(x) for x in np.asarray(arr, dtype=np.int64).ravel()]


def main():
    rng = np.random.default_rng(42)
    root = Path(__file__).resolve().parent.parent
    out_path = root / "fixtures" / "metrics.json"

    # 1. Regression 1D cases (unweighted + weighted with zero weights)
    y_reg = rng.normal(loc=50.0, scale=12.0, size=200)
    y_reg_pred = y_reg + rng.normal(loc=0.0, scale=2.5, size=200)
    sw_200 = rng.uniform(0.1, 5.0, size=200)
    sw_200[::17] = 0.0
    reg_raw = [
        ("sklearn_doc", [3.0, -0.5, 2.0, 7.0], [2.5, 0.0, 2.0, 8.0], None),
        ("perfect", [1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0], None),
        ("mean_pred", [1.0, 2.0, 3.0], [2.0, 2.0, 2.0], None),
        ("negative_r2", [1.0, 2.0, 3.0], [3.0, 2.0, 1.0], None),
        ("constant_perfect", [-2.0, -2.0, -2.0], [-2.0, -2.0, -2.0], None),
        ("constant_imperfect", [-2.0, -2.0, -2.0], [-2.0, -2.0, -2.0 + 1e-8], None),
        ("huge_offset", [1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0], [1e9 + 1.1, 1e9 + 1.9, 1e9 + 3.2, 1e9 + 3.8], None),
        ("weighted_with_zeros", [1.0, 2.0, 3.0, 100.0, 4.0], [1.1, 1.9, 3.1, -50.0, 3.8], [1.0, 2.0, 1.5, 0.0, 0.5]),
        ("medium_200", y_reg, y_reg_pred, None),
        ("medium_200_weighted", y_reg, y_reg_pred, sw_200),
    ]
    r2_cases = [
        {
            "name": name,
            "y_true": to_f64(yt),
            "y_pred": to_f64(yp),
            "sample_weight": None if sw is None else to_f64(sw),
            "r2": float(r2_score(yt, yp, sample_weight=sw)),
            "mse": float(mean_squared_error(yt, yp, sample_weight=sw)),
            "mae": float(mean_absolute_error(yt, yp, sample_weight=sw)),
        }
        for name, yt, yp, sw in reg_raw
    ]

    # 2. Multi-output regression cases
    Y_t1 = np.array([[0.5, 1.0], [-1.0, 1.0], [7.0, -6.0]], dtype=np.float64)
    Y_p1 = np.array([[0.0, 2.0], [-1.0, 2.0], [8.0, -5.0]], dtype=np.float64)
    Y_t2 = np.array([[1.0, 2.0, 10.0], [2.0, 2.0, 20.0], [3.0, 2.0, 30.0], [4.0, 2.0, 25.0]], dtype=np.float64)
    Y_p2 = np.array([[1.2, 2.0, 11.0], [1.8, 3.0, 19.0], [3.1, 2.0, 29.0], [3.9, 2.0, 26.0]], dtype=np.float64)
    Y_const_t = np.array([[2.0, 5.0], [2.0, 5.0], [2.0, 5.0]], dtype=np.float64)
    Y_const_p = np.array([[2.0, 5.0], [2.0, 6.0], [2.0, 5.0]], dtype=np.float64)
    Y_rand_t = rng.normal(size=(80, 5))
    Y_rand_p = Y_rand_t + rng.normal(0.0, 0.3, size=(80, 5))
    sw_80 = rng.uniform(0.2, 3.0, size=80)
    sw_80[::11] = 0.0

    multioutput_cases = []
    for name, yt, yp, sw in [
        ("sklearn_doc_2out", Y_t1, Y_p1, None),
        ("mixed_const_3out", Y_t2, Y_p2, [1.0, 2.0, 0.5, 1.5]),
        ("all_const_fallback", Y_const_t, Y_const_p, None),
        ("random_80x5_weighted", Y_rand_t, Y_rand_p, sw_80),
    ]:
        multioutput_cases.append(
            {
                "name": name,
                "rows": int(yt.shape[0]),
                "cols": int(yt.shape[1]),
                "y_true": to_f64(yt),
                "y_pred": to_f64(yp),
                "sample_weight": None if sw is None else to_f64(sw),
                "r2_raw": to_f64(r2_score(yt, yp, sample_weight=sw, multioutput="raw_values")),
                "r2_uniform": float(r2_score(yt, yp, sample_weight=sw, multioutput="uniform_average")),
                "r2_var_weighted": float(r2_score(yt, yp, sample_weight=sw, multioutput="variance_weighted")),
                "mse_raw": to_f64(mean_squared_error(yt, yp, sample_weight=sw, multioutput="raw_values")),
                "mse_uniform": float(mean_squared_error(yt, yp, sample_weight=sw, multioutput="uniform_average")),
                "mae_raw": to_f64(mean_absolute_error(yt, yp, sample_weight=sw, multioutput="raw_values")),
                "mae_uniform": float(mean_absolute_error(yt, yp, sample_weight=sw, multioutput="uniform_average")),
            }
        )

    # 3. Binary roc_auc_score (arbitrary labels, ties, sample_weight, partial max_fpr)
    y_cls_200 = rng.integers(0, 2, size=200)
    s_cls_200 = y_cls_200 * 0.8 + rng.normal(0.0, 0.7, size=200)
    y_imb = np.zeros(120, dtype=np.int64)
    y_imb[[3, 17, 45, 88, 102]] = 1
    s_imb = np.round(rng.uniform(-1.0, 1.0, size=120), 1)
    roc_raw = [
        ("basic_0_1", [0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], None, None),
        ("arbitrary_2_4", [2, 2, 4, 4], [0.1, 0.4, 0.35, 0.8], None, None),
        ("signed_neg1_pos1", [-1, 1, -1, 1, -1, 1], [0.1, 0.8, 0.4, 0.35, 0.2, 0.6], None, 0.5),
        ("arbitrary_neg10_5", [-10, 5, -10, 5, 5, -10], [0.9, 0.9, 0.2, 0.7, 0.2, 0.1], [1.0, 2.0, 0.5, 3.0, 0.0, 1.5], 0.4),
        ("perfect", [0, 1, 0, 1, 1], [0.1, 0.9, 0.2, 0.8, 0.95], None, None),
        ("inverted", [0, 1, 0, 1], [0.9, 0.1, 0.8, 0.2], None, None),
        ("all_tied", [0, 1, 0, 1, 1], [0.5, 0.5, 0.5, 0.5, 0.5], None, 0.3),
        ("partial_ties", [0, 1, 0, 1, 0, 1, 1, 0], [0.2, 0.5, 0.5, 0.5, 0.1, 0.9, 0.2, 0.9], None, 0.6),
        ("two_samples", [0, 1], [-1e-9, 1e-9], None, None),
        ("imbalanced_ties", y_imb, s_imb, None, 0.2),
        ("medium_200", y_cls_200, s_cls_200, None, 0.25),
        ("medium_200_weighted", y_cls_200, s_cls_200, sw_200, 0.5),
    ]
    roc_cases = []
    for name, yt, ys, sw, max_fpr in roc_raw:
        item = {
            "name": name,
            "y_true": to_i64(yt),
            "y_score": to_f64(ys),
            "sample_weight": None if sw is None else to_f64(sw),
            "roc_auc": float(roc_auc_score(yt, ys, sample_weight=sw)),
            "max_fpr": max_fpr,
            "partial_auc": None if max_fpr is None else float(roc_auc_score(yt, ys, sample_weight=sw, max_fpr=max_fpr)),
        }
        roc_cases.append(item)

    # 4. Multiclass ROC AUC cases (ovr/ovo x macro/weighted/micro, signed labels, sample_weight)
    y_mc_9 = np.array([-2, 0, 5, -2, 0, 5, 0, 5, -2], dtype=np.int64)
    raw_logits_9 = np.array(
        [
            [0.7, 0.2, 0.1],
            [0.2, 0.5, 0.3],
            [0.1, 0.3, 0.6],
            [0.4, 0.4, 0.2],
            [0.3, 0.5, 0.2],
            [0.2, 0.2, 0.6],
            [0.1, 0.7, 0.2],
            [0.35, 0.35, 0.3],
            [0.5, 0.2, 0.3],
        ],
        dtype=np.float64,
    )
    y_mc_90 = rng.choice([-10, 0, 3, 7], size=90, p=[0.4, 0.25, 0.2, 0.15])
    logits_90 = rng.normal(size=(90, 4))
    probs_90 = np.exp(logits_90 - logits_90.max(axis=1, keepdims=True))
    probs_90 /= probs_90.sum(axis=1, keepdims=True)
    sw_90 = rng.uniform(0.1, 4.0, size=90)
    sw_90[::13] = 0.0

    multiclass_roc_cases = []
    for name, ym, pm, sw in [
        ("small_3class_signed", y_mc_9, raw_logits_9, None),
        ("random_4class_90", y_mc_90, probs_90, None),
        ("random_4class_90_weighted", y_mc_90, probs_90, sw_90),
    ]:
        entry = {
            "name": name,
            "rows": int(pm.shape[0]),
            "cols": int(pm.shape[1]),
            "y_true": to_i64(ym),
            "y_score": to_f64(pm),
            "sample_weight": None if sw is None else to_f64(sw),
            "ovr_macro": float(roc_auc_score(ym, pm, multi_class="ovr", average="macro", sample_weight=sw)),
            "ovr_weighted": float(roc_auc_score(ym, pm, multi_class="ovr", average="weighted", sample_weight=sw)),
            "ovr_micro": float(roc_auc_score(ym, pm, multi_class="ovr", average="micro", sample_weight=sw)),
            "ovo_macro": None if sw is not None else float(roc_auc_score(ym, pm, multi_class="ovo", average="macro")),
            "ovo_weighted": None if sw is not None else float(roc_auc_score(ym, pm, multi_class="ovo", average="weighted")),
        }
        multiclass_roc_cases.append(entry)

    # 5. ROC curve coordinate verification case
    fpr_c, tpr_c, thr_c = roc_curve([2, 2, 4, 4, 4], [0.1, 0.4, 0.35, 0.4, 0.8], pos_label=4, drop_intermediate=False)
    roc_curve_case = {
        "y_true": [2, 2, 4, 4, 4],
        "y_score": [0.1, 0.4, 0.35, 0.4, 0.8],
        "fpr": to_f64(fpr_c),
        "tpr": to_f64(tpr_c),
        "finite_thresholds": to_f64(thr_c[1:]),
    }

    # 6. spearmanr & pearsonr cases (including extreme scales)
    x_200 = rng.normal(size=200)
    y_200 = np.exp(0.6 * x_200) + rng.normal(0.0, 0.4, size=200)
    x_ties = np.array([1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 5.0, 5.0, 6.0])
    y_ties = np.array([10.0, 10.0, 12.0, 11.0, 15.0, 15.0, 15.0, 18.0, 20.0, 19.0])
    corr_raw = [
        ("monotone_perfect", [1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 4.0, 9.0, 16.0, 25.0]),
        ("anti_monotone", [1.0, 2.0, 3.0, 4.0], [-10.0, -20.0, -30.0, -40.0]),
        ("heavy_ties", x_ties, y_ties),
        ("small_2", [1.0, 2.0], [5.0, 3.0]),
        ("overflow_1e100", [-1e100, 0.0, 1e100], [-1e100, 0.0, 1e100]),
        ("underflow_1e_100", [-1e-100, 0.0, 1e-100], [0.0, -1e-100, 1e-100]),
        ("overflow_1e200", [-1e200, 0.0, 1e200], [-1e200, 0.0, 1e200]),
        ("underflow_1e_200", [-1e-200, 0.0, 1e-200], [0.0, -1e-200, 1e-200]),
        ("medium_200", x_200, y_200),
    ]
    corr_cases = [
        {
            "name": name,
            "x": to_f64(x),
            "y": to_f64(y),
            "spearmanr": float(spearmanr(x, y).statistic),
            "pearsonr": float(pearsonr(x, y).statistic),
        }
        for name, x, y in corr_raw
    ]

    payload = {
        "generator": "oracle/gen_metrics.py",
        "sklearn_version": __import__("sklearn").__version__,
        "scipy_version": __import__("scipy").__version__,
        "r2_cases": r2_cases,
        "multioutput_cases": multioutput_cases,
        "roc_cases": roc_cases,
        "multiclass_roc_cases": multiclass_roc_cases,
        "roc_curve_case": roc_curve_case,
        "corr_cases": corr_cases,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
