#!/usr/bin/env python3
"""Generate ground-truth JSON fixtures for blearn.metrics using scikit-learn and SciPy."""

import json
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score


def to_f64(arr):
    return [float(x) for x in np.asarray(arr, dtype=np.float64).ravel()]


def to_u64(arr):
    return [int(x) for x in np.asarray(arr, dtype=np.int64).ravel()]


def main():
    rng = np.random.default_rng(42)
    root = Path(__file__).resolve().parent.parent
    out_path = root / "fixtures" / "metrics.json"

    # 1. r2_score, MSE, MAE cases
    y_reg = rng.normal(loc=50.0, scale=12.0, size=200)
    y_reg_pred = y_reg + rng.normal(loc=0.0, scale=2.5, size=200)
    reg_raw = [
        ("sklearn_doc", [3.0, -0.5, 2.0, 7.0], [2.5, 0.0, 2.0, 8.0]),
        ("perfect", [1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]),
        ("mean_pred", [1.0, 2.0, 3.0], [2.0, 2.0, 2.0]),
        ("negative_r2", [1.0, 2.0, 3.0], [3.0, 2.0, 1.0]),
        ("constant_perfect", [-2.0, -2.0, -2.0], [-2.0, -2.0, -2.0]),
        ("constant_imperfect", [-2.0, -2.0, -2.0], [-2.0, -2.0, -2.0 + 1e-8]),
        ("huge_offset", [1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0], [1e9 + 1.1, 1e9 + 1.9, 1e9 + 3.2, 1e9 + 3.8]),
        ("medium_200", y_reg, y_reg_pred),
    ]
    r2_cases = [
        {
            "name": name,
            "y_true": to_f64(yt),
            "y_pred": to_f64(yp),
            "r2": float(r2_score(yt, yp)),
            "mse": float(mean_squared_error(yt, yp)),
            "mae": float(mean_absolute_error(yt, yp)),
        }
        for name, yt, yp in reg_raw
    ]

    # 2. roc_auc_score cases
    y_cls_200 = rng.integers(0, 2, size=200)
    s_cls_200 = y_cls_200 * 0.8 + rng.normal(0.0, 0.7, size=200)
    # Imbalanced + heavy ties
    y_imb = np.zeros(120, dtype=np.int64)
    y_imb[[3, 17, 45, 88, 102]] = 1
    s_imb = np.round(rng.uniform(-1.0, 1.0, size=120), 1)
    roc_raw = [
        ("basic", [0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]),
        ("perfect", [0, 1, 0, 1, 1], [0.1, 0.9, 0.2, 0.8, 0.95]),
        ("inverted", [0, 1, 0, 1], [0.9, 0.1, 0.8, 0.2]),
        ("all_tied", [0, 1, 0, 1, 1], [0.5, 0.5, 0.5, 0.5, 0.5]),
        ("partial_ties", [0, 1, 0, 1, 0, 1, 1, 0], [0.2, 0.5, 0.5, 0.5, 0.1, 0.9, 0.2, 0.9]),
        ("two_samples", [0, 1], [-1e-9, 1e-9]),
        ("imbalanced_ties", y_imb, s_imb),
        ("medium_200", y_cls_200, s_cls_200),
    ]
    roc_cases = [
        {
            "name": name,
            "y_true": to_u64(yt),
            "y_score": to_f64(ys),
            "roc_auc": float(roc_auc_score(yt, ys)),
        }
        for name, yt, ys in roc_raw
    ]

    # 3. spearmanr & pearsonr cases
    x_200 = rng.normal(size=200)
    y_200 = np.exp(0.6 * x_200) + rng.normal(0.0, 0.4, size=200)
    x_ties = np.array([1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 5.0, 5.0, 6.0])
    y_ties = np.array([10.0, 10.0, 12.0, 11.0, 15.0, 15.0, 15.0, 18.0, 20.0, 19.0])
    corr_raw = [
        ("monotone_perfect", [1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 4.0, 9.0, 16.0, 25.0]),
        ("anti_monotone", [1.0, 2.0, 3.0, 4.0], [-10.0, -20.0, -30.0, -40.0]),
        ("heavy_ties", x_ties, y_ties),
        ("small_2", [1.0, 2.0], [5.0, 3.0]),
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
        "roc_cases": roc_cases,
        "corr_cases": corr_cases,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
