#!/usr/bin/env python3
"""Generate ground-truth JSON fixtures for blearn.split using scikit-learn."""

import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut, StratifiedKFold


def pack_folds(splits):
    return [
        {"train": [int(i) for i in tr], "test": [int(i) for te in [te] for i in te]}
        for tr, te in splits
    ]


def main():
    rng = np.random.default_rng(42)
    root = Path(__file__).resolve().parent.parent
    out_path = root / "fixtures" / "split.json"

    # 1. KFold cases (exact division, uneven remainder, minimal 2 splits)
    kfold_cases = []
    for name, n_samples, n_splits in [
        ("even_10_5", 10, 5),
        ("uneven_13_5", 13, 5),
        ("small_2_2", 2, 2),
        ("uneven_23_4", 23, 4),
    ]:
        kf = KFold(n_splits=n_splits, shuffle=False)
        kfold_cases.append(
            {
                "name": name,
                "n_samples": n_samples,
                "n_splits": n_splits,
                "folds": pack_folds(kf.split(np.zeros(n_samples))),
            }
        )

    # 2. StratifiedKFold cases (binary, multiclass appearance-order, imbalanced, small class < n_splits)
    y_multi = [5, 2, 5, 1, 2, 5, 1, 5, 2, 1, 5, 2, 1, 5, 2, 1, 5, 2]
    y_rand = rng.choice([10, 3, 7, 1], size=60, p=[0.4, 0.3, 0.2, 0.1]).tolist()
    y_rare = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2]  # class 2 has 2 < 5 splits
    skf_cases = []
    for name, y, n_splits in [
        ("binary_12_3", [0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1], 3),
        ("multiclass_appearance_order", y_multi, 4),
        ("rare_class_under_nsplits", y_rare, 5),
        ("random_60_5", y_rand, 5),
    ]:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=False)
        skf_cases.append(
            {
                "name": name,
                "y": [int(v) for v in y],
                "n_splits": n_splits,
                "folds": pack_folds(skf.split(np.zeros(len(y)), y)),
            }
        )

    # 3. GroupKFold cases (equal-size ties to test reverse-stable tie break, skewed groups, exact n_groups==n_splits)
    g_ties = [0, 0, 2, 2, 3, 3, 1, 1, 5, 5]
    g_skewed = [10, 10, 10, 10, 10, 10, 2, 2, 2, 7, 7, 7, 4, 4, 9, 1, 1, 8]
    g_rand = rng.integers(0, 17, size=80).tolist()
    gkf_cases = []
    for name, groups, n_splits in [
        ("doc_equal_ties", [0, 0, 2, 2, 3, 3], 2),
        ("five_tied_pairs", g_ties, 3),
        ("skewed_weights", g_skewed, 4),
        ("exact_groups_eq_splits", [100, 50, 100, 20, 50, 20], 3),
        ("random_80_5", g_rand, 5),
    ]:
        gkf = GroupKFold(n_splits=n_splits, shuffle=False)
        gkf_cases.append(
            {
                "name": name,
                "groups": [int(g) for g in groups],
                "n_splits": n_splits,
                "folds": pack_folds(gkf.split(np.zeros(len(groups)), groups=groups)),
            }
        )

    # 4. LeaveOneGroupOut cases (non-contiguous & unsorted group IDs)
    logo_cases = []
    for name, groups in [
        ("basic_3_groups", [1, 1, 2, 2, 3, 3]),
        ("unsorted_large_ids", [500, 10, 500, 42, 10, 42, 99, 10]),
    ]:
        logo = LeaveOneGroupOut()
        logo_cases.append(
            {
                "name": name,
                "groups": [int(g) for g in groups],
                "folds": pack_folds(logo.split(np.zeros(len(groups)), groups=groups)),
            }
        )

    payload = {
        "generator": "oracle/gen_split.py",
        "sklearn_version": __import__("sklearn").__version__,
        "kfold_cases": kfold_cases,
        "stratified_cases": skf_cases,
        "group_cases": gkf_cases,
        "logo_cases": logo_cases,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
