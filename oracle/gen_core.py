#!/usr/bin/env python3
"""Generate ground-truth JSON fixtures for blearn.core using NumPy, SciPy, and scikit-learn."""

import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.preprocessing._data import _is_constant_feature


def to_list(arr):
    return [float(x) for x in np.asarray(arr, dtype=np.float64).ravel()]


def main():
    rng = np.random.default_rng(42)
    root = Path(__file__).resolve().parent.parent
    out_path = root / "fixtures" / "core.json"

    # 1. Matrix cases (small, edge cases, realistic 40-feature tabular)
    X_small = np.array(
        [
            [1.0, 2.0, 5.0, 1e9 + 1.0],
            [3.0, 2.0, -4.5, 1e9 + 2.0],
            [5.0, 2.0, 0.0, 1e9 + 3.0],
            [7.0, 2.0, 12.25, 1e9 + 4.0],
            [9.0, 2.0, -4.5, 1e9 + 5.0],
        ],
        dtype=np.float64,
    )
    take_idx = [4, 0, 2, 0]

    X_tab = rng.normal(loc=10.0, scale=3.5, size=(120, 40)).astype(np.float64)
    # Inject a constant column (col 7), a near-constant column (col 13), and a huge-offset column (col 29)
    X_tab[:, 7] = 42.0
    X_tab[:, 13] = 1e8 + np.linspace(0.0, 1e-10, 120)
    X_tab[:, 29] = 1e9 + rng.normal(loc=0.0, scale=1.0, size=120)

    def pack_matrix_case(name, X, indices=None):
        n, p = X.shape
        means = np.mean(X, axis=0)
        var0 = np.var(X, axis=0, ddof=0)
        var1 = np.var(X, axis=0, ddof=1) if n > 1 else np.zeros(p)
        const_mask = [bool(c) for c in _is_constant_feature(var0, means, n)]
        res = {
            "name": name,
            "rows": int(n),
            "cols": int(p),
            "data": to_list(X),
            "transpose": to_list(X.T),
            "col_means": to_list(means),
            "col_vars_ddof0": to_list(var0),
            "col_vars_ddof1": to_list(var1),
            "is_constant": const_mask,
        }
        if indices is not None:
            res["take_indices"] = [int(i) for i in indices]
            res["taken_data"] = to_list(X[indices, :])
        return res

    # 2. Vector stats, quantiles, argsort, and rankdata cases
    qs = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    vec_inputs = {
        "single": np.array([3.5], dtype=np.float64),
        "all_equal": np.array([7.0, 7.0, 7.0, 7.0, 7.0], dtype=np.float64),
        "heavy_ties": np.array([2.0, -1.0, 2.0, 0.0, -1.0, 5.0, 2.0, 0.0], dtype=np.float64),
        "huge_offset": np.array([1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0, 1e9 + 5.0], dtype=np.float64),
        "neg_and_zero": np.array([-0.0, 0.0, -3.25, 10.5, -3.25, 0.0, 1e-9], dtype=np.float64),
        "random_64": rng.standard_normal(64).astype(np.float64),
    }

    vec_cases = []
    for name, v in vec_inputs.items():
        n = len(v)
        vec_cases.append(
            {
                "name": name,
                "data": to_list(v),
                "mean": float(np.mean(v)),
                "var_ddof0": float(np.var(v, ddof=0)),
                "var_ddof1": float(np.var(v, ddof=1)) if n > 1 else None,
                "std_ddof0": float(np.std(v, ddof=0)),
                "qs": qs,
                "quantiles": to_list(np.quantile(v, qs, method="linear")),
                "argsort_stable": [int(i) for i in np.argsort(v, kind="stable")],
                "rankdata_average": to_list(rankdata(v, method="average")),
            }
        )

    # 3. CSV cases
    csv_cases = [
        {
            "name": "header_basic",
            "text": "f1,f2,target\n1.5,-2.25,10.0\n3.0,0.0,20.5\n-4.5,1e-3,-5.0\n",
            "has_header": True,
            "strict_quotes": True,
            "delimiter": ",",
            "headers": ["f1", "f2", "target"],
            "rows": 3,
            "cols": 3,
            "data": [1.5, -2.25, 10.0, 3.0, 0.0, 20.5, -4.5, 1e-3, -5.0],
        },
        {
            "name": "strict_rfc4180_crlf_quotes_inside_spaces",
            "text": "\ufeff\" 1.25 \", -3.5e2 \r\n 0.0 ,\"42.0\"\r\n\r\n",
            "has_header": False,
            "strict_quotes": True,
            "delimiter": ",",
            "headers": [],
            "rows": 2,
            "cols": 2,
            "data": [1.25, -350.0, 0.0, 42.0],
        },
        {
            "name": "permissive_whitespace_around_quotes",
            "text": "\ufeff \"1.25\" , -3.5e2 \r\n 0.0 , \"42.0\" \r\n",
            "has_header": False,
            "strict_quotes": False,
            "delimiter": ",",
            "headers": [],
            "rows": 2,
            "cols": 2,
            "data": [1.25, -350.0, 0.0, 42.0],
        },
        {
            "name": "tsv_with_header",
            "text": "a\tb\tc\n10\t20.5\t-30.25\n40\t50.0\t60.75\n",
            "has_header": True,
            "strict_quotes": True,
            "delimiter": "\t",
            "headers": ["a", "b", "c"],
            "rows": 2,
            "cols": 3,
            "data": [10.0, 20.5, -30.25, 40.0, 50.0, 60.75],
        },
    ]

    payload = {
        "generator": "oracle/gen_core.py",
        "numpy_version": np.__version__,
        "scipy_version": __import__("scipy").__version__,
        "matrix_cases": [
            pack_matrix_case("small_5x4", X_small, take_idx),
            pack_matrix_case("single_row", X_small[:1, :]),
            pack_matrix_case("single_col", X_small[:, :1]),
            pack_matrix_case("tabular_120x40", X_tab, [0, 119, 50, 13, 7]),
        ],
        "vector_cases": vec_cases,
        "csv_cases": csv_cases,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
