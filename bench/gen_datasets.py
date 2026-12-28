#!/usr/bin/env python3
"""Generate shared little-endian binary & CSV benchmark datasets consumed identically by Blood and Python."""

import json
from pathlib import Path
import numpy as np


def write_bin(path: Path, arr: np.ndarray, dtype):
    np.ascontiguousarray(arr, dtype=dtype).tofile(path)


def main():
    root = Path(__file__).resolve().parent.parent
    out = root / "bench" / "tmp" / "data"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261228)

    # Core datasets
    n_rows, n_cols = 100_000, 40
    X = rng.standard_normal((n_rows, n_cols)).astype("<f8")
    idx = rng.permutation(n_rows)[:80_000].astype("<u8")
    v_norm = rng.standard_normal(n_rows).astype("<f8")
    v_ties = rng.integers(0, 10, size=n_rows).astype("<f8")
    v_sorted = np.sort(v_norm).astype("<f8")
    v_rev = v_sorted[::-1].copy().astype("<f8")

    write_bin(out / "X_100kx40.f64", X, "<f8")
    write_bin(out / "take_idx_80k.u64", idx, "<u8")
    write_bin(out / "v_normal_100k.f64", v_norm, "<f8")
    write_bin(out / "v_ties_100k.f64", v_ties, "<f8")
    write_bin(out / "v_sorted_100k.f64", v_sorted, "<f8")
    write_bin(out / "v_reversed_100k.f64", v_rev, "<f8")

    # Plain and adversarial quoted/CRLF CSVs (100k x 10)
    csv_arr = rng.standard_normal((n_rows, 10))
    header = ",".join(f"c{i}" for i in range(10))
    plain_path = out / "csv_plain_100kx10.csv"
    np.savetxt(plain_path, csv_arr, delimiter=",", header=header, comments="", fmt="%.6f")

    quoted_path = out / "csv_quoted_crlf_100kx10.csv"
    lines = [header]
    for row in csv_arr:
        lines.append(",".join(f'" {v:.6f} "' for v in row))
    quoted_path.write_bytes(("\r\n".join(lines) + "\r\n").encode("utf-8"))

    # Metrics datasets
    y_reg_t = rng.normal(50.0, 12.0, size=n_rows).astype("<f8")
    y_reg_p = (y_reg_t + rng.normal(0.0, 2.5, size=n_rows)).astype("<f8")
    y_bin = rng.choice(np.array([-1, 1], dtype="<i8"), size=n_rows)
    s_bin = (y_bin * 0.4 + rng.standard_normal(n_rows)).astype("<f8")

    y_imb = rng.choice(np.array([2, 4], dtype="<i8"), size=n_rows, p=[0.95, 0.05])
    s_ties = np.round(rng.uniform(-1.0, 1.0, size=n_rows), 1).astype("<f8")  # ~21 tied buckets

    sw = rng.uniform(0.1, 5.0, size=n_rows).astype("<f8")
    sw[::10] = 0.0  # 10% zero weights

    n_mc, k_mc = 20_000, 5
    y_mc = rng.choice(np.array([-2, -1, 0, 1, 2], dtype="<i8"), size=n_mc)
    logits = rng.standard_normal((n_mc, k_mc))
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = (probs / probs.sum(axis=1, keepdims=True)).astype("<f8")

    x_corr = rng.standard_normal(n_rows).astype("<f8")
    y_corr = (0.7 * x_corr + 0.7 * rng.standard_normal(n_rows)).astype("<f8")
    x_ties = rng.integers(-5, 5, size=n_rows).astype("<f8")
    y_ties = (x_ties + rng.integers(-2, 3, size=n_rows)).astype("<f8")
    x_1e100 = (x_corr * 1e100).astype("<f8")
    y_1e100 = (y_corr * 1e100).astype("<f8")

    write_bin(out / "y_reg_true_100k.f64", y_reg_t, "<f8")
    write_bin(out / "y_reg_pred_100k.f64", y_reg_p, "<f8")
    write_bin(out / "y_bin_100k.i64", y_bin, "<i8")
    write_bin(out / "s_bin_100k.f64", s_bin, "<f8")
    write_bin(out / "y_imb_100k.i64", y_imb, "<i8")
    write_bin(out / "s_ties_100k.f64", s_ties, "<f8")
    write_bin(out / "sw_100k.f64", sw, "<f8")
    write_bin(out / "y_mc_20k.i64", y_mc, "<i8")
    write_bin(out / "s_mc_20kx5.f64", probs, "<f8")
    write_bin(out / "x_corr_100k.f64", x_corr, "<f8")
    write_bin(out / "y_corr_100k.f64", y_corr, "<f8")
    write_bin(out / "x_ties_100k.f64", x_ties, "<f8")
    write_bin(out / "y_ties_100k.f64", y_ties, "<f8")
    write_bin(out / "x_1e100_100k.f64", x_1e100, "<f8")
    write_bin(out / "y_1e100_100k.f64", y_1e100, "<f8")

    # Split datasets
    y_strat = rng.choice(np.array([-10, 0, 3, 7], dtype="<i8"), size=n_rows, p=[0.4, 0.3, 0.2, 0.1])
    g_bal = rng.integers(-250, 250, size=n_rows, dtype="<i8")
    # Zipfian skewed groups: 1 giant group (~30%) + heavy-tail 499 groups
    ranks = np.arange(1, 501, dtype=np.float64)
    z_probs = 1.0 / (ranks ** 1.25)
    z_probs /= z_probs.sum()
    g_zipf = rng.choice(np.arange(-250, 250, dtype="<i8"), size=n_rows, p=z_probs)
    g_logo = rng.integers(-10, 10, size=n_rows, dtype="<i8")

    write_bin(out / "y_strat_100k.i64", y_strat, "<i8")
    write_bin(out / "g_bal_500_100k.i64", g_bal, "<i8")
    write_bin(out / "g_zipf_500_100k.i64", g_zipf, "<i8")
    write_bin(out / "g_logo_20_100k.i64", g_logo, "<i8")

    meta = {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "n_take": 80_000,
        "n_mc": n_mc,
        "k_mc": k_mc,
        "zipf_max_group_size": int(np.max(np.unique(g_zipf, return_counts=True)[1])),
        "zipf_unique_groups": int(len(np.unique(g_zipf))),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Generated shared datasets in {out}: {meta}")


if __name__ == "__main__":
    main()
