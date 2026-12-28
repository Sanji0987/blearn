#!/usr/bin/env python3
"""Head-to-head Gate 2 benchmark for blearn.core vs NumPy / SciPy."""

import csv
import io
import resource
import subprocess
import time
from pathlib import Path
import numpy as np
from scipy.stats import rankdata


def median_ms(fn, runs=5):
    fn()  # warmup
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[runs // 2]


def main():
    root = Path(__file__).resolve().parent.parent
    tmp_dir = root / "bench" / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    csv_path = tmp_dir / "core_100k_10.csv"

    rng = np.random.default_rng(42)
    if not csv_path.exists():
        arr = rng.standard_normal((100_000, 10))
        header = ",".join(f"c{i}" for i in range(10))
        np.savetxt(csv_path, arr, delimiter=",", header=header, comments="", fmt="%.6f")

    X = rng.standard_normal((100_000, 40)).astype(np.float64)
    idx = (np.arange(80_000, dtype=np.int64) * 17) % 100_000
    vec100k = rng.standard_normal(100_000).astype(np.float64)
    csv_text = csv_path.read_text(encoding="utf-8")

    py_cmv = median_ms(lambda: (np.mean(X, axis=0), np.var(X, axis=0, ddof=0)))
    py_take = median_ms(lambda: X[idx])
    py_tr = median_ms(lambda: np.ascontiguousarray(X.T))
    py_rank = median_ms(lambda: rankdata(vec100k, method="average"))
    py_csv_loadtxt = median_ms(lambda: np.loadtxt(io.StringIO(csv_text), delimiter=",", skiprows=1), runs=3)

    def py_csv_stdlib():
        r = csv.reader(io.StringIO(csv_text))
        next(r)
        return np.fromiter((float(x) for row in r for x in row), dtype=np.float64, count=1_000_000).reshape(100_000, 10)

    py_csv_iter = median_ms(py_csv_stdlib, runs=3)
    py_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    print(f"python col_means_and_vars_100kx40_ms={py_cmv:.3f}")
    print(f"python take_rows_80kx40_ms={py_take:.3f}")
    print(f"python transpose_100kx40_ms={py_tr:.3f}")
    print(f"python rankdata_100k_ms={py_rank:.3f}")
    print(f"python parse_csv_loadtxt_100kx10_ms={py_csv_loadtxt:.3f}")
    print(f"python parse_csv_fromiter_100kx10_ms={py_csv_iter:.3f}")
    print(f"python peak_rss_mb={py_rss_mb:.1f}")


if __name__ == "__main__":
    main()
