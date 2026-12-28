#!/usr/bin/env python3
"""Head-to-head Gate 2 benchmark for blearn.metrics vs scikit-learn / SciPy (100k rows)."""

import resource
import time
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, roc_auc_score


def median_ms(fn, runs=7):
    fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[runs // 2]


def main():
    rng = np.random.default_rng(42)
    n = 100_000
    y_true = rng.standard_normal(n)
    y_pred = y_true + 0.25 * rng.standard_normal(n)
    y_bin = rng.integers(0, 2, size=n)
    y_score = y_bin * 0.7 + rng.standard_normal(n)

    py_r2 = median_ms(lambda: r2_score(y_true, y_pred))
    py_auc = median_ms(lambda: roc_auc_score(y_bin, y_score))
    py_sp = median_ms(lambda: spearmanr(y_true, y_pred).statistic)
    py_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    print(f"python r2_score_100k_ms={py_r2:.3f}")
    print(f"python roc_auc_100k_ms={py_auc:.3f}")
    print(f"python spearmanr_100k_ms={py_sp:.3f}")
    print(f"python peak_rss_mb={py_rss_mb:.1f}")


if __name__ == "__main__":
    main()
