#!/usr/bin/env python3
"""Head-to-head Gate 2 benchmark for blearn.split vs scikit-learn (100k rows)."""

import resource
import time
import numpy as np
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut, StratifiedKFold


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
    X = np.empty((n, 1), dtype=np.float64)
    y = rng.integers(0, 4, size=n)
    g500 = rng.integers(0, 500, size=n)
    g20 = rng.integers(0, 20, size=n)

    py_kf = median_ms(lambda: sum(len(tr) + len(te) for tr, te in KFold(5).split(X)))
    py_skf = median_ms(lambda: sum(len(tr) + len(te) for tr, te in StratifiedKFold(5).split(X, y)))
    py_gkf = median_ms(lambda: sum(len(tr) + len(te) for tr, te in GroupKFold(5).split(X, groups=g500)))
    py_logo = median_ms(lambda: sum(len(tr) + len(te) for tr, te in LeaveOneGroupOut().split(X, groups=g20)))
    py_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    print(f"python kfold5_100k_ms={py_kf:.3f}")
    print(f"python stratified5_100k_ms={py_skf:.3f}")
    print(f"python group5_100k_ms={py_gkf:.3f}")
    print(f"python logo20_100k_ms={py_logo:.3f}")
    print(f"python peak_rss_mb={py_rss_mb:.1f}")


if __name__ == "__main__":
    main()
