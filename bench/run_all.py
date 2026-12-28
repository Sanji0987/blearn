#!/usr/bin/env python3
"""Master reproducible benchmark runner: shared datasets, equivalence gate, statistics, and RSS breakdown."""

import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path
import numpy as np


def stats(trials):
    arr = np.array(trials, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "median": float(med),
        "iqr": float(q75 - q25),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n": int(len(arr)),
    }


def verify_reports(b_rep, p_rep):
    b_sc = {x["name"]: x["value"] for x in b_rep["verify_scalars"]}
    p_sc = {x["name"]: x["value"] for x in p_rep["verify_scalars"]}
    assert set(b_sc.keys()) == set(p_sc.keys()), f"scalar key mismatch: {b_sc.keys()} vs {p_sc.keys()}"
    for k in b_sc:
        bv, pv = b_sc[k], p_sc[k]
        # Reject NaN/Inf explicitly (IEEE-754 comparisons with NaN evaluate False and would bypass).
        if not (isinstance(bv, (int, float)) and isinstance(pv, (int, float)) and math.isfinite(bv) and math.isfinite(pv)):
            raise AssertionError(f"NON-FINITE EQUIVALENCE FAILURE on {b_rep['suite']}.{k}: blood={bv} vs python={pv}")
        if abs(bv - pv) > 1e-12 + 1e-10 * abs(pv):
            raise AssertionError(f"EQUIVALENCE FAILED on {b_rep['suite']}.{k}: blood={bv} vs python={pv}")

    b_hs = {x["name"]: x["hash"] for x in b_rep["verify_hashes"]}
    p_hs = {x["name"]: x["hash"] for x in p_rep["verify_hashes"]}
    assert set(b_hs.keys()) == set(p_hs.keys()), f"hash key mismatch: {b_hs.keys()} vs {p_hs.keys()}"
    for k in b_hs:
        if b_hs[k] != p_hs[k]:
            raise AssertionError(f"HASH EQUIVALENCE FAILED on {b_rep['suite']}.{k}: blood={b_hs[k]} vs python={p_hs[k]}")


def cpu_info():
    model = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return model


def main():
    root = Path(__file__).resolve().parent.parent
    tmp = root / "bench" / "tmp"
    py_exe = str(root / ".venv" / "bin" / "python")

    # 1. Generate shared datasets
    subprocess.run([py_exe, str(root / "bench" / "gen_datasets.py")], cwd=root, check=True)

    # 2. Build Blood --release benchmark binaries
    suites = ["core", "metrics", "split"]
    for s in suites:
        subprocess.run(
            ["blood", "build", f"bench.{s}.main", "--release", "-o", str(tmp / f"{s}_bench")],
            cwd=root,
            check=True,
        )

    # 3. Single-threaded apples-to-apples environment for Python BLAS/OpenMP
    env_1t = os.environ.copy()
    env_1t["OMP_NUM_THREADS"] = "1"
    env_1t["OPENBLAS_NUM_THREADS"] = "1"
    env_1t["MKL_NUM_THREADS"] = "1"
    env_1t["NUMEXPR_NUM_THREADS"] = "1"

    blood_ver = subprocess.check_output(["blood", "--version"], text=True).strip()
    py_vers = subprocess.check_output(
        [
            py_exe,
            "-c",
            "import sys, numpy, scipy, sklearn; print(f'Python {sys.version.split()[0]}, NumPy {numpy.__version__}, SciPy {scipy.__version__}, scikit-learn {sklearn.__version__}')",
        ],
        text=True,
    ).strip()

    all_results = {
        "meta": {
            "cpu": cpu_info(),
            "cores": os.cpu_count(),
            "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "blood": blood_ver,
            "blood_flags": "--release (x86-64-v3 default, overflow & bounds checks ON, single-threaded)",
            "python": py_vers,
            "python_threads": "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1",
        },
        "suites": {},
    }

    print("=== ENVIRONMENT ===")
    for k, v in all_results["meta"].items():
        print(f"  {k}: {v}")

    for s in suites:
        b_out = subprocess.check_output([str(tmp / f"{s}_bench")], cwd=root, text=True)
        b_rep = json.loads(b_out)
        p_out = subprocess.check_output([py_exe, str(root / "bench" / "py_bench.py"), "--suite", s], cwd=root, env=env_1t, text=True)
        p_rep = json.loads(p_out)

        # Hard equivalence gate BEFORE printing any timings
        verify_reports(b_rep, p_rep)

        b_map = {w["name"]: stats(w["trials_ms"]) for w in b_rep["workloads"]}
        p_map = {w["name"]: stats(w["trials_ms"]) for w in p_rep["workloads"]}

        suite_summary = {
            "blood_setup_ms": b_rep["setup_ms"],
            "python_setup_ms": p_rep["setup_ms"],
            "blood_rss_mb": {
                "baseline": b_rep["baseline_rss_kb"] / 1024.0,
                "after_load": b_rep["after_load_rss_kb"] / 1024.0,
                "peak": b_rep["peak_rss_kb"] / 1024.0,
                "incremental_total": (b_rep["peak_rss_kb"] - b_rep["baseline_rss_kb"]) / 1024.0,
                "working_set": (b_rep["peak_rss_kb"] - b_rep["after_load_rss_kb"]) / 1024.0,
            },
            "python_rss_mb": {
                "baseline": p_rep["baseline_rss_kb"] / 1024.0,
                "after_load": p_rep["after_load_rss_kb"] / 1024.0,
                "peak": p_rep["peak_rss_kb"] / 1024.0,
                "incremental_total": (p_rep["peak_rss_kb"] - p_rep["baseline_rss_kb"]) / 1024.0,
                "working_set": (p_rep["peak_rss_kb"] - p_rep["after_load_rss_kb"]) / 1024.0,
            },
            "blood_workloads": b_map,
            "python_workloads": p_map,
        }
        all_results["suites"][s] = suite_summary

        print(f"\n=== SUITE: {s.upper()} (EQUIVALENCE VERIFIED) ===")
        br = suite_summary["blood_rss_mb"]
        pr = suite_summary["python_rss_mb"]
        print(
            f"  Setup load:  Blood={b_rep['setup_ms']:.1f}ms | Python={p_rep['setup_ms']:.1f}ms\n"
            f"  RSS (Blood):  base={br['baseline']:.1f}MiB  after_load={br['after_load']:.1f}MiB  peak={br['peak']:.1f}MiB  (inc_total={br['incremental_total']:.1f}MiB, work_set={br['working_set']:.1f}MiB)\n"
            f"  RSS (Python): base={pr['baseline']:.1f}MiB  after_load={pr['after_load']:.1f}MiB  peak={pr['peak']:.1f}MiB  (inc_total={pr['incremental_total']:.1f}MiB, work_set={pr['working_set']:.1f}MiB)"
        )
        for name, bs in b_map.items():
            # Map fill_fold variants against Python's split counterpart for fair side-by-side display
            p_key = name.replace("_fill_", "_split_")
            ps = p_map.get(p_key)
            if ps:
                ratio = ps["median"] / bs["median"]
                print(
                    f"  {name:34s}  Blood={bs['median']:7.3f}ms (IQR {bs['iqr']:.3f}) | "
                    f"Py[{p_key}]={ps['median']:7.3f}ms (IQR {ps['iqr']:.3f}) | {ratio:5.2f}x"
                )
            else:
                print(f"  {name:34s}  Blood={bs['median']:7.3f}ms (IQR {bs['iqr']:.3f})")
        for name, ps in p_map.items():
            if name not in b_map:
                print(f"  [Python extra] {name:34s}  Py={ps['median']:7.3f}ms (IQR {ps['iqr']:.3f})")

    (tmp / "bench_report.json").write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {tmp / 'bench_report.json'}")


if __name__ == "__main__":
    main()
