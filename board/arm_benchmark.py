#!/usr/bin/env python3
"""
arm_benchmark.py - ARM Cortex-A9 software baseline on the PYNQ-Z2 (Table X).

Runs on the board, in this folder, next to board_data.npz:

    python3 arm_benchmark.py                 # NumPy and C versions
    python3 arm_benchmark.py --n 200         # quick run on 200 windows

On the Vitis HLS PC, only to write ./arm_data/ for hls/tb_testset.cpp:

    python3 arm_benchmark.py --write-only

What it does
  1. Writes the binary inputs for arm_baseline.c into ./arm_data/.
  2. Times the NumPy reference (features_ref.py) per window, end to end.
  3. Builds and runs the C version pinned to one core (taskset -c 1).
  4. Checks both feature implementations against the features you exported
     from training (key "F" in board_data.npz). Large errors mean a feature
     definition differs from your training code: fix it in features_ref.py
     AND arm_baseline.c, then re-run. Accuracy is only meaningful once the
     features match.
  5. Writes arm_results.json.

Power: run the C binary in --hold / --paced mode while reading the meter,
see README.md.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

import features_ref as fr

HERE = os.path.dirname(os.path.abspath(__file__))
FEATURE_NAMES = ["RMS", "std", "kurtosis", "skewness", "peak-to-peak", "crest",
                 "shape", "impulse", "E(BPFO)", "E(BPFI)", "E(f_B)", "E(2BPFO)",
                 "E(2BPFI)", "E(2f_B)", "centroid", "total energy"]
MODEL_KEYS = ["W1", "b1", "W2", "b2", "W3", "b3", "mu", "sigma"]


def write_c_inputs(d, out_dir, n):
    os.makedirs(out_dir, exist_ok=True)
    d["X"][:n].astype("<f4").tofile(os.path.join(out_dir, "windows.f32"))
    d["rpm"][:n].astype("<i4").tofile(os.path.join(out_dir, "rpm.i32"))
    d["y"][:n].astype("<i4").tofile(os.path.join(out_dir, "labels.i32"))
    model = np.concatenate([np.asarray(d[k], dtype=np.float32).ravel() for k in MODEL_KEYS])
    if model.size != 3332:
        sys.exit("model has %d values, expected 3332 (16-64-32-4 + mu + sigma)" % model.size)
    model.astype("<f4").tofile(os.path.join(out_dir, "model.f32"))


def feature_check(name, F_impl, F_ref):
    """Median and worst relative error per feature against the exported features."""
    rel = np.abs(F_impl - F_ref) / np.maximum(np.abs(F_ref), 1e-12)
    print("\nFeature check: %s vs features exported from training" % name)
    print("  %-14s %12s %12s" % ("feature", "median rel", "max rel"))
    worst = 0.0
    for j, nm in enumerate(FEATURE_NAMES):
        med, mx = np.median(rel[:, j]), np.max(rel[:, j])
        worst = max(worst, med)
        flag = "   <-- definition differs?" if med > 1e-3 else ""
        print("  %-14s %12.2e %12.2e%s" % (nm, med, mx, flag))
    return worst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="board_data.npz")
    ap.add_argument("--n", type=int, default=0, help="windows to use (0 = all)")
    ap.add_argument("--skip-numpy", action="store_true")
    ap.add_argument("--skip-c", action="store_true")
    ap.add_argument("--write-only", action="store_true",
                    help="only write ./arm_data/ (for the HLS testbench on a PC) and exit")
    args = ap.parse_args()

    d = dict(np.load(args.data))
    n = len(d["y"]) if args.n <= 0 else min(args.n, len(d["y"]))
    if args.write_only:
        write_c_inputs(d, os.path.join(HERE, "arm_data"), n)
        print("wrote %d windows to %s" % (n, os.path.join(HERE, "arm_data")))
        return
    X, rpm, y = d["X"][:n], d["rpm"][:n], d["y"][:n]
    F_ref = d["F"][:n] if "F" in d else None
    model = [np.asarray(d[k], dtype=np.float64) for k in MODEL_KEYS]
    results = {"windows": n}

    if not args.skip_numpy:
        for i in range(min(10, n)):                      # warm-up
            fr.extract(X[i], rpm[i])
        F_np = np.zeros((n, 16))
        pred = np.zeros(n, dtype=int)
        dt = np.zeros(n)
        for i in range(n):
            t0 = time.perf_counter_ns()
            F_np[i] = fr.extract(X[i], rpm[i])
            pred[i] = fr.mlp(F_np[i], *model)
            dt[i] = (time.perf_counter_ns() - t0) / 1e3
        results["numpy"] = {
            "median_us": float(np.median(dt)), "p99_us": float(np.percentile(dt, 99)),
            "mean_us": float(dt.mean()), "accuracy": float(np.mean(pred == y)),
        }
        print("NumPy reference: median %.0f us, p99 %.0f us, accuracy %.4f"
              % (results["numpy"]["median_us"], results["numpy"]["p99_us"], results["numpy"]["accuracy"]))
        if F_ref is not None:
            results["numpy"]["worst_median_rel_err"] = float(feature_check("NumPy", F_np, F_ref))

    if not args.skip_c:
        data_dir = os.path.join(HERE, "arm_data")
        write_c_inputs(d, data_dir, n)
        exe = os.path.join(HERE, "arm_baseline")
        if not os.path.exists(exe):
            cmd = ["gcc", "-O3", "-mcpu=cortex-a9", "-mfpu=neon", "-mfloat-abi=hard",
                   "-ffast-math", "-o", exe, os.path.join(HERE, "arm_baseline.c"), "-lm"]
            print("building:", " ".join(cmd))
            subprocess.run(cmd, check=True)
        out = subprocess.run(["taskset", "-c", "1", exe, data_dir, "--dump-features"],
                             check=True, capture_output=True, text=True).stdout
        results["c"] = json.loads(out.strip().splitlines()[-1])
        print("C, -O3, NEON:    median %.0f us, p99 %.0f us, accuracy %.4f"
              % (results["c"]["median_us"], results["c"]["p99_us"], results["c"]["accuracy"]))
        if F_ref is not None:
            F_c = np.fromfile(os.path.join(data_dir, "features_c.f32"), dtype="<f4").reshape(n, 16)
            results["c"]["worst_median_rel_err"] = float(feature_check("C", F_c, F_ref))

    with open("arm_results.json", "w") as fp:
        json.dump(results, fp, indent=2)
    print("\nwrote arm_results.json")


if __name__ == "__main__":
    main()
