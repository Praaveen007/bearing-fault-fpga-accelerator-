#!/usr/bin/env python3
"""
from_hls_headers.py - build board_data.npz straight from the HLS project
headers, without the training notebook.

    python3 from_hls_headers.py                  # the deployed model in pc/deployed_model
    python3 from_hls_headers.py PATH/TO/FOLDER   # e.g. your HLS source folder

Reads
  bearing_model_weights_q88.h      Q8.8 weights and biases
  bearing_feat_norm_wide_q24_8.h   feature mean / std in Q24.8
  hls_test_vectors.h               the 10 real test windows (Q8.8), rpm,
                                   labels and QAT predictions

Writes board_data.npz with those 10 windows, ready for fpga_benchmark.py and
arm_benchmark.py. Use it to check the board scripts end to end today; build
the full 1,534-window set with build_test_set.py (or export_for_board.py).
The headers are parsed as text; nothing in them is executed.
"""
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "board"))
import features_ref as fr  # noqa: E402


def c_array(text, name):
    m = re.search(re.escape(name) + r"\s*(?:\[[^\]]*\]\s*)+=\s*\{(.*?)\};", text, re.S)
    if not m:
        sys.exit("array %s not found" % name)
    return np.array([int(v) for v in re.findall(r"-?\d+", m.group(1))], dtype=np.int64)


def load_model(folder):
    w = open(os.path.join(folder, "bearing_model_weights_q88.h")).read()
    n = open(os.path.join(folder, "bearing_feat_norm_wide_q24_8.h")).read()
    return {
        "W1": c_array(w, "dense1_kernel").reshape(16, 64) / 256.0,
        "b1": c_array(w, "dense1_bias") / 256.0,
        "W2": c_array(w, "dense2_kernel").reshape(64, 32) / 256.0,
        "b2": c_array(w, "dense2_bias") / 256.0,
        "W3": c_array(w, "dense3_kernel").reshape(32, 4) / 256.0,
        "b3": c_array(w, "dense3_bias") / 256.0,
        "mu": c_array(n, "feat_mean_wide_q248") / 256.0,
        "sigma": c_array(n, "feat_std_wide_q248") / 256.0,
    }


def main():
    if len(sys.argv) > 2:
        sys.exit(__doc__)
    folder = sys.argv[1] if len(sys.argv) == 2 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "deployed_model")
    model = load_model(folder)
    t = open(os.path.join(folder, "hls_test_vectors.h")).read()
    rpm = c_array(t, "test_rpm")
    n = len(rpm)
    X = c_array(t, "test_windows").reshape(n, 2048) / 256.0
    y = c_array(t, "expected_class")
    qat = c_array(t, "qat_model_predicted_class")

    F = np.array([fr.extract(X[i], rpm[i]) for i in range(n)])
    emu = np.array([fr.mlp_q88(F[i], *[model[k] for k in ["W1", "b1", "W2", "b2", "W3", "b3", "mu", "sigma"]])
                    for i in range(n)])
    print("windows: %d   labels %s" % (n, y.tolist()))
    print("QAT predictions in header:      %s" % qat.tolist())
    print("reference pipeline (Q8.8 emu):  %s   agrees on %d of %d" % (emu.tolist(), int((emu == qat).sum()), n))

    out = {k: v.astype(np.float32) for k, v in model.items()}
    out.update(X=X.astype(np.float32), F=F.astype(np.float32), y=y.astype(np.int32),
               rpm=rpm.astype(np.int32), qat_pred=qat.astype(np.int32))
    np.savez_compressed("board_data.npz", **out)
    print("wrote board_data.npz")


if __name__ == "__main__":
    main()
