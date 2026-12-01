#!/usr/bin/env python3
"""
check_against_csim.py - compare the floating-point reference features
(board/features_ref.py) with the features the final hardware design computes,
as printed by its C simulation, on the 10 test vectors.

    python3 check_against_csim.py [MODEL_FOLDER]      (default: pc/deployed_model)

The folder needs hls_test_vectors.h, csim_features.txt and the two model
headers. Prints the largest relative difference per feature, and the class
predicted from each feature set with the deployed Q8.8 network.

If hls_test_vectors_feat.h is there too (the notebook's own standardized
features of the same windows, in Q8.8), it also prints how far the hardware's
standardized features are from the notebook's, in Q8.8 steps of the classifier
input. Large values mean the notebook and the hardware define that feature
differently.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "board"))
sys.path.insert(0, HERE)
import features_ref as fr  # noqa: E402
from from_hls_headers import c_array, load_model  # noqa: E402

NAMES = ["RMS", "std", "kurtosis", "skewness", "peak-to-peak", "crest", "shape", "impulse",
         "E(BPFO)", "E(BPFI)", "E(f_B)", "E(2BPFO)", "E(2BPFI)", "E(2f_B)", "centroid", "energy"]
KEYS = ["W1", "b1", "W2", "b2", "W3", "b3", "mu", "sigma"]


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "deployed_model")
    t = open(os.path.join(folder, "hls_test_vectors.h")).read()
    rpm = c_array(t, "test_rpm")
    n = len(rpm)
    X = c_array(t, "test_windows").reshape(n, 2048) / 256.0
    y = c_array(t, "expected_class")
    hw = np.loadtxt(os.path.join(folder, "csim_features.txt"), comments="#")
    model = load_model(folder)
    ref = np.array([fr.extract(X[i], rpm[i]) for i in range(n)])

    rel = np.abs(ref - hw) / np.maximum(np.abs(hw), 1e-9)
    print("%-13s %14s" % ("feature", "max rel diff"))
    for j, nm in enumerate(NAMES):
        print("%-13s %14.2e" % (nm, rel[:, j].max()))
    p_ref = [fr.mlp_q88(f, *[model[k] for k in KEYS]) for f in ref]
    p_hw = [fr.mlp_q88(f, *[model[k] for k in KEYS]) for f in hw]
    feat = os.path.join(folder, "hls_test_vectors_feat.h")
    if os.path.exists(feat):
        z_nb = c_array(open(feat).read(), "test_features").reshape(n, 16)
        z_hw = np.floor((hw - model["mu"]) / (model["sigma"] + fr.EPS) * 256 + 0.5)
        print("\nhardware vs notebook standardized features, largest difference in Q8.8 steps")
        for j, nm in enumerate(NAMES):
            d = np.abs(z_hw[:, j] - z_nb[:, j]).max()
            print("%-13s %6d%s" % (nm, d, "   <-- definitions differ?" if d > 2 else ""))
    print("\nlabels                    ", y.tolist())
    print("classes from reference    ", p_ref)
    print("classes from csim features", p_hw)


if __name__ == "__main__":
    main()
