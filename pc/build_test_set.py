#!/usr/bin/env python3
"""
build_test_set.py - build the full held-out test set from the CWRU .mat
files, using the team's file map (test = the 3 hp recordings), the HLS
model headers and the deployed feature definitions.

    python3 build_test_set.py --data /path/to/Dataset            # deployed model in pc/deployed_model

--data   folder with Normal/ Inner/ Outer/ Ball/ subfolders holding the
         CWRU 12k drive-end files, as in the Colab notebook
--hls    folder holding bearing_model_weights_q88.h and
         bearing_feat_norm_wide_q24_8.h
--stride window stride in samples (default 1024 = 50% overlap). The paper's
         test split has 473 / 354 / 354 / 353 windows: check the counts this
         prints and pick the stride that reproduces them.

Windows are rounded to the Q8.8 grid first, exactly as the board driver
sends them, so every later step sees the same input. qat_pred is produced by
emulating the hardware arithmetic (features_ref.mlp_q88); if you can export
the QAT model's own predictions from the training notebook, prefer those.
Needs numpy and scipy.
"""
import argparse
import os
import sys

import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "board"))
sys.path.insert(0, HERE)
import features_ref as fr          # noqa: E402
from from_hls_headers import load_model   # noqa: E402

# Test recordings from the notebook's FILE_CLASS_MAP (all at 3 hp).
TEST_FILES = {
    "100.mat": ("Normal", 0),
    "108.mat": ("Inner", 1), "172.mat": ("Inner", 1), "212.mat": ("Inner", 1),
    "133.mat": ("Outer", 2), "200.mat": ("Outer", 2), "237.mat": ("Outer", 2),
    "121.mat": ("Ball", 3), "188.mat": ("Ball", 3), "225.mat": ("Ball", 3),
}
NOMINAL_3HP_RPM = 1730


def load_recording(path):
    mat = sio.loadmat(path)
    de = [k for k in mat if "DE_time" in k]
    if not de:
        sys.exit("no DE_time channel in %s" % path)
    if len(de) > 1:
        print("  note: %s holds %s; using %s, as the notebook does" % (os.path.basename(path), de, de[0]))
    rpm_keys = [k for k in mat if "RPM" in k.upper()]
    rpm = int(round(float(np.squeeze(mat[rpm_keys[0]])))) if rpm_keys else NOMINAL_3HP_RPM
    return mat[de[0]].squeeze().astype(np.float64), rpm, bool(rpm_keys)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--hls", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "deployed_model"),
                    help="folder with the weight and normalization headers (default: pc/deployed_model)")
    ap.add_argument("--stride", type=int, default=1024)
    ap.add_argument("--out", default="board_data.npz")
    args = ap.parse_args()

    model = load_model(args.hls)
    order = ["W1", "b1", "W2", "b2", "W3", "b3", "mu", "sigma"]
    X, y, rpm = [], [], []
    for fname, (folder, cls) in TEST_FILES.items():
        sig, r, has_rpm = load_recording(os.path.join(args.data, folder, fname))
        n = (len(sig) - fr.N) // args.stride + 1
        for i in range(n):
            X.append(sig[i * args.stride: i * args.stride + fr.N])
        y += [cls] * n
        rpm += [r] * n
        print("%-8s %-6s %7d samples  rpm %d%s  -> %d windows"
              % (fname, folder, len(sig), r, "" if has_rpm else " (nominal)", n))

    X = np.clip(np.round(np.array(X) * 256.0), -32768, 32767) / 256.0     # Q8.8 grid
    y, rpm = np.array(y), np.array(rpm)
    print("windows per class:", np.bincount(y, minlength=4).tolist(), "(paper: [473, 354, 354, 353])")

    F = np.array([fr.extract(X[i], rpm[i]) for i in range(len(y))])
    qat = np.array([fr.mlp_q88(F[i], *[model[k] for k in order]) for i in range(len(y))])
    print("accuracy of the emulated hardware model: %.2f%%" % (100 * np.mean(qat == y)))

    out = {k: v.astype(np.float32) for k, v in model.items()}
    out.update(X=X.astype(np.float32), F=F.astype(np.float32), y=y.astype(np.int32),
               rpm=rpm.astype(np.int32), qat_pred=qat.astype(np.int32))
    np.savez_compressed(args.out, **out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
