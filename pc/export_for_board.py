#!/usr/bin/env python3
"""
export_for_board.py - run on the training PC. Packs everything the board
scripts and ptq_eval.py need into one file, board_data.npz, and checks the
train/test split for recording leakage.

Use this route only if you can re-run the training notebook. Without it,
pc/build_test_set.py builds the same file from the CWRU .mat files and the
HLS headers, and pc/from_hls_headers.py builds a 10-window file at once.

Fill in load_from_your_pipeline() with your own objects, then:

    python3 export_for_board.py

and copy board_data.npz to the PYNQ-Z2 next to the board/ scripts.

Keys written
  X         (N, 2048) float32  raw test windows, same scaling the accelerator receives
  y         (N,)      int32    labels 0 normal, 1 inner race, 2 outer race, 3 ball
  rpm       (N,)      int32    shaft speed of each window's recording
  qat_pred  (N,)      int32    predictions of the QAT software model (bit-exact reference)
  F         (N, 16)   float32  the 16 features from YOUR training pipeline (Table II order)
  W1 b1 W2 b2 W3 b3   float32  QAT model weights, real values (W as [in, out])
  mu sigma  (16,)     float32  feature standardization from the training set
  fW1 ... fb3         float32  float32 model weights (before QAT) for the PTQ comparison
"""
import numpy as np


def load_from_your_pipeline():
    """Return a dict with the keys listed above, plus rec_train and rec_test.

    rec_train / rec_test are the recording (file) ID of every training and
    test window, e.g. "IR014_1" or the CWRU file number. They are used only
    for the leakage check below and are not written to board_data.npz.
    """
    raise NotImplementedError(
        "Edit load_from_your_pipeline() to return your test windows, labels, rpm, "
        "QAT predictions, exported features, weights, normalization constants and "
        "recording IDs. Example for a Keras model:\n"
        "  W1, b1 = qat_model.layers[i].get_weights()   # repeat per Dense layer\n"
        "  qat_pred = qat_model.predict(Z_test).argmax(1)"
    )


def check_split(rec_train, rec_test):
    """Windows overlap by 50%, so a recording must never feed both sets."""
    shared = sorted(set(map(str, rec_train)) & set(map(str, rec_test)))
    if shared:
        print("LEAKAGE: %d recordings contribute windows to BOTH train and test:" % len(shared))
        print("   ", ", ".join(shared[:20]), "..." if len(shared) > 20 else "")
        print("   Overlapping windows inflate test accuracy. Re-split by recording,")
        print("   retrain, and report the new accuracy in the paper.")
    else:
        print("Split OK: no recording contributes windows to both train and test.")
    return not shared


def main():
    d = load_from_your_pipeline()
    check_split(d.pop("rec_train"), d.pop("rec_test"))

    out = {}
    for k in ["X", "F", "W1", "b1", "W2", "b2", "W3", "b3", "mu", "sigma",
              "fW1", "fb1", "fW2", "fb2", "fW3", "fb3"]:
        if k in d:
            out[k] = np.asarray(d[k], dtype=np.float32)
    for k in ["y", "rpm", "qat_pred"]:
        out[k] = np.asarray(d[k], dtype=np.int32)

    n = len(out["y"])
    assert out["X"].shape == (n, 2048), "X must be (N, 2048)"
    assert out["F"].shape == (n, 16), "F must be (N, 16)"
    assert out["W1"].shape == (16, 64) and out["W2"].shape == (64, 32) and out["W3"].shape == (32, 4)
    print("test windows per class:", np.bincount(out["y"], minlength=4).tolist())

    # The QAT weights should already sit on the Q8.8 grid.
    off = max(np.max(np.abs(out[k] * 256 - np.round(out[k] * 256))) for k in ["W1", "b1", "W2", "b2", "W3", "b3"])
    if off > 1e-3:
        print("note: QAT weights are not exactly on the Q8.8 grid (max offset %.3g LSB)" % off)

    np.savez_compressed("board_data.npz", **out)
    print("wrote board_data.npz with %d test windows" % n)


if __name__ == "__main__":
    main()
