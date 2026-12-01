#!/usr/bin/env python3
"""
ptq_eval.py - quantization comparison for Table VI, run on the PC.

Uses the exported features (F), standardization (mu, sigma), the float32
model weights (fW1..fb3) and the QAT weights (W1..b3) from board_data.npz.

    python3 ptq_eval.py
    python3 ptq_eval.py --acc-in-format    # if your HLS accumulates in the Q format itself

It reports
  * float32 accuracy of the float model                      -> Table VI row 1
  * PTQ accuracy: float weights rounded to Q8.8, Q6.6, Q4.4  -> Table VI PTQ rows
  * QAT weights run through this fixed-point emulator at Q8.8, and how many
    predictions match qat_pred. A full match confirms the emulator mirrors
    your hardware arithmetic; a mismatch means the rounding, saturation or
    accumulation below differs from your HLS code - align it first.

QAT at 12 and 8 bits needs retraining in your framework; this script only
evaluates models it is given.

Emulated arithmetic, matching ap_fixed<W,I,AP_RND,AP_SAT>:
  inputs, weights, biases and each layer's output are rounded half up and
  saturated to the Q format; by default products are summed exactly (a wide
  accumulator) and rounded once per neuron.
"""
import argparse

import numpy as np

FORMATS = [(16, 8), (12, 6), (8, 4)]          # (total bits, integer bits incl. sign)


def quant(x, wl, il):
    frac = wl - il
    q = np.floor(np.asarray(x, dtype=np.float64) * 2.0 ** frac + 0.5)
    q = np.clip(q, -(2 ** (wl - 1)), 2 ** (wl - 1) - 1)
    return q / 2.0 ** frac


def forward_float(Z, layers):
    a = Z
    for i, (W, b) in enumerate(layers):
        a = a @ W + b
        if i < len(layers) - 1:
            a = np.maximum(a, 0.0)
    return a.argmax(1)


def forward_fixed(Z, layers, wl, il, acc_in_format=False):
    a = quant(Z, wl, il)
    for i, (W, b) in enumerate(layers):
        Wq, bq = quant(W, wl, il), quant(b, wl, il)
        if acc_in_format:                      # round and saturate after every MAC
            acc = np.repeat(bq[None, :], a.shape[0], axis=0)
            for k in range(Wq.shape[0]):
                acc = quant(acc + a[:, k:k + 1] * Wq[k][None, :], wl, il)
        else:                                  # wide accumulator, one rounding per neuron
            acc = a @ Wq + bq
        a = quant(acc, wl, il)
        if i < len(layers) - 1:
            a = np.maximum(a, 0.0)
    return a.argmax(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="board_data.npz")
    ap.add_argument("--acc-in-format", action="store_true")
    args = ap.parse_args()

    d = np.load(args.data)
    y = d["y"]
    Z = (d["F"].astype(np.float64) - d["mu"]) / (d["sigma"] + 1.0 / 256.0)   # as in the HLS code
    print("test windows: %d\n" % len(y))
    print("%-34s %10s" % ("model", "accuracy"))

    if "fW1" in d:
        flt = [(d["fW1"], d["fb1"]), (d["fW2"], d["fb2"]), (d["fW3"], d["fb3"])]
        flt = [(W.astype(np.float64), b.astype(np.float64)) for W, b in flt]
        print("%-34s %9.2f%%" % ("float32", 100 * np.mean(forward_float(Z, flt) == y)))
        for wl, il in FORMATS:
            p = forward_fixed(Z, flt, wl, il, args.acc_in_format)
            print("%-34s %9.2f%%" % ("PTQ Q%d.%d (%d-bit)" % (il, wl - il, wl), 100 * np.mean(p == y)))
    else:
        print("(no float weights fW1..fb3 in the file - PTQ rows skipped)")

    qat = [(d["W1"], d["b1"]), (d["W2"], d["b2"]), (d["W3"], d["b3"])]
    qat = [(W.astype(np.float64), b.astype(np.float64)) for W, b in qat]
    p = forward_fixed(Z, qat, 16, 8, args.acc_in_format)
    print("%-34s %9.2f%%" % ("QAT Q8.8, emulated", 100 * np.mean(p == y)))
    if "qat_pred" in d:
        agree = int(np.sum(p == d["qat_pred"]))
        print("\nemulated QAT agrees with exported qat_pred on %d of %d windows" % (agree, len(y)))
        if agree != len(y):
            print("-> align quant()/forward_fixed() with your HLS arithmetic before using the PTQ rows")


if __name__ == "__main__":
    main()
