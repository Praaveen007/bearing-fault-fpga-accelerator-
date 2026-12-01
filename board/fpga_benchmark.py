#!/usr/bin/env python3
"""
fpga_benchmark.py - on-board validation, latency and power runs for the
bearing-fault accelerator on the PYNQ-Z2.

Run on the board as root, in a folder holding the bitstream (.bit + .hwh)
and board_data.npz:

  sudo python3 fpga_benchmark.py --mode validate        # Sec. VI-D, Tables IX and X (latency)
  sudo python3 fpga_benchmark.py --mode sweep           # Table XIII latency at lower clocks
  sudo python3 fpga_benchmark.py --mode idle   --seconds 60   # idle power      (read meter)
  sudo python3 fpga_benchmark.py --mode hold   --seconds 60   # inference power (read meter)
  sudo python3 fpga_benchmark.py --mode paced  --seconds 60   # average node power (read meter)
  add --fclk 25 to run any mode at a lower PL clock

The first thing every run prints is the PL clock (FCLK_CLK0) the overlay set.
The implemented design (bearing_1.zip) runs FCLK_CLK0 at 50 MHz, closed with
1.957 ns of setup slack; do not raise it.

Register offsets are read from the overlay's .hwh (ip_dict) when PYNQ
exposes them, and fall back to the implemented IP's map otherwise (Table IV):
CTRL 0x00, ap_return 0x10, window address 0x18 / 0x1C, rpm 0x24. The map in
use is printed at start-up.
"""
import argparse
import json
import sys
import time

import numpy as np

CTRL, AP_RETURN, WIN_LO, WIN_HI, RPM = 0x00, 0x10, 0x18, 0x1C, 0x24   # xbearing_fault_classify_hw.h
AP_START, AP_DONE = 0x01, 0x02
WINDOW = 2048
PERIOD_S = WINDOW / 12000.0          # 170.7 ms: one window period at 12 kHz
CLASSES = ["normal", "inner", "outer", "ball"]


def to_q88(x):
    """round(x * 256), saturated to int16 - the notebook's to_q88_int16()."""
    q = np.round(np.asarray(x, dtype=np.float64) * 256.0)
    return np.clip(q, -32768, 32767).astype(np.int16)


def discover_registers(ol, ip_name):
    """Offsets from the .hwh register list, falling back to Table IV."""
    regs = {}
    try:
        regs = {k.lower(): v["address_offset"] for k, v in ol.ip_dict[ip_name].get("registers", {}).items()}
    except (KeyError, AttributeError, TypeError):
        pass
    win = sorted(k for k in regs if k.startswith("window"))
    found = {
        "ap_return": regs.get("ap_return", AP_RETURN),
        "window_lo": regs[win[0]] if win else WIN_LO,
        "window_hi": regs[win[1]] if len(win) > 1 else (regs[win[0]] + 4 if win else WIN_HI),
        "rpm": regs.get("rpm", RPM),
    }
    src = "from .hwh" if regs else "Table IV defaults"
    print("register map (%s): %s" % (src, ", ".join("%s 0x%02X" % kv for kv in found.items())))
    return found


def get_fclk():
    from pynq import Clocks
    return float(Clocks.fclk0_mhz)


def set_fclk(mhz):
    from pynq import Clocks
    Clocks.fclk0_mhz = float(mhz)
    return get_fclk()


class Accelerator:
    def __init__(self, bit, ip_name, poll_sleep_us):
        from pynq import Overlay, allocate
        self.ol = Overlay(bit)
        self.ip = getattr(self.ol, ip_name)
        self.reg = discover_registers(self.ol, ip_name)
        self.buf = allocate(shape=(WINDOW,), dtype=np.int16)
        self.addr = getattr(self.buf, "device_address", None) or self.buf.physical_address
        self.poll_sleep = poll_sleep_us / 1e6

    def load(self, window):
        """Copy one window into the DDR buffer (not part of the timed path)."""
        self.buf[:] = to_q88(window)
        self.buf.flush()

    def classify(self, rpm):
        """Timed path: register writes, start, poll for done, read the class."""
        ip, reg = self.ip, self.reg
        ip.write(reg["window_lo"], self.addr & 0xFFFFFFFF)
        ip.write(reg["window_hi"], (self.addr >> 32) & 0xFFFFFFFF)
        ip.write(reg["rpm"], int(rpm))
        ip.write(CTRL, AP_START)
        t_give_up = time.monotonic() + 1.0
        while not (ip.read(CTRL) & AP_DONE):
            if self.poll_sleep:
                time.sleep(self.poll_sleep)
            if time.monotonic() > t_give_up:
                raise RuntimeError("accelerator did not finish within 1 s - check the bitstream and register map")
        return int(ip.read(reg["ap_return"])) & 0xFFFFFFFF


def latency_run(acc, X, rpm, n):
    """Classify n windows once each. Returns predictions and per-window latency (us)."""
    pred = np.zeros(n, dtype=int)
    lat = np.zeros(n)
    copy = np.zeros(n)
    for i in range(min(10, n)):                          # warm-up
        acc.load(X[i]); acc.classify(rpm[i])
    for i in range(n):
        t0 = time.perf_counter_ns()
        acc.load(X[i])
        t1 = time.perf_counter_ns()
        pred[i] = acc.classify(rpm[i])
        t2 = time.perf_counter_ns()
        copy[i] = (t1 - t0) / 1e3
        lat[i] = (t2 - t1) / 1e3
    bad = pred[(pred < 0) | (pred > 3)]
    if bad.size:
        print("WARNING: ap_return gave values outside 0-3:", np.unique(bad)[:10])
    return pred, lat, copy


def stats(us):
    return {"median_us": float(np.median(us)), "p99_us": float(np.percentile(us, 99)),
            "mean_us": float(np.mean(us))}


def ask_power(label):
    try:
        s = input("Steady power you read on the meter during '%s' (W), Enter to skip: " % label).strip()
        return float(s) if s else None
    except (EOFError, ValueError):
        return None


def timed_loop(acc, X, rpm, seconds, period):
    """Back-to-back (period 0) or one window per period, for `seconds`."""
    n = len(X)
    count, busy = 0, 0.0
    print("running for %.0f s - read the power meter now" % seconds)
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        t0 = time.monotonic()
        i = count % n
        acc.load(X[i])
        acc.classify(rpm[i])
        count += 1
        t1 = time.monotonic()
        busy += t1 - t0
        if period > 0:
            wait = period - (t1 - t0)
            if wait > 0:
                time.sleep(wait)
    return {"windows": count, "seconds": seconds, "busy_fraction": busy / seconds}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["validate", "sweep", "idle", "hold", "paced"])
    ap.add_argument("--bit", default="bearing_fault.bit")
    ap.add_argument("--ip", default="bearing_fault_classi_0", help="IP instance name in the block design (.hwh)")
    ap.add_argument("--data", default="board_data.npz")
    ap.add_argument("--n", type=int, default=0, help="windows for validate (0 = all); sweep uses 200 by default")
    ap.add_argument("--fclk", type=float, default=0.0, help="set the PL clock (MHz) before running; only lower it")
    ap.add_argument("--clocks", default="", help="sweep: comma-separated MHz list (default f, f/2, f/4, f/10)")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--poll-sleep-us", type=float, default=0.0,
                    help="sleep between status polls. 0 = busy-poll (use for latency); "
                         "~200 lets the ARM core rest during power runs")
    args = ap.parse_args()

    d = np.load(args.data)
    X, rpm, y = d["X"], d["rpm"], d["y"]
    qat = d["qat_pred"] if "qat_pred" in d else None

    acc = Accelerator(args.bit, args.ip, args.poll_sleep_us)
    f_impl = get_fclk()
    print("PL clock FCLK_CLK0 set by the overlay: %.2f MHz" % f_impl)
    if args.fclk:
        if args.fclk > f_impl:
            sys.exit("refusing to raise the clock above the implemented %.2f MHz" % f_impl)
        print("PL clock now: %.2f MHz" % set_fclk(args.fclk))
    out = {"mode": args.mode, "fclk_implemented_mhz": f_impl, "fclk_run_mhz": get_fclk()}

    if args.mode == "validate":
        n = len(y) if args.n <= 0 else min(args.n, len(y))
        pred, lat, copy = latency_run(acc, X, rpm, n)
        out["windows"] = n
        out["accuracy_vs_labels"] = float(np.mean(pred == y[:n]))
        out["correct"] = int(np.sum(pred == y[:n]))
        if qat is not None:
            out["agree_with_qat"] = int(np.sum(pred == qat[:n]))
            mism = np.nonzero(pred != qat[:n])[0]
            out["first_mismatches"] = mism[:20].tolist()
        conf = np.zeros((4, 4), dtype=int)
        for t, p in zip(y[:n], pred):
            if 0 <= p <= 3:
                conf[t, p] += 1
        out["confusion_rows_true_cols_pred"] = conf.tolist()
        out["latency"] = stats(lat)
        out["copy_and_flush"] = stats(copy)
        np.save("fpga_predictions.npy", pred)
        print("\nwindows %d | correct vs labels %d (%.2f%%)"
              % (n, out["correct"], 100 * out["accuracy_vs_labels"]))
        if qat is not None:
            print("agree with QAT model: %d of %d" % (out["agree_with_qat"], n))
        print("latency (register writes -> class): median %.1f us, p99 %.1f us"
              % (out["latency"]["median_us"], out["latency"]["p99_us"]))
        print("window copy + cache flush (not in the timed path): median %.1f us"
              % out["copy_and_flush"]["median_us"])

    elif args.mode == "sweep":
        n = min(args.n or 200, len(y))
        clocks = ([float(c) for c in args.clocks.split(",")] if args.clocks
                  else [f_impl, f_impl / 2, f_impl / 4, f_impl / 10])
        rows = []
        for f in clocks:
            if f > f_impl + 1e-6:
                print("skip %.2f MHz (above implemented clock)" % f)
                continue
            actual = set_fclk(f)
            pred, lat, _ = latency_run(acc, X, rpm, n)
            row = {"requested_mhz": f, "actual_mhz": actual, **stats(lat),
                   "deadline_met": bool(np.percentile(lat, 99) < PERIOD_S * 1e6)}
            if qat is not None:
                row["agree_with_qat"] = int(np.sum(pred == qat[:n]))
            rows.append(row)
            print("%7.2f MHz: median %9.1f us, p99 %9.1f us" % (actual, row["median_us"], row["p99_us"]))
        set_fclk(f_impl)
        out["sweep"] = rows

    elif args.mode == "idle":
        print("idle for %.0f s with the bitstream loaded - read the power meter now" % args.seconds)
        time.sleep(args.seconds)
        out["power_w"] = ask_power("idle @ %.1f MHz" % get_fclk())

    elif args.mode in ("hold", "paced"):
        period = PERIOD_S if args.mode == "paced" else 0.0
        out.update(timed_loop(acc, X, rpm, args.seconds, period))
        print("windows %d, busy fraction %.4f" % (out["windows"], out["busy_fraction"]))
        out["power_w"] = ask_power("%s @ %.1f MHz" % (args.mode, get_fclk()))

    fname = "fpga_%s_%gMHz.json" % (args.mode, round(get_fclk(), 1))
    with open(fname, "w") as fp:
        json.dump(out, fp, indent=2)
    print("wrote", fname)


if __name__ == "__main__":
    main()
