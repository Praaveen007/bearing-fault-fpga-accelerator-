#!/usr/bin/env python3
"""
collect_sweep.py - gather the word-length sweep into sweep_results.csv (Table VII).

Run in the folder where sweep_precision.tcl created the sweep_* projects:
    python3 collect_sweep.py
"""
import csv
import glob
import os
import re
import xml.etree.ElementTree as ET


def first(root, *tags):
    for t in tags:
        el = root.find(".//" + t)
        if el is not None and el.text and el.text.strip():
            return el.text.strip()
    return ""


def main():
    rows = []
    for proj in sorted(glob.glob("sweep_*")):
        m = re.match(r"sweep_([A-Z]+)_(\d+)_(\d+)$", os.path.basename(proj))
        if not m:
            continue
        stage, w, i = m.group(1), int(m.group(2)), int(m.group(3))
        row = {"stage": stage, "width": w, "int_bits": i, "accuracy": "", "dsp": "", "lut": "",
               "ff": "", "bram_18k": "", "est_clock_ns": "", "target_clock_ns": "", "timing_met": ""}

        for log in glob.glob(os.path.join(proj, "sol", "csim", "report", "*.log")):
            with open(log, errors="ignore") as fp:
                hit = re.search(r"ACCURACY\s+(\d+)\s+(\d+)", fp.read())
            if hit:
                row["accuracy"] = "%.2f%%" % (100.0 * int(hit.group(1)) / int(hit.group(2)))

        xmls = glob.glob(os.path.join(proj, "sol", "syn", "report", "*csynth.xml"))
        top = [x for x in xmls if os.path.basename(x) == "csynth.xml"] or xmls
        if top:
            root = ET.parse(top[0]).getroot()
            row["dsp"] = first(root, "AreaEstimates/Resources/DSP", "AreaEstimates/Resources/DSP48E")
            row["lut"] = first(root, "AreaEstimates/Resources/LUT")
            row["ff"] = first(root, "AreaEstimates/Resources/FF")
            row["bram_18k"] = first(root, "AreaEstimates/Resources/BRAM_18K")
            row["est_clock_ns"] = first(root, "EstimatedClockPeriod")
            row["target_clock_ns"] = first(root, "TargetClockPeriod")
            try:
                row["timing_met"] = "yes" if float(row["est_clock_ns"]) <= float(row["target_clock_ns"]) else "no"
            except ValueError:
                pass
        rows.append(row)

    if not rows:
        print("no sweep_* projects found here")
        return
    with open("sweep_results.csv", "w", newline="") as fp:
        wr = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    for r in rows:
        print("%-5s %2d (%2d)  acc %-8s DSP %-5s LUT %-7s est %-6s ns  timing %s"
              % (r["stage"], r["width"], r["int_bits"], r["accuracy"], r["dsp"], r["lut"],
                 r["est_clock_ns"], r["timing_met"]))
    print("wrote sweep_results.csv  (HLS estimates; confirm the chosen point post-route)")


if __name__ == "__main__":
    main()
