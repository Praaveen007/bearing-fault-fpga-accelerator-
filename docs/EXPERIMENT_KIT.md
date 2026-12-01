# Experiment kit — bearing-fault accelerator paper revision

Every **[TBM]** cell in the revised manuscript comes from one of the runs below.
The kit follows the **final** design in `bearing_1.zip`: the Vitis HLS project
`bearing_pynq` and the implemented Vivado project `bearing_fpga` (PL clock 50 MHz).

- `board/features_ref.py` and `board/arm_baseline.c` use the final feature
  definitions. On the 10 test vectors they match the features printed by the final
  design's C simulation to within 0.06% for every spectral feature, and every
  difference is below half a Q8.8 step of the classifier input.
- `pc/deployed_model/` holds the weights, normalization and test vectors of the
  network inside the bitstream, recovered from the HLS project (see its README).

| Step | Run | Where | Fills in the paper |
| --- | --- | --- | --- |
| 0 | `pc/check_against_csim.py`, `pc/from_hls_headers.py` | any PC | checks the reference against the hardware; 10-window smoke test |
| 1 | `pc/build_test_set.py` (or `pc/export_for_board.py`) | PC with the CWRU files | the 1,534-window `board_data.npz` |
| 2 | `board/fpga_benchmark.py --mode validate` | PYNQ-Z2 | on-board agreement and accuracy (VI-D), measured latency (Table IX, Table X PL row) |
| 3 | `board/arm_benchmark.py` | PYNQ-Z2 | ARM latency and accuracy (Table X ARM rows) |
| 4 | power runs (below) | PYNQ-Z2 + meter | measured power and energy (Table X, Table XIII) |
| 5 | `board/fpga_benchmark.py --mode sweep` | PYNQ-Z2 | latency per clock (Table XIII) |
| 6 | `pc/ptq_eval.py` | PC | float32 and PTQ rows of Table VI (needs the notebook's float weights) |
| 7 | `hls/sweep_precision.tcl` + `hls/collect_sweep.py` | Vitis HLS 2023.2 PC | Table VII |

Already filled from `bearing_1.zip`, no run needed: post-implementation utilization,
routed timing (WNS), the Vivado power estimate, the C/RTL co-simulation latency and
the register map.

Not covered by scripts: QAT at 12 and 8 bits, and the CNN baseline's test accuracy
(run your earlier CNN notebook), for Table VI.

## 0. Check the reference against the hardware, then a smoke test

```bash
python3 pc/check_against_csim.py     # reference features vs the final design's C-simulation features
python3 pc/from_hls_headers.py       # builds a 10-window board_data.npz from pc/deployed_model
```

The first prints the largest difference per feature and the class predicted from
each feature set (expect 10 of 10 on both). It then compares the hardware's
standardized features with the notebook's own (`hls_test_vectors_feat.h`). Today the
spectral features agree to one Q8.8 step, but RMS, standard deviation, skewness,
crest, shape and impulse factors and the centroid differ by 9 to 86 steps: the notebook
and the hardware define them differently (the hardware adds 1/256 to the crest, shape
and impulse denominators, for one). Run step 1 to see what that costs in accuracy
over all 1,534 windows before the board run. The second writes `board_data.npz`;
copy it with the `board/` folder to the PYNQ-Z2 and run steps 2 and 3 on it to make
sure everything works before the full run. To use your own HLS source folder
instead, pass it as the argument (`D:/newzip_praa/Praaveen_Folder/Praaveen_Folder`
in the HLS project). The weights in `Bearing_fpga.zip`'s `Praaveen_Folder` are an
earlier training run; do not use them for the board.

## 1. Full test set

```bash
python3 pc/build_test_set.py --data /path/to/Dataset
```

`--data` is the folder with `Normal/ Inner/ Outer/ Ball/` used by the Colab notebook.
The script takes the ten 3 hp test recordings from your file map, cuts 2048-sample
windows, reads each file's RPM, rounds the windows to Q8.8 as the board does, and
computes features and reference predictions with the deployed definitions and
weights. Check the printed counts per class against the paper's 473 / 354 / 354 / 353
and change `--stride` until they match; then state that stride in Section V-A.

If you can re-run the training notebook, `pc/export_for_board.py` packs its own
predictions and the float32 weights instead; only that route enables step 6.

## 2. On-board validation and latency

Bitstream and hardware handoff: in Vivado, run Generate Bitstream on `bearing_fpga`
(the routed run in the zip stopped before it), then copy
`bearing_fpga.runs/impl_1/design_1_wrapper.bit` and
`bearing_fpga.gen/sources_1/bd/design_1/hw_handoff/design_1.hwh` to the board, renaming
the `.hwh` to `design_1_wrapper.hwh` so PYNQ finds it. The `.xsa` in the project also
contains a `.bit` and `.hwh`, but from 4 August.

```bash
sudo python3 fpga_benchmark.py --mode validate --bit design_1_wrapper.bit
```

It prints the PL clock (expect 50 MHz) and the register map it read from the `.hwh`
(expect ap_return 0x10, window 0x18 / 0x1C, rpm 0x24). Then it classifies every window
and reports agreement with the reference predictions, accuracy, the confusion matrix,
and latency from the first register write to the class read back. Results go to
`fpga_validate_50MHz.json`. Co-simulation gives 172,904 cycles, 3.46 ms at 50 MHz; the
measured latency adds the AXI and driver overhead on top.

Expect agreement close to, but not necessarily exactly, 100%: the reference computes
the features in floating point and the hardware in fixed point, so a window on a
decision boundary can change class. The HLS C simulation of step 7 models the hardware
exactly; its accuracy at the deployed configuration should equal the board's.

## 3. ARM baseline

```bash
python3 arm_benchmark.py
```

Builds `arm_baseline.c` with `-O3 -mfpu=neon`, runs it pinned to one core, and times
the NumPy reference too. It compares both implementations' features with the features
in `board_data.npz`; all relative errors should be small (about 1e-6 for C).

## 4. Power (needs a meter on the board's supply)

The paper already quotes Vivado's estimate (vectorless): 1.953 W on chip, of which
the accelerator is 0.275 W and the processing system 1.528 W. Reviewers asked for
measurements, so measure as well.

Use an inline USB or DC power meter on the PYNQ-Z2 input. Let each run settle for
about 20 s before reading. Each script asks you to type the reading so it is saved
with the results.

```bash
sudo python3 fpga_benchmark.py --mode idle  --seconds 60                      # P_idle
sudo python3 fpga_benchmark.py --mode hold  --seconds 60 --poll-sleep-us 200  # P_inference, PL
taskset -c 1 ./arm_baseline arm_data --hold 60                               # P_inference, ARM
sudo python3 fpga_benchmark.py --mode paced --seconds 60 --poll-sleep-us 200  # average node power, PL
taskset -c 1 ./arm_baseline arm_data --paced 60                              # average node power, ARM
```

`--poll-sleep-us 200` lets the ARM core rest while the accelerator works, as an
interrupt-driven driver would. Without it the core busy-polls at 100% and the PL
figures include a fully loaded ARM core.

Energy per inference, for Table X:

- total = P_inference × median latency
- incremental = (P_inference − P_idle) × median latency

Average node power from the paced runs is the fairest single comparison: both
versions classify one window every 170.7 ms, as a real monitoring node would.

For Table XIII repeat `idle`, `hold` and `paced` with `--fclk` at each clock, e.g.
`--fclk 25`. The script refuses clocks above the implemented 50 MHz.

## 5. Clock sweep

```bash
sudo python3 fpga_benchmark.py --mode sweep
```

Measures latency at 50, 25, 12.5 and 5 MHz (or `--clocks 50,25,10`) on 200 windows and
checks agreement with the reference at each clock.

## 6. PTQ comparison

```bash
python3 pc/ptq_eval.py
```

Needs the float32 weights (`fW1` … `fb3`) from the notebook route. First check the last
line: the emulated QAT model must agree with `qat_pred` on every window. Then take the
float32 and PTQ rows for Table VI.

## 7. Word-length sweep

Make the datapath types in your `bearing_fault_hls_types.h` overridable (instructions
at the top of `hls/sweep_precision.tcl`, which names the final typedefs) and copy
`hls/tb_testset.cpp` and the two `hls/` scripts next to `bearing_fault_hls.cpp`. Write
the test set for the testbench and put it beside them:

```bash
python3 board/arm_benchmark.py --data board_data.npz --write-only
cp -r board/arm_data /path/to/your/hls/sources/      # or: export BEARING_DATA=/full/path/to/board/arm_data
```

Then, in the HLS source folder:

```bash
vitis_hls -f sweep_precision.tcl
python3 collect_sweep.py                  # writes sweep_results.csv
```

C simulation of 1,534 windows per configuration takes a while; trim the test set while
debugging. These are HLS estimates; confirm the chosen configuration post-route.

## Optional: per-module post-route split

Table VIII gives the post-route totals from `impl_1/design_1_wrapper_utilization_placed.rpt`
and the per-module split from the HLS report. For a post-route split, in the Vivado Tcl
console:

```tcl
open_run impl_1
report_utilization -hierarchical -file util_hier.rpt
```
