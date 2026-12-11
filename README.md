# FPGA-Accelerated Quantized Dense-Network Classifier for Real-Time Bearing Fault Diagnosis

A bearing-fault classifier that runs entirely in the programmable logic of a **PYNQ-Z2**
(Zynq-7000, xc7z020), built with **Vitis HLS**. A raw vibration window from the CWRU bearing
dataset goes in; the class (normal, inner-race, outer-race or ball fault) comes out.

## Pipeline (in the PL)

```
2048-sample vibration window, 12 kHz, drive-end accelerometer   (+ shaft RPM)
  -> 8 time-domain statistics (RMS, std, skewness, kurtosis, crest, shape, impulse, peak)
  -> envelope spectrum: FFT -> Hilbert mask -> IFFT -> envelope -> FFT
       6 band energies at BPFO, BPFI, ball-fault frequency and their 2nd harmonics
       + spectral centroid + total energy
  -> 16 features, standardised
  -> dense network 16-64-32-4, quantization-aware trained, Q8.8 fixed point
  -> class
```

Data are split by recording and motor load (0/1 hp train, 2 hp validation, 3 hp test:
1,534 test windows) rather than by random window, so overlapping windows never leak
between training and test.

## Results of the final design

| Item | Value |
|---|---|
| Post-implementation utilisation | 26,519 LUT, 19,436 FF, 121 DSP, 30 BRAM |
| Timing | closed at 50 MHz, WNS +1.957 ns |
| Latency (cycle count) | 172,904 cycles = 3.46 ms per decision at 50 MHz |
| Board vs C simulation | 1,534 / 1,534 predictions identical |
| Accuracy on the PYNQ-Z2 | 95.57 % (balanced 95.20 %); trained model 96.15 % |
| Vivado power estimate | 1.953 W total, accelerator about 0.275 W |
| Model size | 3,300 parameters, 3,200 MACs (1D-CNN baseline: 55,156 parameters, 92.55 %) |

The 0.6-point gap between the board and the trained model comes from feature-definition
differences between the training notebook and the hardware, not from fixed-point rounding
(see `results/check_against_csim.txt`).

## Implementation

![Vivado block design](docs/figures/vivado_block_design.png)

*Vivado block design: the `bearing_fault_classify` HLS IP connected to the Zynq PS through
AXI4-Lite (control) and an AXI master port to DDR (window).*

| Utilisation | Chart |
|---|---|
| ![Utilisation table](docs/figures/vivado_utilization_table.png) | ![Utilisation chart](docs/figures/vivado_utilization_chart.png) |

![HLS latency report](docs/figures/hls_latency_report.png)

*Vitis HLS latency and resources per function: `extract_features` and `dense_network_forward`.*

More Vivado screenshots (timing summary, power estimate, device views, top-level I/O) are in
[`docs/figures/`](docs/figures).

## This repository

```
pc/deployed_model/   weights (Q8.8), feature normalisation, test vectors and C-simulation
                     features of the network inside the bitstream
pc/                  reference checks, test-set builder, PTQ evaluation, board-data export
board/               PYNQ-Z2 scripts: FPGA validation and latency benchmark, ARM software
                     baseline (C and Python), reference feature extractor
hls/full_pipeline_src/  Vitis HLS source of the full on-chip pipeline (top:
                     bearing_fault_classify): FFT, envelope spectrum, features, dense network,
                     types, weights, twiddle ROM and C testbench (July 2026 version)
hls/classifier_src/  Vitis HLS source of the dense classifier only (top: bearing_classify)
hls/logs/            Vitis HLS C/RTL co-simulation log and g++ C-simulation logs
hls/                 C-simulation testbench over the full test set, precision sweep for Vitis HLS
notebooks/           Colab notebooks of the CNN baselines (1D CNN 4/10-class, 2D spectrogram CNN)
results/             outputs of the PC-side checks
docs/figures/        Vivado and Vitis HLS screenshots
docs/EXPERIMENT_KIT.md   step-by-step guide for every measurement
```

Quick check on any PC (`pip install numpy scipy`):
```
python3 pc/check_against_csim.py   # reference features vs the hardware's C-simulation features
python3 pc/from_hls_headers.py     # 10-window smoke test, writes board_data.npz for the board
```
Both currently give 10 / 10 windows classified the same as the hardware. The HLS classifier's
C/RTL co-simulation also passes 10 / 10 (see `hls/classifier_src/README.md`), and the C
simulation of the full on-chip pipeline passes 10 / 10 on raw windows (see
`hls/full_pipeline_src/README.md`).

## Team

Praaveen Hari G S, Indra Priyadharshani M G, Rahul Sivesh S — Department of ECE,
Bannari Amman Institute of Technology. Guide: Dr. A. Stephen Sagayaraj.
