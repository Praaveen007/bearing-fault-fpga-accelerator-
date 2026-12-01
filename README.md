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

## This repository

```
pc/deployed_model/   weights (Q8.8), feature normalisation, test vectors and C-simulation
                     features of the network inside the bitstream
pc/                  reference checks, test-set builder, PTQ evaluation, board-data export
board/               PYNQ-Z2 scripts: FPGA validation and latency benchmark, ARM software
                     baseline (C and Python), reference feature extractor
hls/classifier_src/  Vitis HLS source of the dense classifier (top: bearing_classify), types,
                     Q8.8 weights and C testbench
hls/logs/            Vitis HLS C/RTL co-simulation log and g++ C-simulation logs
hls/                 C-simulation testbench over the full test set, precision sweep for Vitis HLS
results/             outputs of the PC-side checks
docs/EXPERIMENT_KIT.md   step-by-step guide for every measurement
```

Quick check on any PC (`pip install numpy scipy`):
```
python3 pc/check_against_csim.py   # reference features vs the hardware's C-simulation features
python3 pc/from_hls_headers.py     # 10-window smoke test, writes board_data.npz for the board
```
Both currently give 10 / 10 windows classified the same as the hardware. The HLS classifier's
C/RTL co-simulation also passes 10 / 10 (see `hls/classifier_src/README.md`).

## Team

Praaveen Hari G S, Indra Priyadharshani M G, Rahul Sivesh S — Department of ECE,
Bannari Amman Institute of Technology. Guide: Dr. A. Stephen Sagayaraj.
