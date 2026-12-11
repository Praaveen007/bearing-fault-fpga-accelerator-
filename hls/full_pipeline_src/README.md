# HLS source — full on-chip pipeline (feature extraction + classifier)

Top function `bearing_fault_classify(window, rpm)`: one raw 2048-sample Q8.8 vibration window and
the shaft speed go in over AXI (`m_axi` for the window, AXI4-Lite for `rpm` and the result); the
fault class comes out. Everything between runs in the PL:

```
window (2048 x Q8.8) ──► 8 time-domain statistics (RMS, std, kurtosis, skewness,
                         peak-to-peak, crest, shape, impulse)
                    ──► FFT ──► Hilbert mask ──► IFFT ──► envelope ──► FFT
                         6 band energies at BPFO, BPFI, BSF and their 2nd harmonics
                         + spectral centroid + spectral energy
                    ──► z-score with the training mean/std (Q24.8)
                    ──► dense 16-64-32-4 (QAT, Q8.8) ──► argmax ──► class
```

This is the **July 2026 version** of the full-pipeline source. The design inside the final
bitstream was developed from it (separate spectral type, window buffered on chip, frequency-based
band selection); its weights and C-simulation features are in `../../pc/deployed_model/`.

| File | Contents |
|---|---|
| `bearing_fault_hls.cpp` | radix-2 FFT (shared twiddle ROM), time-domain statistics, Hilbert envelope spectrum, band energies, dense network, top function |
| `bearing_fault_hls.h` | top-level prototype |
| `bearing_fault_hls_types.h` | fixed-point types and sizes (see below) |
| `bearing_fault_hls_tb.cpp` | C testbench: 10 raw windows, checked against the QAT model's predictions |
| `bearing_model_weights_q88.h` | QAT weights and biases as raw Q8.8 integers (July run) |
| `bearing_feat_norm_wide_q24_8.h` | feature mean and std as Q24.8 integers |
| `fft_twiddle_q88.h` | 1,024-entry twiddle ROM, W₂₀₄₈ᵏ in Q8.8 |
| `hls_test_vectors.h` | 10 raw test windows (Q8.8), RPM, labels and QAT predictions |
| `csim_shim/hls_math.h` | `hls::sqrt` stand-in, only for C simulation without Vitis |

## Fixed-point types

| Type | Format | Used for |
|---|---|---|
| `fixed_t` | `ap_fixed<16,8>` (Q8.8) | window samples, weights, activations |
| `acc_t` | `ap_fixed<32,16>` | dense-layer accumulator |
| `raw_feat_t` | `ap_fixed<48,24>` | features, moments, FFT data |
| `big_acc_t` | `ap_fixed<64,32>` | sums over the window |

All use rounding (`AP_RND`) and saturation (`AP_SAT`).

## Fix in this version

`raw_to_widefixed()` now bit-copies the Q24.8 statistics into bits 47..16 of `raw_feat_t`.
The earlier code converted the integer to `raw_feat_t` and then divided by 256. For the
spectral-energy statistics the raw integer (mean 62,178,686) is larger than `raw_feat_t`'s
integer range (±8,388,608), so feature 15's mean and std saturated at 32,768 and the
classifier labelled the inner-race and ball windows as outer-race (6 / 10). With the bit copy
the C simulation gives 10 / 10.

## Verification

| Run | Result | Log |
|---|---|---|
| C simulation, g++ with the open-source `ap_fixed` headers | 10 / 10 match the QAT model and the labels, PASS | `../logs/csim_gpp_full_pipeline_july.txt` |

The feature values printed in the log agree with the final design's C simulation
(`../../pc/deployed_model/csim_features.txt`) for the eight time-domain statistics, centroid and
energy. The band energies at BPFO and BPFI differ, because the final design selects the band by
frequency rather than by rounded bin index.

C simulation without Vitis:
```
git clone https://github.com/Xilinx/HLS_arbitrary_Precision_Types
g++ -O2 -std=c++14 -I HLS_arbitrary_Precision_Types/include -I csim_shim -I . \
    bearing_fault_hls.cpp bearing_fault_hls_tb.cpp -o csim && ./csim
```
In Vitis HLS, add `bearing_fault_hls.cpp` with `bearing_fault_classify` as the top function and
the testbench with `-tb`, target `xc7z020-clg400-1`, and leave out `csim_shim/` (Vitis provides
`hls_math.h`).
