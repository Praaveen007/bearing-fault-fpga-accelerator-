# HLS source — dense classifier (Vitis HLS 2023.2, xc7z020-clg400-1)

Top function `bearing_classify`: takes one normalised 16-feature vector in Q8.8 and runs the
16 → 64 → 32 → 4 dense network. The result is the argmax class plus the four pre-softmax logits.

| File | Contents |
|---|---|
| `bearing_types.h` | `data_t`/`weight_t` = `ap_fixed<16,8,AP_RND,AP_SAT>` (Q8.8), `acc_t` = `ap_fixed<32,16>`, layer sizes |
| `bearing_inference.cpp/.h` | `dense_layer<IN,OUT>` template (`PIPELINE II=1`, inner `UNROLL factor=4`, weight ROMs `ARRAY_PARTITION cyclic factor=4`), ReLU, argmax |
| `bearing_model_weights_q88.h` | QAT weights and biases as raw Q8.8 integers, plus the feature mean and std |
| `bearing_inference_tb.cpp` | C testbench: 10 feature vectors (`hls_test_vectors_feat.h`), checked against the QAT model's own predictions |

This is the classifier-only HLS design (July 2026): feature extraction runs upstream. In the final
design, feature extraction (time-domain statistics plus the FFT/Hilbert envelope spectrum) moved
into the PL as well. The weights here are from an earlier training run. The weights of the
network inside the final bitstream are in `../../pc/deployed_model/`.

## Verification

| Run | Result | Log |
|---|---|---|
| Vitis HLS C/RTL co-simulation (XSIM), July weights | 10 / 10 match the QAT model, `C/RTL co-simulation finished: PASS`; about 2,470 ns per vector at 100 MHz | `../logs/cosim_vitis_hls_2023.2.log` |
| C simulation with g++ and the open-source `ap_fixed` headers, July weights | 10 / 10, PASS | `../logs/csim_gpp_july_weights.txt` |
| Same, with the final deployed weights | 10 / 10, PASS | `../logs/csim_gpp_deployed_weights.txt` |

C simulation without Vitis:
```
git clone https://github.com/Xilinx/HLS_arbitrary_Precision_Types
g++ -std=c++14 -I HLS_arbitrary_Precision_Types/include -I . bearing_inference.cpp bearing_inference_tb.cpp -o csim && ./csim
```
In Vitis HLS: add `bearing_inference.cpp` as the design source with `bearing_classify` as the top
function, add the testbench files with `-tb`, and target `xc7z020-clg400-1` at 10 ns.
