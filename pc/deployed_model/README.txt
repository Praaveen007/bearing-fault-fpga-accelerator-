Deployed model, recovered from bearing_1.zip
============================================

These files describe the model inside the implemented bitstream. The source
folder of the Vitis HLS project (D:/newzip_praa/Praaveen_Folder/Praaveen_Folder)
was not in the zip, so they were recovered from the preprocessed sources that
Vitis HLS keeps:

  bearing_model_weights_q88.h     bearing_pynq/solution1/.autopilot/db/bearing_fault_hls.pp.0.cpp
  bearing_feat_norm_wide_q24_8.h  same file
  hls_test_vectors.h              bearing_pynq/solution1/sim/wrapc/bearing_fault_hls_tb.cpp_pre.cpp.tb.cpp
  csim_features.txt               bearing_pynq/solution1/csim/report/bearing_fault_classify_csim.log

Comments and #defines are gone (the preprocessor removed them), so these are for
the Python scripts only, not for compiling. The values are exact.

The weights differ by a few LSB from the July 2026 headers in Bearing_fpga.zip
(Praaveen_Folder): the deployed network is a later training run. The
normalization constants and the 10 test vectors are the same.

Use them with:
  python3 pc/from_hls_headers.py              (defaults to this folder)
  python3 pc/check_against_csim.py            (reference vs hardware features)

hls_test_vectors_feat.h comes from Bearing_fpga.zip (Praaveen_Folder); the final
HLS project lists a file of the same name. It holds the notebook's standardized
features of the same 10 windows, which check_against_csim.py compares with the
hardware's.
