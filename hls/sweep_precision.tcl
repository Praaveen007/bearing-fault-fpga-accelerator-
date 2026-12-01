# sweep_precision.tcl - word-length sweep for Table VII.
#
# For each configuration: C simulation over the whole test set (accuracy) and
# C synthesis (DSP, LUT, estimated clock period). Collect the results with
#   python3 collect_sweep.py
#
# Run from the folder that holds the HLS sources (bearing_fault_hls.cpp and
# its headers):
#   vitis_hls -f sweep_precision.tcl          (Vitis HLS 2023.2, as used for the paper)
#
# BEFORE RUNNING
# 1. Use the final sources of the bearing_pynq project
#    (D:/newzip_praa/Praaveen_Folder/Praaveen_Folder), not the July copy in
#    Bearing_fpga.zip, whose bearing_fault_hls_types.h is a duplicate of the
#    .cpp.
# 2. Make the datapath types overridable where they are typedef'd. The final
#    bearing_fault_hls_types.h has (all AP_RND, AP_SAT):
#        fixed_t     ap_fixed<16,8>   classifier activations, weights, window port
#        acc_t       ap_fixed<32,16>  classifier accumulator
#        raw_feat_t  ap_fixed<48,24>  features, moments, normalization
#        moment_t    ap_fixed<24,8>   deviations x - mean and their squares
#        big_acc_t   ap_fixed<64,32>  sums over the window
#        spec_feat_t ap_fixed<32,18>  FFT data, twiddles, magnitudes
#    MOM drives raw_feat_t, SPEC drives spec_feat_t, CLS drives fixed_t, e.g.
#        #ifndef MOM_W
#        #define MOM_W 48
#        #define MOM_I 24
#        #endif
#        typedef ap_fixed<MOM_W, MOM_I, AP_RND, AP_SAT> raw_feat_t;
#    raw_to_widefixed() places the Q24.8 statistics at bits 47..16 of
#    raw_feat_t; rewrite it as a division by 256 before changing MOM_W/MOM_I.
#    Keep the window port at 16 bits: the board sends Q8.8. The weights are
#    stored as raw Q8.8 integers and bit-copied, so the CLS rows below 16 bits
#    need the weight ROM re-exported per format; skip them otherwise.
# 3. Write the test set for the testbench on this PC:
#        python3 board/arm_benchmark.py --data board_data.npz --write-only
#    then copy board/arm_data/ next to this script, or set BEARING_DATA to
#    its full path.

set top        bearing_fault_classify
set srcs       {bearing_fault_hls.cpp}
set tb         tb_testset.cpp
if {[info exists ::env(BEARING_DATA)]} {
    set data_dir [file normalize $::env(BEARING_DATA)]
} else {
    set data_dir [file normalize ./arm_data]
}
if {![file exists [file join $data_dir windows.f32]]} {
    puts "missing [file join $data_dir windows.f32] - see step 3 at the top of this script"
    exit 1
}
set part       xc7z020clg400-1
set period     15                       ;# ns - the full pipeline's target in the paper; match your solution

# stage  width  integer-bits      (chosen values: MOM 48/24, SPEC 32/18, CLS 16/8)
set configs {
    {MOM  32 16} {MOM  40 20} {MOM  48 24}
    {SPEC 24 18} {SPEC 28 18} {SPEC 32 18} {SPEC 48 24}
    {CLS   8  4} {CLS  12  6} {CLS  16  8}
}

foreach cfg $configs {
    lassign $cfg stage w i
    set name  "sweep_${stage}_${w}_${i}"
    set flags "-D${stage}_W=${w} -D${stage}_I=${i}"
    puts "=== $name ($flags) ==="
    open_project -reset $name
    set_top $top
    foreach s $srcs { add_files $s -cflags $flags }
    add_files -tb $tb -cflags "$flags -Wno-unknown-pragmas"
    open_solution -reset sol -flow_target vivado
    set_part $part
    create_clock -period $period
    csim_design -argv $data_dir
    csynth_design
    close_project
}
exit
