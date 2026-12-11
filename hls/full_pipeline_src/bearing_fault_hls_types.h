#ifndef BEARING_FAULT_HLS_TYPES_H
#define BEARING_FAULT_HLS_TYPES_H

// Fixed-point types and sizes for the full on-chip pipeline (July 2026 version).
// All formats use rounding (AP_RND) and saturation (AP_SAT).

#include "ap_fixed.h"
#include "ap_int.h"

typedef ap_fixed<16, 8,  AP_RND, AP_SAT> fixed_t;     // Q8.8: window samples, weights, activations
typedef ap_fixed<32, 16, AP_RND, AP_SAT> acc_t;       // dense-layer accumulator
typedef ap_fixed<48, 24, AP_RND, AP_SAT> raw_feat_t;  // features, moments, FFT data (24 int, 24 frac bits)
typedef ap_fixed<64, 32, AP_RND, AP_SAT> big_acc_t;   // sums over the 2048-sample window

// Complex sample for the in-place radix-2 FFT
struct cplx_t {
    raw_feat_t re;
    raw_feat_t im;
    cplx_t() : re(0), im(0) {}
    cplx_t(raw_feat_t r, raw_feat_t i) : re(r), im(i) {}
};

#ifndef WINDOW_SIZE
#define WINDOW_SIZE  2048     // samples per window (CWRU drive end, 12 kHz)
#endif
#define FS           12000    // sampling rate, Hz
#define N_FEATURES   16       // 8 time-domain + 6 band energies + centroid + energy
#define HIDDEN1_SIZE 64
#define HIDDEN2_SIZE 32
#define N_CLASSES    4        // normal, inner, outer, ball

#endif // BEARING_FAULT_HLS_TYPES_H
