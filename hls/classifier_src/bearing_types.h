#ifndef BEARING_TYPES_H
#define BEARING_TYPES_H

#include "ap_fixed.h"
#include "ap_int.h"

// ---------------------------------------------------------------------------
// Q8.8 fixed point: 16 total bits, 8 integer bits (incl. sign), 8 fractional
// bits -> step size 1/256, range [-128.0, 127.99609375]. This matches the
// SCALE = 2^8 = 256 convention used by to_q88_int16() in the notebook
// (Cell 10 / feature test-vector export).
// ---------------------------------------------------------------------------
typedef ap_fixed<16, 8, AP_RND, AP_SAT> data_t;    // features / activations
typedef ap_fixed<16, 8, AP_RND, AP_SAT> weight_t;  // weights / biases

// Wider accumulator for the MAC chain in each dense layer so partial sums
// don't overflow before the final round-and-saturate back down to Q8.8.
typedef ap_fixed<32, 16, AP_RND, AP_SAT> acc_t;

// Network dimensions -- must match FEATURE_NAMES length and the QuantDense
// layer sizes in build_qat_model() in the notebook.
#define N_FEATURES 16   // len(FEATURE_NAMES) from Cell 6
#define N_HIDDEN1  64   // QuantDense(64, 'relu')
#define N_HIDDEN2  32   // QuantDense(32, 'relu')
#define N_CLASSES   4   // normal, inner, outer, ball

#endif // BEARING_TYPES_H
