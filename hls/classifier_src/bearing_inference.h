#ifndef BEARING_INFERENCE_H
#define BEARING_INFERENCE_H

#include "bearing_types.h"

// ---------------------------------------------------------------------------
// Top-level function: classifies one pre-extracted, normalized, Q8.8-
// quantized feature vector (the 16 features from Cell 6, after the
// (x - feat_mean) / feat_std normalization -- NOT the raw 2048-sample
// window).
//
// Feature extraction (RMS, kurtosis, Hilbert-envelope FFT band energies,
// etc.) is assumed to run upstream, e.g. on the Zynq PS / host CPU, since
// it's control-flow heavy and not a great fit for a first HLS pass. This
// function accelerates the part that actually benefits from PL parallelism:
// the 16->64->32->4 dense forward pass.
//
// logits_out receives the pre-softmax layer-3 outputs (Q8.8) if the caller
// wants them (e.g. for confidence/margin checks); the return value is the
// argmax class index, which is what the testbench checks against.
// ---------------------------------------------------------------------------
int bearing_classify(data_t features[N_FEATURES], data_t logits_out[N_CLASSES]);

#endif // BEARING_INFERENCE_H
