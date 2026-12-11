// Auto-generated WIDE-FORMAT (Q24.8) raw feature normalization stats
// feat_mean/feat_std computed on RAW (pre-z-score) features in Cell 6 --
// several dimensions (spectral_energy, band energies) are large-magnitude
// unnormalized sums, hence the wider format vs the Q8.8 used elsewhere.
#ifndef BEARING_FEAT_NORM_WIDE_Q24_8_H
#define BEARING_FEAT_NORM_WIDE_Q24_8_H

#include "ap_int.h"

static const ap_int<32> feat_mean_wide_q248[16] = {
  70, 70, 1368, 14, 802, 1385, 374, 2125, 48437, 36267, 23636, 28261, 21476, 8780, 672864, 62178686
};

static const ap_int<32> feat_std_wide_q248[16] = {
  52, 52, 1786, 35, 729, 519, 60, 1128, 70971, 37286, 24882, 38616, 21992, 7081, 139615, 77260123
};

#endif
