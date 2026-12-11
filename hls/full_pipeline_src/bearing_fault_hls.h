#ifndef BEARING_FAULT_HLS_H
#define BEARING_FAULT_HLS_H

#include "bearing_fault_hls_types.h"

// Full on-chip pipeline: raw 2048-sample window + RPM in, fault class out.
// Runs feature extraction (time-domain stats + FFT/Hilbert envelope-band
// energies) and the dense classifier entirely in hardware.
int bearing_fault_classify(fixed_t window[WINDOW_SIZE], int rpm);

#endif // BEARING_FAULT_HLS_H
