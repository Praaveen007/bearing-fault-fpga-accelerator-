#include "bearing_fault_hls.h"
#include "bearing_model_weights_q88.h"       // dense1_kernel/bias, ..., dense3_...
#include "bearing_feat_norm_wide_q24_8.h"    // feat_mean_wide_q248/feat_std_wide_q248
#include "fft_twiddle_q88.h"                 // twiddle_re_q88/twiddle_im_q88 ROM
#include <hls_math.h>
#include <iostream>

// ---------------------------------------------------------------------------
// Reinterpret an ap_int<16> raw Q8.8 value as a fixed_t (weights/biases,
// which are genuinely small and fit Q8.8 fine).
// ---------------------------------------------------------------------------
static inline fixed_t raw_to_fixed(ap_int<16> raw) {
#pragma HLS INLINE
    fixed_t w;
    w.range(15, 0) = raw.range(15, 0);
    return w;
}

// Same trick, for the wide Q24.8 (32-bit) feature normalization stats.
// The raw Q24.8 integer is bit-copied into bits 47..16 of raw_feat_t
// (ap_fixed<48,24>, 24 fractional bits), which gives exactly raw / 256.
// Converting the integer to raw_feat_t first and then dividing by 256
// saturates for the spectral-energy statistics (raw mean 62,178,686 is
// larger than raw_feat_t's +/-8,388,608 integer range), so the mean and
// std of feature 15 were pinned at 32768 and the classifier mislabelled
// inner-race and ball windows.
static inline raw_feat_t raw_to_widefixed(ap_int<32> raw) {
#pragma HLS INLINE
    raw_feat_t w = 0;
    w.range(47, 16) = raw.range(31, 0);
    return w;
}

// Divide-by-zero guard epsilon -- one Q8.8 ULP, small enough not to distort
// real divisions, large enough not to underflow to 0.
static const fixed_t EPS = (fixed_t)(1.0 / 256.0);
static const raw_feat_t EPS_WIDE = (raw_feat_t)(1.0 / 256.0);
// Separate, much smaller epsilon for the skewness/kurtosis moment ratios.
// var*var runs as low as ~1e-5 for low-amplitude (normal/ball) windows --
// EPS_WIDE (1/256 = 0.0039) is ~200x larger than that and was dominating
// the denominator outright, pinning kurtosis near its -3 floor regardless
// of the real distribution shape. Set to raw_feat_t's own smallest step
// (2^-24) -- small enough to be a true zero-guard, still ~168x smaller
// than the var*var values it needs to avoid distorting.
static const raw_feat_t EPS_MOMENT = (raw_feat_t)1.0 / (raw_feat_t)16777216.0;

// ---------------------------------------------------------------------------
// cplx_t arithmetic on raw_feat_t.
// ---------------------------------------------------------------------------
static inline cplx_t cadd(const cplx_t &a, const cplx_t &b) {
#pragma HLS INLINE
    return cplx_t((raw_feat_t)(a.re + b.re), (raw_feat_t)(a.im + b.im));
}
static inline cplx_t csub(const cplx_t &a, const cplx_t &b) {
#pragma HLS INLINE
    return cplx_t((raw_feat_t)(a.re - b.re), (raw_feat_t)(a.im - b.im));
}
static inline cplx_t cmul(const cplx_t &a, const cplx_t &b) {
#pragma HLS INLINE
    raw_feat_t r = (raw_feat_t)(a.re * b.re - a.im * b.im);
    raw_feat_t i = (raw_feat_t)(a.re * b.im + a.im * b.re);
    return cplx_t(r, i);
}

// ---------------------------------------------------------------------------
// Radix-2 iterative FFT (in place) on raw_feat_t-precision complex data.
// ---------------------------------------------------------------------------
static inline cplx_t twiddle_lookup(int idx, bool invert) {
#pragma HLS INLINE
    raw_feat_t wr = (raw_feat_t)raw_to_fixed(twiddle_re_q88[idx]);
    raw_feat_t wi_fwd = (raw_feat_t)raw_to_fixed(twiddle_im_q88[idx]);
    raw_feat_t wi = invert ? (raw_feat_t)(-wi_fwd) : wi_fwd;
    return cplx_t(wr, wi);
}

void fft_custom(cplx_t data[WINDOW_SIZE], bool invert) {
#pragma HLS INLINE off
    const int n = WINDOW_SIZE;

BITREV:
    for (int i = 1, j = 0; i < n; i++) {
#pragma HLS PIPELINE II=1
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) { j ^= bit; }
        j ^= bit;
        if (i < j) {
            cplx_t tmp = data[i];
            data[i] = data[j];
            data[j] = tmp;
        }
    }

STAGE_LOOP:
    for (int len = 2; len <= n; len <<= 1) {
        int stride = FFT_N / len;
    BLOCK_LOOP:
        for (int i = 0; i < n; i += len) {
        BUTTERFLY_LOOP:
            for (int k = 0; k < len / 2; k++) {
#pragma HLS PIPELINE II=1
                cplx_t w = twiddle_lookup(k * stride, invert);
                cplx_t u = data[i + k];
                cplx_t v = data[i + k + len / 2];
                cplx_t vw = cmul(v, w);
                data[i + k] = cadd(u, vw);
                data[i + k + len / 2] = csub(u, vw);
            }
        }
    }

    if (invert) {
        raw_feat_t inv_n = (raw_feat_t)1.0 / (raw_feat_t)n;
    NORM_FFT_LOOP:
        for (int i = 0; i < n; i++) {
#pragma HLS PIPELINE II=1
            data[i] = cplx_t((raw_feat_t)(data[i].re * inv_n), (raw_feat_t)(data[i].im * inv_n));
        }
    }
}

// ============================================================================
// Time-domain statistical features. Unchanged from the previous fix --
// this part is already matching Python closely.
// ============================================================================
void time_domain_features(fixed_t window[WINDOW_SIZE], raw_feat_t &rms, raw_feat_t &std_dev,
                           raw_feat_t &kurt, raw_feat_t &skewness, raw_feat_t &peak_to_peak,
                           raw_feat_t &crest_factor, raw_feat_t &shape_factor, raw_feat_t &impulse_factor)
{
    big_acc_t sum = 0, sum_sq = 0, sum_abs = 0;
    raw_feat_t max_val = (raw_feat_t)window[0], min_val = (raw_feat_t)window[0], max_abs = 0;

STAT_LOOP1:
    for (int i = 0; i < WINDOW_SIZE; i++) {
#pragma HLS PIPELINE II=1
        raw_feat_t v = (raw_feat_t)window[i];
        sum += v;
        sum_sq += v * v;
        raw_feat_t av = (v < 0) ? (raw_feat_t)(-v) : v;
        sum_abs += av;
        if (v > max_val) max_val = v;
        if (v < min_val) min_val = v;
        if (av > max_abs) max_abs = av;
    }

    raw_feat_t mean = (raw_feat_t)sum / WINDOW_SIZE;
    raw_feat_t mean_sq = (raw_feat_t)sum_sq / WINDOW_SIZE;
    raw_feat_t mean_abs = (raw_feat_t)sum_abs / WINDOW_SIZE;

    rms = (raw_feat_t)hls::sqrt((float)mean_sq);
    std_dev = (raw_feat_t)hls::sqrt((float)(mean_sq - mean * mean));
    peak_to_peak = max_val - min_val;

    raw_feat_t recip_mean_abs = (raw_feat_t)1.0 / (mean_abs + EPS_WIDE);
    crest_factor = max_abs / (rms + EPS_WIDE);
    shape_factor = rms * recip_mean_abs;
    impulse_factor = max_abs * recip_mean_abs;

    big_acc_t sum_cube = 0, sum_quad = 0;
STAT_LOOP2:
    for (int i = 0; i < WINDOW_SIZE; i++) {
#pragma HLS PIPELINE II=1
        raw_feat_t d = (raw_feat_t)window[i] - mean;
        raw_feat_t d2 = d * d;
        sum_cube += d2 * d;
        sum_quad += d2 * d2;
    }
    raw_feat_t var = mean_sq - mean * mean;
    raw_feat_t m3 = (raw_feat_t)sum_cube / WINDOW_SIZE;
    raw_feat_t m4 = (raw_feat_t)sum_quad / WINDOW_SIZE;
    raw_feat_t var_sqrt = (raw_feat_t)hls::sqrt((float)var);
    raw_feat_t var_pow1_5 = var * var_sqrt;
    skewness = m3 / (var_pow1_5 + EPS_MOMENT);
    kurt = (m4 / (var * var + EPS_MOMENT)) - (raw_feat_t)3.0;
}

// ============================================================================
// Frequency-bin helpers.
// FIX: freq_hz / df / center_freq must be raw_feat_t, NOT fixed_t.
// fixed_t is ap_fixed<16,8,...> -- only 8 integer bits, range +/-127.996.
// Hz-scale quantities here (up to FS/2 = 6000 Hz, and 2x-harmonic band
// centers of a few hundred Hz) blow straight through that ceiling and
// SATURATE. That saturation is what pinned spectral_centroid near ~127
// for every window regardless of class, and corrupted the band-energy
// bin selection for the higher harmonics (2x bpfi, 2x bsf).
// ============================================================================
int freq_to_bin(raw_feat_t freq_hz) {
#pragma HLS INLINE
    raw_feat_t df = (raw_feat_t)FS / (raw_feat_t)WINDOW_SIZE;
    return (int)(freq_hz / df + (raw_feat_t)0.5);
}

raw_feat_t band_energy(raw_feat_t magnitude[WINDOW_SIZE/2 + 1], raw_feat_t center_freq) {
#pragma HLS INLINE off
    int center_bin = freq_to_bin(center_freq);
    int bandwidth_bins = freq_to_bin((raw_feat_t)8.0);
    int lo = (center_bin - bandwidth_bins < 0) ? 0 : center_bin - bandwidth_bins;
    int hi = (center_bin + bandwidth_bins > WINDOW_SIZE/2) ? WINDOW_SIZE/2 : center_bin + bandwidth_bins;

    big_acc_t energy = 0;
BAND_LOOP:
    for (int b = 0; b <= WINDOW_SIZE/2; b++) {
#pragma HLS PIPELINE II=1
        if (b >= lo && b <= hi) energy += magnitude[b];
    }
    return (raw_feat_t)energy;
}

// ============================================================================
// Full feature extraction. features[] output is raw_feat_t throughout.
// ============================================================================
void extract_features(fixed_t window[WINDOW_SIZE], int rpm, raw_feat_t features[N_FEATURES])
{
#pragma HLS DATAFLOW

    raw_feat_t rms, std_dev, kurt, skewness, peak_to_peak, crest_factor, shape_factor, impulse_factor;
    time_domain_features(window, rms, std_dev, kurt, skewness, peak_to_peak,
                          crest_factor, shape_factor, impulse_factor);
    features[0] = rms;
    features[1] = std_dev;
    features[2] = kurt;
    features[3] = skewness;
    features[4] = peak_to_peak;
    features[5] = crest_factor;
    features[6] = shape_factor;
    features[7] = impulse_factor;

    static cplx_t fft_buf[WINDOW_SIZE];
FFT_IN_LOOP:
    for (int i = 0; i < WINDOW_SIZE; i++) {
#pragma HLS PIPELINE II=1
        fft_buf[i] = cplx_t((raw_feat_t)window[i], (raw_feat_t)0);
    }
    fft_custom(fft_buf, false);
    cplx_t *fft_out = fft_buf;

    static raw_feat_t raw_magnitude[WINDOW_SIZE/2 + 1];
RAW_MAG_LOOP:
    for (int b = 0; b <= WINDOW_SIZE/2; b++) {
#pragma HLS PIPELINE II=1
        raw_magnitude[b] = (raw_feat_t)hls::sqrt((float)(fft_out[b].re * fft_out[b].re
                                                        + fft_out[b].im * fft_out[b].im));
    }

    static cplx_t hilbert_freq[WINDOW_SIZE];
HILBERT_MASK_LOOP:
    for (int i = 0; i < WINDOW_SIZE; i++) {
#pragma HLS PIPELINE II=1
        if (i == 0 || i == WINDOW_SIZE / 2)
            hilbert_freq[i] = fft_out[i];
        else if (i < WINDOW_SIZE / 2)
            hilbert_freq[i] = cplx_t((raw_feat_t)(fft_out[i].re * (raw_feat_t)2.0),
                                      (raw_feat_t)(fft_out[i].im * (raw_feat_t)2.0));
        else
            hilbert_freq[i] = cplx_t(0, 0);
    }
    fft_custom(hilbert_freq, true);
    cplx_t *analytic = hilbert_freq;

    static raw_feat_t envelope[WINDOW_SIZE];
    big_acc_t env_sum = 0;
ENV_MAG_LOOP:
    for (int i = 0; i < WINDOW_SIZE; i++) {
#pragma HLS PIPELINE II=1
        raw_feat_t mag = (raw_feat_t)hls::sqrt((float)(analytic[i].re * analytic[i].re
                                                       + analytic[i].im * analytic[i].im));
        envelope[i] = mag;
        env_sum += mag;
    }
    raw_feat_t env_mean = (raw_feat_t)env_sum / WINDOW_SIZE;

    static cplx_t env_fft_buf[WINDOW_SIZE];
ENV_DEMEAN_LOOP:
    for (int i = 0; i < WINDOW_SIZE; i++) {
#pragma HLS PIPELINE II=1
        env_fft_buf[i] = cplx_t((raw_feat_t)(envelope[i] - env_mean), (raw_feat_t)0);
    }
    fft_custom(env_fft_buf, false);
    cplx_t *env_fft_out = env_fft_buf;

    static raw_feat_t env_magnitude[WINDOW_SIZE/2 + 1];
ENV_SPEC_LOOP:
    for (int b = 0; b <= WINDOW_SIZE/2; b++) {
#pragma HLS PIPELINE II=1
        env_magnitude[b] = (raw_feat_t)hls::sqrt((float)(env_fft_out[b].re * env_fft_out[b].re
                                                        + env_fft_out[b].im * env_fft_out[b].im));
    }

    // FIX: all Hz-scale quantities now raw_feat_t (24 integer bits), not
    // fixed_t (8 integer bits, saturates above +/-127.996). rpm can be
    // thousands, and 2x-harmonic band centers (2*bpfi, 2*bsf) run into the
    // hundreds of Hz -- both silently clipped before.
    raw_feat_t fr = (raw_feat_t)rpm / (raw_feat_t)60.0;
    raw_feat_t bpfo = (raw_feat_t)3.585 * fr;
    raw_feat_t bpfi = (raw_feat_t)5.415 * fr;
    raw_feat_t bsf  = (raw_feat_t)4.714 * fr;

    features[8]  = band_energy(env_magnitude, bpfo);
    features[9]  = band_energy(env_magnitude, bpfi);
    features[10] = band_energy(env_magnitude, bsf);
    features[11] = band_energy(env_magnitude, (raw_feat_t)2.0 * bpfo);
    features[12] = band_energy(env_magnitude, (raw_feat_t)2.0 * bpfi);
    features[13] = band_energy(env_magnitude, (raw_feat_t)2.0 * bsf);

    big_acc_t weighted_sum = 0, mag_sum = 0, energy_sum = 0;
    // FIX: df computed directly in raw_feat_t; freq = b * df computed
    // entirely in raw_feat_t with NO intermediate cast of the bin index
    // through fixed_t. The old line --
    //   raw_feat_t freq = (raw_feat_t)((fixed_t)b * df);
    // -- cast b (up to 1024) through fixed_t first, saturating at 127.996
    // for every bin above ~128 and pinning spectral_centroid near that
    // ceiling for every window regardless of actual spectral content.
    raw_feat_t df_wide = (raw_feat_t)FS / (raw_feat_t)WINDOW_SIZE;
SPEC_LOOP:
    for (int b = 0; b <= WINDOW_SIZE/2; b++) {
#pragma HLS PIPELINE II=1
        raw_feat_t freq = (raw_feat_t)b * df_wide;
        weighted_sum += freq * raw_magnitude[b];
        mag_sum += raw_magnitude[b];
        energy_sum += raw_magnitude[b] * raw_magnitude[b];
    }
    // FIX: divide while still in big_acc_t (32 integer bits -- headroom
    // to ~2.1e9), then narrow only the final ratio to raw_feat_t. The
    // previous version cast weighted_sum itself down to raw_feat_t (only
    // 24 integer bits, max ~8.39e6) before dividing -- for higher-energy
    // classes (inner, outer) weighted_sum genuinely exceeds that ceiling
    // and silently saturates, which is why centroid error grew with
    // signal amplitude (normal/ball fine, inner/outer badly clipped low).
    big_acc_t centroid_acc = weighted_sum / (mag_sum + (big_acc_t)EPS_WIDE);
    features[14] = (raw_feat_t)centroid_acc;                  // spectral_centroid
    features[15] = (raw_feat_t)energy_sum;                    // spectral_energy
}

// ============================================================================
// Dense network forward pass. Unchanged.
// ============================================================================
int dense_network_forward(raw_feat_t features[N_FEATURES])
{
    fixed_t norm_feat[N_FEATURES];
NORM_LOOP:
    for (int i = 0; i < N_FEATURES; i++) {
#pragma HLS PIPELINE II=1
        raw_feat_t mean_val = raw_to_widefixed(feat_mean_wide_q248[i]);
        raw_feat_t std_val  = raw_to_widefixed(feat_std_wide_q248[i]);
        raw_feat_t z = (features[i] - mean_val) / (std_val + EPS_WIDE);
        norm_feat[i] = (fixed_t)z;
    }

    fixed_t h1[HIDDEN1_SIZE];
LAYER1_OUT:
    for (int j = 0; j < HIDDEN1_SIZE; j++) {
#pragma HLS PIPELINE II=1
        acc_t acc = raw_to_fixed(dense1_bias[j]);
    LAYER1_IN:
        for (int i = 0; i < N_FEATURES; i++) {
#pragma HLS UNROLL factor=4
            acc += norm_feat[i] * raw_to_fixed(dense1_kernel[i][j]);
        }
        h1[j] = (acc > 0) ? (fixed_t)acc : (fixed_t)0;
    }

    fixed_t h2[HIDDEN2_SIZE];
LAYER2_OUT:
    for (int j = 0; j < HIDDEN2_SIZE; j++) {
#pragma HLS PIPELINE II=1
        acc_t acc = raw_to_fixed(dense2_bias[j]);
    LAYER2_IN:
        for (int i = 0; i < HIDDEN1_SIZE; i++) {
#pragma HLS UNROLL factor=4
            acc += h1[i] * raw_to_fixed(dense2_kernel[i][j]);
        }
        h2[j] = (acc > 0) ? (fixed_t)acc : (fixed_t)0;
    }

    fixed_t logits[N_CLASSES];
LAYER3_OUT:
    for (int j = 0; j < N_CLASSES; j++) {
#pragma HLS PIPELINE II=1
        acc_t acc = raw_to_fixed(dense3_bias[j]);
    LAYER3_IN:
        for (int i = 0; i < HIDDEN2_SIZE; i++) {
#pragma HLS UNROLL factor=4
            acc += h2[i] * raw_to_fixed(dense3_kernel[i][j]);
        }
        logits[j] = (fixed_t)acc;
    }

    int best_class = 0;
    fixed_t best_val = logits[0];
ARGMAX_LOOP:
    for (int j = 1; j < N_CLASSES; j++) {
#pragma HLS PIPELINE II=1
        if (logits[j] > best_val) { best_val = logits[j]; best_class = j; }
    }
    return best_class;
}

// ============================================================================
// Top-level function.
// ============================================================================
int bearing_fault_classify(fixed_t window[WINDOW_SIZE], int rpm)
{
#pragma HLS INTERFACE m_axi port=window offset=slave bundle=gmem depth=2048
#pragma HLS INTERFACE s_axilite port=rpm bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    raw_feat_t features[N_FEATURES];
    extract_features(window, rpm, features);

#ifndef __SYNTHESIS__
    std::cout << "  [DEBUG] features: ";
    for (int i = 0; i < N_FEATURES; i++) std::cout << (double)features[i] << " ";
    std::cout << std::endl;
#endif

    return dense_network_forward(features);
}
