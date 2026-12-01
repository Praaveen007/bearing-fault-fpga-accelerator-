"""
features_ref.py - NumPy reference of the deployed pipeline: the 16 features
with the definitions of the final HLS code (Vitis HLS project bearing_pynq,
the IP in the implemented Vivado design), and the 16-64-32-4 dense network.

In floating point these definitions reproduce the features that the final
design's C simulation prints for the 10 hardware test vectors (see
pc/check_against_csim.py) and the class of all 10 vectors. The hardware
works in fixed point (spec_feat_t, ap_fixed<32,18>, in the FFT path), so its
features differ slightly from these; agreement with the board is per class,
not bit for bit, and a window close to a decision boundary can differ. The
HLS C simulation (hls/tb_testset.cpp) is the exact model of the hardware.

arm_baseline.c implements the same definitions in C; change both files
together if the HLS code changes.

Feature order (Table II of the paper):
  0 RMS            4 peak-to-peak      8  E(BPFO)     12 E(2*BPFI)
  1 std. dev.      5 crest factor      9  E(BPFI)     13 E(2*f_B)
  2 excess kurt.   6 shape factor      10 E(f_B)      14 spectral centroid (Hz)
  3 skewness       7 impulse factor    11 E(2*BPFO)   15 total spectral energy

Definitions that matter (all as in the HLS code):
  * kurtosis is EXCESS kurtosis, m4 / var^2 - 3
  * crest, shape, impulse divide by (rms + 2^-8) or (mean|x| + 2^-8)
  * band "energy" = SUM OF MAGNITUDES |E[k]| over every bin whose frequency
    k * df lies within f_c - 8 Hz .. f_c + 8 Hz, ends included (two or three
    bins at df = 5.86 Hz). The July 2026 code used the nearest bin +/- 1
    instead; the final code and the training features use the 8 Hz window.
  * centroid and total energy use the raw window's spectrum (no mean
    removal), one-sided bins 0..1024; total energy = sum |X[k]|^2
  * f_B = 4.714 f_r is the ball-fault frequency (2 x BSF)
"""
import numpy as np

FS = 12000.0          # sampling rate, Hz
N = 2048              # window length
DF = FS / N           # bin spacing, 5.859375 Hz
EPS = 1.0 / 256.0     # divide-by-zero guard used by the HLS code
EPS_MOMENT = 2.0 ** -24

K_BPFO = 3.585        # multiples of the shaft frequency f_r, SKF 6205-2RS
K_BPFI = 5.415
K_FB = 4.714          # ball-fault frequency f_B = 2 x BSF

FREQS = np.arange(N // 2 + 1) * DF
_H = np.zeros(N)
_H[0] = 1.0
_H[N // 2] = 1.0
_H[1:N // 2] = 2.0
BAND_HZ = 8.0                       # half-width of each fault band


def band(mag, fc):
    """Sum of magnitudes over the bins within fc +/- 8 Hz (ends included)."""
    sel = (FREQS >= fc - BAND_HZ) & (FREQS <= fc + BAND_HZ)
    return mag[sel].sum()


def extract(x, rpm):
    """16 features of one 2048-sample window at shaft speed rpm."""
    w = np.asarray(x, dtype=np.float64)
    mean = w.mean()
    msq = np.mean(w * w)
    a = np.abs(w)
    mabs = a.mean()
    rms = np.sqrt(msq)
    var = msq - mean * mean
    std = np.sqrt(var)
    d = w - mean
    d2 = d * d
    m3 = np.mean(d2 * d)
    m4 = np.mean(d2 * d2)
    mxa = a.max()

    X = np.fft.fft(w)                                   # raw window, no mean removal
    mag = np.abs(X[:N // 2 + 1])
    env = np.abs(np.fft.ifft(X * _H))                   # Hilbert envelope
    E = np.fft.fft(env - env.mean())
    emag = np.abs(E[:N // 2 + 1])
    fr = rpm / 60.0

    return np.array([
        rms, std,
        m4 / (var * var + EPS_MOMENT) - 3.0,
        m3 / (var * np.sqrt(var) + EPS_MOMENT),
        w.max() - w.min(),
        mxa / (rms + EPS), rms / (mabs + EPS), mxa / (mabs + EPS),
        band(emag, K_BPFO * fr), band(emag, K_BPFI * fr), band(emag, K_FB * fr),
        band(emag, 2 * K_BPFO * fr), band(emag, 2 * K_BPFI * fr), band(emag, 2 * K_FB * fr),
        np.sum(FREQS * mag) / (mag.sum() + EPS),
        np.sum(mag * mag),
    ])


def standardize(features, mu, sigma):
    return (features - mu) / (sigma + EPS)


def mlp(features, W1, b1, W2, b2, W3, b3, mu, sigma):
    """Float dense network (the ARM software baseline). Returns the class index."""
    z = standardize(features, mu, sigma)
    h1 = np.maximum(z @ W1 + b1, 0.0)
    h2 = np.maximum(h1 @ W2 + b2, 0.0)
    return int(np.argmax(h2 @ W3 + b3))


def _q(x, wl, il):
    """ap_fixed<wl, il, AP_RND, AP_SAT>: round half up, saturate."""
    f = wl - il
    v = np.floor(np.asarray(x, dtype=np.float64) * 2.0 ** f + 0.5)
    return np.clip(v, -2.0 ** (wl - 1), 2.0 ** (wl - 1) - 1) / 2.0 ** f


def mlp_q88(features, W1, b1, W2, b2, W3, b3, mu, sigma):
    """Hardware arithmetic: Q8.8 activations and weights, ap_fixed<32,16>
    accumulator rounded to Q8.8 once per neuron. Returns the class index."""
    a = _q(standardize(features, mu, sigma), 16, 8)
    for i, (W, b) in enumerate(((W1, b1), (W2, b2), (W3, b3))):
        a = _q(_q(a @ _q(W, 16, 8) + _q(b, 16, 8), 32, 16), 16, 8)
        if i < 2:
            a = np.maximum(a, 0.0)
    return int(np.argmax(a))
