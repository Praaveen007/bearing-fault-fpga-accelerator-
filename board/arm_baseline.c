/*
 * arm_baseline.c - software baseline of the bearing-fault pipeline for the
 * ARM Cortex-A9 of the Zynq-7000 (PYNQ-Z2). Same 16 features and 16-64-32-4
 * dense network as the accelerator, in float32 (moment sums in double, the
 * software counterpart of the accelerator's wide accumulators).
 *
 * One timed call = window already in memory -> class index, the same
 * boundary the accelerator is timed at (paper Section V-E).
 *
 * Feature definitions follow the final HLS code (Vitis HLS project
 * bearing_pynq): excess kurtosis, band "energy" = sum of envelope-spectrum
 * MAGNITUDES over the bins within f_c +/- 8 Hz, centroid and total energy
 * from the raw (not mean-removed) spectrum. features_ref.py is the NumPy twin.
 *
 * Build on the board:
 *   gcc -O3 -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard -ffast-math \
 *       -o arm_baseline arm_baseline.c -lm
 *
 * Run pinned to one core (data_dir is written by arm_benchmark.py):
 *   taskset -c 1 ./arm_baseline data_dir                  # latency + accuracy
 *   taskset -c 1 ./arm_baseline data_dir --dump-features  # also features_c.f32
 *   taskset -c 1 ./arm_baseline data_dir --hold 60        # back-to-back, read the power meter
 *   taskset -c 1 ./arm_baseline data_dir --paced 60       # one window per 170.7 ms, read the meter
 *
 * data_dir must contain:
 *   windows.f32  N x 2048 float32      rpm.i32     N int32
 *   labels.i32   N int32               model.f32   3332 float32:
 *     W1[16*64] b1[64] W2[64*32] b2[32] W3[32*4] b3[4] mu[16] sigma[16]
 *   (W stored row-major as [in][out], the Keras Dense layout)
 *
 * If a feature definition differs from your training code, change it here
 * AND in features_ref.py.
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N        2048
#define LOG2N    11
#define FS       12000.0f
#define NFEAT    16
#define H1       64
#define H2       32
#define NCLS     4
#define BAND_HZ  8.0f
#define NMODEL   (NFEAT * H1 + H1 + H1 * H2 + H2 + H2 * NCLS + NCLS + NFEAT + NFEAT)
#define PI_D     3.14159265358979323846

#define EPS      (1.0 / 256.0)          /* divide-by-zero guard, as in the HLS code */
#define EPS_MOM  (1.0 / 16777216.0)     /* 2^-24, for the moment ratios */

/* Characteristic-frequency multipliers of f_r, SKF 6205-2RS (CWRU drive end),
 * as used in the HLS code. K_FB is the ball-fault frequency f_B = 2 x BSF. */
#define K_BPFO 3.585f
#define K_BPFI 5.415f
#define K_FB   4.714f

static float cos_t[N / 2], sin_t[N / 2];
static int rev_t[N];

static void fft_init(void)
{
    for (int k = 0; k < N / 2; k++) {
        cos_t[k] = (float)cos(2.0 * PI_D * k / N);
        sin_t[k] = (float)sin(2.0 * PI_D * k / N);
    }
    for (int i = 0; i < N; i++) {
        int r = 0;
        for (int b = 0; b < LOG2N; b++)
            if (i & (1 << b))
                r |= 1 << (LOG2N - 1 - b);
        rev_t[i] = r;
    }
}

/* In-place iterative radix-2 FFT; inverse = 1 scales by 1/N. */
static void fft(float *re, float *im, int inverse)
{
    for (int i = 0; i < N; i++) {
        int j = rev_t[i];
        if (j > i) {
            float t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    const float sgn = inverse ? 1.0f : -1.0f;
    for (int len = 2; len <= N; len <<= 1) {
        const int half = len >> 1, step = N / len;
        for (int i = 0; i < N; i += len) {
            for (int k = 0; k < half; k++) {
                const float wr = cos_t[k * step], wi = sgn * sin_t[k * step];
                const int a = i + k, b = a + half;
                const float tr = re[b] * wr - im[b] * wi;
                const float ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
    }
    if (inverse) {
        const float s = 1.0f / N;
        for (int i = 0; i < N; i++) { re[i] *= s; im[i] *= s; }
    }
}

/* Sum of |E[k]| over every bin whose frequency k*df lies within fc +/- 8 Hz,
 * ends included, as in the final HLS band_energy() (two or three bins). */
static float band_energy(const float *mag, float fc)
{
    const float df = FS / N, lo_f = fc - BAND_HZ, hi_f = fc + BAND_HZ;
    int lo = (int)(lo_f / df) - 1, hi = (int)(hi_f / df) + 1;
    if (lo < 0) lo = 0;
    if (hi > N / 2) hi = N / 2;
    float e = 0.0f;
    for (int k = lo; k <= hi; k++) {
        const float f = k * df;
        if (f >= lo_f && f <= hi_f) e += mag[k];
    }
    return e;
}

static void features(const float *x, float rpm, float *f)
{
    static float re[N], im[N], env[N], emag[N / 2 + 1];

    /* time domain: pass 1 sums and extremes, pass 2 central moments */
    double s = 0.0, s2 = 0.0, sabs = 0.0;
    float mx = x[0], mn = x[0], pk = 0.0f;
    for (int i = 0; i < N; i++) {
        const float v = x[i], a = fabsf(v);
        s += v; s2 += (double)v * v; sabs += a;
        if (v > mx) mx = v;
        if (v < mn) mn = v;
        if (a > pk) pk = a;
    }
    const double mean = s / N, msq = s2 / N, mabs = sabs / N;
    const double var = msq - mean * mean, rms = sqrt(msq), sd = sqrt(var);
    double m3 = 0.0, m4 = 0.0;
    for (int i = 0; i < N; i++) {
        const double d = x[i] - mean, d2 = d * d;
        m3 += d2 * d; m4 += d2 * d2;
    }
    m3 /= N; m4 /= N;
    f[0] = (float)rms;
    f[1] = (float)sd;
    f[2] = (float)(m4 / (var * var + EPS_MOM) - 3.0);      /* excess kurtosis */
    f[3] = (float)(m3 / (var * sd + EPS_MOM));
    f[4] = mx - mn;
    f[5] = (float)(pk / (rms + EPS));
    f[6] = (float)(rms / (mabs + EPS));
    f[7] = (float)(pk / (mabs + EPS));

    /* raw spectrum of the window (no mean removal), one-sided bins 0..N/2 */
    for (int i = 0; i < N; i++) { re[i] = x[i]; im[i] = 0.0f; }
    fft(re, im, 0);
    double num = 0.0, den = 0.0, tot = 0.0;
    const float df = FS / N;
    for (int k = 0; k <= N / 2; k++) {
        const float p = re[k] * re[k] + im[k] * im[k], mag = sqrtf(p);
        num += (double)(k * df) * mag;
        den += mag;
        tot += p;
    }
    f[14] = (float)(num / (den + EPS));
    f[15] = (float)tot;

    /* analytic signal: keep DC and Nyquist, double positive bins, zero negative */
    for (int k = 1; k < N / 2; k++) { re[k] *= 2.0f; im[k] *= 2.0f; }
    for (int k = N / 2 + 1; k < N; k++) { re[k] = 0.0f; im[k] = 0.0f; }
    fft(re, im, 1);

    /* envelope, mean removed, then envelope spectrum magnitude */
    double em = 0.0;
    for (int i = 0; i < N; i++) {
        env[i] = sqrtf(re[i] * re[i] + im[i] * im[i]);
        em += env[i];
    }
    em /= N;
    for (int i = 0; i < N; i++) { re[i] = (float)(env[i] - em); im[i] = 0.0f; }
    fft(re, im, 0);
    for (int k = 0; k <= N / 2; k++) emag[k] = sqrtf(re[k] * re[k] + im[k] * im[k]);

    const float fr = rpm / 60.0f;
    f[8]  = band_energy(emag, K_BPFO * fr);
    f[9]  = band_energy(emag, K_BPFI * fr);
    f[10] = band_energy(emag, K_FB * fr);
    f[11] = band_energy(emag, 2.0f * K_BPFO * fr);
    f[12] = band_energy(emag, 2.0f * K_BPFI * fr);
    f[13] = band_energy(emag, 2.0f * K_FB * fr);
}

static int classify(const float *feat, const float *w)
{
    const float *W1 = w,              *b1 = W1 + NFEAT * H1;
    const float *W2 = b1 + H1,        *b2 = W2 + H1 * H2;
    const float *W3 = b2 + H2,        *b3 = W3 + H2 * NCLS;
    const float *mu = b3 + NCLS,      *sg = mu + NFEAT;
    float z[NFEAT], h1[H1], h2[H2], o[NCLS];

    for (int i = 0; i < NFEAT; i++) z[i] = (feat[i] - mu[i]) / (sg[i] + (float)EPS);
    for (int j = 0; j < H1; j++) {
        float acc = b1[j];
        for (int i = 0; i < NFEAT; i++) acc += z[i] * W1[i * H1 + j];
        h1[j] = acc > 0.0f ? acc : 0.0f;
    }
    for (int j = 0; j < H2; j++) {
        float acc = b2[j];
        for (int i = 0; i < H1; i++) acc += h1[i] * W2[i * H2 + j];
        h2[j] = acc > 0.0f ? acc : 0.0f;
    }
    for (int j = 0; j < NCLS; j++) {
        float acc = b3[j];
        for (int i = 0; i < H2; i++) acc += h2[i] * W3[i * NCLS + j];
        o[j] = acc;
    }
    int best = 0;
    for (int j = 1; j < NCLS; j++) if (o[j] > o[best]) best = j;
    return best;
}

static void *read_file(const char *dir, const char *name, size_t *bytes)
{
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    fseek(fp, 0, SEEK_END);
    long n = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    void *buf = malloc((size_t)n);
    if (!buf || fread(buf, 1, (size_t)n, fp) != (size_t)n) {
        fprintf(stderr, "cannot read %s\n", path);
        exit(1);
    }
    fclose(fp);
    *bytes = (size_t)n;
    return buf;
}

static void write_file(const char *dir, const char *name, const void *buf, size_t bytes)
{
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *fp = fopen(path, "wb");
    if (!fp || fwrite(buf, 1, bytes, fp) != bytes) { fprintf(stderr, "cannot write %s\n", path); exit(1); }
    fclose(fp);
}

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Run back-to-back (period 0) or one window per period, for `seconds`. */
static void run_for(const float *X, const int32_t *rpm, int n, const float *w,
                    double seconds, double period)
{
    float feat[NFEAT];
    long count = 0;
    double busy = 0.0;
    const double t_end = now_s() + seconds;
    fprintf(stderr, "running for %.0f s - read the power meter now\n", seconds);
    while (now_s() < t_end) {
        const double t0 = now_s();
        const int i = (int)(count % n);
        features(X + (size_t)i * N, (float)rpm[i], feat);
        volatile int c = classify(feat, w);
        (void)c;
        count++;
        const double t1 = now_s();
        busy += t1 - t0;
        if (period > 0.0) {
            const double wait = period - (t1 - t0);
            if (wait > 0.0) {
                struct timespec ts = { (time_t)wait, (long)((wait - (time_t)wait) * 1e9) };
                nanosleep(&ts, NULL);
            }
        }
    }
    printf("{\"mode\": \"%s\", \"seconds\": %.1f, \"windows\": %ld, \"busy_fraction\": %.4f}\n",
           period > 0.0 ? "paced" : "hold", seconds, count, busy / seconds);
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s data_dir [--dump-features] [--hold S | --paced S]\n", argv[0]);
        return 1;
    }
    const char *dir = argv[1];
    int dump = 0;
    double hold = 0.0, paced = 0.0;
    for (int a = 2; a < argc; a++) {
        if (!strcmp(argv[a], "--dump-features")) dump = 1;
        else if (!strcmp(argv[a], "--hold") && a + 1 < argc) hold = atof(argv[++a]);
        else if (!strcmp(argv[a], "--paced") && a + 1 < argc) paced = atof(argv[++a]);
        else { fprintf(stderr, "unknown argument %s\n", argv[a]); return 1; }
    }

    size_t bx, br, bl, bm;
    float *X = read_file(dir, "windows.f32", &bx);
    int32_t *rpm = read_file(dir, "rpm.i32", &br);
    int32_t *lab = read_file(dir, "labels.i32", &bl);
    float *w = read_file(dir, "model.f32", &bm);
    const int n = (int)(bx / (sizeof(float) * N));
    if (br != n * sizeof(int32_t) || bl != n * sizeof(int32_t) || bm != NMODEL * sizeof(float)) {
        fprintf(stderr, "file sizes do not match: %d windows, model %zu floats (expected %d)\n",
                n, bm / sizeof(float), NMODEL);
        return 1;
    }
    fft_init();

    if (hold > 0.0) { run_for(X, rpm, n, w, hold, 0.0); return 0; }
    if (paced > 0.0) { run_for(X, rpm, n, w, paced, (double)N / 12000.0); return 0; }

    float *F = malloc(sizeof(float) * NFEAT * (size_t)n);
    int32_t *pred = malloc(sizeof(int32_t) * (size_t)n);
    double *dt = malloc(sizeof(double) * (size_t)n);

    for (int i = 0; i < n && i < 10; i++)          /* warm-up: caches, page faults */
        features(X + (size_t)i * N, (float)rpm[i], F);

    int correct = 0;
    for (int i = 0; i < n; i++) {
        const double t0 = now_s();
        features(X + (size_t)i * N, (float)rpm[i], F + (size_t)i * NFEAT);
        pred[i] = classify(F + (size_t)i * NFEAT, w);
        dt[i] = now_s() - t0;
        correct += pred[i] == lab[i];
    }

    write_file(dir, "preds_c.i32", pred, sizeof(int32_t) * (size_t)n);
    if (dump) write_file(dir, "features_c.f32", F, sizeof(float) * NFEAT * (size_t)n);

    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += dt[i];
    qsort(dt, (size_t)n, sizeof(double), cmp_double);
    const double med = dt[n / 2], p99 = dt[(int)(0.99 * (n - 1))];
    printf("{\"implementation\": \"ARM A9, C\", \"windows\": %d, \"median_us\": %.1f, "
           "\"p99_us\": %.1f, \"mean_us\": %.1f, \"accuracy\": %.4f}\n",
           n, med * 1e6, p99 * 1e6, sum / n * 1e6, (double)correct / n);
    return 0;
}
