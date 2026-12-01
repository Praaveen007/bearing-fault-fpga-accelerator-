// tb_testset.cpp - Vitis HLS testbench that classifies every test window and
// prints "ACCURACY <correct> <total>" for collect_sweep.py.
//
// Matches the final full-pipeline code (Vitis HLS project bearing_pynq):
//   int bearing_fault_classify(fixed_t window[WINDOW_SIZE], int rpm);
// If your final top function differs, edit the marked line.
//
// Reads the binaries that board/arm_benchmark.py writes into arm_data/:
//   windows.f32 (N x 2048 float32), rpm.i32 (N int32), labels.i32 (N int32)
// The data folder is passed as argv[1] (sweep_precision.tcl does this).
// Each sample is converted exactly as the board driver does it,
// int16 = round(x * 256), then bit-copied into fixed_t like the existing
// bearing_fault_hls_tb.cpp.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "bearing_fault_hls.h"

static const int WIN = 2048;

template <typename T>
static std::vector<T> read_all(const char *dir, const char *name)
{
    char path[1024];
    std::snprintf(path, sizeof path, "%s/%s", dir, name);
    std::vector<T> v;
    FILE *fp = std::fopen(path, "rb");
    if (!fp) { std::printf("cannot open %s\n", path); return v; }
    std::fseek(fp, 0, SEEK_END);
    long bytes = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    v.resize(bytes / sizeof(T));
    if (std::fread(v.data(), sizeof(T), v.size(), fp) != v.size()) v.clear();
    std::fclose(fp);
    return v;
}

int main(int argc, char **argv)
{
    const char *dir = argc > 1 ? argv[1] : ".";
    std::vector<float> X = read_all<float>(dir, "windows.f32");
    std::vector<int32_t> rpm = read_all<int32_t>(dir, "rpm.i32");
    std::vector<int32_t> lab = read_all<int32_t>(dir, "labels.i32");
    const int n = (int)lab.size();
    if (n == 0 || (int)X.size() != n * WIN || (int)rpm.size() != n) {
        std::printf("input files missing or inconsistent\n");
        return 1;
    }

    static fixed_t window[WIN];
    int correct = 0;
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < WIN; k++) {
            long q = std::lrint((double)X[(size_t)i * WIN + k] * 256.0);   // round half to even
            if (q > 32767) q = 32767;
            if (q < -32768) q = -32768;
            fixed_t w;
            w.range(15, 0) = ap_int<16>((int)q).range(15, 0);
            window[k] = w;
        }
        int c = bearing_fault_classify(window, rpm[i]);     // EDIT if your top function differs
        correct += (c == lab[i]);
        if ((i + 1) % 200 == 0) std::printf("  %d / %d windows\n", i + 1, n);
    }
    std::printf("ACCURACY %d %d\n", correct, n);
    return 0;
}
