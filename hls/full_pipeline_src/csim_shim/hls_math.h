// C-simulation stand-in for Vitis HLS hls_math.h (only hls::sqrt is used)
#ifndef HLS_MATH_SHIM_H
#define HLS_MATH_SHIM_H
#include <cmath>
namespace hls { inline float sqrt(float x) { return std::sqrt(x); } }
#endif
