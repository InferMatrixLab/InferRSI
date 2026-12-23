#include "kernel_operator.h"
extern "C" __global__ __aicore__ void hotspot(GM_ADDR input, GM_ADDR scale, GM_ADDR output) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __gm__ float* x = (__gm__ float*)input;
    __gm__ float* w = (__gm__ float*)scale;
    __gm__ float* y = (__gm__ float*)output;
#ifdef INFERRSI_VALUE_FAULT
    constexpr float sign = 1.0f;
#else
    constexpr float sign = -1.0f;
#endif
    for (int j = 0; j < 2048; ++j) {
        int i = j / 64 * 128 + j % 64;
        y[i] = x[i] * w[j] + sign * x[i + 64] * w[j + 2048];
        y[i + 64] = x[i + 64] * w[j] + x[i] * w[j + 2048];
    }
#ifdef INFERRSI_GUARD_FAULT
    y[4096] = 1.0f;
#endif
}
