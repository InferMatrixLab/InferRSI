#include "kernel_operator.h"
extern "C" __global__ __aicore__ void hotspot(GM_ADDR input, GM_ADDR scale, GM_ADDR output) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __gm__ float* x = (__gm__ float*)input;
    __gm__ float* w = (__gm__ float*)scale;
    __gm__ float* y = (__gm__ float*)output;
    float sum = 0;
    for (int i = 0; i < 2048; i++) sum += x[i] * x[i];
#ifdef INFERRSI_VALUE_FAULT
    constexpr float eps = 1.0f;
#else
    constexpr float eps = 0.000001f;
#endif
    float rms = sqrt(sum / 2048.0f + eps);
    for (int i = 0; i < 2048; i++) y[i] = x[i] * w[i] / rms;
#ifdef INFERRSI_GUARD_FAULT
    y[2048] = 1.0f;
#endif
}
