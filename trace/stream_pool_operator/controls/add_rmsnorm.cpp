#include "kernel_operator.h"
extern "C" __global__ __aicore__ void hotspot(GM_ADDR input, GM_ADDR residual, GM_ADDR scale) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __gm__ float* x = (__gm__ float*)input;
    __gm__ float* r = (__gm__ float*)residual;
    __gm__ float* w = (__gm__ float*)scale;
#ifdef INFERRSI_VALUE_FAULT
    constexpr float eps = 1.0f;
#else
    constexpr float eps = 0.000001f;
#endif
    for (int row = 0; row < 2; ++row) {
        float sum = 0;
        for (int j = 0; j < 16; ++j) {
            int i = row * 16 + j;
            float v = x[i] + r[i];
            sum += v * v;
        }
        float rms = sqrt(sum / 16.0f + eps);
        for (int j = 0; j < 16; ++j) {
            int i = row * 16 + j;
            float v = x[i] + r[i];
            r[i] = v;
            x[i] = v * w[j] / rms;
        }
    }
#ifdef INFERRSI_GUARD_FAULT
    r[32] = 1.0f;
#endif
}
