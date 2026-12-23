#include "kernel_operator.h"
extern "C" __global__ __aicore__ void hotspot(GM_ADDR input, GM_ADDR positions,
                                             GM_ADDR cache, GM_ADDR output) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __gm__ float* x = (__gm__ float*)input;
    __gm__ int64_t* pos = (__gm__ int64_t*)positions;
    __gm__ float* table = (__gm__ float*)cache;
    __gm__ float* y = (__gm__ float*)output;
#ifdef INFERRSI_VALUE_FAULT
    constexpr float sign = 1.0f;
#else
    constexpr float sign = -1.0f;
#endif
    for (int token = 0; token < 4; ++token) {
        int64_t p = pos[token];
        if (p < 0 || p >= 4) continue;
        for (int head = 0; head < 2; ++head) {
            for (int j = 0; j < 4; ++j) {
                int i = (token * 2 + head) * 8 + j;
                int k = int(p) * 8 + j;
                y[i] = x[i] * table[k] + sign * x[i + 4] * table[k + 4];
                y[i + 4] = x[i + 4] * table[k] + x[i] * table[k + 4];
            }
        }
    }
#ifdef INFERRSI_GUARD_FAULT
    y[64] = 1.0f;
#endif
}
