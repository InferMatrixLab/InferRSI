#include "kernel_operator.h"
extern "C" __global__ __aicore__ void hotspot(GM_ADDR lhs, GM_ADDR rhs,
                                             GM_ADDR bias, GM_ADDR output) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __gm__ float* a = (__gm__ float*)lhs;
    __gm__ float* b = (__gm__ float*)rhs;
    __gm__ float* c = (__gm__ float*)bias;
    __gm__ float* y = (__gm__ float*)output;
    for (int j = 0; j < 4; ++j) {
        float sum = c[j];
        for (int k = 0; k < 8; ++k) sum += a[k] * b[k * 4 + j];
        y[j] = sum;
    }
#ifdef INFERRSI_VALUE_FAULT
    y[0] += 1.0f;
#endif
#ifdef INFERRSI_GUARD_FAULT
    y[4] = 1.0f;
#endif
}
