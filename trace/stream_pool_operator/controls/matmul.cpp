#include "kernel_operator.h"
extern "C" __global__ __aicore__ void hotspot(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR output) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __gm__ float* a = (__gm__ float*)lhs;
    __gm__ float* b = (__gm__ float*)rhs;
    __gm__ float* y = (__gm__ float*)output;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 5; ++j) {
            float sum = 0;
            for (int k = 0; k < 3; ++k) sum += a[i * 3 + k] * b[k * 5 + j];
            y[i * 5 + j] = sum;
        }
    }
#ifdef INFERRSI_VALUE_FAULT
    y[0] += 1.0f;
#endif
#ifdef INFERRSI_GUARD_FAULT
    y[10] = 1.0f;
#endif
}
