#include "kernel_operator.h"
extern "C" __global__ __aicore__ void hotspot(GM_ADDR query, GM_ADDR keys, GM_ADDR values,
                                             GM_ADDR lengths, GM_ADDR mask, GM_ADDR output) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __gm__ float* q = (__gm__ float*)query;
    __gm__ float* k = (__gm__ float*)keys;
    __gm__ float* v = (__gm__ float*)values;
    __gm__ int32_t* len = (__gm__ int32_t*)lengths;
    __gm__ int32_t* keep = (__gm__ int32_t*)mask;
    __gm__ float* y = (__gm__ float*)output;
    for (int b = 0; b < 2; ++b) {
        float total = 0, a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (int t = 0; t < 4; ++t) {
            if (t >= len[b] || !keep[b * 4 + t]) continue;
            int offset = (b * 4 + t) * 4;
            float dot = 0;
            for (int d = 0; d < 4; ++d) dot += q[b * 4 + d] * k[offset + d];
            float weight = 1;
            for (int j = 8; j > 0; --j) weight = 1.0f + (dot * 0.125f) * weight / float(j);
            weight *= weight;
            weight *= weight;
            total += weight;
            a0 += weight * v[offset];
            a1 += weight * v[offset + 1];
            a2 += weight * v[offset + 2];
            a3 += weight * v[offset + 3];
        }
        if (total == 0) continue;
        y[b * 4] = a0 / total;
        y[b * 4 + 1] = a1 / total;
        y[b * 4 + 2] = a2 / total;
        y[b * 4 + 3] = a3 / total;
    }
#ifdef INFERRSI_VALUE_FAULT
    y[0] += 1.0f;
#endif
#ifdef INFERRSI_GUARD_FAULT
    y[8] = 1.0f;
#endif
}
