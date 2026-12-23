#include "kernel_operator.h"
extern "C" __global__ __aicore__ void hotspot(GM_ADDR input, GM_ADDR logits, GM_ADDR experts,
                                             GM_ADDR offsets, GM_ADDR tokens, GM_ADDR output) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __gm__ float* x = (__gm__ float*)input;
    __gm__ float* scores = (__gm__ float*)logits;
    __gm__ int32_t* selected = (__gm__ int32_t*)experts;
    __gm__ int32_t* starts = (__gm__ int32_t*)offsets;
    __gm__ int32_t* ids = (__gm__ int32_t*)tokens;
    __gm__ float* y = (__gm__ float*)output;
    int slot = 0;
    for (int e = 0; e < 3; ++e) {
        starts[e] = slot;
        for (int t = 0; t < 4; ++t) {
            float score = scores[t * 3 + e];
            int rank = 0;
            for (int j = 0; j < 3; ++j) {
                float other = scores[t * 3 + j];
                if (other > score || (other == score && j < e)) ++rank;
            }
            if (rank >= 2 || slot >= 8) continue;
            selected[t * 2 + rank] = e;
            ids[slot] = t;
            for (int d = 0; d < 4; ++d) y[slot * 4 + d] = x[t * 4 + d];
            ++slot;
        }
    }
    starts[3] = slot;
#ifdef INFERRSI_VALUE_FAULT
    ids[0] = 3;
#endif
#ifdef INFERRSI_GUARD_FAULT
    y[32] = 1.0f;
#endif
}
