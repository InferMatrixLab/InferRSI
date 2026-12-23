#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void hotspot(GM_ADDR input, GM_ADDR scale, GM_ADDR output) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int n = 768;
    GlobalTensor<float> X, W, Y;
    X.SetGlobalBuffer((__gm__ float*)input, n);
    W.SetGlobalBuffer((__gm__ float*)scale, n);
    Y.SetGlobalBuffer((__gm__ float*)output, n);
    LocalTensor<float> x(TPosition::VECIN, 0, n);
    LocalTensor<float> w(TPosition::VECIN, n * 4, n);
    LocalTensor<float> y(TPosition::VECOUT, n * 8, n);
    DataCopy(x, X, n);
    DataCopy(w, W, n);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Silu(y, x, n);
    PipeBarrier<PIPE_V>();
    Mul(y, y, w, n);
#ifdef INFERRSI_VALUE_FAULT
    PipeBarrier<PIPE_V>();
    Adds(y, y, 1.0f, n);
#endif
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(Y, y, n);
    PipeBarrier<PIPE_ALL>();
#ifdef INFERRSI_GUARD_FAULT
    ((__gm__ float*)output)[n] = 1.0f;
#endif
}
