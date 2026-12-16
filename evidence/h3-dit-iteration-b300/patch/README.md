# Code identity

The measured implementation is [94cdd8b](https://github.com/InferMatrixLab/InferRSI/commit/94cdd8bb32cf7da86a02721021f9ed0a3aa30d0a). The control uses [e15980e](https://github.com/InferMatrixLab/InferRSI/commit/e15980edce0b15cde1d9827b474a87d462fa8e8d) with exactly the registered H3 task directory and its registry entry from the measured commit. The common adapter is necessary because the base repository has no MiniMax-H3 engineering task.

The integration subsequently moved worker-only dependency injection from the generic benchmark child to a dedicated Apps subprocess. After the measurement, the worker also began broadcasting every five seconds during idle waits so other ranks do not wait on one long collective. The frozen worker computation, candidate functions and scoring rules remain unchanged. The original task digest list is intentionally tied to the measured revision.

The two reviewed panel patches come from the [published pilot](https://github.com/InferMatrixLab/omni-rsi-bench/tree/2b684874bf3dc792f49e792217a2b5832aebad08/evidence/pilot). The negative controls are generated deterministically by the panel driver. Fresh search sources never serve as inputs to the other arm.
