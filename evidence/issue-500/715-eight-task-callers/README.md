# #715 首批八个 Task 旧包验收回执

本回执固定到 8 个旧引用和精确修订，逐次保存命令参数、退出码及标准输出和错误流的字节数与 SHA-256。由原始的 210 个进程回执重算了 420 份原始流。回执以可辨识的执行入口替代本机绝对路径，并保留全部选择参数。 [逐项回执](receipt.json)

- 官方 v0.3.4 wheel、Codex 和 WorkSwarm 共完成 96 次原生调用，完整 L1、紧凑 L1、固定原文和固定 Record 共 32 组响应，三种安装逐组同字节。八份 Task 原文也在四份官方发布资产中按归档成员名核对。 [官方发布资产](https://github.com/InferMatrixLab/InferRSI/releases/expanded_assets/v0.3.4)
- 实际共享候选 `70bce0ed` 的 wheel 完成 64 次调用。24 次返回 `unavailable_revision`，40 次返回命令错误，完整旧包交付 0/8。16 次显式 L3 对照也记录在内。 [实际共享候选安装](https://github.com/InferMatrixLab/InferRSI/blob/9acdd744ee3ac3cdb32fe529d105b1b94483e751/evidence/issue-500/70bce0ed-installed-acceptance/README.md)
- 使用本地试验授权的隔离 wheel 完成 50 次调用。八个旧引用各验证 716 个有序成员，合计 5,728 项原路径与字节，预算少 1 字节均拒绝交付。同批的 32 次单项验证及两次缺选择器拒绝也已记录。隔离安装只测试本地已安装库。

#715 正式处置仍为 0/107。对这八项，待逐条确认原受众、宿主、允许的读取操作和分发依据，核对共同的 715 个资源及各自的 Record，并在获准的发布包中复验。若选择替换或退役，在相应引用上记录内容负责人的决定、替换目标及通知。 [验收口径](https://github.com/InferMatrixLab/InferRSI/issues/715#issuecomment-7216601173)
