# InferRSI Box

Box controls an exclusively owned Python worker through a versioned local JSON
channel. The initial profile supports registered synchronous Python functions
and direct methods in managed source modules. Registration names any retained
aliases. Installing a candidate assigns new code to those same function
objects, so a retained alias or bound method sees the new body.

A `Lab` owns the fixed parent source, starts the process, binds its startup
identity to the control channel, and verifies the whole old process domain is
empty before respawn. `Box` serializes commands and validates receipts. The
worker's `Endpoint` verifies the effective source and code objects and manages
the patch stack. The Harness supplies lifecycle and cleanup when it owns a
service. A Lab can route `check` through its engine's workload path and return
the same receipt with actual participant witnesses.

## Architecture

点击图中的模块卡片展开说明，再次点击即可收起。

<!-- Keep module images inside picture so GitHub leaves them clickable inside the summary. -->
<table>
<thead>
<tr><th colspan="5">调用与控制</th></tr>
</thead>
<tbody>
<tr>
<td width="26%" valign="top">

<details name="box-module">
<summary><picture><img src="../../../docs/assets/box-architecture-modules/caller.png" width="110" alt="调用方"></picture></summary>

调用方使用 `Box(lab)` 读取源码、安装补丁、运行检查、撤销补丁或重置。重试时用同一个 `operation_id`，用 `expected` 绑定目标实例和激活。通过 `accept_evidence()` 提交的检查回执必须已结算，且属于当前激活。

实现入口为 [Box 公共接口](control.py)。

</details>

</td>
<td width="4%" align="center" valign="top">→</td>
<td width="29%" valign="top">

<details name="box-module">
<summary><picture><img src="../../../docs/assets/box-architecture-modules/box.png" width="145" alt="Box 控制器"></picture></summary>

Box 串行发送命令，校验回执与操作、实例和激活的对应关系，再更新当前身份和补丁记录。遇到回执超时、参与方丢失或回执不一致时，返回 `in_doubt` 并暂停接收后续操作，直到完成受验证的重启。

实现位于 [control.py](control.py)。

</details>

</td>
<td width="4%" align="center" valign="top">→</td>
<td width="37%" valign="top">

<details name="box-module">
<summary><picture><img src="../../../docs/assets/box-architecture-modules/lab.png" width="125" alt="Lab · 进程管理"></picture></summary>

Lab 持有固定的起始源码和工作进程域。它通过 `start()` 返回启动身份，用支持截止时间的 `exchange()` 收发命令，并由 `cleanup()` 确认旧进程域已清空。Box 通过 Lab 完成清理后重启。

接口位于 [control.py](control.py)，原生服务的进程管理实现在 [owned.py](repos/vllm_common/owned.py)。

</details>

</td>
</tr>
<tr><th colspan="3">命令与回执</th><th colspan="2">可选引擎适配</th></tr>
<tr>
<td colspan="3" valign="top">

<details name="box-module">
<summary><picture><img src="../../../docs/assets/box-architecture-modules/protocol.png" width="160" alt="本地 JSON 协议 · 命令与回执"></picture></summary>

`Command` 携带协议版本、操作 ID、预期身份、截止时间和载荷。身份包含实例、代际和激活，回执校验检查它们是否与已发出的命令对应。单个模块的 UTF-8 源码上限为 256 KiB，协议帧上限为 2 MiB。

实现位于 [protocol.py](protocol.py)。

</details>

</td>
<td colspan="2" valign="top">

<details name="box-module">
<summary><picture><img src="../../../docs/assets/box-architecture-modules/adapters.png" width="206" alt="可选引擎适配 · vLLM-Ascend 与 vLLM-Omni"></picture></summary>

原生服务适配器实现 Lab，并把 Box 管理命令送到相应参与方。适配器还可经已准入的原生工作负载路径运行检查，并把真实的参与方见证汇入回执。

入口见 [vLLM-Ascend](repos/vllm_ascend/README.md) 和 [vLLM-Omni](repos/vllm_omni/README.md)。

</details>

</td>
</tr>
<tr><th colspan="5">↕ 受管工作进程</th></tr>
<tr>
<td colspan="5" valign="top">

<details name="box-module">
<summary><picture><img src="../../../docs/assets/box-architecture-modules/endpoint.png" width="235" alt="Endpoint · 准入与分发"></picture></summary>

Endpoint 在工作进程内解析命令并核对身份、截止时间和重复请求。它从受管模块读取有效源码，将写操作交给事务日志，并为已注册的工作负载运行检查。检查前后都会验证受管绑定。

实现位于 [endpoint.py](endpoint.py)。

</details>

</td>
</tr>
<tr><th colspan="3">补丁事务</th><th colspan="2">执行见证</th></tr>
<tr>
<td valign="top">

<details name="box-module">
<summary><picture><img src="../../../docs/assets/box-architecture-modules/patch-spec.png" width="134" alt="PatchSpec · 补丁定义"></picture></summary>

`PatchSpec` 描述候选模块、完整候选源码、基线哈希和目标绑定。显式列出目标时沿用函数体替换规则，空目标列表启用结构发现。多个模块编辑可用 `CompoundPatchSpec` 作为一次操作提交。

实现位于 [patch.py](patch.py)。

</details>

</td>
<td align="center" valign="top">→</td>
<td valign="top">

<details name="box-module">
<summary><picture><img src="../../../docs/assets/box-architecture-modules/transaction.png" width="150" alt="TransactionLog · 补丁事务"></picture></summary>

事务日志先准备各模块的候选计划，再在已验证的安全点应用变更并更新补丁栈。它利用检查点处理部分失败，也能撤销栈顶补丁，或撤销指定补丁及其后继补丁。

实现位于 [transaction.py](kernel/transaction.py)。

</details>

</td>
<td colspan="2" valign="top">

<details name="box-module">
<summary><picture><img src="../../../docs/assets/box-architecture-modules/witness.png" width="176" alt="WitnessWindow · 执行见证"></picture></summary>

`check` 执行已注册的工作负载，并返回输出与各目标的命中记录。`WitnessWindow` 计算请求前后的线程安全计数差，Python 命中来自 AST 插桩，代码指纹使用未插桩的字节码。

实现位于 [witness.py](kernel/witness.py)。

</details>

</td>
</tr>
<tr>
<td valign="top">

<details name="box-module">
<summary><picture><img src="../../../docs/assets/box-architecture-modules/managed-module.png" width="161" alt="ManagedModule · 受管模块"></picture></summary>

受管模块记录生效源码、已登记的绑定和代码指纹。准备阶段解析、编译且检查候选源码。应用函数体编辑时可在同一函数对象上替换代码，已登记的别名和绑定方法仍引用该对象。

实现位于 [swap.py](kernel/swap.py)。

</details>

</td>
<td></td>
<td valign="top">

<details name="box-module">
<summary><picture><img src="../../../docs/assets/box-architecture-modules/journal.png" width="161" alt="Journal · 逆序恢复"></picture></summary>

Journal 记录由 Box 写入的属性和命名空间条目及其前后值。撤销时先确认当前值仍与记录一致，再按逆序写回并验证原值。恢复无法核验时，事务进入 `in_doubt`。

实现位于 [journal.py](kernel/journal.py)。

</details>

</td>
<td colspan="2" valign="top">

<details name="box-module">
<summary><picture><img src="../../../docs/assets/box-architecture-modules/triton.png" width="176" alt="Triton JIT · 启动与编译见证"></picture></summary>

受支持的 Triton 补丁会刷新相关编译和调优缓存。执行检查可以在 Python 命中之外返回内核启动与编译缓存见证。撤销用快照恢复原有 JIT 状态。

实现位于 [jit.py](kernel/jit.py)。

</details>

</td>
</tr>
</tbody>
</table>

<details>
<summary>查看完整连线图</summary>

![InferRSI Box 架构图。控制端经版本化本地 JSON 通道向工作进程发送命令并接收回执。Endpoint 将补丁交给事务内核，并采集已注册工作负载的运行见证。可选的引擎适配提供原生服务和工作负载路由。](../../../docs/assets/box-architecture-zh-CN.png)

</details>

The five operations are available through `inferrsi.box.control.Box`.

| Operation | Behavior |
| --- | --- |
| `source(module)` | Returns effective source, its hash, observed bindings, and active patch IDs. |
| `install(patch)` | Installs a full-module `PatchSpec` against its worker and effective base. |
| `check(workload, payload)` | Runs an admitted workload and records output and per-target hits for that request. |
| `uninstall(patch_id=None)` | Reverses the top patch or the selected patch and its successors. |
| `reset(kind="state")` | Clears declared state and preserves installed code. Use `"respawn"` to verify process cleanup and start the fixed parent. |

Pass `operation_id` to retry the same admitted command and `expected` to
bind it to a specific instance and activation. Every committed mutation and
verified reversal advances the generation and creates a fresh activation.
`accept_evidence(receipt)` admits only a settled check from the current
activation. Call `close()` when finished and inspect its cleanup result.

Box parses and compiles candidates in `prepare`. It resolves imports and
decorators from already loaded namespaces or staged declarations without
running them. During commit, new functions use the actual module dictionary
as their global namespace. A journal restores prior object identities on
uninstall or rollback, including the inverse of a partially settled group
uninstall.

- A nonempty `targets` list keeps the original body-only admission, including
  unchanged signatures, defaults, decorators, closures, and module bindings.
  Omit `targets` on the wire or pass `targets=()` for structural discovery.
  Box applies the enrolled target policy to the discovered definitions.
- Structural edits support compatible function signatures and defaults,
  declared constants, imports from loaded or same-patch modules, and added
  functions and methods. Supported auxiliary classes and decorators use
  verified construction semantics. A surviving reference to a removed method
  must resolve to a callable fallback. Box also checks ordinary Python fallback
  signatures for unambiguous direct calls with fixed argument counts and names.
  In-place constructor or JIT signature changes, direct JIT deletion, and
  unresolved cold imports require a restart.
  To switch a JIT signature in a live process, add a renamed kernel and update
  the wrapper in the same patch.
- `PatchSpec(action="create", base_hash=None, targets=())` creates a dotted,
  previously unused module in memory. `CompoundPatchSpec` orders staged
  dependencies before their callers and retires them in reverse. CPU workers
  opt in through an `Endpoint` `create_module_policy` callback returning the
  approved virtual source path. Native adapters derive that approval from
  their module allowlist or prefixes and source roots.

The Lab declares reset items, admits trusted candidate sources, and owns
quiescence. Each managed workload stays within its admitted lifetime. Python
witnesses count AST-inserted hits and keep the canonical `code_hash`. Native
JIT witnesses report launches and compiled cache entries. Source receipts
include a deterministic `structure_hash`, and mutation receipts include
`structure_hashes` by module. The native coordinator checks those hashes
across worker ranks. Box controls registered Python bindings and the reset
items declared by the Lab.

The protocol limits a module's UTF-8 source to 256 KiB and a frame to 2 MiB.
If the participant is lost or a receipt is incomplete, late, or inconsistent,
the controller returns `in_doubt` and closes admission until verified respawn.

Run `python -m pytest tests/box` to verify the CPU profile. The subprocess
suite uses a private local socket on POSIX and the Harness foreground process
supervisor.

For native vLLM serving with eager Ascend workers, see the
[vLLM-Ascend adapter](repos/vllm_ascend/README.md#native-vllm-serving).
For native `vllm serve --omni` Diffusion serving on Ascend NPU, see the
[vLLM-Omni adapter](repos/vllm_omni/README.md).
