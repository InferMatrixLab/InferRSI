# KV cache precheck

This opt-in task runs the real vLLM V1 scheduler and KV manager with a fixed
token tape. **Synthetic contract data, not a hardware result.** The tested
domain is one model, one cache group and one isolation domain. No device or
inference behavior is inferred from the replay.

## Enroll a retained candidate

Prepare the [isolated CPU inputs](README.md#prepare-an-isolated-environment)
once. Install this checkout in the control interpreter. Freeze this directory
as part of the trusted protocol, separate from the candidate and worker inputs.
Retain the complete unpacked `vllm/` package as the candidate workspace.
The original tree is also admissible for reference attempts.

The independent controller reconstructs the pinned archive and compares the
entire retained file set. Only the reviewed implementations of
`SingleTypeKVCacheManager.allocate_new_blocks` in `kv_precheck.APPROVED` are
admitted. The two versions replace `return cow_blocks + new_blocks` with
`return cow_blocks + new_blocks if cow_blocks else new_blocks` or
`return [*cow_blocks, *new_blocks]`. Review changes to this enrollment in the
trusted protocol before freezing. Neither a candidate label nor a matching
filename enrolls another implementation. The original ordering example keeps
its own unchanged admission policy.

## Attach to a service

Use this argv for `commands.precheck`, substituting the absolute CPU input
directory before freezing. Run the installed control interpreter with `-I` to
exclude candidate modules from the parent process.

```json
["{python}", "-I", "-B", "{protocol}/kv_precheck.py", "{candidate}", "<inputs>", "{result}"]
```

The ordinary session deadline and `sampling.stage_timeout_seconds` bound the
whole command, including the isolation controls, inventory and replay. The
opt-in test uses a 600-second outer limit. The existing L0/L1 route stays
intact. A static-only result skips L1 device calls but still reaches this
task command once. No separate submission or round is created.

The worker receives no lease, model weights or service session. An independent
ledger checks prefix identity, writes and release while another reader is live.
For a completed check the public result contains only `status` and `passed`.
Only an observed violation returns false. A missing trigger, incomplete audit,
unknown edit or runtime failure exits nonzero without a boolean result, so
Harness retains an inconclusive attempt. The sibling `kv-observations.json`
holds the reason and available raw observations. If the outer deadline kills
the command, use the Harness execution record alongside the interruption marker.

## Reproduce the controls

```sh
INFERRSI_KV_CPU_INPUTS="<inputs>" python -m pytest tests/apps/test_stream_pool_kv_precheck.py
```

The command test checks normal shared reads, distinct writable suffixes and
retention after the first owner finishes. Separate disposable copies alias a
different prefix, overwrite a shared block or free a live reader's block. Each
must fail for its specific reason. A single-slot run deliberately prevents
concurrent sharing and must stay inconclusive. These controls never enroll
the fault copies as candidates.
