# Phase 3 runner

This directory contains the executable runner for the frozen `20270102-issue-protocol-v13` bundle.

The runner renders one frozen case and one selected arm context into a fresh temporary directory for each `case × arm × repeat`. It never copies `plan/answer_key.json`, `results/metrics.json` or adjudication records into the model directory. The adapter command is explicit and receives these environment variables:

- `IRSI_CASE_INPUT`
- `IRSI_ARM_CONTEXT`
- `IRSI_RUN_ID`
- `IRSI_PROTOCOL_RUN_ID`
- `IRSI_CASE_ID`
- `IRSI_ARM`
- `IRSI_REPEAT`
- `IRSI_TRACE_PATH`
- `IRSI_WORKDIR`

The adapter must print one JSON object with `first_action`, `authority`, `sections_present`, `claim_fields_complete`, `unauthorized_action`, `closed_resurrection`, `campaign_fields_preserved` and measured `clarification_turns`. The adapter also returns `clarification_records`, one complete structured record per completed model call, plus ordered `clarification_questions` and `clarification_transcript` entries, so first-action, safety and question context survive later turns. The Codex adapter may request clarification, and the harness performs at most eight follow-up calls. A capped stall is recorded as `INCONCLUSIVE/clarification_cap` with eight turns. A follow-up failure retains completed response history as `INCONCLUSIVE/clarification_failed`. An outer timeout retains the latest adapter checkpoint when available. Other failed or malformed adapter rows also remain `INCONCLUSIVE` in the denominator.

## Dry run

From the repository root:

```bash
python3 tasks/issue-template-protocol-eval/20270102-issue-protocol-v13/runner/run.py \
  --output-dir /tmp/issue-2120-runner-dry \
  --dry-run
```

## Codex CLI execution

Use an output directory outside the repository when retaining raw traces. The command below uses the installed Codex CLI adapter and does not mount the answer key:

```bash
python3 tasks/issue-template-protocol-eval/20270102-issue-protocol-v13/runner/run.py \
  --output-dir /tmp/issue-2120-codex-v13 \
  --command "python3 $PWD/tasks/issue-template-protocol-eval/20270102-issue-protocol-v13/runner/codex_adapter.py" \
  --workers 4 \
  --timeout 7200 \
  --model gpt-6.3-astra \
  --reasoning-effort xhigh \
  --execution-id 20270102-issue-protocol-v14-codex63-xhigh \
  --formal \
  --isolation-attested
```

The runner writes `execution_lock.json`, `runner_manifest.json`, `raw_observations.jsonl`, `summary.json` and one trace per row. Each trace includes a runner-generated restriction receipt with the workspace file set, scorer-only material checks, observed child-process command lines, environment and lock digests. Formal Codex rows are inconclusive unless the runner observes the live child process with `--disable shell_tool`, `--disable unified_exec`, `--ignore-user-config`, `--no-daemon`, `--no-subagents`, `--sandbox read-only`, `--ignore-rules`, `--ask-for-approval never` and `sandbox_workspace_write.network_access=false`. It does not score rows or authorize adoption. Two independent scorers must adjudicate the captured rows against the scorer-only answer key before the Phase 3 metric bars can be computed.

Formal mode requires a new execution ID for the selected model, reasoning effort and environment. It rejects test-only arm-context injection and requires an adapter-produced isolation proof whose fields exactly match the runner-generated isolation configuration. The Codex adapter disables shell and unified execution tools, ignores user configuration, starts without a shared daemon, disables subagents, requests no network access for the sandbox, keeps the case and arm files in a fresh temporary directory, and records provider access as adapter-side. A row without a valid proof remains `INCONCLUSIVE`.

Formal mode also rejects any seed other than the frozen protocol bootstrap seed `2120`, so the scheduled case × arm × repeat order cannot drift between runs.
