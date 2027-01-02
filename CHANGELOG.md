# Changelog

## [Unreleased]

### Changed

- **Breaking for archive paths and Python callers** (Refs #1816).
  Published campaign bundles move from `evidence/<id>/` to
  [`trace/evidence/<id>/`](trace/evidence/README.md). Pair the updated
  checkout with the matching package and update scripts and links.
  `inferrsi.contracts.evidence.campaign_evidence_root(repo, id)`
  now returns `repo / "trace" / "evidence" / id`. Use the repository root as
  the first argument. Replay pinned runs with their original revision.
  `inferrsi evidence init --directory` and session-local output paths are unchanged.

- Knowledge commands (Refs #1815). Use `knowledge find` for installed navigation,
  `knowledge find --records` for `knowledge list` and `knowledge read ID --metadata`
  for `knowledge show ID`. Replace `catalog-select Q` with `knowledge find Q --catalog`
  and its selection step with `knowledge read --catalog Q --selection FILE`.
  Use `knowledge read --id ID` for `collect --id ID`, `knowledge read ID --format markdown`
  for `context --id ID` and `knowledge read ID --resource PATH --revision REV --output FILE`
  for `resource ID PATH --revision REV --output FILE`. The seven old forms, including
  `knowledge navigation`, stay compatible for at least one full release cycle.
  Remove each only in an approved breaking release once active in-tree calls
  have migrated, known hosts pass, historical replay works, downstream owners
  confirm migration and maintainers explicitly approve removal. Maintainers
  will set the earliest eligible release before shipping. Short `find` and `read`
  stay supported. Session directory browsing and file citations keep their existing gate.

- **Breaking change targeted for v0.5.0** (Refs #1244). Replace
  `inferrsi skills [--root DIR] enter NAME` with `inferrsi read --task NAME
  [--root DIR]`. Keep any `--native` and `--target-*` flags on the new command.
  The retired command exits 2 with migration guidance. Update the CLI and
  navigation together and use `task_read_args` in place of `enter_args`.

- **Breaking for source checkouts** (Refs #1402). Repository commands moved
  into task directories. Update scripts and checkouts together using the
  [command map](tools/README.md). Run `python -m tools.skill_eval.compare`
  and `python -m tools.skill_eval.pr` for comparisons and PR automation.
  Frozen reports use their original trusted revision. Installed `inferrsi`
  commands and published evidence keep their existing contracts.

- The Qwen Nightly relay rejects unchanged optimization submissions. General
  project sessions continue to accept intentional A/A controls.
- External knowledge reads use `inferrsi read` (Refs #1223). Replace
  `cannbot read <locator>` with `read --locator <locator>` and
  `mindie explain --input FILE` with `read --input FILE`. Search results
  provide `read_args` for pinned reads, including managed sessions. Archived
  commands remain readable in historical traces.

### Added

- Packaged tasks can opt into [UCB direction selection](docs/guides/optimization-direction-policy.md)
  after a search plateau (Refs #947). Use `session start benchmark --direction-policy policy.json
  --round-mode up_to`. Both `session round` and `session exclude-mechanism` cite the current
  `--direction-receipt` and `--mechanism-id`. An exclusion requires evidence and costs no
  attempt. The summary reports effective UCB exposures and an independent round-robin replay.
  `tools/experiments/direction_alpha_replay.py` compares exploration coefficients on synthetic rewards.
- A service-reuse round can cite a local Read receipt with
  `session round --knowledge-ref` (Refs #893). Use a receipt from the same
  session and the current reference epoch. An invalid citation is refused
  before the round reserves a slot or starts a candidate. Each attempt,
  including a retry, stores its own citations. `session status` shows the
  latest attempt's citations for each round.
- `tools/phibench_ab.py` runs a Φ-Bench A/B batch with one command: it draws
  tasks in the suite's type mix, runs plain Codex and Codex + InferRSI per task
  in an isolated run directory, retries unfinished arms on `--resume`, and
  prints one score with the scored set's selfcheck/calibration/empty-patch
  quality and the sensitivity of the score to those inclusions. It exits
  non-zero for an unfinished or partially scored run unless `--allow-partial`
  is given. See [one-command Φ-Bench A/B](docs/benchmarks/phibench-one-command.md).
- `inferrsi benchmarks external list|run|selfcheck` runs a Φ-Bench task and scores it
  with the suite's own grader (Refs #688, slice 1). It lands the `noop`, `negative` or
  `oracle` control, a candidate patch or one agent command, captures the patch and
  judges the controls against the suite's documented expectations. The `docker`
  executor delegates to the suite runner; the `rootless` executor replays the task
  image layout under proot for hosts without Docker and records what it did not
  replay. See [public benchmarks](docs/benchmarks/public-benchmarks.md).
- `benchmarks external run --mode agent` keeps the suite's `tests/` and `solution/`
  out of the agent's step (the suite mounts them only for grading), forwards named
  environment variables with `--agent-env` and bounds the agent step with the
  task's own `[agent] timeout_sec`. Like the suite runner, it grades an agent that
  failed or timed out on the tree it left and marks a timed-out grader
  `verifier_timed_out`; that run has status `verifier_timeout` and exits 1 even when
  the grader wrote a reward (the raw score stays in `result.json` for audit), and a
  control judged on it is `INCONCLUSIVE`; a run with no readable
  reward is `no_reward` and exits 1, and steps without a `timeout_sec` use the
  suite runner's defaults, read from `task.toml` with the suite's own TOML parser;
  the rootless agent step cannot see the suite clone and
  cannot leave files for the grading step under `/tests` or `/logs/verifier`.

### Fixed

- Session commands no longer re-parse the runtime's Python sources on every runtime-identity
  check (Refs #862). The import closure of each source is cached by its exact bytes, so a
  changed file is still parsed again and the frozen-runtime refusal is unchanged. Each check
  took about one second, and service commands run it about twice.
- Six Apps defects from the 2026-11-23 repository review (Refs #595, group 2):
  - CUDA inspection and qualification share one whole-token device-model match, so
    `--device-model L4` no longer accepts an `L40S`.
  - `benchmarks compare --action status` marks a trial whose job evidence cannot be read
    as blocked instead of failing the whole command, as `report` already did.
  - Delivery after `final` exports from the session root Harness committed under, so a
    session reached through a symlinked directory publishes its report.
  - The service-reuse dashboard page carries the generator marker the writer checks, so
    it can be refreshed in place. A page written before this fix has no marker: write
    the refreshed dashboard to a new output path or remove the old page first.
  - `campaign import-search` unwraps shell options before `-c` and a leading `env`, on
    either OS's path style. Other shells, script files and options it cannot read now
    count as incomplete coverage instead of a complete record with no retrieval.
  - The read agent records `agent.failed` when the workspace has no `task.json` or
    contains a symbolic link.
- `tools/submit_optimization_record.py` now prints the reason for a rejected push remote
  and for its other fixed workflow checks (Refs #806). The remote needs exactly one push
  URL that names `github.com` directly. SSH host aliases, including aliases produced by
  `insteadOf`, are still rejected; the
  [record skill](.agents/skills/submit-optimization-record/SKILL.md) shows how to set
  a direct push URL. Errors that can carry paths or payloads stay generic.

### Added

- A `musa` platform backend and a `vllm_musa` repository pack cover Moore
  Threads MUSA text-LLM and Omni serving. `doctor --backend musa` runs a
  `pymtml` probe inside the target Python; the probe does not depend on a
  preinstalled vendor CLI such as `mthreads-gmi`, and it records
  `MUSA_VISIBLE_DEVICES`, `torch_musa`, `torchada`, `mate`, `mthreads-ml-py`
  and `vllm-musa` with the run. `--repo-type vllm_musa`
  admits `llm.decode`, `llm.serving`, `diffusion.image_generation`,
  `diffusion.video_generation` and `audio.tts`. Three source-derived records and
  one skill state the device-identity boundary (MTML answers with physical ids
  and is unaffected by `MUSA_VISIBLE_DEVICES` while `torch.musa` remaps), the
  `torchada` dispatch boundary, and the Omni image's pinned dependency set.
  Every descriptor stays unverified, the records carry
  `locally_verified: false`, and this change claims no MUSA result.
- The DeepSeek Harness plugin's test-environment form offers `MUSA` beside GPU
  and NPU, so a session can start a campaign on the backend the CLI now accepts
  instead of only naming a generic GPU.

### Changed

- The ready-lane `full-check` job runs the suite on four `pytest-xdist` workers and
  reports the 30 slowest tests (Refs #862). The `dev` extra pins `pytest-xdist==3.8.0`.
  Tests marked `serial` run afterwards in one process; see [tests](tests/README.md).
  The job now times out after 30 minutes.
- Rename the internal Harness service Profile receipt module from `serving._profile` to
  `serving.profile_receipt`. Profile receipts and offline replay retain their existing format.
- The Python `inferrsi.harness.api.Harness` wrapper is retired (Refs #766).
  Replace `Harness.allocate(...)` with `inferrsi.harness.records.allocate_attempt(...)`,
  `Harness.execute(spec)` with `inferrsi.harness.executor.execute_attempt(store, target, spec, ...)`,
  and `Harness.read(...)` with `RunStoreReader.read(attempt_id, record_version)` from
  `inferrsi.harness.records`. Pass the existing artifact and evidence callbacks
  as keyword arguments to `execute_attempt`. Existing CLI syntax and stored attempt
  identities continue to work.

- Import `run_session` and its operation-specific requests from `inferrsi.harness.manager`.
  The former `inferrsi.harness.optimization_session.session_command` accepted parsed CLI
  arguments. Python hosts now pass a request such as `StartProjectSession`,
  `EvaluateSessionRound` or `SessionStatus` and supply the same ports as Apps.
  For a retained plan, rounds and final assessment, use `manager.read_session_records`
  in place of `inferrsi.harness.optimization.read_records`.

- Import parallel round scheduling from `inferrsi.harness.manager`. The former
  `inferrsi.harness.parallel_round` operations `prepare`, `submit`, `ticket_status`,
  `serve_ticket` and `close_round` map to `prepare_parallel_round`,
  `submit_parallel_ticket`, `parallel_ticket_status`, `serve_parallel_ticket` and
  `close_parallel_round`. The command-line subcommands and persisted tickets keep their
  existing names.

- For native agent sessions, import `prepare_agent_session`, `bind_agent_session`,
  `dispatch_agent_session`, `record_agent_session`, `agent_session_status` and
  `AGENT_TERMINAL_STATES` from `inferrsi.harness.manager`. They replace `prepare`,
  `bind`, `dispatch`, `record`, `status` and `TERMINAL` in `inferrsi.harness.agent_sessions`.
- Import `session_runtime_identity` from `inferrsi.harness.manager` to read the installed
  source fingerprint used by ordinary sessions and benchmark comparisons.
- For ordinary projects, import `prepare_project` and `execute_ordinary` from
  `inferrsi.harness.executor`. The former `inferrsi.harness.project` operations
  `prepare`, `steps`, `inspect_step` and `assess` are now `executor.prepare_project`,
  `evaluator.project_steps`, `evaluator.inspect_project_step` and `evaluator.assess_project`.
  Use `executor.validate_project` and `executor.PROJECT_DECISIONS` for the former
  `project.validate` and `project.DECISIONS`. Import paired statistics and explanation helpers from `inferrsi.harness.evaluator`
  in place of `inferrsi.harness.measurement`. Packaged tasks retain their own scoring rules.

- Import `prepare_task_protocol`, `run_task_protocol` and `TaskProtocolError` from
  `inferrsi.harness.executor`. They replace `prepare`, `run` and `TaskProtocolError`
  in the former `inferrsi.harness.task_protocol` module. Each operation uses the
  frozen task resources and the same isolated child process protocol.

- Import `launch_server`, `stop_server`, `post_json` and `ImageProtocol` from
  `inferrsi.harness.executor`. This replaces the published
  `inferrsi.harness.serving.server` (launch and stop), `inferrsi.harness.serving.http`
  (JSON transport) and `inferrsi.harness.serving.image` (image requests) modules.
  Managed service callers import `prepare_service` and `execute_service_attempt` from
  `inferrsi.harness.executor`, and `service_assessment` and `service_settlement_reason`
  from `inferrsi.harness.evaluator`. The former `harness.project_service` and
  `harness.service_evidence` modules have been removed.

- Import the four-port AB/BA loop with `from inferrsi.harness.manager import run_experiment`.
  The former `inferrsi.harness.runner` module was removed. The `inferrsi run` CLI and
  `inferrsi.apps.legacy.run.run_experiment` continue to supply the four port bindings.

- Apps module retirement (0.3.4). Use the [documented replacements](docs/apps-module-migrations.json).
  The public evaluation API remains at `inferrsi.apps.api`. See the
  [migration instructions](docs/guides/module-layout.md#apps-modules-and-retired-imports) for
  script entries, retained pickles and frozen runs.

- Harness storage clients now import `RunStore` and `RunStoreReader` from
  `inferrsi.harness.records`. Import `request_digest` from
  `inferrsi.harness.executor` and `PublicError`, `PartialExecutionFacts` and
  `PUBLIC_ERROR_CODES` from `inferrsi.harness.api`. The former `harness.run_store`,
  `harness.execution_spec` and `harness.errors` paths have been removed. Existing
  store roots retain their namespace, object references and exact record versions.

- Import `LocalCpuTarget` from `inferrsi.harness.executor`. Its former
  `inferrsi.harness.api` entry was removed. Hosts continue to import `Harness`
  from `inferrsi.harness.api`.
- Import `prepare_generation`, `read_prepared_binding`, `project_prepared_binding`
  and `verify_prepared_binding` from `inferrsi.harness.executor`. These replace
  `harness.generation.prepare_generation` and `harness.prepared_binding`'s
  `read`, `project` and `verify`. They accept the same specs and artifact readers.
- Hosts execute a prepared spec through `Harness.execute` from `inferrsi.harness.api`.
  The former `harness.execution_service`, `harness.entry_code`, `harness.input_binding`
  and `harness.evidence_capture` implementations now live inside Executor.
  The source modules `candidates`, `confinement`, `skill_evaluation` and `artifact_sandbox`
  moved from `inferrsi.harness` to `inferrsi.harness.executor` with their in-tree callers.
- Service recovery uses `process_group_empty` from `inferrsi.harness.executor`.
  Local process supervision, launch records and device leases live under
  `harness.executor`; the three former root modules were removed.
- The external trial runner moved from `harness.trials.external` to
  `harness.executor.trials.external` for apps that inject single-command trials.
- Import `Verdict` and `parse_verdict` from `inferrsi.contracts.claim`.
  The former `inferrsi.harness` exports have been removed.

- `inferrsi benchmarks compare` keeps every attempt of an arm (Refs #509, P1.1). The new
  `--action retry --trial <id>` opens a fresh attempt with its own job and workspace after a
  collected, terminal attempt. The collected attempt stays as evidence, and no campaign is renamed.
  Retry is never automatic. It is refused while the current attempt is uncollected or not terminal,
  and when it is an eligible completed result. The report adds an **Attempts and wall time** table:
  attempts, failed attempts with their statuses, the successful campaign wall, and the total wall
  from the first attempt's start to the last attempt's end. An attempt's start and end come from
  the optional `native_session_window` in its terminal host observation, never from campaign or
  receipt times; without it the total wall is unknown with a reason. A collected attempt keeps its
  recorded status, eligibility and gaps when its job or campaign no longer re-reads. Failed attempts
  count only that recorded classification. The report marks the attempt as not re-verified,
  shows the re-read status and eligibility separately, and treats its cost as unknown. Such an
  attempt also has no successful campaign wall. Tokens across attempts stay unknown unless every
  attempt has a complete session export. The pure rule is
  `benchmark.comparison.attempt_accounting`. The verdict still reads each arm's latest attempt,
  including its campaign `wall_seconds`, and is unchanged. So is Harness failure classification.
  A collected trial whose job is gone now reports as unverifiable (`blocked`), not `pending`.
  Each attempt is collected once: repeating `--action collect` for it returns the first record
  with `already_collected: true` and writes no new snapshot, so it cannot change the recorded
  classification or make a recorded eligible completion retryable.
  Every operation strictly checks the plan, retained collection digests and each trial's current
  runtime copy. Each collection reference, current or archived, must name its own regular file
  under the experiment's `collections/` before it is read, and the record's `id` must be its
  owning trial and its `attempt` the attempt the reference stands for, so references exchanged
  between trials or between attempts of one trial are refused. Each collection record now names
  its attempt; a record or reference written before retries existed carries none and is
  attempt 1. At most 2 MiB are read from a record, whatever its size when opened. An earlier
  attempt's runtime copy is checked only in report, for that attempt: a
  missing or changed copy is that attempt's re-read gap with unknown cost, and the report is still
  generated. Retry copies the current, verified runtime.
  Experiments prepared earlier load unchanged: attempt 1 keeps the existing job and workspace paths.
- `inferrsi.harness.scenarios` is now `inferrsi.harness.trials` (Refs #558). Its one
  module, `external.py`, runs an external command as one trial and retains its record
  (`execute_trial`, `collect_trial_checks`); it holds no scenario logic and is the same
  for every model. There is no forwarding module or alias, and the import gate fails any
  import of the old package name, with or without a file behind it.
  - The optimization session's runtime identity now hashes `harness/trials/external.py`
    instead of `harness/scenarios/external.py`. A benchmark or AB/BA session planned before
    this change, whose plan carries that identity, is refused before `status`, `recover` or
    any other operation runs, and none of its files change. Resume such a session with the
    runtime that planned it. Service-reuse campaigns are dispatched before this check, so
    the rename does not change how they resume.
    `tests/fixtures/optimization-session/pre-trials-rename-session/` is a real session of
    that kind, and its README records the paired-wheel recovery.
- The `inferrsi.infra` and `inferrsi.model` packages are removed (Refs #498, slices 3b, 4
  and 5). There is no forwarding module or alias, and the import gate fails any import of
  either package name, with or without a file behind it.
  - `inferrsi.infra.artifacts` is now `inferrsi.apps.artifacts`. Apps owns this copy with
    the same function source as the Harness and Benchmark copies, and
    `tests/repository/test_artifact_helper_copies.py` keeps the three equal. `apps/delivery/`, the
    tools, the examples and the tests import it. The Apps copy and `harness/artifact_primitives.py`
    use the same `.session.lock` file lock, so a Harness writer and an Apps export exclude
    each other across processes.
  - `inferrsi.model.anthropic_agent`, `anthropic_edit_agent` and `request_guard` are now
    `inferrsi.apps.integrations.anthropic.*`. Only the two path-valued `SOURCE` constants
    changed. `tools/skill_eval_compare.py` hashes the new files as controllers, so a new
    comparison plan binds them; an existing plan keeps its recorded identities. The
    Messages worker still loads its adjacent `request_guard.py` by file location.
  - The optimization session's runtime identity no longer hashes `infra/artifacts.py`.
    A session planned before this change is refused before `status`, `recover` or any other
    operation runs, and its plan is not changed. Resume such a session with the runtime that
    planned it, as for the serving move.
  - The package now holds exactly `apps`, `benchmark`, `contracts`, `harness`, `knowledge`
    and `resources`. `tests/test_package_root_inventory.py` fails a returning `infra/` or
    `model/`, a new sibling package and a missing one.
  - The Windows host job now compares the Harness copy with the Apps copy and runs the
    cross-process lock test.
- Plugins built from a source checkout without `--release-version` now report
  `0.0.0+source` as their own version instead of `0.1.0` (Codex, WorkSwarm) or
  `0.0.0` (DSH) (Refs #511). This covers the template version, `plugin_version` in
  `runtime/manifest.json` and `--plugin-info`. `runtime_version` still reports the
  bundled runtime, so the two differ in a source build. Release builds are
  unchanged: `--release-version` still accepts only `MAJOR.MINOR.PATCH`, must match
  the built runtime and is rejected before any output is written. The DSH bundle
  has no release mode.
- Apps workflow implementations now live in `apps/workflows/`: campaign capture,
  task launching, paired benchmark comparison, improvement and skill evaluation.
  The previous Apps imports retain explicit compatibility exports. New optimization
  plans fingerprint the canonical implementation; existing frozen sessions must use
  their original pinned runtime for `status` and `recover`. See
  [release-boundary recovery](docs/guides/optimization-workflow-unification.md#release-boundary-recovery).
- The host bindings move from `inferrsi.infra` to the new `inferrsi.apps.host`
  package (Refs #498, slice 3a). There is no forwarding module or alias, and the
  import gate fails any import of an old path.
  - `inferrsi.infra.commands`, `inspection`, `environment`, `platforms` and
    `targets` are now `inferrsi.apps.host.commands`, `inspection`, `environment`,
    `platforms` and `targets`. Only one import line changes, in `inspection.py`,
    which reads the neutral data leaf one package level deeper.
  - The permanent neutral-leaf importer rule now names
    `inferrsi.apps.host.inspection`. It moved with its file in the same change,
    and `inferrsi.infra.inspection` is retired, so no window admits two importers.
    `technical_leaf.permanent_importers` in `docs/legacy-knowledge-manifest.json`
    names the new module. The A1 state is kept unchanged in `revision_history`, and
    every leaf lock is unchanged. The move needs the same formal architecture review
    as the rule.
  - The `apps/host/` package keeps Infra's limit: the gate fails any path from it to
    a Knowledge, Harness or Benchmark module.
  - `inferrsi.infra` now holds only `artifacts.py`.
- The `inferrsi.infra.campaign` import facade is removed (Refs #498, slice 3c). It
  only re-exported Infra helpers, and its one caller is the example campaign.
  There is no forwarding module or alias, and the import gate fails any import of
  the old path.
  - `examples/qwen21_turbo_b300.py` imports `inferrsi.infra.artifacts`,
    `inferrsi.infra.environment` and `inferrsi.infra.targets` directly.
  - `helper_hashes` moves into that example unchanged. It hashes every Python file
    of the installed package, so a record made after this change no longer lists
    `inferrsi/infra/campaign.py`. Every other path it binds is unchanged, and
    existing records are not rewritten.
- The serving helpers move from `inferrsi.infra` and `inferrsi.model` to the new
  `inferrsi.harness.serving` package (Refs #498, slice 2). There is no forwarding
  module or alias, and the import gate fails any import of an old path.
  - `inferrsi.infra.processes` is now `inferrsi.harness.serving.server`,
    `inferrsi.infra.http` is now `inferrsi.harness.serving.http`, and
    `inferrsi.model.protocols.image` is now `inferrsi.harness.serving.image`.
    The emptied `inferrsi.model.protocols` package is removed. The server helpers
    keep their Linux-only process-group contract.
  - The package initializer imports nothing, so importing the HTTP or image client
    does not load the server helpers.
  - `inferrsi.infra.campaign` no longer re-exports `launch_server` and
    `stop_server`. The example campaign imports them from
    `inferrsi.harness.serving.server`.
  - The optimization session's runtime identity now hashes
    `harness/serving/server.py` in place of `infra/processes.py`. A session planned
    before this change is refused before `status`, `recover` or any other operation
    runs, and its plan is not changed. Resume such a session with the runtime that
    planned it: install the wheel or source of the commit it was started from, and
    run the same `inferrsi benchmarks session` command there.
  - Pickled objects that name an old module path no longer load.
- `docs/contracts/schemas/contract-v1.schema.json` validates more strictly
  (Refs #497). Eleven `pattern` values ended with `$`, which in Python `re`, and so in
  `jsonschema`, also matches before one trailing LF: `"att-1\n"` passed `Id`. They now
  end with `(?![\s\S])`, which matches only at the end of input in Python `re` and in
  ECMA-262. This is a bug fix inside the Proposed `contract-v1`.
  - Changed: `Id`, `Sha256`, `SemanticId`, `Timestamp`, `Decimal`, the `JsonValue` and
    `Parameters` `propertyNames`, `UsageObservation.currency`, `StorageMount.namespace`,
    and `StorageConfig.archive_namespace` and `harness_namespace`. `Path` is unchanged:
    its lookahead already rejects U+0000–U+001F and U+007F.
  - Newly rejected: a value that is valid apart from one trailing LF. Every other value
    keeps its result, and no value is trimmed. In ECMA-262, `$` already rejected the
    trailing LF.
  - The schema SHA-256 changes from `38a11bfe…b004` to `38bdae2a…027d`; no file pins
    it. `dto-field-index.md` shows the new patterns. `fixtures/t108-v4/` is unchanged.
  - New `docs/contracts/fixtures/pattern-boundary-cases.json` pairs a valid value with
    LF, CRLF and CR variants for all twelve patterns.
    `tests/test_contract_schema_patterns.py` validates them through the named
    definitions and runs the patterns in Node.js. `jsonschema>=4.18` joins the `dev`
    extra so these checks run in CI rather than skip. The existing `jsonschema` checks
    in `tests/test_harness_execute.py` now run there too.
- The metric contract and the quality validators move from `inferrsi.model` to
  Benchmark (Refs #498, slice 1). There is no forwarding module or alias, and the
  import gate fails any import of an old path, even when no file is behind it.
  - `inferrsi.model.protocols.metrics` is now `inferrsi.benchmark.metrics`.
    `inferrsi.model.validators` (`flare`, `image`) is now
    `inferrsi.benchmark.validators`.
  - The Flare adapter command is now
    `python -m inferrsi.benchmark.validators.flare`, with the same arguments,
    outputs and exit codes. The old `python -m inferrsi.model.validators.flare`
    fails with `ModuleNotFoundError`.
  - New `inferrsi.benchmark.artifacts` holds Benchmark's own `sha256`,
    `write_json` and `atomic_write_json`. Their code equals the copies in
    `inferrsi.infra.artifacts` and Harness, and
    `tests/repository/test_artifact_helper_copies.py` keeps the copies equal.
    `inferrsi.infra.artifacts` stays for its other users.
  - A new Flare receipt keeps its schema and keys. Its `adapter` digests are those
    of `benchmark/validators/flare.py` and `benchmark/artifacts.py`. Existing
    receipts are not rewritten.
  - The MoE task's `benchmark.py` imports the Benchmark modules. Each MoE
    `evaluate` call prepares its own copy of the task files and launches that copy
    in the same call, so a new run binds the changed `benchmark.py` bytes and no
    directory prepared before this change is launched again.
  - Pickled objects that name an old module path no longer load. The Knowledge
    records that cite `src/inferrsi/model/protocols/metrics.py` at commit
    `b3ef95a` keep that pinned path.
- The five runtime resource loaders are closed and the combined tree is isolated
  (Refs #412, R3). `first_wave_report()` now has no violation and no blocker, and
  `new_core_closure_isolated` and `isolation_complete` are both true.
  - The Harness task protocol no longer runs in the Harness process. Each
    `validate_arguments`, `arguments` and `assess` call runs the new
    `harness/protocol_child.py` as `python -I -B` under a 120 second deadline, in
    its own process group or Windows Job, and returns one strict JSON envelope.
    The child compiles only protocol bytes that match the frozen SHA-256, and a
    protocol `SystemExit` keeps its exit code (argparse usage errors still exit 2).
    An exception the protocol raises is recorded as before R3, under its own type and
    message: an `assess` failure settles as `"<Type>: <message>"`, an `arguments`
    failure keeps its type and message in `coordinator-error.json` and settles through
    the existing coordinator path, and a `validate_arguments` failure prints its own
    message at `session start`. Transport, identity and result failures are recorded
    as `TaskProtocolError` with their kind.
    After every operation the last 4 KiB of the child's stderr, protocol prints
    included, is copied to the caller's stderr; the scratch directory is then
    deleted. The 16 MiB envelope limit and the stderr tail apply when Harness reads
    the files, and the deadline bounds the run.
    `task_protocol.protocol()` is removed; callers use `task_protocol.run()`. A
    task `optimization.py` must take and return JSON values.
  - `moe-forward-npu`: `processes.py` is folded into `benchmark.py`
    (`MARKER`, `cleanup` and `_members` unchanged) and leaves `TASK_FILES`.
  - `qwen3-tts-npu`: `evaluation.py` and the CLI are one `benchmark.py`; the
    prepared bundle no longer has `evaluation.py`. A bundle prepared before this
    change fails its frozen digests and must be prepared again. Retained results
    are not rewritten.
  - The MoE grader and Qwen21 evaluator keep loading the frozen candidate by path in
    their own process, which timing requires. The gate admits
    `importlib.util.module_from_spec` only in task bundle programs, files directly
    inside a `benchmark/tasks/<bundle>/` directory without `__init__.py`, and names no
    task, so a new bundle needs no gate change. Package code may not import a bundle
    program. Name-based lookups (`__import__`, `import_module`, `find_spec` in any
    spelling) still fail there. `first_wave_report().runtime_execution`
    lists each bundle program that loads by path, because static isolation does not
    cover what the loaded code does at run time.
  - The optimization session's runtime identity adds `harness/protocol_child.py`,
    and `harness/task_protocol.py` changed, so a session started before this
    change does not resume after it.

- Six Harness modules stop importing Infra (Refs #412, R2). `agent_sessions`,
  `candidates`, `optimization`, `optimization_session`, `project` and
  `task_protocol` take `digest`, `sha256` and `file_lock` from the new
  `harness/artifact_primitives.py` and `atomic_write_json` from the existing
  `harness/atomic_json.py`. The function bodies equal those in
  `infra/artifacts.py`, so digests, file hashes, JSON bytes, atomic replace and
  lock files are unchanged, and a Harness lock and an Infra lock on the same
  path still exclude each other. `infra/artifacts.py` stays for its other users.
  - `first_wave_report()` no longer reports `harness reaches model/infra`; it had
    12 hits, the package-level `inferrsi.infra` and `inferrsi.infra.artifacts`
    edge from each of the six modules. Harness has no `inferrsi.model` edge.
  - The optimization session's runtime identity adds
    `harness/artifact_primitives.py`. The six edited modules are already in it,
    so a session started before this change does not resume after it.
  - Isolation is still incomplete: the five runtime resource loaders (R3, #412)
    remain.

- The local MindIE adapter moves into the Apps package and its four root files
  are removed (Refs #452, M1), with no forwarding shell, `sys.modules` alias or
  import fallback:
  - `inferrsi.mindie_project` → `inferrsi.apps.mindie.project`
  - `inferrsi.mindie_context` → `inferrsi.apps.mindie.context`
  - `inferrsi.mindie_mcp` → `inferrsi.apps.mindie.mcp`
  - `src/inferrsi/_mindie_read_worker.py` →
    `src/inferrsi/apps/mindie/read_worker.py`, a standalone file that is run by
    path and never imported
  - The four files move with their code unchanged apart from the imports that
    name their neighbours (`.context`, `.project`, `.mcp`) and the package
    version, which `mcp.py` now reads with `from ... import __version__`.
    `apps/mindie/__init__.py` imports nothing and does not re-export the
    version. The `inferrsi mindie` and `inferrsi campaign import-mindie`
    commands, the Codex configuration and the MCP server name are unchanged.
  - The worker keeps its boundary: it starts with `-I -B` in a private working
    directory, with a 20 second limit and a 2 MiB cap, opens SQLite read-only,
    imports only the standard library at the top level and imports
    `mindie_knowledge` inside `read()`. It is not standard-library-only overall.
    The grant file, its explicit opt-in and the recorded read receipts are
    unchanged, as is the OBS layout.
  - Importing `inferrsi.mindie_project`, `inferrsi.mindie_context` or
    `inferrsi.mindie_mcp` now raises `ModuleNotFoundError`, in external Python
    code as well as in this repository, and a pickle that names an object by
    one of these paths no longer loads. Callers import from
    `inferrsi.apps.mindie`. Frozen evidence is not rewritten.
  - The tracked package root shrinks from six files to the final two,
    `__init__.py` and `__main__.py`. The four paths join `RETIRED_ROOT_MODULES`
    in the gate, so a root file that returns under any of them fails, and the
    installed-wheel checker verifies that the adapter and worker ship under
    `apps/mindie/` and that the installed adapter starts the installed worker by
    file path and gets its structured rejection for an unavailable catalog.
  - Isolation is still incomplete: the 12 Harness hits into Infra (R2, #412)
    and the five runtime resource loaders (R3, #412) remain.


- The campaign chart renderer and the single-task launcher move into the Apps
  package and the two root modules are removed (Refs #408, A2), with no
  forwarding shell, `sys.modules` alias or import fallback. Both files move
  with their bytes unchanged:
  - `inferrsi.summary_chart` → `inferrsi.apps.views.summary_chart`
    (`src/inferrsi/summary_chart.py` →
    `src/inferrsi/apps/views/summary_chart.py`), which keeps `build_svg`,
    `build_markdown`, `spec_from_evaluation`, `check_trial_chart_eligibility`,
    `SpecError` and `main`
  - `inferrsi.benchmark_operations` → `inferrsi.apps.benchmark_operations`
    (`src/inferrsi/benchmark_operations.py` →
    `src/inferrsi/apps/benchmark_operations.py`), which keeps `run_task`
  - `tools/campaign_summary_chart.py` keeps its command line and arguments.
    Its exit codes, stdout, stderr and the SVG and Markdown bytes it writes are
    unchanged. The dashboard, the HTML report and `benchmarks run` import the
    canonical modules.
  - Importing `inferrsi.summary_chart` or `inferrsi.benchmark_operations` now
    raises `ModuleNotFoundError`, in external Python code as well as in this
    repository, and a pickle that names an object by either path no longer
    loads. Callers import from `inferrsi.apps.views.summary_chart` and
    `inferrsi.apps.benchmark_operations`. Frozen evidence is not rewritten.
  - The tracked package root shrinks from eight files to six. Besides
    `__init__.py` and `__main__.py`, the four left (`mindie_context.py`,
    `mindie_mcp.py`, `mindie_project.py` and `_mindie_read_worker.py`) wait for
    M1 (#452). The gate's exact-file `APPLICATION_ENTRIES` listing is removed
    with its last entry, so no root file is application assembly, and
    `inferrsi.summary_chart` and `inferrsi.benchmark_operations` join
    `RETIRED_ROOT_MODULES`, so a root file that returns under either name
    fails.
  - Isolation is still incomplete: the 12 Harness hits into Infra (R2, #412)
    and the five runtime resource loaders (R3, #412) remain.

- The CLI moves into the Apps package and the two root CLI modules are removed
  (Refs #408, A1), with no forwarding shell, `sys.modules` alias or import
  fallback:
  - `inferrsi.cli` → `inferrsi.apps.cli` (`src/inferrsi/cli.py` →
    `src/inferrsi/apps/cli/__init__.py`), which exposes the canonical `main`
  - `inferrsi.arguments` → `inferrsi.apps.cli.arguments`
    (`src/inferrsi/arguments.py` → `src/inferrsi/apps/cli/arguments.py`), which
    holds `parser`, `make_spec` and `device_ids`
  - The `inferrsi` console script names `inferrsi.apps.cli:main`, and
    `python -m inferrsi` delegates to the same function. Commands, flags, exit
    codes and stdout/stderr are unchanged. The shared Codex and WorkSwarm
    launcher and the DSH remote bootstrap import the canonical modules.
  - Importing `inferrsi.cli` or `inferrsi.arguments` now raises
    `ModuleNotFoundError`, in external Python code as well as in this
    repository, and a pickle that names an object by either path no longer
    loads. Callers import `main` from `inferrsi.apps.cli` and the parser
    helpers from `inferrsi.apps.cli.arguments`. Test injection points move
    with the code: `inferrsi.cli._knowledge_reader` and `inferrsi.cli.files`
    are the same names on `inferrsi.apps.cli`. Frozen evidence is not
    rewritten.
  - The tracked package root shrinks from ten files to eight. Besides
    `__init__.py` and `__main__.py`, the six left (`summary_chart.py`,
    `benchmark_operations.py` and the four MindIE files) wait for A2 (#408) and
    M1 (#452). The gate's `APPLICATION_ENTRIES` lists only
    `benchmark_operations.py`, and `inferrsi.cli` and `inferrsi.arguments` join
    `RETIRED_ROOT_MODULES`, so a root file that returns under either name
    fails.
  - The temporary neutral-leaf entry for root `arguments.py`
    (`technical_leaf.temporary_importers`, `TEMPORARY_LEAF_IMPORTERS`) and its
    `temporary leaf importers` blocker are removed, and nothing replaces them.
    The moved parser reads `REPO_TYPES` through `inferrsi.knowledge.catalog`,
    which binds the one tuple object from
    `inferrsi.resources.repository_packs`. An Apps module that imports the leaf
    itself still fails as a second importer. The permanent
    `inferrsi.infra.inspection` rule and the empty `compatibility_pairs` are
    unchanged, and the manifest keeps the removed entry in `revision_history`.
    This route for `REPO_TYPES` needs architecture review and is not
    self-approved.
  - Isolation is still incomplete: the 12 Harness hits into Infra (R2, #412)
    and the five runtime resource loaders (R3, #412) remain.
- Eleven legacy root modules are removed (Refs #412, R1). Their implementations
  already lived in `inferrsi.knowledge` and `inferrsi.apps`. The root files are
  deleted in the change that moves their last consumers, with no forwarding
  shells, `sys.modules` aliases or import fallbacks:
  - `inferrsi._skill_selection` → `inferrsi.knowledge._skill_selection`
  - `inferrsi._source_snapshot` → `inferrsi.knowledge._source_snapshot`
  - `inferrsi.catalog` → `inferrsi.knowledge.catalog`, and
    `inferrsi.resources.repository_packs` for `REPO_TYPES` and `repository_pack`
  - `inferrsi.knowledge_operations` → `inferrsi.knowledge.knowledge_operations`
  - `inferrsi.knowledge_store` → `inferrsi.knowledge.knowledge_store`
  - `inferrsi.research` → `inferrsi.knowledge.research`
  - `inferrsi.skill_catalog` → `inferrsi.knowledge.skill_catalog`
  - `inferrsi.evaluation` → `inferrsi.apps.legacy.evaluation`
  - `inferrsi.execution` → `inferrsi.apps.legacy.run` for `run_experiment` and
    for `execute_trial`, the former `_execute`; `inferrsi.infra.targets` for
    `repository_identity`; `inferrsi.harness.local_process` for `_WindowsJob`
    and `_stop_tree`
  - `inferrsi.reporting` → `inferrsi.apps.legacy.reporting`
  - `inferrsi.inspection` → `inferrsi.apps.inspection`
  - Importing any of the eleven old module paths now raises
    `ModuleNotFoundError`, in external Python code as well as in this
    repository. A pickle that names a class or function by one of those paths
    no longer loads. Objects defined in the canonical modules have named them
    in new pickles since they moved there. `inferrsi.execution.run_experiment`
    and `inferrsi.inspection.inspect_environment` were defined in the root
    files themselves, so every existing pickle of either function reference is
    affected. Such pickles need explicit migration or the prior release. `src/`
    has no pickle usage, and frozen evidence is not rewritten: a historical
    campaign replays with its original source-pinned bundle or wheel.
  - No CLI command, flag, output or exit code changes. Root `cli.py` and
    `arguments.py` stay in place until A1 (#408); this change edits only their
    imports. `arguments.REPO_TYPES` is still the one
    `inferrsi.resources.repository_packs.REPO_TYPES` tuple object, now imported
    from that module directly instead of through root `catalog`.
  - Root `inspection.py` was not an alias: it bound the Infra facts API to the
    host. `inferrsi.apps.inspection.inspect_environment` keeps its signature and
    result and holds that binding. `_command` is `infra.commands.probe_command`
    and `repository_identity` is `infra.targets.repository_identity`, both read
    from the module on each call. Test injection points move with it, from
    `inferrsi.inspection._command` and `inferrsi.execution.repository_identity`
    to those two names on `inferrsi.apps.inspection`. `infra/inspection.py` is
    unchanged and imports no Apps module, and an inspection no longer loads the
    old-run composition or Benchmark to obtain the snapshot.
  - `inferrsi.apps.legacy.run.run_experiment(spec, environment)` is the
    two-argument entry that root `execution.run_experiment` was. Its `execute`
    and `snapshot` keyword defaults are now `None` and resolve to the module's
    `execute_trial` and `repository_identity` when the run starts. A test that
    replaced `inferrsi.execution._execute` now replaces
    `inferrsi.apps.legacy.run.execute_trial`. An explicitly passed port still
    wins.
  - `docs/legacy-knowledge-manifest.json` ends at zero `compatibility_pairs`,
    from nine. Eight were edges of the seven deleted Knowledge shells; root
    `catalog` had two. The nine records and root `catalog`'s two routes are
    kept, unchanged, under the manifest's last `revision_history` entry. The
    ninth pair, `infra.inspection` → `inferrsi.resources.repository_packs`, is a
    live import that no deletion removes. It is now a permanent exact rule
    outside the allowlist: `technical_leaf.permanent_importers` in the manifest
    and `LEAF_IMPORTERS` in `tests/repository/_gate_policy_support.py`. That one module
    binds only `repository_pack`, with one plain module-level `from` import.
    Any other importer, name, alias, import of the leaf as a module object,
    nested import, `sys.modules` use or dynamic import fails, and an
    `inferrsi.resources.` prefix allows nothing. The leaf's bytes, locked
    SHA-256, allowed imports, two symbols, top-level shape and import-free
    parent initializer are unchanged.
  - One temporary entry is declared beside that rule and is not part of it.
    Root `arguments.py` reads `REPO_TYPES` from the leaf
    (`technical_leaf.temporary_importers`, `TEMPORARY_LEAF_IMPORTERS`), and it
    joins `cli.py` in the gate's exact `APPLICATION_ENTRIES` because it now
    names `inferrsi.knowledge` itself. Both end in A1 (#408), which removes root
    `arguments.py`. Until then the report carries a
    `temporary leaf importers: 1` blocker.
  - The gate no longer registers `LEGACY_RUN_FORWARDERS`. The eleven names are
    `RETIRED_ROOT_MODULES`: a file that returns under one is a violation, and
    no Knowledge, Harness, Benchmark or Apps closure may reach one.
  - `first_wave_report()` on this tree has no violation, and the `allowlist`
    and `legacy run forwarders` blockers are gone. `isolation_complete` and
    `new_core_closure_isolated` are still false. Three blockers remain: the
    temporary entry above, twelve `harness` → `inferrsi.infra` hits in six
    Harness modules (R2), and five declared runtime resource loaders (R3).
  - The permanent importer rule, the temporary entry and this manifest revision
    require formal architecture review. Passing tests do not supply it, and the
    implementer does not self-approve them.
  - `.github/knowledge-model-policy.json` drops the three deleted shell paths
    (`src/inferrsi/catalog.py`, `src/inferrsi/skill_catalog.py` and
    `src/inferrsi/knowledge_operations.py`) from `protected_paths`. The three
    `src/inferrsi/knowledge/` implementations stay protected, and no other
    policy field changes.
  - The exact root inventory in `tests/test_package_root_inventory.py` shrinks
    from 21 to 10 tracked files: `__init__.py`, `__main__.py`,
    `_mindie_read_worker.py`, `arguments.py`, `benchmark_operations.py`,
    `cli.py`, `mindie_context.py`, `mindie_mcp.py`, `mindie_project.py` and
    `summary_chart.py`. The final two-file root waits for the A1/A2 (#408) and
    M1 (#452) moves. The build-generated `_version.py` stays wheel metadata, not
    a tracked root file.
- Repository-pack access and the evidence path rules leave the package root
  (Refs #451). Root `_repo_pack_data.py` and `evidence_paths.py` are removed in the
  same change, with no forwarding shells or `sys.modules` aliases:
  - `inferrsi._repo_pack_data` → `inferrsi.resources.repository_packs`
    (`REPO_TYPES`, `repository_pack`).
  - `inferrsi.evidence_paths` → `inferrsi.contracts.evidence` for
    `EVIDENCE_SEGMENTS`, `campaign_evidence_root` and `evidence_subpaths`, and
    `inferrsi.apps.evidence_layout` for `ensure_evidence_layout`.
  - Importing either old module path fails, and a pickle that names one of these
    functions by an old module path no longer loads. Such external pickles need
    explicit migration or the prior release; new pickles name the canonical
    modules above. `src/` has no pickle usage, and frozen evidence is not
    rewritten.
  - Signatures, return values and errors are unchanged. `REPO_TYPES` stays one
    seven-entry tuple object for every remaining consumer: root `catalog`,
    `knowledge.catalog` and the CLI arguments. The reader keeps the anchor
    `files("inferrsi").joinpath("harness", "data", "repo_packs", ...)` and imports
    no `inferrsi` module, and `resources/__init__.py` imports nothing. The seven
    `pack.json` files keep their bytes and stay under `harness/data/`.
  - `contracts.evidence` only builds paths and does no filesystem I/O.
    `apps.evidence_layout` creates the four directories in the same order with
    the same `mkdir(parents=True, exist_ok=True)` call. `contracts/__init__.py`
    still re-exports only `RunSpec`.
  - `docs/legacy-knowledge-manifest.json` relocks the neutral leaf's module and
    file path and points the `catalog` and `infra.inspection` pairs at the new
    module. The leaf's bytes and locked hash value are unchanged, and the nine
    compatibility pairs remain. That relock requires formal architecture review:
    passing tests do not supply it, and the implementer does not self-approve it.
  - The exact root inventory in `tests/test_package_root_inventory.py` shrinks
    from 23 to 21 tracked files: `__init__.py`, `__main__.py`,
    `_mindie_read_worker.py`, `_skill_selection.py`, `_source_snapshot.py`,
    `arguments.py`, `benchmark_operations.py`, `catalog.py`, `cli.py`,
    `evaluation.py`, `execution.py`, `inspection.py`, `knowledge_operations.py`,
    `knowledge_store.py`, `mindie_context.py`, `mindie_mcp.py`,
    `mindie_project.py`, `reporting.py`, `research.py`, `skill_catalog.py` and
    `summary_chart.py`. It is an exact set that each later removal shrinks, not
    the final two-file root. The build-generated `_version.py` is wheel metadata,
    not a tracked root file.
  - The #412 entry above supersedes three statements in this entry: root
    `catalog` is no longer a `REPO_TYPES` consumer, the nine compatibility pairs
    are retired, and the root inventory is 10 files.
- Shared technical contracts now live in `inferrsi.contracts` (Refs #451). The four
  root files `_json_v1.py`, `runspec.py`, `claim.py`, and `contracts.py` are removed
  in the same change. Canonical implementations are `contracts/json_v1.py`,
  `contracts/runspec.py`, and `contracts/claim.py`; `contracts/__init__.py`
  re-exports only `RunSpec` from its single definition. Public
  `from inferrsi.contracts import RunSpec` remains supported, and Harness
  re-exports the same `inferrsi.contracts.claim.Verdict` object.
  - The old `inferrsi._json_v1`, `inferrsi.runspec`, and `inferrsi.claim` imports
    and pickle module paths are retired, with no forwarding shells or
    `sys.modules` aliases. Historical pickles require explicit migration or the
    prior release; new pickles name the canonical implementation modules.
  - Canonical JSON bytes, error stages, RunSpec serialization/validation, and
    Verdict values are unchanged. Frozen evidence is not rewritten.
  - `tests/test_package_root_inventory.py` locked the exact 23-file root
    inventory that this change left and rejects unexpected additions; each later
    removal must shrink that set in its own PR, rather than requiring the final
    two-file root now. The entry above shrinks it to 21.
- The `inferrsi.observability` package is dissolved into its owning packages. No forwarding
  modules remain, so imports must use the new paths:
  - `campaign_records`, `campaign_trace`, `optimization_log`, `optimization_trace`,
    `profile_timeline` and `timing_clock` are under `inferrsi.harness.records`.
  - `dashboard`, `dashboard_data`, `dashboard_external`, `dashboard_live`,
    `dashboard_timeline`, `dashboard_workflow`, `experiment_timing`, `optimization_chart`,
    `optimization_story` and both HTML templates are under `inferrsi.apps.views`.
  - `pre_profile_searches` from `profile_timeline` is in
    `inferrsi.apps.views.profile_searches`.
  - `capture_context` and `verify_capture` from `knowledge_capture`, and `create_campaign`
    with backend validation, are in `inferrsi.apps.campaign`.
- The old `run` chain is split by owner. The CLI, its exit codes 0/1/2 and the
  `evaluation.json` bytes are unchanged. Root `inferrsi.evaluation`,
  `inferrsi.execution` and `inferrsi.reporting` keep working as forwarders.
  That held until the #412 entry above removed all three.
- Moved import paths, with no forwarder left under `inferrsi.harness`:
  - `inferrsi.harness.evaluation` → `inferrsi.apps.legacy.evaluation` (`evaluate` with a
    `RunSpec`) and `inferrsi.benchmark.legacy_run_v0` (the gates).
  - `inferrsi.harness.reporting` → `inferrsi.apps.legacy.reporting`.
  - `inferrsi.harness.scenarios.media` → `inferrsi.benchmark.sampling`.
- `inferrsi.harness.runner.run_experiment` now requires its `execute`, `snapshot`,
  `assess` and `report` ports. Use `inferrsi.apps.legacy.run.run_experiment` for the
  composed old run with the previous defaults.
- `inferrsi.harness.scenarios.external.execute_trial` takes `metric=` (a complete
  validation function) in place of `metric_reader=`. Use
  `inferrsi.apps.legacy.run.execute_trial` to keep `metric_reader=` with the common
  metric contract applied.

## [0.1.0] — Developer Preview

Pre-release only. v0.1.0 is a planned Developer Preview. The `v0.1.0` Git tag is not published yet, and this note does not publish a tag or a GitHub Release. There is no API stability promise. The package is not on PyPI. After the tag is published, install from that Git tag. Licensed under Apache-2.0 (`LICENSE`).

### Added

Documented workbench contents for this preview, from the repository README:

- CLI workbench (`inferrsi`) for inference optimization with coding agents. Requires Python 3.10+.
- Knowledge search and cited context export for a coding agent (`inferrsi knowledge search`, `inferrsi context`).
- Evaluation of the benchmark and validation commands you provide, including repeated A/B comparisons with quality gates, source fingerprints, and an HTML evidence report. Verdicts are `PASS`, `FAIL`, or `INCONCLUSIVE`.
- Documented Harness × Model × Infra boundaries, an operation guide, and packaged skill and knowledge records.

### Known limitations

- Developer Preview / pre-release: no API stability promise.
- Not published on PyPI. The `v0.1.0` tag is not published yet.
- Automatic search and automatic knowledge promotion remain planned. Automatic evidence-to-knowledge promotion and automatic RunSpec population are not implemented.
- Knowledge retrieval is read-only. Candidate storage is optional and separately authorized.
- Missing or incomplete evidence stays `INCONCLUSIVE`.
- Process-cleanup behavior still needs platform-specific validation.

### Install

- From this checkout (Python 3.10+): `python -m pip install .`
- After the v0.1.0 tag is published: `pip install "git+https://github.com/InferMatrixLab/InferRSI.git@v0.1.0"`
- PyPI install is not available for this preview.
