# Diagnostic profiling

## Search diagnostics

Command-based projects and packaged tasks share the Harness search policy,
retained-source replay and receipt format. `benchmarks compare --focus inferrsi`
selects that policy by default on both arms. New preparations inherit the
Harness default. Existing sessions keep their frozen settings and runtime
identity. Other comparison focuses keep their existing behavior.

| `--profiling` | When the next proposal receives a new diagnostic |
| --- | --- |
| `auto` | Before the first proposal, on a material advance, after three settled rounds without an advance, or on request |
| `each` | Before every proposal, even when the same source remains best |
| `first` | Before the first proposal in a reference epoch |
| `off` | No search replay |

New plans freeze search policy v2. Each submitted proposal consumes its
boundary, including a round that ends as `INCONCLUSIVE`. That outcome does
not advance the score or count as a stall. If an interruption precedes the
first measurement, the first measured baseline supplies the initial score
without repeating the baseline diagnostic. A retry in the same reference
epoch uses the original slot. A new epoch starts with its own baseline.

The first adoption in an epoch triggers `advance`. Subsequent adoptions
trigger when the cumulative gain from the epoch's initial score doubles
relative to the last available capture. For example, if a refresh measures
the initial source at 13 and the retained parent at 15, a first adoption at
17 followed by a successful capture sets the gain anchor at 4. For a metric
to maximize, 19 falls short and 21 triggers.

Every third conclusive round without adoption triggers `stalled`. An adoption,
an available capture or a new epoch resets the streak. An unavailable
receipt consumes its boundary without resetting the streak or moving the
anchor. It supplies no operator evidence. Repeating a request at that
boundary returns the receipt without launching another replay.

The [Harness](../../src/inferrsi/harness/profiler/search.py) applies these
rules to each session separately. It checks each submitted or pending
proposal against the evidence available before it. Recovery does not
backfill missing diagnostics. Quality gates, ranking and budgets are unchanged.

For standalone sessions, opt in at `session start project` or
`session start benchmark`. A command-based project requires profiling in
the approved intake. A preview does no measurement. Paired AB/BA starts
profile the published baseline. Sequential projects profile after establishing
the reference. To request evidence for the next proposal in an active
session with N completed rounds, run the following command.

```bash
inferrsi session profile --session "$session" --round "$N"
```

Use zero for the initial source. A repeated request at the same boundary
returns the existing receipt. Pending evaluations, exhausted round budgets
and Finals do not admit new diagnostics. The replay runs on a disposable
copy of the retained best source with the frozen evaluation prefix. It uses
the project measurement command or the packaged task's own arguments and
offline verifier. Search wall time includes replay and export. The profiler
respects the evaluation timeout and reserves the independent Final window.
Allow enough budget for one full cold workload per requested capture.

In a sequential project, use `completed_rounds` from `session status` for N.
If round 2 stopped at the reference guard after round 1 completed, refreshing
the references opens a new epoch with round 2 still available. Its baseline
receipt has `before_round: 2`, and `--round 1` requests that receipt in
`auto` mode. After the round settles, a diagnostic for round 3 has its own
receipt even if the retained source is unchanged. An explicit `--retry-of`
within the same epoch keeps the original round number.

After an inconclusive resubmission, the number of completed rounds can
still be 1 while the next proposal is round 3. With v2, an explicit `auto`
request there records `requested`. A missing baseline for round 2 stays
missing. Frozen v1 plans keep their original scheduling and verification
rules, which may label the later receipt as another baseline. If refresh
stopped before collection, v1 records the preceding observation digest
to distinguish a newly requested baseline from an earlier misplaced one.

Older sequential sessions may report `Duplicate diagnostic slot after reference refresh`.
The previous writer could assign the same round number to the refreshed
baseline and the diagnostic after adopting the resubmitted candidate.
The session cannot resume with that sequence. A rejected resubmission can
instead leave a single baseline marked for round 3. Status omits that stale
feedback and retains the original receipt. Earlier sessions still require
their frozen runtime for recovery and Final. Preserve the evidence and start
a new session if the slot is inconsistent.

Install `msprof` in the Ascend evaluation environment. For CUDA-only visible
devices, install `nsys`. The shared vendor decoders read Ascend timelines
and Nsight Systems SQLite exports. Ascend operator-summary CSV is also
supported. Local `search-profiles/<capture-id>/` directories contain the
disposable work, private exports and receipt. Feedback identifies the source,
reference epoch, next round, trigger and availability. It includes up to 16
device operators ranked by summed duration. The window can include setup,
warmups, multiple devices and overlapping work. Summed operator time cannot
be interpreted as a fraction of a single request's TTFT.

For new `msprof_*.json` search captures, `msprof-search-v2` computes device
operator self time and calls within each trace, then sums across traces by
sanitized name. Shapes share one name. Unsafe names fold into `other`.
The 16 largest totals appear first, with ties ordered by name ascending.
`omitted_operator_names` counts distinct names beyond those 16, including
zero when all fit. This final cut keeps the diagnostic available. The public
per-trace summary still shows up to 32 host and device groups. Host activity
can no longer hide otherwise complete device timing from search.

Each trace has its own clock. Equal process and thread labels cannot identify
a shared physical lane or a duplicate event. Search neither deduplicates
events nor infers nesting across files. Splitting a trace preserves totals
only when it preserves each lane's self-time contributions. Parallel lane
durations can overlap, so the sum does not measure end-to-end latency.

Any incomplete operator lane, even a host-only one, makes the entire timing
unavailable (`operator_timing_unavailable`). Malformed timelines, missing
device activity or exceeding 32 traces, 256 MiB per archive or 65,536 distinct
sanitized device names also yield no partial totals. Earlier `msprof-tar-v1`
search receipts retain their original rows and order, with omissions unknown.
CSV-only and Nsight receipts keep their existing formats.

### Qwen4 TTFT on a resident Ascend Box

Prepare a fresh `a2-box` reference and use the task's standard serving
arguments. The profile includes vLLM's `--profiler-config` on both arms.
It leaves worker profiling idle until a diagnostic is due. A retained
baseline uses the clean parent. A retained patch follows the ordinary
Box admission, all-rank check and rollback. Each diagnostic verifies the
service and worker identities and the request count. A compatible resident
can then serve the next round.

The controller calls `/start_profile` and `/stop_profile` around one
calibrated C1 prompt with `max_tokens=1` and prefix caching disabled.
The task requires exactly one generated token and accepts `length` for
this request. The separate scored trial still uses the full workload,
natural termination, Needle recall and decode TPOT. A diagnostic has
no score and cannot replace a trial.

Ascend daemon workers may leave raw CANN data. The controller moves each
worker's capture to the diagnostic directory and drains the resident
trace directory. The evaluation environment must provide `msprof` for
offline export. Each worker PID and device ID is bound to its raw CANN
directory before export. The `torch-npu-ttft-op-summary-v1` decoder checks
each report's device ID against that directory and reconciles full-window
counts and durations with device compute and communication statistics.
It rejects zero-duration events and allows half a nanosecond per rounded
event and summary row. Each logical collective counts once.
The decoder intersects the device intervals with
`[dispatch, first token)` using integer nanoseconds. Missing devices,
misaligned clocks and incomplete reports yield no ranking. Detailed
per-device aggregates stay in `ttft-operators.json`. Feedback includes the
top 16 by total duration across devices. Overlapping operations can make
the sum larger than wall time.

### Qwen4 1P1D Decode on Ascend (`--focus inferrsi` and standalone search)

The default `a2` profile of `qwen4-35b-pd-decode-npu` includes the same dormant
vLLM `--profiler-config` (`torch_profiler_dir: "{trace_dir}"`) on the Decode
server. Scored rounds keep the profiler idle and verify that the bound trace
directory stays empty. Prepare a fresh reference so baseline, candidate, and
Final share identical serving arguments.

When search diagnostics are due (including both `inferrsi` and `plain` arms of
`benchmarks compare --focus inferrsi`), the Harness invokes `evaluate
--diagnostic-profile --profile-trace-dir <dir>` on the retained patch (rebuilding
edited AscendC C++ sources when present). After one short warmup outside the
profiler window, the collector posts `/start_profile` and `/stop_profile` to
the Decode server around one short, fixed-length concurrent Decode cohort
(`concurrency = min(first_concurrency, 16)`, `max_tokens = min(32, target_output_tokens)`),
verifies 1P1D `/metrics` anti-bypass deltas and session continuity, and writes
`candidate/profile.json` with no scored `result.json`.

Offline export runs `msprof --export=on --type=all` on the isolated per-worker
CANN captures. Offline verification replays both `before` and `after` session
attestations (session ID, PIDs, ports, timestamps, distinct challenges, and
digests), recomputes the 1P1D Prefill/Decode `/metrics` counter summary against
the collected requests, and checks CANN device IDs against the verified Decode
allocation (rank-local IDs, allocated `ASCEND_RT_VISIBLE_DEVICES`, or verified
physical IDs under `ASCEND_VISIBLE_DEVICES`), withholding rankings on unrelated
devices. The profile child also retains `pd-cleanup-inflight.json` on exit `86`
or unconfirmed cleanup so the parent preserves `search-profiles/inflight.json`
and blocks reuse of the allocation. The collector brackets the cohort with
paired `time.time_ns()` and `time.perf_counter_ns()` samples (rejecting
wall-clock step drift above 10 ms or `offset_range_ns > 20 ms`) to align SSE
monotonic timestamps to the CANN epoch timeline. The
`torch-npu-decode-op-summary-v1` decoder validates each Decode rank's device
ID, reconciles full-window compute and logical HCCL communication counts and
durations, and intersects device intervals with the Decode span
`[decode_start_ns, decode_end_ns)` in integer nanoseconds. Detailed per-device
aggregates stay in `decode-operators.json`, and search feedback reports the top
16 operators across Decode devices with `coverage:
decode_span_first_to_last_token`.

A missing collector, unusable export or verified failed replay yields an
unavailable receipt. Preserve the formal score and use measured evidence
that exists. If termination cannot be confirmed, the retained launch marker
blocks further work on that allocation. Verify cleanup before recovery.

## Managed service captures

Service campaigns can freeze a dedicated capture in their evaluation JSON. The
manager copies the profiler block into both plan.json and campaign.json before
search. Inline capture runs after the candidate checkpoint. A settled round can
also be profiled through `inferrsi session profile --session DIR --round N`.
A diagnostic workload has a separate command, timeout, receipts and clock.
Performance and quality decisions use the existing formal stages. If a diagnostic
client’s process domain cannot be confirmed empty, the attempt retains those
checkpoint measurements and reports unverified cleanup, including after a timeout.

```json
{
  "profiler": {
    "version": 1,
    "backend": "torch-cuda",
    "driver": "http",
    "workload": "profile-request",
    "window": {"kind": "requests", "wait": 0, "warmup": 1, "active": 2},
    "decoder_version": "kineto-dir-tar-v1",
    "timeout_seconds": 300,
    "max_raw_bytes": 268435456,
    "scopes": ["stage0"],
    "metric": "duration",
    "unit": "us"
  },
  "commands": {
    "profile_workload": ["{python}", "{protocol}/diagnostic.py", "{result}"]
  }
}
```

Add these fields to a complete service protocol. Use a workload name distinct
from all formal scenarios. A plan accepts either this block or the existing
`commands.profile` script. The legacy script keeps its existing receipt format.
Every populated wait, warmup and active phase runs the dedicated command once.
The service and its clients receive the frozen JSON spec in `INFERRSI_PROFILE_PLAN`.
Each diagnostic client receives `INFERRSI_PROFILE_WORKLOAD`, the attempt binding, and
`INFERRSI_PROFILE_WINDOW` as JSON with `kind`, `phase` and `count`.
The client runs the declared number of requests or engine steps, or drives load
for the specified seconds. It returns its observed workload and window with the
usual bound, completed result. Only the active phase runs between start and stop.

| Driver | Service contract | Retained format |
| --- | --- | --- |
| http | The verified ready result includes `"profiler":{"endpoint":"http://127.0.0.1:PORT","trace_directory":"traces"}` with a numeric port. Launch the service with profiling enabled and a fresh trace directory inside this attempt. If the plan declares `activities`, `record_shapes` or `with_stack`, configure them at launch and attest them by value in `ready.profiler.options`. The collector posts to `/start_profile` and `/stop_profile`. | A single JSON/gzip leaf using `kineto-summary-v1` or `torch-npu-trace-v1`. For multiple Kineto workers use `kineto-dir-tar-v1`. Each member has its own clock, rank and coverage. |
| script | The dedicated script controls its profiler during the active workload and returns an additional attempt-relative `raw_artifact` path. | The plan selects the decoder. |
| wrap | Backfill restarts an owned foreground service under the installed host backend. Ready binds the supervisor PID and actual loaded revision. The protocol stop command gracefully stops the service so the wrapper can flush its export. | Backend `nsys` uses its named session and SQLite export. Backend `msprof` starts and stops dynamic collection on the running service. After service exit it runs `msprof --export=on` and archives the resulting `msprof_*.json` timelines. |

The plan caps retained bytes. The original single-file Kineto and Chrome versions
retain their 64 MiB limit. New formats allow up to 256 MiB per capture. Directory
captures accept up to 32 JSON or gzip traces. When msprof exports decimal epoch timestamps,
Ascend summaries report relative microseconds and record the integer epoch offset
in `coverage.timestamp_origin_us`. Scope projections are produced
per member. Missing or ambiguous scopes remain visible in replay.

## Offline replay and diagnosis

```sh
inferrsi profile summarize --directory DIR --capture-id ID
inferrsi profile summarize --directory DIR --capture-id ID --diagnosis-draft > draft.json
inferrsi session diagnose --session DIR --bottleneck "Agent-selected hypothesis" --evidence draft.json
inferrsi profile compare --directory DIR --manifest paired-repetitions.json \
    --bindings-sha256 "$EXPECTED_BINDINGS_SHA256"
```

Summarize verifies the immutable receipt and digest, then replays its recorded
decoder. For an existing external campaign, supply `--source FILE --decoder-version
VERSION --capture-id ID` to read archived bytes and compute their digest.
`--ledger FILE` adds a native vLLM-Omni SessionPerfLedger snapshot. For a duplex
benchmark metrics file, also pass `--session-id ID`. The report ranks recorded
stage busy time by interval union and reports dropped or late spans as partial
coverage. Device category time and operator self time retain their trace clock.
Every suggestion carries a replay query, coverage and capture identity.
Saving a draft and selecting a bottleneck uses the normal diagnosis evidence path.

The comparison manifest supplies `baseline_revision`, `candidate_revision`,
`repetitions`, `scopes` and two lists, `baseline` and `candidate`. Each entry
has `capture_id`, `repetition`, `comparison`, `workload`, `rank`, `clock` and
`window`. Use `member` to select an archive member when rank alone is ambiguous.
Freeze a separate map of collecting attempt IDs to expected capture bindings
before analysis. For each attempt, record the capture ID, revision and all the
entry fields above, including the member name when one is selected. A single
trace uses the S1 binding format and may omit `member`. A rank-only archive
selection requires exactly one matching member.

For a Kineto trace with the same stage name on the host and device, set
`"scope_domain": "host"` or `"scope_domain": "device"` once at the top of the
comparison manifest. Include the same field in **every** selected attempt in
a new frozen map. Keep the capture entries and their trace `clock` unchanged.
Omit the field from both documents to require unique names across domains.
An explicit `null`, a missing binding or a mismatch makes the comparison
`unavailable`.

After selecting one trace, Analyzer requires exactly one row in that domain
for each requested scope, including reference regions, in every repetition
of both arms. It checks the full path across captures. A missing row, duplicate
leaf across lanes or paths, or incomplete scope coverage prevents comparison.
The selection appears in `analysis_report.conditions.scope_domain` when verified.
It does not filter counters or change `profile summarize`.

Place the map at `DIR/profile-evidence/diagnostic-bindings.json`. Take its
expected SHA-256 from the frozen workload plan, a signed receipt, or an issue
record kept outside the campaign directory. Supply that value to the compare
command with `--bindings-sha256`. For the dashboard, set
`INFERRSI_PROFILE_BINDINGS_SHA256` in the dashboard process environment to
the recorded value for the campaign being reviewed.

Both readers verify the exact map bytes and look up each capture by its receipt's
attempt ID. A missing or mismatched external digest yields `unavailable`
comparison evidence. Existing capture summaries can still be replayed.
The digest authenticates the attempt-to-capture map against the external record.
The raw trace checksum is checked separately against the retained capture receipt.

Optional `reference_regions`, `family_size` and `mechanism` follow the measurement
evidence contract. The same capture or lineage cannot supply independent repeats.
The service dashboard shows verified category shares and scope totals. To display
a mechanism check for its candidate captures, supply the manifest at
`profile-evidence/comparison.json`. The dashboard recomputes the result.

Add `--analysis-report` to `profile compare` to include Analyzer's version 1
`analysis_report` alongside `evidence` and `mechanism`. It ranks the projected scopes
by candidate median duration in microseconds, breaking ties by scope name. Each
scope identifies its trace path and clock domain. The report records the paired
conditions and the verified capture IDs, decoder versions and raw digests. A failed
replay returns a coverage gap and one request to replay with matching retained profiles.

The report identifies its source as `retained_profile_replay` and sets `formal_evidence`
to `false`. Evaluator uses the Executor's formal performance and quality samples for
its verdicts. Summaries provided through `session diagnose` carry the `caller_supplied`
source in newly recorded diagnoses.
