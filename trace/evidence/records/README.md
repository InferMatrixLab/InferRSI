# Optimization run records

From an installed InferRSI plugin, choose **Preview trace** after the result
or invoke [inferrsi-feedback](../../../plugins/inferrsi/skills/inferrsi-feedback/SKILL.md)
in the optimization workspace. Preview runs locally. Publication requires
separate approval of the reviewed files and public PR.

From the InferRSI checkout, use the
[submit-optimization-record skill](../../../.agents/skills/submit-optimization-record/SKILL.md)
to prepare optional public feedback after a run. Select one native campaign's
v1 result-delivery bundle and a prompt you may share. The skill creates a
redacted derivative and shows the exact staged files and PR text for review
before publication.
The campaign directory remains the runtime trace source and may hold private
material. Keep it and the original prompt outside the public commit.

This tree is for maintainer analysis, not prompt tutorials; curated developer
prompt guidance is in [prompt cases](../../../docs/guides/prompt-cases/).

## Layout

```text
trace/evidence/records/<YYYYMMDDTHHMMSSZ>-<12-hex>/
  record.json
  model-config.json
  prompt.md
  trace/
    01-execution.json
    02-result.json
```

- `record.json` is the v1 manifest. It identifies the run's user-reported
  agent and InferRSI versions, source export schema, original execution and
  assessment status, gaps, and the relative paths and SHA-256 digests of
  included files. A public project acceptance issue or approved archive
  reference can accompany the snapshot.
- `model-config.json` separates allowlisted agent sampling/reasoning settings
  from optimized-model identity and runtime settings. Unavailable values are
  null with a corresponding omission.
- `prompt.md` includes only redacted user prompt text and selected user
  refinements. Its manifest entry records `withheld` or `unavailable` when
  omitted.
- The trace JSON files retain the source execution state, attempt history,
  result, existing verdict and its verification state. Metrics require a
  matching public acceptance issue and permission under the repository's
  [claim rules](../../../docs/contributing.md#evidence-and-claims).

### Reconstructed multi-session `campaign-trace` v1

When a campaign ran across multiple agent sessions or external runners outside a
single native Harness export, `trace/evidence/records/<YYYYMMDDTHHMMSSZ>-<12-hex>/`
also accepts a redacted `source_format: "inferrsi.campaign-trace"` v1 bundle.
This packaged public record format is distinct from the append-only runtime
JSONL event stream written by `src/inferrsi/harness/records/campaign_trace.py`.
`tools/evidence/submit_optimization_record.py` (`prepare`/`stage`/`review`/`publish`)
and the `submit-optimization-record` skill remain native-v1-only; `campaign-trace`
v1 bundles are maintainer-commit-only.

```text
trace/evidence/records/<YYYYMMDDTHHMMSSZ>-<12-hex>/
  record.json
  model-config.json
  trace/
    01-execution.json
    02-result.json
    03-optimization-log.json
```

- `record.json` declares `bundle_kind: "campaign-trace"`,
  `provenance_mode` from the explicit v1 allowlist
  (`{"reconstructed_multi_session"}`), SHA-256 digests and exact byte counts for
  all four artifacts, a `privacy_audit` map with boolean flags (`redacted: true`),
  and explicit `omissions` using the `campaign-trace` v1 omission vocabulary
  (`unavailable`, `withheld`, `redacted`, `multiple_models_used`,
  `multiple_versions_recorded`; native v1 keeps its separate 3-value `OMISSIONS`
  set unchanged).
- `model-config.json` leaves `agent_model.id` null when multiple models
  participated, attributing turns per model across `execution` and
  `control_plane` sessions and reconciling them against per-session `models` maps.
- `trace/01-execution.json` separates baseline/control runs from optimization
  attempts and rolls up redacted session telemetry per provider.
- `trace/02-result.json` keeps `verification: "unverified"`,
  `delivery_accepted: false`, and never claims top-level `verdict: "PASS"` while
  unverified. Metric validation checks offline self-consistency of `mean_s` and
  exact `statistics.median` (`median_s`) over the record's own `samples_s` arrays
  (not verification against external references), uses the v1 `same_lease_s0_s` /
  `-5%` gate shape (`target_minus_5pct_s`, `delta_pct_vs_s0`,
  `margin_to_gate_ms`, `clears_minus_5pct_gate`), requires each metric row to
  declare `reference_binding` (`"bound_control"` bound to matching-scenario
  `reference_control_ids` in `baseline_and_control_runs` whose `mean_s` matches
  `same_lease_s0_s`, or `"unverified_historical_reference"` with empty
  `reference_control_ids` and `clears_minus_5pct_gate: null` so unbound
  historical references are not marked as verified gate comparisons), and
  separates structured quality sub-gates from lossy caveats.
- `trace/03-optimization-log.json` conforms to InferRSI's native
  `optimization_log` v2 schema. Inside one bundle, execution attempts and log
  iterations are tied positionally (attempt `ordinal` 1..N paired with strictly
  increasing `round`, matching `candidate_id` and `outcome`) with distinct
  pre-run `rationale` and post-run `decision.reason` entries.

The UTC prefix uses the source's timezone-qualified run start truncated to a
second. The fallback is first preparation time. The manifest records the
timestamp basis. Keep the generated ID and prepared directory for retries.

Validate the inventory with `python tools/evidence/validate_evidence.py` from a checkout.
This checks layout, file digests, and the public JSON schema offline. The same
schema check rejects unknown or duplicate JSON fields before staging. User and
PR review remain essential for [privacy](../../../docs/privacy-security.md). Follow the
[archive guide](../../../docs/guides/evidence-archiving.md) for raw and oversized
records. The usual R6 reporting thresholds apply. The skill can reference a
previously approved versioned public archive or record an availability gap.
