# <task-slug>

## Task and preconditions

Describe the developer task this prompt is for. State what must already be
true before someone uses it, such as a checkout, a workload, or a quality
check that is already chosen. Use placeholders for private or run-specific
values.

## Prompt

```text
Task: <task-slug>
Repository: <repo-checkout>
Workload: <workload>
Quality check: <quality-check>

<preconditions>

Do this:
1. <step>
2. <step>

Report: <artifact-names>
Do not claim: <excluded-claims>
```

## Constraints to confirm

List the constraints to confirm before using the prompt. Include the scope
that stays fixed and any value that must remain a placeholder, such as
`<MODEL_PATH>` or `<REMOTE_HOST>`.

## Expected artifacts

Name the artifacts the prompt should lead the developer to produce, and the
role of each one. Do not paste traces, transcripts, or logs.

## Claims not to make from the case

State the conclusions this case does not support. A prompt case is guidance.
Do not treat the case or its examples as performance proof. It is not a
measured verdict and does not by itself justify `PASS`.

## Evidence link

Optional. When citing evidence, link only an approved public fixed version.
If none exists, omit the link.

- Approved public record: `trace/evidence/records/<record-id>/` at `<fixed-revision>`
