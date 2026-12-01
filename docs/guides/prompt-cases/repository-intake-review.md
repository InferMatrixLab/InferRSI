# repository-intake-review

## Task and preconditions

Use this prompt to assess an external repository as a possible knowledge
source before anything from it enters the skill library. The result is a
bounded intake report. It does not add a skill, a knowledge record or
coverage credit.

Before using it:

- A governing issue accepts the intake scope for the repository.
- The repository's canonical location is known, and it can be read at a fixed
  revision.
- The existing knowledge owners that might overlap are known, or can be
  searched.

This case is distilled from the intake reports under
[`docs/reviews/`](../../reviews/), for example the
[AFD plugin intake](../../reviews/issue91-afd-plugin-intake.md) and the
[Local Dream scope review](../../reviews/local-dream-repo-to-skill.md).

## Prompt

```text
Task: repository-intake-review
Repository: <external-repo> at <fixed-revision>
Workload: none (source reading only)
Quality check: every statement is tied to a source anchor at <fixed-revision>

Use InferRSI to review <external-repo> for intake under <governing-issue>.
Read only at <fixed-revision> and do not run its code.

Do this:
1. Record identity and license: canonical location, the revision and tree you
   read, the license text and any mixed-license notices. Say whether the
   license covers every file or only the ones you read.
2. Pick one concrete mechanism worth extracting and state the question it
   answers. Prefer a mechanism that real callers in the repository consume.
3. List bounded source anchors: file, line range, Git blob, and what each
   range was used for. Mark tests as inspected, not run.
4. Compare with existing owners in the skill library and say which owner, if
   any, a later procedure would belong to. Do not register a new owner.
5. Describe the follow-up extraction a later authorized task should do, and
   the smallest environment it would need.

Report: an intake report with status, identity and license, selected
mechanism and decision, source anchors, ownership and follow-up.
Do not claim: executed results, compatibility beyond what upstream states,
or adoption of upstream benchmark figures.
```

## Constraints to confirm

- Read at one fixed revision. Every link in the report uses that revision.
- Upstream compatibility statements stay upstream statements. They are not a
  frozen or locally validated dependency set.
- Existing descriptors, owners and registries stay unchanged unless the
  governing issue says otherwise.
- Keep `<external-repo>`, `<fixed-revision>` and `<governing-issue>` as
  placeholders until the run.

## Expected artifacts

- One intake report with an explicit status line, such as descriptor-only or
  located-not-mined.
- A source-anchor table with revision-pinned links and blob IDs.
- A proposed list of positive and negative cases for a later extraction.

## Claims not to make from the case

- Reading source and tests is not execution evidence.
- An intake report is not a skill and does not earn coverage credit.
- Upstream performance claims are not adopted by the review.
- This case is guidance, not performance proof, and does not by itself justify
  `PASS`.

## Evidence link

The review is source reading, not a measured run, so no evidence record
applies. The link is omitted.
