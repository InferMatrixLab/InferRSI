# Prompt cases

This directory holds curated prompt guidance for developers. A case is an
edited usage guide for one task: the preconditions, a prompt to adapt, and
the limits of what that prompt is for.

A case here is not a single run's `prompt.md` under
[`evidence/records/`](../../../evidence/records/). It is not a Knowledge Case
under [`src/inferrsi/knowledge/`](../../../src/inferrsi/knowledge/). It is not
a place for traces. Maintainer-analysis traces belong in
[`evidence/records/`](../../../evidence/records/README.md).

When a case cites evidence, link only an approved public fixed version. If
none exists, omit the link. Do not treat the case or its examples as
performance proof.

## Add a case

Add the case as `docs/guides/prompt-cases/<task-slug>.md`. Copy
[`_template.md`](_template.md), keep every section, and replace the
placeholders. Use a short task slug for the filename. Leave private and
run-specific values as placeholders. Do not commit traces, transcripts, or
run logs in this directory.

## Cases

- [service-reuse-decode-latency](service-reuse-decode-latency.md): search for
  lower decode latency on a running service under a frozen service-reuse
  protocol.
- [stacked-round-image-latency](stacked-round-image-latency.md): stack several
  optimization rounds on an image engine while keeping images identical.
- [day0-checkpoint-bringup](day0-checkpoint-bringup.md): bring a new checkpoint
  up in an existing engine and show parity with a reference.
- [local-exploratory-search](local-exploratory-search.md): run exploratory
  rounds on one machine without an acceptance issue.
- [repository-intake-review](repository-intake-review.md): assess an external
  repository as a knowledge source before intake.
