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

## Cases

- [Hy4-Flash-FP8 single-request TPOT](hy4-flash-fp8-tpot.md)
- [Hy4-Flash-FP8 1P1D Decode throughput](hy4-flash-fp8-1p1d-decode-throughput.md)

## Add a case

Add the case as `docs/guides/prompt-cases/<task-slug>.md`. Copy
[`_template.md`](_template.md), keep every section, and replace the
placeholders. Use a short task slug for the filename. Leave private and
run-specific values as placeholders. Do not commit traces, transcripts, or
run logs in this directory.

## Ascend A3 prompt cases

- [Hy4-Flash BF16 steady output throughput](hy4-bf16-steady-throughput.md)
- [DeepSeek-V4.1 Flash 1P1D steady output throughput](dsv41-pd-steady-throughput.md)
- [DeepSeek-V4.1 Flash Prefill input throughput](dsv41-prefill-input-throughput.md)
- [DeepSeek-V4.1 Flash Decode throughput at fixed load](dsv41-decode-fixed-load.md)
