# InferRSI #714 LMCache KV tier management checkout replay

The replay covers the checkout migration claimed on
[InferRSI #714](https://github.com/InferMatrixLab/InferRSI/issues/714#issuecomment-7245335436).

- Candidate base 022968d4bdda3cb4d1405b3199a24ad347cbca72
- Implementation head 87713326afa57425ebfbaa6e00302c1a21997321
- Implementation tree de4be27d1a8ec084bb8273c9a0d55ab23d8975d8
- Published v0.3.4 source commit e2f3be102c66c358803ed2186ed67bf627ebcbdf
- Published v0.3.4 wheel SHA-256 9a1015f2c1e1347f46d1ca899d2cb8e32c8279a75e88669b9de1a8c8bda5b6c9

The ledger includes 14 authentic v0.3.4 CLI calls and their unmodified raw
stdout and stderr. The checkout and two representative package identities
returned the same 13,402-byte original. The 107 legacy package manifests
declare this shared original. The Flare hyperlink is navigation, and its
old identity rejects direct access. The checkout has zero mandatory external
files and had no standalone legacy host entry.

The old public L1 DecisionSource response was partial, omitted validation
and contained 4,931 bytes. It is distinct from the 3,199 bytes selected by
the candidate Reader. Candidate receipts cover the ordered L0 through L3
groups, exact and short budgets, authorization, and stale revisions. Normal
public CLI and installed host acceptance remain tracked in #715.

Two independent fixed-source builds produced 3,417 byte-identical files.
The preserved
[original guide](https://github.com/InferMatrixLab/InferRSI/blob/e2f3be102c66c358803ed2186ed67bf627ebcbdf/src/inferrsi/knowledge/data/skill_library/systems/engines/lmcache/kv-tier-management/SKILL.md)
records the LMCache/LMCache c3b875a source-only Apache-2.0 provenance and
pre-existing not_run state.

Verify the ZIP against the adjacent SHA256SUMS. The ZIP carries checksums
for the archived results and receipts.
