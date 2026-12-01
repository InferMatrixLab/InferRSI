# Issue #714 installed migration evidence

This directory supplies the full ledger referenced by the [published installed-candidate summary](https://github.com/InferMatrixLab/InferRSI/blob/9acdd744ee3ac3cdb32fe529d105b1b94483e751/evidence/issue-500/70bce0ed-installed-acceptance/crosswalk.json) and the seven Task route receipts requested in [#714](https://github.com/InferMatrixLab/InferRSI/issues/714#issuecomment-7315534575). Both came from the same installed candidate.

- Candidate commit `70bce0ed2072bb985110df877571c0c5d9d89d0d`, tree `6a6e1f08ea29d5550ad014de133adaa4c218ec78`, and installed wheel SHA-256 `48a12208bce75c2361bd88fe9f9dce0797aaa0b3e2f78b27f914bfaa3d4ba5ad`.
- Installed generation `sha256:88d4dc31bff5f44bc148be214a14c97bef9e33d15c3f22791e48c4ae3b88882e`.
- Frozen v0.3.4 wheel SHA-256 `9a1015f2c1e1347f46d1ca899d2cb8e32c8279a75e88669b9de1a8c8bda5b6c9`. For Git provenance, prepend `src/inferrsi/knowledge/` to a member alias and use the [frozen source revision](https://github.com/InferMatrixLab/InferRSI/tree/e2f3be102c66c358803ed2186ed67bf627ebcbdf/src/inferrsi/knowledge/data/skill_library).

## Original and consumer reconciliation

- [Full crosswalk](crosswalk.json) is the exact 434,318-byte ledger identified in the earlier summary. `members` has 715 distinct original paths. Each row carries the frozen byte size, SHA-256 and owner, plus the complete, matching installed atom ref, revision and layer. Two paths have multiple complete matching pins and each path is counted once.
- `consumers` gives all 107 v0.3.4 consumer refs and revisions, their Record JSON SHA-256, and the original document alias and digest. Join the alias and digest to `members` and compare the consumer pins and fingerprints with the [frozen reader receipt](frozen-consumers.json). `candidate_public_ref_present` records public availability independently of the original-document binding.
- `alternate_immutable_sources_excluded` records the Day-0 and Performance Intake preludes, including their commit, source path, byte range, pin and digest. These are slices from newer revision `7626c58f8158986770f0515888572ebb550d1751`. Their bytes and digests differ from the complete v0.3.4 originals. Use the complete matching pins under `members` when accounting for either old path.

## Seven installed Task routes

[Task route receipt](task-routes.json) gives the installed ref and revision, router-card SHA-256, four layer results and two public CLI trace digests for each of the seven Tasks. Source byte ranges were checked against the [frozen Task manifest and source archive](https://github.com/InferMatrixLab/InferRSI/tree/70bce0ed2072bb985110df877571c0c5d9d89d0d/tests/fixtures/atomic-reader).

- The installed reader ran all 28 L0–L3 checks against the pinned generation. All delivered at the exact budget and returned `over_budget` with zero body bytes one byte below it. The 21 foreign-context L1–L3 probes returned `not_applicable` without bodies. L0 is public discovery. The router returned no L3 body when given no Task.
- Each matching Task and the router returned the same L3 card bytes and pin. Seven public `skills enter` calls and seven `skills resource` calls checked the installed entry and card. The Day-0 and Performance entry probes checked the updated installed instructions for presence. The other five entry probes matched the frozen entry instruction fingerprints.
- The [CLI replay receipt](task-cli/receipt.json) includes the actual argv, exit status, byte sizes and SHA-256 digests, together with all 28 adjacent raw stdout and stderr files. The recording uses the absolute paths from the original run. To replay from another offline installation of the same wheel, substitute the executable and sealed skills directory in argv and set the recorded generation. The serialized resource paths will vary by installation. Compare the resolved card size and SHA-256 to confirm its content.

- These are author-side installed receipts. Independent reproduction, retirement sign-off and formal legacy-package acceptance remain open.

[SHA-256 checksums](SHA256SUMS)
