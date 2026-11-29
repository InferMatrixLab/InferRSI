# Issue #500 public CLI and receipt rollback evidence

The [downloadable ZIP](cli-and-rollback.zip) contains six ledgers, this note, the manifest, and SHA-256 checksums. Verify the extracted files against `SHA256SUMS`. The manifest records the SHA-256 of each original local ledger, the SHA-256 of each published ledger, and all content substitutions. The original subprocess streams were hashed and counted before export. Exit codes, logical paths, revisions and measured stream hashes and byte counts are preserved. Absolute local paths use numbered placeholders, and six copies of the same public resource body use a placeholder with the original body length and SHA-256 recorded in the manifest. The original streams are retained separately. [Evidence request](https://github.com/InferMatrixLab/InferRSI/issues/715#issuecomment-7248392780)

## Frozen public CLI workload

The frozen Windows workload ran 21 journeys and 64 public CLI calls on the official v0.3.4 wheel and on the isolated installed trial. Counts cover raw stdout from discovery, navigation, reads, repeats, budget and authorization refusals where exercised, and response receipts. Both workload runs had zero stderr bytes.

- Ordinary Skill, 9 journeys and 27 calls, went from 186,129 to 180,346 bytes.
- Record, 4 journeys and 11 calls, went from 96,113 to 86,962 bytes.
- Finding, 4 journeys and 11 calls, went from 183,419 to 142,652 bytes.
- Composition, 4 journeys and 15 calls, went from 163,325 to 163,029 bytes.
- Total stdout went from 628,986 to 572,989 bytes, a reduction of 55,997 bytes (8.90%). [Ordinary baseline](https://github.com/InferMatrixLab/InferRSI/issues/715#issuecomment-7202632004) · [Typed baseline](https://github.com/InferMatrixLab/InferRSI/issues/715#issuecomment-7205493284) · [Trial results](https://github.com/InferMatrixLab/InferRSI/issues/715#issuecomment-7248276015)

The official wheel was `inferrsi-0.3.4-py3-none-any.whl`, SHA-256 `9a1015f2c1e1347f46d1ca899d2cb8e32c8279a75e88669b9de1a8c8bda5b6c9`. The isolated trial wheel was `inferrsi-0.3.5-py3-none-any.whl`, SHA-256 `83a3f7f025fbb06c767336dec022083aa8f1fafdc1d87935a24a729cc80e22bf`, built from `df26155769e7d1c8f7138ffd313ac5c1d5b3fbb7`. It used shared candidate `b3fe9e8228bbcb4edabf36412b75e42de16a4d70` and local Reader CLI commit `3bb4ff3ebad7e5df4197be08683097f800d1921c` on the then-published Reader `52bcbb16a23231256a9fbff3d4fbf2e7a38767d8`. The trial enabled candidate CLI routing explicitly in an isolated installation with the legacy library held out. Its sealed generation was `sha256:3ff19177a2cbae136a1dbc5076ffb51c5c7bbce7a52d31f49a3dc829b94ea925`.

## Saved material flags

The nine focused probes cover `checkout:performance-ceiling-analysis` and its exact acceptance-criteria resource. With a current revision, the saved `--material --resource … --omit-resources` command delivered the 5,917-byte resource with the same body hash as the old release. Stdout for this command was 18,385 bytes on the old wheel and 17,097 bytes on the trial wheel. The trial refused a 5,916-byte budget as `over_budget` without emitting the body, refused an invalid or unauthorized resource, and refused the stale v0.3.4 revision. The focused ledger retains the exact commands and responses.

## Earlier installed release swap

The rollback ledger is from the earlier isolated trial `fab863d326493c59ca4827f0b7e4a2177bbbd695`, wheel SHA-256 `d90bd710b0673388a8b60c250fb018c876c3c2fa7750a9e81228ee096074a48f`. It records a switch to the sealed trial and restoration by reinstalling the official v0.3.4 wheel. The saved old receipt has SHA-256 `41d15f44ae9b03ba0a103a9a7f19dcd6d54746c3375cb46bc12a90bda96843ac`. It records 38 probes in total. The 29 restored-release calls replayed one L1, two refusals, and 26 ordered L3 reads with matching exit codes and exact stdout and stderr lengths and hashes. The restored calls emitted 595,523 stdout bytes and zero stderr bytes. The six separate follow-up probes preserve the earlier saved-flag failure later addressed in the `df261557` focused run.

Whole-corpus verification, normal release publication, real host acceptance, rollback on the final release candidate, and Day-3 remain covered by the [#715 checklist](https://github.com/InferMatrixLab/InferRSI/issues/715) and [main cutover PR](https://github.com/InferMatrixLab/InferRSI/pull/745).
