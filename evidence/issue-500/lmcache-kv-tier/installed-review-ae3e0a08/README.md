# InferRSI #838 installed LMCache receipts

This replay covers the [LMCache checkout claim](https://github.com/InferMatrixLab/InferRSI/issues/714#issuecomment-7245335436) and [the current review](https://github.com/InferMatrixLab/InferRSI/pull/838#pullrequestreview-6103578874). The implementation head is `87713326afa57425ebfbaa6e00302c1a21997321`. Its parent and merge-base on both candidate snapshots is `022968d4bdda3cb4d1405b3199a24ad347cbca72`. The [previously reviewed ZIP](https://github.com/InferMatrixLab/InferRSI/raw/2ae53f61fb5e8efa0bb4b31072cadd8d06070f02/evidence/issue-500/lmcache-kv-tier/lmcache-kv-tier-87713326-receipts.zip) used that parent and the standalone tree `de4be27d1a8ec084bb8273c9a0d55ab23d8975d8`. Its 14 installed v0.3.4 calls remain the legacy comparison.

- **Recorded review snapshot.** Base `e11dbffe1c5a5d128520148bf90e0973be2ef38e` and merge tree `16efe6a83fbb2a0477c061da1435d5f3606922fa`. This wheel installed with pip's `--no-compile`, with 3,502 sealed files. Its installed Reader from `site-packages` verified the four layers. The historical snapshot preceded the public atomic CLI.
- **Shared candidate trial.** Base `ae3e0a082b98bb1d0d40d4339f74333700621a03` and merge tree `0f7aaef465a449e17592164304045440a3402965`. The wheel installed with ordinary pip compilation. All 4,127 sealed files match the staged generation. There were 84 additional pip bytecode caches, 1,770 catalog items and 34 host entries.
- **Joint #835 trial.** Adding exact Flare head `9a8f93e0861694901e14965da6e76f76928b84c0` gives tree `0d41ee673f1bce8bce9098b739865ba2bae3d368`. Its wheel installed with ordinary pip compilation and matched all 4,152 sealed files. The additional Flare paths belong to [the separate #835 claim](https://github.com/InferMatrixLab/InferRSI/issues/714#issuecomment-7243669645).

All three wheels stage the generation from their exact merge trees. The installed wheels omit the legacy skill-library directory so the calls exercise the atomic generation without a legacy fallback. The #838 source consists of five paths and their bytes match the PR head in every merge tree. Sealed content and installed CLI output are trial evidence for the pinned inputs.

## Installed behavior

- `checkout:kv-tier-management` returns the original 13,402-byte guide. The matching v0.3.4 Git blob is `8e3a244e37738bd1721e3cebad509981090220f2`. The installed Reader checks L0 through L3 selection order, per-atom permission, exact budget, one byte under budget and stale revision. The L1 selected source has 3,199 bytes. The public L1 decision card is 4,931 bytes, remains `partial` with `validation` missing, and matches the old fields with the candidate revision substituted.
- On the shared candidate trial, the installed public Read succeeds for the checkout identity, rejects wrong revision and insufficient budgets, and refuses the legacy package alias under the checkout. Its catalog does not contain the Flare composition.
- In the joint trial, the public CLI reads the Flare guide under `checkout:audit-flare-session-lifecycle`. Its LMCache link resolves to the authored path. The Flare checkout returns `resource_unavailable` with zero bytes for the LMCache resource. Selecting the LMCache checkout returns the same original. Under explicit caller grants supplied at the installed Reader's permission interface, each owner reads its own source and direct cross-owner reads return `permission_denied` with zero bytes. This demonstrates navigation and denial on the joint tree. There is no Flare-to-LMCache dependency grant.
- The installed trial also replays the exact two old package commands. The `package:inferrsi.common.skills.rsi_evidence` legacy route recognizes its old revision but returns `resource_unavailable` with zero bytes for LMCache. The `package:inferrsi.common.skills.task_debug` identity exists as a Skill composition with no legacy package resource route. Its old command exits 2. Their package migration and compatibility remain part of #715.

## Verification

The archive includes each staged inventory, wheel SHA-256 and Reader ledger. For the shared candidate and joint trial, `cli.json` records actual installed argv, exit codes and SHA-256 hashes of stdout and stderr. Raw output files retain those bytes. The scoped source checks passed 22 tests on the shared candidate trial and two named migration tests on the joint trial. Ruff passed for the #838 test file. The Python fixture tests in the source tree use the exact tree's stock legacy assets. The wheels were built and checked before those fixtures were populated.

From a repo with the pinned commits, independently reproduce the merge trees with Git 2.56 or another version that supports the explicit merge-base option.

```text
git merge-base e11dbffe 87713326
git merge-base ae3e0a08 87713326
git merge-tree --write-tree e11dbffe 87713326
git merge-tree --write-tree ae3e0a08 87713326
git merge-tree --write-tree --merge-base=022968d4bdda3cb4d1405b3199a24ad347cbca72 0f7aaef465a449e17592164304045440a3402965 9a8f93e0
```

To build a replay, export the resulting tree and remove `src/inferrsi/knowledge/data/skill_library` from that export. Build `src/inferrsi/_atomic` with `inferrsi.knowledge.atomic_build.build_generation`, using `src/inferrsi/knowledge` and the fixed source root at the published v0.3.4 commit `e2f3be102c66c358803ed2186ed67bf627ebcbdf`. Grant build operations `read`, `retain` and `redistribute`. The wheel build used setuptools 84.2.1, setuptools-scm 10.3.4, wheel 0.48.0 and PyYAML 6.0.4. Install in an empty environment, clear source-checkout imports, and point `INFERRSI_KNOWLEDGE_GENERATION` to the exact seal in `build.json`. Check the generation with `InstalledGeneration` and use the commands and budgets in `cli.json`. For permission probes use a Reader policy that grants `read` to the caller's checkout reference and its own atom references only.

Compare the ZIP to the adjacent `SHA256SUMS` and its extracted files to the `SHA256SUMS` inside the archive.
