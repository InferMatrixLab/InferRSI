# #500 public CLI replay on the installed shared candidate

Candidate `eb24416a1dec036d3a1ff8110c8fa8c6f715a252` was built as an sdist, built into a wheel, then installed with pip outside the checkout. Its wheel SHA-256 is `3f5721ec293a9b171d3637458ab47c2376b6f421d4f0425e89a96a993e6f0c4c`. The installed knowledge generation is `sha256:fc98e6e79999915dd4a9ff174fe5d2facb9f512ae8b594c05688cb165b3bacdb`, with 4,331 sealed files.

Run each candidate `argv` array in the [command and receipt ledger](public-cli-21-paths-64-calls.json) through the installed `inferrsi.exe` in a directory outside the checkout. Set `INFERRSI_KNOWLEDGE_GENERATION=sha256:fc98e6e79999915dd4a9ff174fe5d2facb9f512ae8b594c05688cb165b3bacdb`. The ledger gives the actual arguments, exit code and both stream fingerprints for each candidate and old baseline call. Find uses the frozen command, and each subsequent Read follows the exact candidate revision and public continuation returned during the run.

- 9 ordinary Workflow paths and 27 calls passed.
- 4 Record paths and 11 calls passed, including the four CacheDiT paths.
- 4 finding paths and 11 calls passed.
- 4 composition paths and 15 calls passed.

All 64 candidate calls ran as separate processes without skipping or reusing earlier captures. The checks compare discovery rank, decision status and body byte counts, revision-normalized L1 cards, delivered content hashes, and the applicable budget or stale-revision receipts. Candidate command envelopes can carry current revisions and generation identifiers. The two sets of raw streams, 128 each, were independently checked against the listed lengths and SHA-256 hashes before export. [Review request](https://github.com/InferMatrixLab/InferRSI/issues/715#issuecomment-7302848285)
