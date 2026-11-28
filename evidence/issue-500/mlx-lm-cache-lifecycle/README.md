# MLX-LM generation cache lifecycle migration receipts

Evidence for InferRSI #714, `checkout:generation-cache-lifecycle` and the old
owner `package:inferrsi.common.skills.generation_cache_lifecycle`.

- Proposed code base `e11dbffe1c5a5d128520148bf90e0973be2ef38e`
- DCO-signed code head `1320954f61c229aaebce7f00961066e9bdf5a65b`
- Code tree `a4fb547c1890dbe91aa7d35536f2617e35e35e51`
- Native v0.3.4 checkout ledger SHA-256 `5867fb6c235341366610d5028f8784269ad41686a423f91dc74944e833407bc0`
- Native v0.3.4 package-owner ledger SHA-256 `287018c859e773e230c81b2b3a3ed1aa242747a9ccc57fc4d7045606dc5568dd`
- Archive SHA-256 `f6b250f0ac4abd4055fd4e883d7ba01627e19234af4de151dfb8c38d2e19b5c9`

`receipts.zip` includes 25 original checkout/authorization CLI calls and two
original package-owner CLI calls, with exact stdout and stderr for every call.
It also includes the bound frozen byte inventory, candidate-installed L0–L3
receipts, and `SHA256SUMS` for the archived artifacts. The package-owner replay
checks the original document and binding. Full package migration is tracked under
#714. The model stays disabled and the source-only validation remains `not_run`.
