# Audit recurrent KV finalization migration evidence

Implementation `7e76e6a70d331db2c82d592e356a05337dbe10ab` was built from shared candidate `e8b57f3d8a5d94512158af4ea2315c9b6ff85d08`. The built generation is `sha256:69c7505255ff9e202980cb2dbaa913afeea63a4c09df839c172c28d6a2f5861f`. Two independent installations matched across all 3,586 files.

- `legacy/` contains the native v0.3.4 public CLI ledger, stdout and stderr for 18 calls, and the 6,851-byte published L1 decision card. Its original partial state preserves `candidate` and `not_run` with `validation` absent. The five old original files match the wheel and the pinned Git object.
- `candidate/` contains the installed Reader result and receipts for the original order, exact byte caps, one-byte-short refusals, denied access, stale generation, and a different checkout attempting to read an equivalent path. Reader L1 holds ordered source excerpts. The separate public decision-card baseline is available under `legacy/`.
- `package:inferrsi.common.skills.audit_recurrent_kv_finalization` could read the same five original files under its own old revision. The `package-material-07` receipt identifies `SKILL.md` as its old document. The shared guide atom is reused from #756 and the existing #782 mandatory binding remains intact. The migration adds the checkout while the package bindings remain in the separate #714 package work.
- `SHA256SUMS` verifies every bundled payload against the bytes used in this review. Each native CLI stream also has its own digest in the legacy ledger.
