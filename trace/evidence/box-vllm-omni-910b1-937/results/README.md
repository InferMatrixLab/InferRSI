# Results

Six arms from the v6 run on one exclusive Ascend 910B1 card. The hardened
offline auditor reports `verified: true` with `rollback_verdict: pass`, 19
checks and eight decoded media comparisons; cold-to-cold parity is `exact`.

- [summary.json](summary.json)
- [trials.jsonl](trials.jsonl)
- [receipt_index.json](receipt_index.json): SHA-256 of every published file
- [full_audit.json](full_audit.json): auditor output for the archive
- [core-integrity.json](core-integrity.json): SHA-256 of the retained files
- [artifacts.json](artifacts.json): archive authority

`receipt_index.json` is written last, after `trials.jsonl` and `summary.json` are
final for the published `--archive-id`. A replay that rewrites those files
requires rebuilding the index and publishing a new archive version.
