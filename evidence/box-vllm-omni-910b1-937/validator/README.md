# Validator

The offline auditor pins the frozen #937 acceptance contract: media
digests and per-phase check receipts, same-request witnesses, rollback
attribution with operation receipts, 503 drain window ordering, refusals and
cleanup. Replay from the extracted archive root:

```bash
python audit_pilot.py --root box-vllm-omni-910b1-937 \
  --output full_audit.json --results-dir results \
  --index-out receipt_index.json \
  --archive-id box-vllm-omni-910b1-937-v3 --expected-calls 8
```

`parent_source.py` is the unmodified module source the patch is applied to.
