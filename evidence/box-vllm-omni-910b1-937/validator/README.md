# Validator

The offline auditor pins the frozen #937 acceptance contract: media
digests, same-request witnesses, rollback attribution, 503 drain window
ordering, refusals and cleanup. Replay with the archived `audit_pilot.py`:

```bash
python audit_pilot.py --root box-vllm-omni-910b1-937 \
  --output full_audit.json --index-out receipt_index.json
```

`parent_source.py` is the unmodified module source the patch is applied to.
