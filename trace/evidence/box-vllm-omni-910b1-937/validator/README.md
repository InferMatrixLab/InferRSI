# Validator

The offline auditor pins the frozen #937 acceptance contract: media
digests and per-phase check receipts, same-request witnesses, rollback
attribution with operation receipts, 503 drain window ordering, refusals and
cleanup. Run the command below from the directory that contains the extracted
`box-vllm-omni-910b1-937/` bundle, with PyAV installed and the reviewed
InferRSI checkout on `PYTHONPATH`, so the auditor can import
`tests.box.vllm_omni.media_parity`:

```bash
PYTHONPATH=/path/to/InferRSI python box-vllm-omni-910b1-937/audit_pilot.py \
  --root box-vllm-omni-910b1-937 \
  --output box-vllm-omni-910b1-937/full_audit.json \
  --results-dir box-vllm-omni-910b1-937/results \
  --index-out box-vllm-omni-910b1-937/receipt_index.json \
  --archive-id box-vllm-omni-910b1-937-v3 --expected-calls 8
```

`parent_source.py` is the unmodified module source the patch is applied to.
