# Verify the pilot

Run the [driver](../README.md#reproduce) from the frozen model and engine pins.
The trial index, timing summaries and source receipt digests are generated from
the original run records by `materialize.py`. Recompute them by passing the
original pilot output to `--pilot`, the extended output to `--chain`, and a
new output directory with the model manifest to `--bundle`.

`python tools/validate_evidence.py` verifies the bundled files and digests.
The public trial index supports recomputing the schedule totals. The original
per-request receipts, server logs and clips remain in controlled storage.
