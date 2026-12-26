# Reading the GLM-Image receipts

## Image checks by phase

For a measurement invocation, `quality: true` records that the warmup and both
measured images matched the three frozen stock RGB hashes. The packed validator
leaves `comparisons` empty in this phase. Each managed trial identifies its
phase in `invocation`. The direct trials carry `phase: "measurement"`.

In the packed quality phase, the baseline saves the reference images. The
candidate records the pixel and channel differences for all four images,
including the second teapot seed. The public verifier checks those counts and
the changed-seed control. Run `python results/verify.py` from the bundle to
recompute the comparisons and timings.

## Original controller observations

Each `observation_sha256` in the shared and packed summaries covers the exact
bytes of the controller's original `observation.json`, including its assessment.
A reviewer with the original campaign workspace can run the following command
from the bundle.

```sh
python results/verify_observations.py "$GLM_RSI_WORKSPACE"
```

The check locates the original observation for each cohort, verifies its digest
and verdict, and compares each reported speedup with the assessment. This covers
the initial inconclusive stock qualification, both rounds and both independent
finals. The public trial exports support the separate timing replay.

## Controller and toolkit versions

The shared-table comparison used InferRSI `5058434f`. The packed-Q/K
comparison and the direct stock/packed run used `1c235ec9`. Each timing result
compares arms within its own cohort. The documentation-only changes between
`1c235ec9` and `bf1968eb` concern the later controller.

The run specification pins image
`sha256:a1abda7da5d6acdb2523f9521fd234fc0b07b98f87bd416b2d1b511f5642e75b`
and driver `25.5.0`. Subsequent inspection of that image found `version=9.3.0`
in `/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/ascend_toolkit_install.info`.
The launch script mounts the host driver and firmware and uses the image's
toolkit. The original measurement receipts omit the toolkit version. For the
acceptance record, CANN 9.3.0 is an image-derived identification made after the
run.
