# #715 response field comparison for eight first-party Tasks

The earlier three-surface rehearsal showed raw stdout differences from v0.3.4. This receipt joins the eight owner-approved package references and revisions to the published historical calls. It rehashes the 96 captured responses from the new isolated wheel, Codex and WorkSwarm installations. The existing verifier also compares the parsed JSON with the rehashed historical captures.

- All 96 calls contain every historical field with its original value. The prior rehearsal omitted 17 metadata fields from the original and Record responses. The local compatibility change restores those fields.
- All 24 original and 24 Record payloads match their frozen original or approved Record SHA-256. The full and compact L1 responses preserve their historical field values.
- Full stdout SHA-256 still differs for each call. The new fields are knowledge_generation and receipt. Original and Record responses also carry status. The three new hosts agree byte for byte for each of these 32 commands.
- The code under test was local commit 8ff5c130fa7059c31a9a393b6ec63783e23f7621 with isolated generation sha256:c9af07fb859f090480162066c30ef45f16f0824cec8c214c2b82cda97d3e003a. Formal release acceptance for #715 remains 0/107. These calls still need the authorized release replay, including the separate ordered group and budget checks.

[Field comparison receipt](receipt.json) SHA-256 is c3730e58061e3b0d877d94803b2f498bd36e368f635c3388745155ed6a907f7f. [Historical receipt](https://github.com/InferMatrixLab/InferRSI/blob/1f1a956488c3d68eac01565f192e78873b39058a/evidence/issue-500/715-eight-task-callers/README.md) · [Owner disposition](https://github.com/InferMatrixLab/InferRSI/issues/715#issuecomment-7322700935) · [Independent scope review](https://github.com/InferMatrixLab/InferRSI/issues/715#issuecomment-7323237417)

## Source for the isolated replay

The [source snapshot ade05010b280](https://github.com/InferMatrixLab/InferRSI/commit/ade05010b2801acce51fa106bc3cd4b90fadc687) has the same Git tree (d0e1d45c664c2cae7f3bf82ff38fbfa01aea7790) as the local replay source 8ff5c130fa7059c31a9a393b6ec63783e23f7621. Its [parent snapshot](https://github.com/InferMatrixLab/InferRSI/commit/253b5362799209b0dcfe0504579b2021c9390741) has the exact prerequisite tree (27a09d36ecaaa7766910290be7afed486eb3f2e7). Compare the snapshots to inspect the three-file change that restores the 17 historical response fields.

The replay used a separately authorized private fixture. Replaying the installed comparison requires the fixture and its applicable permission. This source link records the isolated trial. Formal legacy package acceptance remains 0/107 pending verification against the authorized cutover artifact.
