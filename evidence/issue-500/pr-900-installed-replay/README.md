# PR #900 installed Omni Record replay

Two source compositions at PR head acb7cd755d4176909d774c7214f2518d1c8df466 each ran from a newly installed wheel in an isolated directory outside the source checkout. The commands use the installed inferrsi entry point and specify all inputs through argv. No piped input is required.

| Source base | Exact tested commit | Exact tested tree | Find card |
| --- | --- | --- | --- |
| 7346218e8509939735692c0376f9a8adb81df5a2 | e03db46ef0e6b560784355badc114c728adde7d6 | bbc5aca7f620cf3566374329f138de9e3eb708e7 | available |
| eb24416a1dec036d3a1ff8110c8fa8c6f715a252 | 688bd2b9d3f8c9a10ffb56a6d8a7d825f75061f3 | 9fd41068702e657902972641b4648626d73151c1 | complete |

Both installations loaded generation sha256:062028475577fcfb0ff42addb5514bbc616f721a483cac42acde63f86d4f02d9. Their installed manifest bytes are identical. The included manifest was independently compared with both wheels and source distributions, and each of its 4,504 listed files was verified against both wheels and installations. The manifest itself is the 4,505th file.

evidence.json pairs each command's exact argv and exit code with stdout and stderr bytes and SHA-256. The 72 raw streams include each empty stderr file. For each target and each of six records, the first Find result gives the installed revision pin, the exact L3 group read returns the bound attachment and record.json in that order, and the one-byte-short L3 read returns over_budget with zero bodies. The receipts also record the exact source archive, sdist, wheel, and historical wheel hashes.

Run python verify.py pr-900-installed-replay.zip from a directory containing the ZIP and the extracted verifier. To also verify the tested commit/tree and parent identities, and compare delivered bytes with all 12 historical Git source blobs, add --git PATH_TO_INFERRSI_CHECKOUT. The local Git checkout must include both tested commits and frozen source commit e2f3be102c66c358803ed2186ed67bf627ebcbdf.

[Reviewer request](https://github.com/InferMatrixLab/InferRSI/pull/900#pullrequestreview-6126354287)
