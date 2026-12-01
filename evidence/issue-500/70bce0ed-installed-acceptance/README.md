# #900 installed shared-candidate acceptance

The exact shared candidate was `70bce0ed2072bb985110df877571c0c5d9d89d0d`, tree `6a6e1f08ea29d5550ad014de133adaa4c218ec78`. It produced a sealed 0.3.5 sdist and an offline pip installation from a wheel rebuilt from that sdist. All 4,515 sealed files matched by path and bytes from staging through installation. [#900 merge receipt](https://github.com/InferMatrixLab/InferRSI/pull/900#issuecomment-7304632663)

- **Public Record replay.** All 18 frozen Records passed all 180 CLI calls, with zero retries and 360 rehashed stdout and stderr streams. Every Find matched at rank one. The replay checked L1 decisions, Record material, exact and one-byte-short L3 reads, attachment provenance and refusal of foreign pins and attachments. [Structured receipt](receipt.json)
- **Frozen source fidelity.** The same install verified 715/715 whole v0.3.4 originals and 107/107 document bindings. The count requires an exact old source path, frozen immutable source, full bytes and a byte match to the official wheel. The complete old-package acceptance gate is tracked separately in #715 and #745. [Crosswalk summary](crosswalk.json)
- **Artifact identity.** Wheel SHA-256 `48a12208bce75c2361bd88fe9f9dce0797aaa0b3e2f78b27f914bfaa3d4ba5ad`. Sealed generation `sha256:88d4dc31bff5f44bc148be214a14c97bef9e33d15c3f22791e48c4ae3b88882e`. [Checksums](SHA256SUMS)
