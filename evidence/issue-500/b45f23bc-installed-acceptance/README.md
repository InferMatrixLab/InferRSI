# #500 installed shared-candidate acceptance

The exact shared candidate was `b45f23bc78e2da07d63ef97143b8fd3302237750`. An isolated build from its Git archive produced a sealed 0.3.5 sdist, then a wheel that was installed with offline pip. The installed wheel SHA-256 is `509825cbf6e1b0f53f57b5e2e40d36ad652fd0de35550374f8e6a8bb48b62298`. The source-mount proof was local to the replay.

- **Frozen coverage.** The installation contained **715/715** full v0.3.4 originals and **107/107** document bindings. Each count requires verified provenance, the exact frozen Git source commit and path, full bytes, and an exact official wheel match. Two new #898 excerpts cite the same paths at a newer source commit and contribute zero originals.
- **#898 on b45.** The installed no-legacy public CLI passed **8/8** calls across Day-0 and Performance. Each ran Find, returned L0 Read, exact-budget L3 schema Read, and a one-byte-short L3 refusal with zero delivered bytes. The schema bodies were 2,186 B and 11,276 B. All 18 streams, including an environment probe, were rehashed.
- **Frozen public CLI on b45.** **21/21 paths** and **64/64 calls** passed, with zero skips and zero reused Find processes. Stdout was 590,494 B versus 628,986 B for the frozen baseline. All 128 captured streams were rehashed.
- **Attachment Records on b45.** **12/18** frozen Records passed, covering every current pin in the sealed candidate. Six frozen Omni Record refs were absent. The replay ran 120 calls and rehashed 240 streams.
- **#843 on earlier exact merge d7afb297.** The stock install replayed **7/7** frozen public commands with byte-identical stdout. The locally staged atomic install delivered **7/7** original RSI Evidence aliases and **7/7** Router cards through its internal test route, and **0/7** aliases through the frozen public route. The internal checks supplied a frozen caller and exact pins. All 56 negative controls returned zero body bytes.

The complete old-package acceptance gate remains **0/107**. The 107 document bindings measure source fidelity. Owner authorization, whole-package compatibility, managed workloads and production publication remain separate acceptance gates for #715/#745.

- [Crosswalk](crosswalk.json) contains original metadata for all 715 paths and 107 binding consumers. It includes source aliases and digests and the two excluded excerpt pins.
- [Structured receipt](receipt.json) records the code, build, generation, results and source-to-portable fingerprint for each included metric. CLI and Record evidence uses structured summaries.
- [Checksums](SHA256SUMS) cover the three payload files.
