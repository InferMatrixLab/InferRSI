# #843 aliases on the installed 70bce0ed candidate

The checks ran outside the repository against the wheel for
`70bce0ed2072bb985110df877571c0c5d9d89d0d`, tree
`6a6e1f08ea29d5550ad014de133adaa4c218ec78`. The [structured receipt](receipt.json)
pins the generation and wheel and records the arguments, status, process exit,
and byte count and SHA-256 of both streams for all 21 public CLI calls.
Host-local paths are represented by placeholders.

The old public command delivered 0/7 aliases and exited 2 with empty stdout.
The generation-selected old command and the explicit L3 command each delivered
0/7 and returned `unavailable_revision` with empty bodies. The installed
internal projection delivered all seven frozen bodies under isolated test
permissions, totaling 57,304 bytes. All 28 refusal controls returned zero
body bytes. The internal receipt records the installed replay process, each
selection and each source span. These cases remain open under [#715](https://github.com/InferMatrixLab/InferRSI/issues/715).
