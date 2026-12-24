# Read-only classic VBench source reference

`reference.zip` contains unmodified public files from
[Vchitect/VBench at fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490](https://github.com/Vchitect/VBench/tree/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490):
the four audited count reducers, their shared loader, complete prompt metadata,
scoring constants, and the original Apache-2.0 `LICENSE`.

These files are reference data. Tests read/hash them and materialize a temporary
checkout; they never import or execute upstream source, load weights or infer video.
The archive keeps original bytes, including line endings and final newlines.
`manifest.json` records the archive SHA-256, each upstream Git blob ID and each raw
and LF-normalized SHA-256. Blob IDs were verified from the pinned GitHub Contents API.

The source and license remain attributed to the VBench project and its contributors.
No source changes were made in this redistribution. Upstream code and dependencies
are not part of InferRSI's runtime package.
