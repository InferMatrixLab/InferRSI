# Native artifact reuse for a vLLM-Ascend task

Copy [native_build.py](native_build.py) into the task's serving protocol before
freezing a new campaign. Use the same adapter in serving precheck and in every
launch that needs to install native artifacts, including cold fallback.

```python
from native_build import ensure_native_build, install_native_build

# In commands.precheck, before writing the ordinary precheck result:
ensure_native_build(request, workspace, attempt)

# In the launcher, before importing vllm_ascend:
install_native_build(request, workspace, attempt)
```

Pass the retained request object, the materialized workspace path and the
attempt directory path. The adapter keeps the attempt's
candidate revision separate from the artifact identity. Protocols migrating
from a revision-keyed build should use the adapter's precheck return value or
`native-build-precheck.json` for the candidate revision. The shared artifact
manifest describes the build inputs and files.

The adapter uses the task's Linux Python 3.12+, Ascend/ATB environment scripts,
and clean `setup.py build_ext --inplace` pipeline. The frozen effective config
supplies `native_root` (a task-owned local cache outside the workspace),
`catlass_archive`, and `catlass_sha256`. Set `SOC_VERSION` explicitly in the
build environment to enable reuse. Configure `native_build_cache` with:

- `toolchain_files`, mapping component names to dictionaries of absolute file
  paths and expected SHA-256 hashes. Include `cann`, `atb`, `compiler`, `torch`,
  and `torch_npu`. Bind the active toolchain and runtime ABI with files or
  immutable distribution manifests from the task's pinned environment. Add
  any other external build inputs from that environment to the map.
- `runtime_only_python`, a list of exact paths under `vllm_ascend/` reviewed as
  independent of native compilation and extension registration. For example,
  list an attention implementation only after verifying that the task's
  build and registration check do not load it. These files are absent from
  the build copy and remain in the candidate launch workspace. All other source
  paths contribute to the fingerprint.
- `incremental_native_build`, an optional boolean for tasks using the
  vLLM-Ascend CMake/Make extension build and Ninja ACLNN package. A clean
  build retains verified build trees in the task's cache. For native source
  edits with known dependencies, the adapter reads Ninja's source-copy
  commands and target graph to rebuild affected ACLNN device variants. It
  also uses the CMake compile database and build rules to rebuild extension
  sources. It runs the retained package and extension targets directly.
  Extension-only edits reuse the ACLNN package. The adapter verifies and
  publishes the complete bundle.

Unavailable pins or an implicit SoC use a clean build. Cache lookups verify the
complete file manifest under a per-key lock. A corrupt bundle is replaced only
after its clean replacement is built and validated. Each entry point records
the source revision, native fingerprint, artifact hashes, build mode and reason,
and separate build and validation times in the attempt directory.

Incremental attempts report `build_mode: incremental_build` and the verified
targets in `rebuilt_targets`. Changes to headers, textually included sources,
the source inventory, build rules, SoC, or toolchain select a clean build.
The adapter scans the frozen inputs for literal includes, including directives
with comments. Nonliteral includes in native inputs, edits without proven
dependencies, damaged build state, unsuccessful rebuilds, and incomplete
bundles also take the clean path.

Reuse the same attempt directory when restarting its retained workspace. The
adapter records which files it installed, verifies their hashes, and excludes
those outputs from the source fingerprint and clean-build copy. A missing
installed file can be restored from the verified bundle. Use a fresh workspace
if an installed file has changed or the new bundle differs.

```sh
python -m pytest tests/apps/test_vllm_ascend_native_build_example.py
```

The CPU regression uses Git snapshots and a stand-in build command to check
cache reuse across revisions, cold installation, same-workspace relaunch,
invalidation, concurrent publication, ACLNN and extension rebuilds, and clean
fallback.
