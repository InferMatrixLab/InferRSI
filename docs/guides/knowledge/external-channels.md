# External knowledge channels

`inferrsi find` can query knowledge that lives outside this repository. This page
explains what that is, why it is not installed with the package, and what to do
when you need it.

## A fresh install has no external channel

This is the **default and intended state**, not a missing installation step.

```bash
$ inferrsi find "CeilDivision 向上取整"
local_no_match    135 entries searched; try another query or scope

external (not locally verified; scores are not comparable across channels)
  cannbot-knowledge  [not_enabled]  cannbot knowledge is not enabled for this project
     fix: For Ascend tasks, install cannbot-knowledge if needed (checkout, Python environment and index), then enable it: inferrsi cannbot enable --checkout <path> --python <interpreter> --backend ascend --platform <platform>. Latest installation and verification guide: https://github.com/InferMatrixLab/InferRSI/blob/main/docs/guides/knowledge/external-channels.md#setting-one-up . For local-only search, use inferrsi find <query> --no-external.
```

`local_no_match` describes the packaged corpus. Each external source reports
its own status. In JSON, an external hit makes `no_match` false even when
`items` is empty. If an attempted source did not answer and no other source
found a hit, `no_match` is null. `matched` counts local matches.

On `main` `6c7e2379`, the packaged corpus holds **6 Ascend content cards and 0
per-API cards**. The external cannbot-knowledge corpus holds **10,550 cards,
2,993 of them Ascend C API cards**. Ignoring that gap is what the channel exists
to prevent.

## Why it is not downloaded for you

cannbot-knowledge has its own CANN Open Software License Agreement v2.0.
InferRSI requires an explicitly approved local checkout and interpreter; it
does not clone, install or deploy that source automatically. Review the upstream
terms for your intended use before enabling it. Keeping the content outside the
package does not establish permission to use, transmit or redistribute it;
that organisational decision remains open in #476 Q1.

An external lookup does not add upstream content to the packaged corpus.
Managed CANNBot receipts retain metadata. For MindIE, a caller can explicitly
archive native query and explain returns with `evidence import-mindie`.

## Setting one up

You supply a checkout, an interpreter, and the backend it serves. The `git`
executable must be available for read-time revision checks. Use Python 3.10+
and an interpreter with PyYAML. The following POSIX shell example uses `a2`;
replace it with the confirmed target platform. If an authorized checkout,
environment and index already exist locally, reuse them and proceed to `enable`
in the target Git project:

```bash
mkdir -p ~/src ~/venvs
git clone https://gitcode.com/cann/cannbot-knowledge.git ~/src/cannbot-knowledge
python3 -m venv ~/venvs/cannbot && ~/venvs/cannbot/bin/pip install pyyaml

# Build the search index once; the server refuses to answer a stale index.
~/venvs/cannbot/bin/python \
  ~/src/cannbot-knowledge/.agents/skills/knowledge-query/scripts/knowledge_index.py build

inferrsi cannbot enable \
  --checkout ~/src/cannbot-knowledge \
  --python ~/venvs/cannbot/bin/python \
  --backend ascend \
  --platform a2
```

`enable` proves the checkout answers before writing anything: it checks for
`.git`, the `knowledge/` bundle, the `knowledge-query` scripts and an executable
interpreter, then runs a real `discover`. A checkout that cannot answer is
refused rather than recorded, so a later search never fails for a reason you
already could have fixed.

| Flag | Meaning |
| --- | --- |
| `--checkout` | Git checkout containing `knowledge/` |
| `--python` | Interpreter with `pyyaml`, able to run the checkout's scripts |
| `--backend` | Default task backend; explicit `find --backend` takes precedence. Cannbot serves Ascend only. |
| `--platform` | Default upstream platform (`a2`, `a3`, `950`, `310p`, `910`, …) |

### Verify the installation

Run these checks from the same target Git project that was enabled. Choose a
platform supported by the task; the example below uses `a2`.

**1. Check discovery and configuration.**

```bash
$ inferrsi cannbot describe
{"state": "ok", "revision": "92dc2607...", "cards": 10550,
 "index": {"schema": "cannbot-knowledge-index.v1", "version": 3,
           "content_fingerprint": "75ef3269..."}, "platforms": ["a2"]}
```

Require `state: "ok"` and a source `revision`. A successful `enable` or process
exit code 0 alone is insufficient. `platforms` reports the grant's default
platforms, not every platform the checkout can answer: check that list when
relying on the default platform, and verify an explicit target (`--platform`)
in steps 2 and 3 rather than re-enabling unnecessarily.

**2. Check integrated search.**

```bash
inferrsi find "CeilDivision" --backend ascend --platform a2 --external-limit 1 --json
```

Inspect the `cannbot-knowledge` entry in `external[]`: require `state: "ok"`,
its `revision` and at least one result with an `open` command. Local
`local_no_match` does not make this check fail. If the source answers with zero
hits, discovery worked but search-to-read verification is still incomplete; use
a term known to exist on the selected platform. A timeout or `index_stale`
needs repair first.

**3. Open the returned card with its identity.**

Run the exact `open` command returned by step 2. Its shape is:

```bash
inferrsi read --locator <locator> --sha256 <card_sha256> --revision <revision>
```

Require `state: "ok"`, non-empty `text`, and a `card_sha256` and `revision`
matching the search result. Use the returned `next_read_args` with `inferrsi`
for the next page. A drift rejection requires a new
search; do not drop the flags to make verification succeed. This verifies the
delivery path, not the card's technical claims, source-use authorization or
campaign evidence eligibility. Do not copy the returned body into shared logs
or `evidence/`.

Revoke it with `inferrsi cannbot disable`. The grant lives at
`~/.config/inferrsi/cannbot-projects/<sha256(checkout)>.json` and is bound to the
project's `.git` identity, so copying it to another clone does not carry the
approval along.

## Using the shared registry

Find and managed round retrieval use the same Apps registry for external
sources. Packaged knowledge is searched independently. Find uses the current
Git project and calls sources eligible for the task backend. An explicit
`--backend` takes precedence over a grant default. If available sources declare
different defaults, Find requires an explicit backend before calling any source.
`--no-external` runs Find without using the registry.

CANNBot serves Ascend and uses its native indexed query and exact-page read
through the approved checkout's worker. Ordinary Find also includes MindIE when
the current checkout's independent grant opts in to [default navigation](../plugins/codex-plugin.md#find-navigation).
Managed sessions can select one source with `--external-source cannbot-knowledge`
or `--external-source mindie-agent`. CANNBot also takes `--cannbot-platform`.
The session freezes the Git checkout and grant, and checks them again for both
search and read. Use `find QUERY --session DIR`, then execute the hit's
`read_args` with `inferrsi`. The read returns the native response and a session
receipt. See [external knowledge in a session](../../benchmarks/optimization-benchmarks.md#include-external-knowledge-in-a-session).

### Explicit discovery in the knowledge assistant

`ChannelRegistry` also supports sources that can suggest documents without
offering a managed Read. An operator can approve GitHub, GitLab and Gitee
repositories at fixed commits, documentation pages with pinned digests,
arXiv or a web search service. After checking its local results, the
assistant can choose one source and reuse one of the local queries.
Repository and documentation text is searched locally. The caller must
also opt in to sending an exact phrase to arXiv or a web search service
with `--allow-query-export`.

Only an explicit `session assist knowledge --search-public` consultation
registers these sources. Ordinary Find, backend selection and the vendor
Read commands never select them. A public result is an unverified lead,
kept separate from citable local results. See [approved public sources](../../../trace/session_assist/README.md#search-approved-public-sources)
for setup, permissions and limits.

## Using it

Once approved, the default path searches automatically because the grant declares
the backend:

```bash
inferrsi find "AscendC tiling 参数怎么算"
```

Or declare it per call:

```bash
inferrsi find "AscendC tiling 参数怎么算" --backend ascend --platform a2
inferrsi find "CeilDivision 向上取整" --backend ascend --platform a2 --external-limit 100
inferrsi read --locator ops/ascendc/apis/utils_api/cpp_stdlib/math_functions/ceil_division
```

Each Find hit provides `read_args` with `--revision <revision>` and
`--sha256 <card_sha256>`. Execute those arguments with `inferrsi`. When the
response includes `next_read_args`, execute them to read the next page of the
same card. The worker checks HEAD before and after reading and verifies the
digest of the full card bytes. A changed HEAD returns `version_mismatch`.
Changed bytes fail the digest check even at the same HEAD. Each successful
response reports the observed revision and full-card digest.
The upstream CLI uses `card_sha256` for a parsed metadata/body fingerprint;
this adapter preserves it as `source_card_sha256`. Before emitting a selected
hit, it verifies the source fingerprint using the approved checkout's parser
and computes `card_sha256` over those same raw bytes. It returns neither the
bytes nor private filesystem paths in search results.
A locator-only read returns the current card, revision and digest, without
promising continuity with an earlier search or page. A card digest does not validate its
cited resources or make it eligible as campaign evidence.

`find --platform` overrides the grant's upstream platform. If neither supplies
one, the channel reports `rejected` and gives the missing-platform guidance.
The default external result cap is 100 for cannbot; `--external-limit` overrides
it (1–200). These are returned hits, not the total number of upstream matches.

`--external-timeout` covers discovery and search together. Channels run
concurrently under that deadline. On timeout the caller cancels owned worker
processes and discards late results; subprocess teardown adds a short cleanup
interval. The CANNBot adapter terminates its process group on POSIX and uses
`taskkill /T /F` while the Windows worker is alive. Its process-tree regression
runs on POSIX. MindIE Find starts its Windows worker inside a Job Object, so
cleanup covers descendants after the launcher exits. Find reports `rejected` if
cleanup cannot confirm that the job is empty.
Generic Python channel adapters must cooperate with the request deadline and
register owned resources. Python cannot forcibly stop arbitrary in-process threads.

### The backend gate

| Task backend | Channels searched |
| --- | --- |
| `ascend` | Eligible CANNBot and opted-in MindIE grants, plus any platform-neutral channel |
| `cuda`, `mlx`, `rocm`, `cpu` | none — an Ascend source must not answer a CUDA task |
| not declared, no grant | none; `cannbot-knowledge` reports `not_enabled` with setup guidance (channels without a more specific availability hint report `backend_unknown`) |

The backend is never inferred from the query text. A query containing "asc" is
not evidence that the task is an Ascend task, and a wrong inference would be
silent.

### Reading the result

```json
"external": [{
  "channel": "cannbot-knowledge", "state": "ok",
  "revision": "92dc2607...", "elapsed_ms": 1310,
  "score_scale": "knowledge-search.v5", "count": 3,
  "items": [{"locator": "ops/ascendc/apis/.../ceil_division", "score": 14.0,
             "status": "stable", "platforms": ["a2", "a3"],
             "card_sha256": "<raw-byte-sha256>",
             "source_card_sha256": "<upstream-card-fingerprint>",
             "revision": "<checkout-revision>",
             "read_args": ["read", "--locator", "ops/...", "--sha256", "<card_sha256>", "--revision", "<revision>"]}]
}]
```

Three things to keep in mind:

**External hits are never in `items`.** They were not ranked on this corpus and
are not locally verified. A caller that only reads `items` therefore cannot
mistake them for validated knowledge.

**Scores are not comparable across channels.** `score_scale` names the system
that produced the number. The packaged corpus ranks 143 skills; upstream ranks
10,550 cards; the same word has a different idf in each. Merging them would mean
inventing a normalisation, so the columns stay separate.

**A state other than `ok` is not "no results".** `not_enabled`, `unreachable`,
`index_stale`, `timeout`, `version_mismatch`, `rejected` and `backend_unknown`
each mean the channel did not answer. Read `detail` and `fix`.

## Coverage measured

Six Ascend queries against a checkout at `92dc2607`, default cap 100. Local
counts are identical with and without the channel; only the external column
changes.

| Query | Local only | Local + external |
| --- | --- | --- |
| AscendC tiling 参数怎么计算 | 14 | 114 |
| CeilDivision 向上取整 | 0 | 100 |
| matmul 分块 性能 | 10 | 110 |
| 算子 精度 调试 溢出 | 75 | 175 |
| ACLGraph 图模式 捕获 | 100 | 200 |
| KV cache 显存 布局 | 128 | 228 |
| **Total** | **327** | **927** |

## Evidence and licensing

An external result is **not locally verified**. Cite it as
`cannbot-knowledge @ <revision>` and say so. It does not participate in a `PASS`
verdict.

[External knowledge in a session](../../benchmarks/optimization-benchmarks.md#include-external-knowledge-in-a-session)
records CANNBot search metadata and pinned read receipts. A receipt identifies
the search, locator, index revision, card SHA-256 and requested page. The
authorized read returns text directly to the caller. The campaign retains
metadata only. Candidate attribution requires an explicit citation when
submitting a round.

Whether CANN OSL v2.0 permits even a local read-only copy is an open question for
the organisation; see #476 Q1. This page documents the mechanism, not a legal
conclusion.

## Capability status

| Capability | State |
| --- | --- |
| CANNBot project grant | `cannbot enable`, `cannbot describe`, `cannbot disable` |
| CANNBot navigation and pinned card reads | `find QUERY --backend ascend` queries the approved source. Run the hit's `read_args` with `inferrsi` to open its pinned page. |
| Managed external retrieval | `find QUERY --session DIR` follows the frozen source rule. The hit's `read_args` opens the selected result and returns a receipt for session attribution. |
| MindIE project grant and navigation | `mindie enable`, `mindie describe`, `mindie disable`. Standalone `find` uses an opted-in project default or `--backend ascend --external-source mindie-agent`. It returns versioned refs and condition exclusion counts. Use `find --input FILE` for native requests. [Find navigation](../plugins/codex-plugin.md#find-navigation) |
| MindIE card reads and evidence | `read --locator` opens one exact version. `read --input FILE` opens a batch. `evidence import-mindie` retains the supplied native query and explain returns. [MindIE workflow](../plugins/codex-plugin.md#mindie-knowledge) |
| `cannbot serve` (stdio MCP proxying `discover` / `search` / `read_card`) | not yet |
| Import retained CANNBot receipts into evidence | not yet |
| Automatic clone, index build or deployment | deliberately absent |
| In-memory discovery cache | deferred; discovery and search share the current call’s budget |

## Related

- [Operation guide](../operations.md) — every entry point, effect class, boundary
- [#476](https://github.com/InferMatrixLab/InferRSI/issues/476) — access design and licence boundary
- [#388](https://github.com/InferMatrixLab/InferRSI/issues/388) — external dependency governance
- [Knowledge base](../../knowledge-base.md) — the packaged corpus this sits beside
