# Knowledge contribution workflow

For a standard Skill, commit only its directory under
`src/inferrsi/knowledge/data/skill_library/`. The ordinary build derives its registry
entry and compiled inputs. Use the [local checks](#steps) before opening a PR.
[Issue #355](https://github.com/InferMatrixLab/InferRSI/issues/355#issuecomment-6730172305)
describes the earlier projection format.

## Choose the submission

Start with the reader's question. Look for the existing answer and its sources.
If search missed a usable answer, fix discovery. If the judgment, applicability,
attribution and evidence are unchanged, there is nothing to submit.

| What changed | Where the material goes |
|---|---|
| A fact, counterexample, scope, method or review decision | Update the owning Record, Case or Skill. Keep raw logs and trial bundles in the source project. Link an immutable source and location. |
| The user explicitly chose to share a run or prompt | Follow [feedback submission](../../../.agents/skills/submit-optimization-record/SKILL.md) for separate redaction and approval. A prompt case can stand alone. |
| A reviewed round needs portable retrieval attribution | Follow [Dashboard capture](../../dashboard.md) for just that round. Keep private traces local. |
| Formal acceptance or a separately commissioned archive | Cite the decision covering the object, paths, purpose and trials. Follow the [archive rules](../evidence-archiving.md), including unsuccessful trials and recovery checks. |

For example, a measurement on engine 0.28 and a port to 0.30 support different
answers. Keep the measured comparison scoped to 0.28. Cite the port for the
mechanism. Leave the current benefit on 0.30 open until a matching measurement
exists. In the PR describe the question, the previous answer, the correction,
the pinned source and the limits. A new campaign or materials PR is unnecessary.

For ordinary human and bot submissions, run
`git diff --exit-code "$BASE...$HEAD" -- trace/evidence/ evidence/` with full history.
Check for raw copies in tests, Knowledge and managed storage too. An exception
only covers the approved portion of a mixed PR. A campaign-shaped path grants
no permission to add or remove files.

## Preview a local contribution

Edit the canonical Skill for a procedure, a Case for a set of trial results,
or one [Record](../../../src/inferrsi/knowledge/data/skill_library/records/README.md)
for a standalone finding. Include the scope, source evidence and validation
state in the authored entry. With the
[checkout CLI installed](../../contributing.md#development),
run these commands from the repository root, substituting your Skill name and
a query that a reader might use:

```sh
inferrsi skills --root src/inferrsi/knowledge/data/skill_library show performance-ceiling-analysis
inferrsi find "performance ceiling analysis" --skill-root src/inferrsi/knowledge/data/skill_library --kinds skill --no-external --decision-cards --limit 3 --json
```

`skills show` previews the instructions. `find` tests discoverability offline.
Open the matching hit with `inferrsi` followed by its `decision_card.read_args`
to check what readers see at L1. For a Record, use `knowledge read ID --metadata` to inspect
the catalog view and `find "<question>" --kinds record --no-external` to test discovery.
For a Case, search with `--kinds case` and open the selected finding's
`decision_card.read_args`.

The catalog builder computes SHA-256 hashes from committed Git file bytes.
Maintainers bind exact source revisions, byte ranges and publication permissions
when preparing a [released snapshot](knowledge-layout.md#atomic-library-for-domain-authors-and-apps).

## Review Record applicability

For a new or edited Record, use schema v2. Declare `searchspace` as a nonempty
list of distinct resource and stage pairs, for example `[["Accelerator", "Verify"]]`.
The corresponding task route card can request pairs with `record_cells`.
Use the primary task name to select its listed card from the router.

```sh
inferrsi read --task task-performance
inferrsi skills show inference-task-router
inferrsi skills resource inference-task-router references/routes/performance.json
```

When a built-in card declares cells, the explicit resource lookup uses
`DecisionReader.route_items` to return `record_navigation` with its task,
generation and visible candidate keys. Keys alone grant no action. Use a real
question and facts with Find, follow its returned `read_args` and compare
delivered items within the same generation. A missing navigation field leaves
only the resource path. Explicit skill roots stay separate from installed
Record indexes. Neither ranking nor the primary task instructions change.

Each item needs `when` conditions or a reason per `unrestricted` dimension
for model, engine and backend. A concrete Record backend already counts.
Provide direct `evidence_refs` and set `review.evidence` to `source` for guidance
or historical attribution. Effects and quality claims need `measurement`, a
workload and cited original trials. Actions need an `anchor`, an `acceptance`
check and `requires` edges. Justify an empty list with `requires_exception`.

Check each citation against the original bytes and locator. Record its digest
and source `rechecked_at` date. Record the applicability decision in
`scope_review` with `decision` set to `confirmed`, a `reason` and a UTC
`rechecked_at` timestamp at whole-second precision. A changed condition also
requires a fresh review and rationale for dependent actions. Keep existing
deadlines. Unchanged Records without this declaration get a lifecycle warning.

For the recurrent drafting example, run the same probe in the checkout and
with a separately staged wheel containing the reviewed source revisions.

```sh
PYTHONPATH=src python -m pytest -q -p no:cacheprovider tests/apps/test_record_route_probe.py
INFERRSI_ROUTE_PROBE_PACKAGE=1 "$WHEEL_PYTHON" -I tests/apps/test_record_route_probe.py
```

The first command tests navigation from the isolated checkout. The second
command is a standard-library runner, so it works in a clean wheel environment
without installing pytest. A wheel without the staged Record is expected to
return only the resource path as a negative navigation control. It still runs
Find → Read against the explicit checkout and checks match, conflict and
unknown results. A wheel containing the staged Record and route card should
add `record_navigation` at the resource step.

Inspect the returned `read_args` and the delivered items. A match permits a
local check. Missing facts and legacy `any` stay unknown. An explicit
`analogue_on: ["model"]` allows a model mismatch to appear as a reference
when every affected prerequisite also permits it. Conflicts take precedence.
Warnings cannot deliver actions. Historical observations keep their
`historical_only` restriction.

## Review a changed Skill with Find and Read

Run this Python example with the `inferrsi` CLI on your path. It keeps two
temporary copies of one authored file, `align-traces/SKILL.md`. The query
matches the Skill's `description` at L0. At L1 the reviewer can inspect
what to do, when to stop and how to check the result.

```python
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def cli(*args):
    return json.loads(subprocess.check_output(["inferrsi", *args]))


fields = {
    "empirical_validation": "not_run",
    "applicability": {
        "scope": "Two traces of the same request set.",
        "prerequisites": ["Each trace records a request ID per row."],
        "refusal_point": "Stop if any row has an empty or repeated ID.",
    },
}
pins = []
with TemporaryDirectory() as tmp:
    for version in ("before", "after"):
        root = Path(tmp, version)
        owner = root / "align-traces"
        owner.mkdir(parents=True)
        if version == "after":
            fields["recommendations"] = ["Join trace rows by request ID."]
            fields["validation_plan"] = [
                "Compare the two ID sets. Expect an empty symmetric difference."
            ]
        header = "---\nname: align-traces\ndescription: Check request alignment in saved traces.\n"
        (owner / "SKILL.md").write_bytes(
            (header + "metadata:\n  inferrsi: |\n    " + json.dumps(fields)
             + "\n---\nUse the saved reference and candidate traces.\n").encode("utf-8")
        )
        query = ["find", "request alignment", "--skill-root", str(root), "--kinds", "skill",
                 "--no-external", "--json"]
        hit, = cli(*query, "--decision-cards")["items"]
        pin = hit.pop("decision_card")
        assert [hit] == cli(*query)["items"]  # The default hit still opens the body.
        pins.append(pin)
        card = cli(*pin["read_args"])["card"]
        assert card["revision"] == pin["revision"]
        print(version, card["revision"])
        print(card["status"], card["missing_fields"], card["declared"]["empirical_validation"])

    assert pins[0]["ref"] == pins[1]["ref"] and pins[0]["revision"] != pins[1]["revision"]
    assert cli(*pins[0]["read_args"])["card"]["status"] == "partial"
    print(*card["decision"]["recommendation"])
    print(card["decision"]["refusal_or_limits"]["refusal_point"])
    print(*card["decision"]["validation"])
```

The first read reports `partial ['recommendation', 'validation'] not_run`.
The second reports `complete [] not_run` and prints the action, refusal point
and proposed check. The expected observation is still a plan. Keep unknown
fields absent when reviewing a real change.

For a Record, open its hit's `decision_card.read_args`. Compare the decision
and original `verification` with the authored JSON using `next_read_args`.
For a Case, open the selected **finding's** `decision_card.read_args`. Follow
`source_read_args` to review its direction, outcome, reason, bounds and
revisit condition in the original `case.json`. A positional pointer identifies
that finding only in that revision. Run Find again after an edit. Correct the
canonical source and repeat the local checks below.

## What you write and what tools derive

| You write | Tools derive |
| --- | --- |
| Candidate skill document, references and cases | Registry entry, catalog views, headers and resource hashes |
| Matrix rows in `docs/reference-matrix.md` and `docs/searchspace-matrix.md` | [Local coverage and coordinate exports](../../skill-coverage.md) |
| The PR's knowledge authorship declaration: every material AI author's actual tool, model and effort, or `human_only` | The head SHA and the exact protected, policy and generated path lists |

Tooling never infers authorship, model, effort, human contribution or an exception
decision.

A skill owner edits one `SKILL.md`. Put structured InferRSI fields in the
`metadata.inferrsi` literal string. The host sees a string-valued annotation,
and InferRSI reads its JSON object. For example, a candidate owner can declare:

```yaml
---
name: example-skill
description: "Inspect an inference configuration."
metadata:
  inferrsi: |
    {"status": "candidate", "tags": ["configuration"]}
---
```

Write the procedure after the closing delimiter. Add references or cases only
when the procedure needs those resources.

### Decision fields and Case finding identity

Review decision fields in the canonical source. For a Skill use the
`metadata.inferrsi` object above. For a Record use its authored JSON. Put the
conditions for use in `applicability`, with `prerequisites` or `conditions`
when available. Preserve explicit `refusal_point`, `failure_modes` and
`limitations`. Use `recommendations` for the proposed action and
`validation_plan` for the checks. Keep imported claims, measurements and
verification in the source's own vocabulary. An absent field is visible on a
partial card, so authors can review gaps without inventing a conclusion.

For a new finding in a Case's `findings` array, choose a stable, unique string
`id` within that Case and retain it when editing or reordering the finding.
Keep its attempted `direction`, `outcome` and `reason` together. Record
`scope`, `bounds` and `revisit_when` when the evidence supplies them.
Existing entries without a unique ID use a position in the revision-pinned
original JSON. For example, the historical Sarathi TTFT/TBT comparison is
`case.sarathi-chunk-budget` at `case.json#/findings/3` in the source revision
returned by Find. Reviewers can compare its card and original using the
[decision card read contract](../../knowledge-operations.md#read-a-decision-card).

## Steps

1. Commit one owner directory with its `SKILL.md`, declared references and provenance
   files. Put a new `local-skill-v1` candidate under its category. The CUDA and
   Ascend platform paths set the backend. Host and playbooks are shared. Elsewhere
   set `backend` inside `metadata.inferrsi`. Preserve reviewed assignments. Edit
   matrix rows only when an editorial judgment changes.
2. From a clean Git checkout, verify the catalog in a fresh directory outside
   the library. Use Git 2.45 or newer and the development dependencies.

   ```bash
   export PYTHONPATH=src
   out=$(mktemp -d)
   python tools/knowledge/build_skill_index.py --source-revision HEAD --catalog-dir "$out/catalog"
   python tools/knowledge/build_skill_index.py --source-revision HEAD --catalog-dir "$out/catalog" --check
   python tools/knowledge/build_skill_coverage.py
   python tools/knowledge/build_skill_coverage.py --check
   ```

   The build creates `skill-index.json`, `_compiled/inputs.json` and
   `_compiled/_provenance.json` together. The local coverage report lives at
   `docs/skill-coverage.generated.md`. Add `--searchspace-index` for a coordinate
   export. Find computes coordinates in memory when the export is absent.
   After switching branches or changing Skill metadata, rerun the command
   with `--searchspace-index` if Find reports a stale index.
   The documentation navigation check reads only the Git copy of `skill-index.json`.
   Use the local coverage report to check newly discovered owners.

3. Leave the generated catalog and reports out of the commit. The ordinary build
   derives the catalog from committed inputs. Registration grants no release rights.
   List the declaration paths for the final head:

   ```bash
   python tools/governance/knowledge_declaration_paths.py --base origin/main --head HEAD
   ```
   The generated paths can overlap the other path lists. Do not add their counts.

4. Write the declaration in the PR body with the reported `head_sha`. Update it after
   every new commit.

## Check a snapshot or a proposed change

Run the maintenance check at the repository root with the development
dependencies and full Git history, including the fixed capacity baseline
`47c8b60dabfa6557fb170a2a4ce0e9d6c632a7e5` and the commits named by the
publication grants. Use a fixed UTC instant to replay a result. The check
reads committed bytes and rebuilds the released view in temporary storage.
It works offline. It does not run device trials, grant publication rights,
write back to Knowledge or remove evidence.

Historical inventory checks also need the tools move at
`1a5cf62c0f05cf580e6e4bc4c789b14755248f74`. If that commit cannot be
resolved, restore the full upstream history and retry. If the upstream
history itself changed, stop and request review of the missing reference.
Do not substitute a newer baseline or recreate a retired path.

```sh
export PYTHONPATH=src
python -B -m tools.knowledge.check_knowledge_lifecycle \
  --head "$(git rev-parse HEAD)" --as-of "$AS_OF" > snapshot.json
python -B -m tools.knowledge.check_knowledge_lifecycle \
  --base "$PR_BASE" --head "$PR_HEAD" --as-of "$AS_OF" > comparison.json
```

Set `AS_OF` to a value such as `2026-12-12T19:20:06Z`. For the second
command check out the pull request merge commit first. Its second parent
must be the full head SHA. Its first parent must be the full base SHA or
a descendant of that base, which is what happens when the base branch
moves before checkout. The proposal covers the unique merge base through
the submitted head. Publication, removals and capacity compare that
checked-out first parent with the merge result. `revisions.base` is that
parent, and `revisions.event_base` records the requested base when the
two differ. Comparing the two branch tips directly can charge a
contributor for unrelated changes.

Review the JSON in this order.

1. Check `status` and the pinned revisions. Exit 2 means invalid input or
   structure. Exit 3 means incomplete verification. Both require correction
   before relying on the report. Exit 0 includes `review` and `checked`.
   Exceeding any fixed budget alone produces `review`, even if the PR
   shrinks that category. Neither status grants approval. Inspect the
   six totals, deltas and overages separately. `budget_over` includes
   inherited excess. `budget_regressions` lists only over-limit buckets
   that grew in this comparison. A standalone run has no delta.
   Use `budget_regressions` to review this PR and `budget_over` to check
   the cumulative release limits. A zero delta does not waive an excess.
   Compare `vs_baseline` with the original `47c8b60d` byte counts and
   `vs_limit` with the approved ceilings ([#1393](https://github.com/InferMatrixLab/InferRSI/issues/1393#issuecomment-7668682255),
   with fixtures and evidence updated in [#1519](https://github.com/InferMatrixLab/InferRSI/issues/1519)).
   Only source, fixtures and evidence received additional space. Recheck all six
   buckets before default cutover and at the first release that includes it.
   The three baseline fixture directories always count. Check
   `extra_fixture_bytes` against the diff. To catch relocated examples,
   the tool also charges the full size of new or edited fixture paths,
   non-Python test files and copies of baseline examples, even when a
   changed helper or guide turns out to contain no new example. Identify
   such cases in review. Declare missing paths with repeated `--fixture`
   options.
2. Compare `authored` with `pinned` and `reconciliation`. A source edit
   alone cannot update the installed answer. Inspect the next review work
   per claim and action. A deadline or changed upstream citation calls
   for review and cannot establish a performance result. For v2 changes,
   inspect `impact` for old and new consumers even where an edit only
   narrows a condition. Check legacy changes by file digest and pointer.
3. Inspect `proposal.review` and the diff for copied or renamed material.
   Detection of raw payloads is heuristic. Review each exception against
   its actual decision and verify consent, scope and redaction separately.
4. For retirements, inspect blocked dependants, shared methods, citations
   and grants. The file estimate excludes individual JSON members. Their
   `member_bytes` counts original spans before reformatting or repinning.
   Inspect `methods` in the preview and `detached_methods` in the actual
   comparison. Check citations in authored and pinned Records separately
   from `catalog` grants. Treat each granted source outside the Record
   directory as a possible method or supporting file. Count its parts
   and compositions that use the source or its parts. Losing one consumer
   lists the path even when both Record views still cite it.
   Check for other callers before considering removal. Check
   `removals` and measured installed bytes after editing
   the source and distribution together. A preview cannot prove recovery
   or authorize deletion. Verify recovery before releasing archive data.

Compare `trials` in the two snapshots separately. To group measurements
in v2, cite the original result file's `content_sha256`, an exact
`locator` for the arm and an optional `trial` in that source, for example
`{"project":"org/engine","session":"experiment-7","id":"3","arm":"base"}`.
Use the original project's identifiers for the experiment or session,
trial and arm. Keep them unchanged in excerpts, charts and follow-up PRs.
Omit `trial` when the original identity or digest is unknown. If supplied,
all four keys must be present with nonempty, unpadded string values, no
extra fields and a valid `content_sha256` on the source.
The tool groups consistent pins for review and lists missing or conflicting
attribution as `unconfirmed`. Never add groups across snapshots or count
citations, arms or unconfirmed results as independent repetitions. Check
the raw samples and stated precision before comparing rounded values.
Explain different metrics, denominators and aggregations separately even
when they use the same samples. Grouping alone cannot verify a measurement.

The following optional inputs are local JSON files. Use the audited
commit for `revision`, which is the merge commit in comparison mode.

| Input | Contents |
|---|---|
| `--events` | `revision` and `urls`, exact public HTTPS URLs without credentials or query strings. Preserve line anchors. `unmatched_events` counts distinct misses. Check spelling and scope locally. |
| `--retire` | `revision` and `targets`, an array of objects with Record `ref` and optional item `id`. Omit the ID for a whole Record. |
| `--decisions` | PR only. Bind `fork` and `head` to the exact proposal SHAs. Each entry in `scopes` supplies a repository decision URL in `decision`, the evidence directory in `object`, exact repository paths in `files`, `purpose` and `trials`. Use string trial identifiers for `archive`, the record ID for `feedback` or round numbers as strings for `attribution`. Each list covers only its own object. |

Ready CI retains the comparison for seven days. Nightly checks the current
snapshot even on days without a PR. Manual Nightly dispatch accepts the
events JSON in `knowledge_events`. Only submit public links. Workflow inputs
may appear in run metadata or logs. The report omits submitted URLs.
Inspect the temporary artifacts and
link decisions to the owning change. Keep generated reports out of Git.

## Check staged Record and route sources

Use this offline check for one proposed edit to an existing Record and one
task-router card. It makes no release decision. The input is a dedicated,
single-parent commit adding only these two files, with the same relative
paths as their counterparts under `src/inferrsi/knowledge/data/skill_library/`.

- `knowledge-candidates/records/<record-id>.json`
- `knowledge-candidates/tasks/inference-task-router/references/routes/<task>.json`

Keep the published originals and grant intact. In a disposable repository
you can simulate a squash and compare it with a topic commit containing the
same tree. For a real review, obtain full IDs from verified main history.
The tool checks ancestry against the main commit you supply. It cannot
authenticate a remote branch or decide who approved an edit.

Prepare an independent review file outside the checkout. Use the generation
from the published grant and lowercase SHA-256 digests of the exact Git blobs
before and after each edit. Replace each file key below with its full active
repository path. For every rolling route excerpt, supply the reviewed
half-open byte range in the candidate, excluding JSON quotes. The original
condition must still match at that position inside `choose_when`.

```json
{
  "generation": "sha256:<published-generation-digest>",
  "files": {
    "<active-record-path>": {"before": "<digest>", "after": "<digest>"},
    "<active-card-path>": {"before": "<digest>", "after": "<digest>"}
  },
  "excerpts": {"<condition-atom-ref>": [90, 174]}
}
```

```sh
PYTHONPATH=src python -m tools.knowledge.check_staged_sources \
  --main "$main" --landed "$landed" --review "$review" --preview-parent "$scratch"
```

Omit `--preview-parent` for a receipt only. A successful check reports both
logical targets, the committed staging paths, digests, excerpt ranges and
Record impact. The optional fresh directory contains data and minimal
checkout markers. Use its returned `checkout` path for standalone checks.

```sh
inferrsi skills --root "$checkout/src/inferrsi/knowledge/data/skill_library/tasks" \
  resource inference-task-router "references/routes/$task.json"
inferrsi find "$question" --purpose action --conditions "$facts" \
  --no-external --checkout "$checkout" --json
```

Follow each hit's `read_args` unchanged and compare the checkout generation
and items. Repeat without the preview using the installed CLI to verify
the published snapshot separately. Remove the temporary directory after
review. Copying staged files directly onto live sources can still block the
pin plan. Promotion requires separate release review, including the mapping
from landed bytes to their logical paths and historical replay.

## Mechanical re-pins

After a source edit lands, run
`PYTHONPATH=src python -m tools.knowledge.plan_pins --head <full-commit>` to
list pending atom and composition pin changes. The planner updates only complete L3 original atoms whose source blob changed,
plus generated parts located by their declared section or JSON pointers.
Historical pins stay frozen when recorded in
`tools/knowledge/orphan_retention.json`, `tools/knowledge/frozen_pins.json`, or
bound as aliases of a `legacy_package_resources` composition; only the active
registry marker and current pins roll forward. Rolling members of a directory
Skill composition share one common source commit and refresh unchanged sibling
pins together; mixed frozen groups are blocked. Excerpts without a locator and parts
whose locator disappeared are reported under `blocked` with candidate byte
ranges for manual review. The planner never edits `grant.json` or licenses; re-seal the
grant separately through the existing release builder after committing the
mechanical descriptor changes. `--apply` writes only when the checkout matches
the planned head and every target file matches its planned blob. Re-running
after the applied commit produces `status: empty`.

## Packaged format

Engineering findings live in `skill_library/records/<id>.json`. Their source
tier, provenance and validation state travel with each record. The catalog assembles
public schema-1 views on demand. Each owner's header and Git file hashes live
in `_compiled/inputs.json`. The procedure stays in `SKILL.md`.

For ordinary builds, the v2 manifest records the source revision and two registry
hashes. The source hash identifies the reviewed Git blob. The derived hash checks
the bytes in the package. Build a wheel from a Git checkout or a complete sdist.
The sdist carries its catalog and a digest of the library so the wheel build can
check the handoff without Git. Rebuild from source after resolving owner edits.
The separate grant-filtered release still uses its own approved inputs.

After a squash merge, the recorded source revision can fall outside the new main branch history. The installed wheel still contains its inputs. Git-backed SkillEval planning requires a reachable source pin and reports an unavailable check otherwise.
