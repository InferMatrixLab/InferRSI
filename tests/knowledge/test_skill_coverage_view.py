"""The coverage view accounts for checkout owners and their reviewed assignments."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from inferrsi.knowledge.skill_catalog import skill_metadata
from tests.knowledge.skill_inventory import skill_owners
from tools.knowledge import build_skill_coverage as coverage

PROJECT = Path(__file__).resolve().parents[2]
LIBRARY = PROJECT / coverage.LIBRARY


def _registry():
    return json.loads((PROJECT / coverage.INDEX).read_text(encoding="utf-8"))["skills"]


def test_skill_selection_reads_frozen_protocols_in_the_trace_archive():
    campaigns = coverage.eval_campaigns(PROJECT)
    assert "skill-eval-v1-20261021" in campaigns["inference-benchmark-design"]


def test_view_lists_every_registered_skill_exactly_once():
    registry = _registry()
    rows, unregistered, documents, dead, _ = coverage.collect(PROJECT)
    owners = skill_owners(LIBRARY)
    assert [row["id"] for row in rows] == sorted(owners)
    assert {row["id"]: row["path"] for row in rows} == owners
    assert {row["id"]: {"path": row["path"], "backend": row["backend"]}
            for row in rows if row["id"] in registry} == registry
    assert not set(unregistered) & set(owners.values())
    assert len(rows) + len(unregistered) == documents
    assert dead == []


def test_coverage_discovers_a_candidate_without_claiming_a_matrix_mapping(tmp_path):
    library = tmp_path / coverage.LIBRARY
    path = "systems/platforms/cuda/prefetch"
    owner = library / path
    nested = owner / "sub-skills/prefetch"
    nested.mkdir(parents=True)
    (nested / "SKILL.md").write_bytes(b"Not a second owner")
    (owner / "SKILL.md").write_bytes(
        b"---\nname: prefetch\ndescription: Candidate\nmetadata:\n"
        b'  inferrsi: |\n    {"profile":"local-skill-v1","kind":"skill","schema_version":1,'
        b'"status":"candidate","provenance_readsets":[]}\n---\n'
    )
    index = tmp_path / coverage.INDEX
    index.write_bytes(b'{"schema_version":1,"skills":{}}')
    (tmp_path / "docs").mkdir()
    target = f"../{coverage.LIBRARY.as_posix()}/{path}"
    missing = f"{target}/sub-skills/missing/SKILL.md"
    matrices = (coverage.REFERENCE, coverage.SEARCHSPACE)
    for matrix in matrices:
        (tmp_path / matrix).write_text(
            "## 1 · Graphics Card / Accelerator\n"
            f"| Diagnose | [prefetch]({target}/sub-skills/prefetch/SKILL.md) |\n"
            f"| Verify | [`prefetch`]({missing}) |\n",
            encoding="utf-8",
        )

    rows, unregistered, documents, dead, _ = coverage.collect(tmp_path)
    assert [row["id"] for row in rows] == ["prefetch"]
    assert rows[0]["path"] == path and rows[0]["backend"] == "cuda"
    assert rows[0]["status"] == "candidate" and coverage.layer_state(rows[0]) == "unknown"
    assert unregistered == [f"{path}/sub-skills/prefetch"] and documents == 2
    assert {"no-SearchSpace-layer", "no-Reference-Matrix-row"} <= set(coverage.gaps(rows[0]))
    assert dead == sorted((str(matrix), missing) for matrix in matrices)
    assert json.loads(index.read_bytes())["skills"] == {}

    for matrix in matrices:
        (tmp_path / matrix).write_text(
            "## 1 · Graphics Card / Accelerator\n"
            f"| Configure | [prefetch]({target}/SKILL.md) |\n"
            f"| Verify | [`prefetch` reference]({target}/references/note.md) |\n",
            encoding="utf-8",
        )
    rows, _, _, dead, _ = coverage.collect(tmp_path)
    assert not dead and len(rows[0]["rm"]) == 2
    assert rows[0]["layers"]["1"][0] == ["Configure", "Verify"]


def test_view_rows_copy_owner_state_without_promotion():
    rows, _, _, _, _ = coverage.collect(PROJECT)
    for row in rows:
        assert row["task"]
        assert coverage.layer_state(row) != "conflict", row["id"]
        owner = skill_metadata((LIBRARY / row["path"]).parent, row["id"])
        # The projection equals its owner, including a state other than not_run.
        assert row["status"] == owner.get("status", "unknown")
        assert row["validation"] == owner.get("empirical_validation", "unknown")


def test_non_default_owner_state_is_projected_not_downgraded(tmp_path):
    """A skill may record a validation state other than not_run."""
    lib = tmp_path / "src/inferrsi/knowledge/data/skill_library"
    skill_dir = lib / "systems/platforms/host/synthetic-verified-skill"
    skill_dir.mkdir(parents=True)
    (tmp_path / "docs").mkdir(parents=True)
    (tmp_path / "docs/searchspace-matrix.md").write_text("# SearchSpace\n", encoding="utf-8")
    (tmp_path / "docs/reference-matrix.md").write_text("# Reference\n", encoding="utf-8")
    (lib / "skill-index.json").write_text(
        json.dumps({
            "schema_version": 1,
            "skills": {
                "synthetic-verified-skill": {
                    "path": "systems/platforms/host/synthetic-verified-skill",
                    "backend": "common",
                }
            },
        }),
        encoding="utf-8",
    )
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: synthetic-verified-skill\n"
        "description: Synthetic skill with non-default validation state.\n"
        "metadata:\n"
        "  inferrsi: |\n"
        "    {\"status\": \"active\", \"empirical_validation\": \"verified\"}\n"
        "---\n# Synthetic\n",
        encoding="utf-8",
    )
    rows, _, _, _, _ = coverage.collect(tmp_path)
    by_id = {row["id"]: row for row in rows}
    assert by_id["synthetic-verified-skill"]["status"] == "active"
    assert by_id["synthetic-verified-skill"]["validation"] == "verified"


def test_layer_stages_are_unioned_not_repeated():
    rows, _, _, _, _ = coverage.collect(PROJECT)
    for row in rows:
        for stages, _ in row["layers"].values():
            assert len(stages) == len(set(stages))


def test_supplementary_resource_tables_count_as_recorded_guidance():
    rows, _, _, _, _ = coverage.collect(PROJECT)
    by_id = {row["id"]: row for row in rows}
    # These are mapped by a supplementary Resource table, not a numbered layer.
    for name in ("reason-hopper-kernels", "generation-cache-lifecycle"):
        assert name in by_id, f"{name} is not registered at this revision"
        assert by_id[name]["layers"], f"{name} lost its supplementary mapping"
        assert coverage.guidance_only(by_id[name])
        assert "no-SearchSpace-layer" not in coverage.gaps(by_id[name])


def test_input_digest_is_checkout_location_independent(tmp_path):
    source = tmp_path / "a"
    copy = tmp_path / "b"
    for root in (source, copy):
        (root / "docs").mkdir(parents=True)
        (root / "docs" / "x.md").write_text("same bytes\n", encoding="utf-8")
    left = coverage.input_digest(source, [source / "docs" / "x.md"])
    right = coverage.input_digest(copy, [copy / "docs" / "x.md"])
    assert left == right


def test_input_digest_orders_by_relative_path_not_by_path_object(tmp_path):
    """Path objects sort case-folded on Windows and case-sensitively on POSIX.

    The expected digest is built here from the documented contract — relative
    POSIX path, a NUL separator, then the SHA-256 of the bytes, in sorted path
    order — rather than by calling the function twice. Comparing two calls
    would pass on either host even with the old `sorted(paths)`, because the
    two inputs collapse to whichever order that host happens to produce.
    """
    root = tmp_path / "repo"
    skill = root / "x" / "SKILL.md"
    sidecar = root / "x" / "metadata.json"
    skill.parent.mkdir(parents=True)
    # newline="" keeps the bytes identical on a CRLF-translating platform.
    skill.write_text("{}\n", encoding="utf-8", newline="")
    sidecar.write_text("{}\n", encoding="utf-8", newline="")

    body = hashlib.sha256(b"{}\n").digest()
    expected = hashlib.sha256()
    for relative in ("x/SKILL.md", "x/metadata.json"):
        expected.update(relative.encode("utf-8"))
        expected.update(b"\0")
        expected.update(body)

    assert "SKILL.md" < "metadata.json"  # relativePOSIX order, both platforms
    assert coverage.input_digest(root, [skill, sidecar]) == expected.hexdigest()
    assert coverage.input_digest(root, [sidecar, skill]) == expected.hexdigest()


def test_regeneration_is_byte_identical():
    first = coverage.collect(PROJECT)
    second = coverage.collect(PROJECT)
    assert first[-1] == second[-1], "input digest is not stable"
    assert coverage.render(*first) == coverage.render(*second)


@pytest.mark.parametrize("options, output", [
    ([], coverage.OUTPUT),
    (["--searchspace-index"], coverage.COORDINATE_INDEX),
])
def test_local_exports_check_without_writing(tmp_path, monkeypatch, options, output):
    root = tmp_path / coverage.LIBRARY
    skill = root / "playbooks/check/SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_bytes(b"---\nname: check\ndescription: Test coverage\n---\n")
    registry = {"check": {"path": "playbooks/check", "backend": "common"}}
    (tmp_path / coverage.INDEX).write_text(
        json.dumps({"schema_version": 1, "skills": registry}), encoding="utf-8",
    )
    (tmp_path / "docs").mkdir()
    (tmp_path / coverage.REFERENCE).write_bytes(b"# Matrix\n")
    matrix = (PROJECT / coverage.SEARCHSPACE).read_bytes() if options else b"# Matrix\n"
    (tmp_path / coverage.SEARCHSPACE).write_bytes(matrix)
    guide = tmp_path / "docs/skill-coverage.md"
    guide.write_bytes(b"# Snapshot\n")
    target = tmp_path / output
    args = ["build_skill_coverage.py", "--root", str(tmp_path), *options]
    monkeypatch.setattr(sys, "argv", [*args, "--check"])
    assert coverage.main() == 1
    assert not target.exists()
    monkeypatch.setattr(sys, "argv", args)
    assert coverage.main() == 0
    exported = target.read_bytes()
    assert b"check" in exported
    assert guide.read_bytes() == b"# Snapshot\n"
    monkeypatch.setattr(sys, "argv", [*args, "--check"])
    assert coverage.main() == 0
    skill.write_bytes(skill.read_bytes().replace(b"Test coverage", b"Updated task"))
    assert coverage.main() == 1
    assert target.read_bytes() == exported


def test_absent_and_empty_applicability_are_both_unknown_but_distinct_from_na():
    """Absent, empty and not-applicable are three states, not one blank cell."""
    assert coverage.conditions({}) == {
        "scope": None, "not_applicable": [], "dimensions": 0,
    }
    assert coverage.conditions({"applicability": {}})["dimensions"] == 0
    na = coverage.conditions({
        "applicability": {"scope": "x", "hardware": coverage.NOT_APPLICABLE},
    })
    assert na["scope"] == "x"
    assert na["not_applicable"] == ["hardware"]
    assert coverage.conditions({
        "applicability": {"hardware": [coverage.NOT_APPLICABLE]},
    })["not_applicable"] == ["hardware"]


def test_gaps_separate_unknown_applicability_from_a_declared_statement():
    base = {"layers": {}, "layer_exclusion": None, "rm": [], "eval": [],
            "conditions": coverage.conditions({"applicability": {"scope": "x"}})}
    assert "no-applicability" not in coverage.gaps(base)
    # A not-applicable-only declaration is a statement, not a missing field.
    stated = dict(base, conditions=coverage.conditions({
        "applicability": {"hardware": coverage.NOT_APPLICABLE},
    }))
    assert "no-applicability" not in coverage.gaps(stated)
    blank = dict(base, conditions=coverage.conditions({"applicability": {}}))
    assert "no-applicability" in coverage.gaps(blank)
    absent = dict(base, conditions=coverage.conditions({}))
    assert "no-applicability" in coverage.gaps(absent)


def test_declared_workflow_conditions_reach_the_rows():
    """The five workflow owners expose typed conditions, not only a scope."""
    rows, _, _, _, _ = coverage.collect(PROJECT)
    by_id = {row["id"]: row for row in rows}
    for name in (
        "cite-check-downstream-pr", "claim-contract", "competitor-scan",
        "draft-acceptance-issue", "rsi-evidence", "npu-skill-factory",
    ):
        assert name in by_id, f"{name} is not registered at this revision"
        row = by_id[name]
        assert row["conditions"]["scope"], f"{name} lost its declared scope"
        assert row["typed_conditions"] == [
            "failure_modes", "input_contract", "produced_artifact", "refusal_point",
        ], f"{name} does not carry the workflow shape"
        assert row["advice"], f"{name} declares no recommendations"
        assert "no-applicability" not in coverage.gaps(row)


def test_rendered_view_shows_the_collected_contract_and_advice_summary():
    """The Markdown projection must consume what collect() gathers per row."""
    rows, _, _, _, _ = coverage.collect(PROJECT)
    rendered = coverage.render(rows, [], 0, [], "digest")
    workflow = next(row for row in rows if row["id"] == "claim-contract")
    line = next(
        text for text in rendered.splitlines()
        if "workflows/governance/claim-contract/SKILL.md" in text
    )
    assert "failure_modes, input_contract, produced_artifact, refusal_point" in line
    assert f"{workflow['advice']} advice" in line
    # A skill without these fields keeps one empty marker, not a blank cell.
    silent = next(row for row in rows if not row["typed_conditions"] and row["advice"] is None)
    silent_line = next(
        text for text in rendered.splitlines()
        if f"skill_library/{silent['path']}/SKILL.md" in text
    )
    assert "| — |" in silent_line


def test_na_only_declaration_keeps_its_marker_without_a_scope():
    """An N/A dimension is a statement even when no scope is named."""
    rows = [{
        "id": "probe", "path": "methods/probe", "backend": "common",
        "category": "methods", "task": "probe", "status": "candidate",
        "validation": "not_run", "readsets": 0,
        "conditions": coverage.conditions({"applicability": {"hardware": "not-applicable"}}),
        "typed_conditions": [], "advice": 0, "layers": {}, "layer_exclusion": None,
        "other_ss": [],
        "rm": [], "eval": [],
    }]
    rendered = coverage.render(rows, [], 0, [], "digest")
    line = next(text for text in rendered.splitlines() if "methods/probe/SKILL.md" in text)
    assert "N/A: hardware" in line
    assert "— (declared, no scope)" in line
    assert "0 advice" in line
    assert "no-SearchSpace-layer" in coverage.gaps(rows[0])


def test_list_valued_scope_is_rendered_not_treated_as_missing(tmp_path):
    """The catalog accepts a string list for scope; the view must show it."""
    library = tmp_path / coverage.LIBRARY
    skill = library / "methods" / "probe"
    skill.mkdir(parents=True)
    (library / "skill-index.json").write_text(json.dumps({
        "schema_version": 1,
        "skills": {"probe": {"path": "methods/probe", "backend": "common"}},
    }), encoding="utf-8")
    (skill / "SKILL.md").write_text(
        "---\nname: probe\ndescription: probe\n---\nBody\n", encoding="utf-8"
    )
    (skill / "metadata.json").write_text(
        json.dumps({"applicability": {"scope": ["serving", "kv-cache"]}}), encoding="utf-8"
    )
    for matrix in (coverage.SEARCHSPACE, coverage.REFERENCE):
        (tmp_path / matrix).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / matrix).write_text("", encoding="utf-8")
    collected = coverage.collect(tmp_path)
    line = next(
        text for text in coverage.render(*collected).splitlines()
        if "methods/probe/SKILL.md" in text
    )
    assert "serving; kv-cache" in line
    assert "no scope" not in line


def test_applicability_is_descriptive_and_never_promotes_validation():
    """Filling conditions must not raise locally_verified or change declared state."""

    rows, _, _, _, _ = coverage.collect(PROJECT)
    described = [row for row in rows if row["typed_conditions"]]
    assert described, "expected at least one workflow owner at this revision"
    for row in described:
        metadata = skill_metadata((LIBRARY / row["path"]).parent, row["id"])
        assert metadata.get("verification", {}).get("locally_verified", False) is False
        assert row["validation"] == metadata.get("empirical_validation", "unknown")


def test_recommendations_default_only_when_the_owner_is_silent():
    from inferrsi.knowledge import catalog as index_builder

    assert index_builder.recommendations({}) == index_builder.DEFAULT_RECOMMENDATIONS
    # An explicit empty list is a statement, so it must not fall back.
    assert index_builder.recommendations({"recommendations": []}) == []
    own = ["Read the acceptance issue first."]
    assert index_builder.recommendations({"recommendations": own}) == own


def test_resource_layer_decisions_preserve_unknown_na_and_conflicts(tmp_path):
    from tools.knowledge import build_skill_index as index_builder

    library = tmp_path / coverage.LIBRARY
    names = ("unknown", "process", "covered", "guidance", "conflict")
    registry = {name: {"path": f"methods/{name}", "backend": "common"} for name in names}
    reason = "Checks claim wording.\nSee SKILL.md, Procedure."
    display_reason = "Checks claim wording. See SKILL.md, Procedure."
    for name in names:
        directory = library / registry[name]["path"]
        directory.mkdir(parents=True)
        (directory / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Test procedure\n---\n"
            "## Procedure\nCheck claim wording.\n", encoding="utf-8",
        )
        metadata = {"status": "candidate", "empirical_validation": "not_run"}
        if name in ("process", "conflict"):
            metadata["searchspace_not_applicable"] = reason
        (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (library / "skill-index.json").write_text(json.dumps({
        "schema_version": 1, "skills": registry,
    }), encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / coverage.REFERENCE).write_text("", encoding="utf-8")
    (tmp_path / coverage.SEARCHSPACE).write_text(
        "## 1 · Graphics Card / Accelerator\n"
        "| Stage | Skill |\n|---|---|\n"
        "| Diagnose | `covered` |\n| Observe | `conflict` |\n"
        "## Procedure guidance\n| Resource | Skill |\n|---|---|\n"
        "| RAM / Host Memory | `guidance` |\n", encoding="utf-8",
    )
    collected = coverage.collect(tmp_path)
    rows = {row["id"]: row for row in collected[0]}
    assert {name: coverage.layer_state(row) for name, row in rows.items()} == {
        "unknown": "unknown", "process": "not-applicable", "covered": "covered",
        "guidance": "supplementary", "conflict": "conflict",
    }
    assert "no-SearchSpace-layer" in coverage.gaps(rows["unknown"])
    assert "no-SearchSpace-layer" not in coverage.gaps(rows["process"])
    assert "conflicting-SearchSpace-layer" in coverage.gaps(rows["conflict"])
    rendered = coverage.render(*collected)
    assert "| Recorded on a numbered SearchSpace resource layer | 1 |" in rendered
    assert "| Recorded only in a supplementary guidance table (†) | 1 |" in rendered
    assert "| Resource layers explicitly not applicable | 1 |" in rendered
    assert "| Conflicting resource-layer declarations | 1 |" in rendered
    assert f"N/A: {display_reason}" in rendered
    assert f"**CONFLICT**: N/A ({display_reason})<br>Matrix: 1 Accelerator" in rendered
    assert "wording.\nSee" not in rendered
    assert "| **unknown** |" in rendered
    assert skill_metadata(library, "process")["searchspace_not_applicable"] == reason
    # render_index names its inputs with the pinned prefix, which K02 kept while
    # the physical corpus moved under the Knowledge module.
    hashes = {
        f"{index_builder.PINNED_LIBRARY.as_posix()}/{path.relative_to(library).as_posix()}":
        hashlib.sha256(path.read_bytes()).hexdigest()
        for path in library.rglob("*") if path.is_file()
    }
    outputs = index_builder.render_index(library, "0" * 40, hashes)
    from inferrsi.knowledge.catalog import COMPILED, skill_views

    (library / COMPILED).mkdir()
    for name, content in outputs.items():
        (library / COMPILED / name).write_text(content, encoding="utf-8")
    record = next(r for r in skill_views(library) if r["title"] == "process")
    assert record["skill_metadata"]["searchspace_not_applicable"] == reason
    assert record["skill_metadata"]["status"] == "candidate"
    assert record["skill_metadata"]["empirical_validation"] == "not_run"
    assert record["verification"]["locally_verified"] is False
