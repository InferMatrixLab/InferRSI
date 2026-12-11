"""Contract and parity tests for Harness Indexer citation verification."""

from __future__ import annotations

import json
import os

import pytest

from inferrsi.apps.cli import main
from inferrsi.harness.indexer import refs as indexer_refs
from inferrsi.harness.manager import _state as optimization
from tests.apps.test_optimization_session import session as session
from tests.apps.test_optimization_session import task as task
from tests.apps.test_project_optimization import project as project
from tests.apps.test_project_optimization import start as start_project
from tests.fixtures import service_reuse as service
from tests.fixtures.service_reuse import campaign as campaign

ITEM_SEP = chr(35)


def _session_bytes(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _session_dirs(root):
    return {p.relative_to(root) for p in root.rglob("*") if p.is_dir()}


def _delivered_capture(*, entrypoint="read", search_ref="knowledge/find-1.json",
                       item_ref="package:demo.item", content="delivered body"):
    return {
        "kind": "knowledge_context",
        "context_id": "read-1",
        "request": {"search_ref": search_ref},
        "retrieval": {"entrypoint": entrypoint},
        "contexts": [{
            "ref": item_ref,
            "revision": "rev-1",
            "resources": [{"path": "SKILL.md", "role": "core", "content": content}],
        }],
    }


def test_verify_knowledge_refs_pure_contract_and_error_messages():
    contexts = [
        {"path": "knowledge/find-1.json", "kind": "knowledge_search", "round": 1},
        {
            "path": "knowledge/read-1.json",
            "kind": "delivered_context",
            "round": 1,
            "search_ref": "knowledge/find-1.json",
        },
        {
            "path": "knowledge/read-legacy.json",
            "kind": "delivered_context",
            "round": 1,
        },
        {"path": "knowledge/empty-1.json", "kind": "empty_context", "round": 1},
        {"path": "knowledge/external-1.json", "kind": "external_read", "round": 1},
    ]
    captures = {
        "knowledge/read-1.json": _delivered_capture(),
        "knowledge/read-legacy.json": _delivered_capture(),
    }
    reads = []

    def read_retained(reference):
        reads.append(reference["path"])
        return captures[reference["path"]]

    valid = [
        "knowledge/read-1.json",
        f"knowledge/read-1.json{ITEM_SEP}package:demo.item",
        "knowledge/external-1.json",
    ]
    result = indexer_refs.verify_knowledge_refs(contexts, valid, read_retained=read_retained)
    assert result == valid and result is not valid
    assert reads == ["knowledge/read-1.json", "knowledge/read-1.json"]

    for bad_refs in ("knowledge/read-1.json", ("knowledge/read-1.json",), [123]):
        with pytest.raises(
            ValueError,
            match=r"^Knowledge references must be a list of delivered references$",
        ):
            indexer_refs.verify_knowledge_refs(contexts, bad_refs, read_retained=read_retained)

    with pytest.raises(ValueError, match=r"^Cite unique delivered knowledge references$"):
        indexer_refs.verify_knowledge_refs(
            contexts,
            ["knowledge/read-1.json", "knowledge/read-1.json"],
            read_retained=read_retained,
        )

    for bad_ref in (
        "knowledge/missing.json",
        "knowledge/find-1.json",
        "knowledge/empty-1.json",
        f"knowledge/external-1.json{ITEM_SEP}item",
    ):
        with pytest.raises(
            ValueError,
            match=r"^Cite a delivered context or external read receipt from this session$",
        ):
            indexer_refs.verify_knowledge_refs(contexts, [bad_ref], read_retained=read_retained)

    with pytest.raises(
        ValueError,
        match=r"^Cite an item with delivered resources from this context$",
    ):
        indexer_refs.verify_knowledge_refs(
            contexts,
            [f"knowledge/read-1.json{ITEM_SEP}package:other.item"],
            read_retained=read_retained,
        )

    with pytest.raises(
        ValueError,
        match=r"^Cite an item with delivered resources from this context$",
    ):
        indexer_refs.verify_knowledge_refs(
            contexts,
            ["knowledge/read-1.json"],
            read_retained=lambda _: _delivered_capture(content=""),
        )

    for bad_ref, capture in (
        ("knowledge/read-legacy.json", _delivered_capture()),
        ("knowledge/read-1.json", _delivered_capture(entrypoint="find")),
        ("knowledge/read-1.json", _delivered_capture(search_ref="knowledge/find-other.json")),
    ):
        with pytest.raises(
            ValueError,
            match=r"^Cite a scoped Read receipt; legacy captures are audit-only$",
        ):
            indexer_refs.verify_knowledge_refs(
                contexts, [bad_ref], read_retained=lambda _, doc=capture: doc,
            )


def test_verify_service_round_refs_pure_contract_stage_id_and_error_messages():
    base_contexts = [
        {"path": "knowledge/find-1.json", "kind": "knowledge_search", "round": 1},
        {
            "path": "knowledge/read-1.json",
            "kind": "delivered_context",
            "round": 1,
            "search_ref": "knowledge/find-1.json",
            "reference_epoch": 2,
            "stage_id": "stage-1",
        },
        {
            "path": "knowledge/read-none-stage.json",
            "kind": "delivered_context",
            "round": 1,
            "search_ref": "knowledge/find-1.json",
            "reference_epoch": 2,
        },
        {
            "path": "knowledge/read-unregistered-find.json",
            "kind": "delivered_context",
            "round": 1,
            "search_ref": "knowledge/find-missing.json",
            "reference_epoch": 2,
        },
        {"path": "knowledge/external-1.json", "kind": "external_read", "round": 1},
    ]
    capture = _delivered_capture()
    reads = []

    def read_capture(path):
        reads.append(path)
        return capture

    valid = ["knowledge/read-1.json", f"knowledge/read-1.json{ITEM_SEP}package:demo.item"]
    result = indexer_refs.verify_service_round_refs(
        base_contexts, valid, reference_epoch=2, read_capture=read_capture,
    )
    assert result == valid and result is not valid
    assert reads == ["knowledge/read-1.json", "knowledge/read-1.json"]

    assert indexer_refs.verify_service_round_refs(
        base_contexts,
        ["knowledge/read-none-stage.json"],
        reference_epoch=2,
        read_capture=read_capture,
        stage_id=None,
    ) == ["knowledge/read-none-stage.json"]

    assert indexer_refs.verify_service_round_refs(
        base_contexts,
        ["knowledge/read-1.json"],
        reference_epoch=2,
        read_capture=read_capture,
        stage_id="stage-1",
    ) == ["knowledge/read-1.json"]

    for ref, stage in (
        ("knowledge/read-1.json", None),
        ("knowledge/read-none-stage.json", "stage-1"),
        ("knowledge/read-1.json", "stage-2"),
    ):
        with pytest.raises(
            ValueError,
            match=r"^Cite a Read receipt from the current evaluation stage$",
        ):
            indexer_refs.verify_service_round_refs(
                base_contexts, [ref], reference_epoch=2,
                read_capture=read_capture, stage_id=stage,
            )

    for bad_refs in ("knowledge/read-1.json", [None]):
        with pytest.raises(
            ValueError,
            match=r"^Knowledge references must be a list of delivered references$",
        ):
            indexer_refs.verify_service_round_refs(
                base_contexts, bad_refs, reference_epoch=2, read_capture=read_capture,
            )

    with pytest.raises(ValueError, match=r"^Cite unique delivered knowledge references$"):
        indexer_refs.verify_service_round_refs(
            base_contexts,
            ["knowledge/read-1.json", "knowledge/read-1.json"],
            reference_epoch=2,
            read_capture=read_capture,
        )

    with pytest.raises(
        ValueError,
        match=r"^Cite a Read receipt retained by this service-reuse session$",
    ):
        indexer_refs.verify_service_round_refs(
            base_contexts, ["knowledge/missing.json"], reference_epoch=2, read_capture=read_capture,
        )

    for bad_kind in ("knowledge/find-1.json", "knowledge/external-1.json"):
        with pytest.raises(
            ValueError,
            match=r"^Cite a local Read receipt, not a Find or external result$",
        ):
            indexer_refs.verify_service_round_refs(
                base_contexts, [bad_kind], reference_epoch=2, read_capture=read_capture,
            )

    with pytest.raises(
        ValueError,
        match=r"^Cite a local Read receipt retained from a registered Find$",
    ):
        indexer_refs.verify_service_round_refs(
            base_contexts,
            ["knowledge/read-unregistered-find.json"],
            reference_epoch=2,
            read_capture=read_capture,
        )

    with pytest.raises(
        ValueError,
        match=(
            r"^Cite a Read receipt from the current reference epoch; "
            r"read the material again after refreshing references$"
        ),
    ):
        indexer_refs.verify_service_round_refs(
            base_contexts, ["knowledge/read-1.json"], reference_epoch=3, read_capture=read_capture,
        )

    for bad_capture in (
        {**capture, "retrieval": "bad"},
        {**capture, "retrieval": {"entrypoint": "find"}},
        {**capture, "request": "bad"},
        {**capture, "request": {"search_ref": "knowledge/other.json"}},
    ):
        with pytest.raises(
            ValueError,
            match=r"^Cite a scoped Read receipt from this service-reuse session$",
        ):
            indexer_refs.verify_service_round_refs(
                base_contexts,
                ["knowledge/read-1.json"],
                reference_epoch=2,
                read_capture=lambda _, doc=bad_capture: doc,
            )

    for empty_capture in (
        {**capture, "contexts": "bad"},
        {**capture, "contexts": []},
        _delivered_capture(content=""),
    ):
        with pytest.raises(ValueError, match=r"^Cite a Read receipt that delivered resources$"):
            indexer_refs.verify_service_round_refs(
                base_contexts,
                ["knowledge/read-1.json"],
                reference_epoch=2,
                read_capture=lambda _, doc=empty_capture: doc,
            )

    with pytest.raises(ValueError, match=r"^Cite an item delivered by this Read receipt$"):
        indexer_refs.verify_service_round_refs(
            base_contexts,
            [f"knowledge/read-1.json{ITEM_SEP}package:other.item"],
            reference_epoch=2,
            read_capture=read_capture,
        )


def test_manager_wrappers_preserve_return_values_stage_id_and_safe_path_confinement(
    session, tmp_path, capsys,
):
    assert main(["find", "cgroupv2", "--session", str(session), "--limit", "1"]) == 0
    found = json.loads(capsys.readouterr().out)
    hit, = found["items"]
    assert main(hit["read_args"]) == 0
    opened = json.loads(capsys.readouterr().out)
    ord_path = opened["reference"]["path"]
    ord_contexts = json.loads((session / "state.json").read_text(encoding="utf-8"))["contexts"]
    assert optimization._validate_knowledge_refs(
        session,
        ord_contexts,
        [ord_path, f"{ord_path}{ITEM_SEP}{hit['material_ref']}"],
    ) is None

    service_root = tmp_path / "service"
    (service_root / "knowledge").mkdir(parents=True)
    read_doc = _delivered_capture()
    (service_root / "knowledge" / "read-1.json").write_text(
        json.dumps(read_doc), encoding="utf-8",
    )
    (service_root / "knowledge" / "read-nostage.json").write_text(
        json.dumps(read_doc), encoding="utf-8",
    )
    state_no_stage = {
        "reference_epoch": 0,
        "contexts": [
            {"path": "knowledge/find-1.json", "kind": "knowledge_search", "round": 1},
            {
                "path": "knowledge/read-1.json",
                "kind": "delivered_context",
                "round": 1,
                "search_ref": "knowledge/find-1.json",
                "reference_epoch": 0,
                "stage_id": "stage-1",
            },
            {
                "path": "knowledge/read-nostage.json",
                "kind": "delivered_context",
                "round": 1,
                "search_ref": "knowledge/find-1.json",
                "reference_epoch": 0,
            },
        ],
    }
    valid_service = ["knowledge/read-1.json", f"knowledge/read-1.json{ITEM_SEP}package:demo.item"]
    assert optimization._validate_service_round_refs(
        service_root, state_no_stage, valid_service,
    ) == valid_service

    state_none_stage = {**state_no_stage, "stage_id": None}
    assert optimization._validate_service_round_refs(
        service_root, state_none_stage, ["knowledge/read-nostage.json"],
    ) == ["knowledge/read-nostage.json"]
    with pytest.raises(ValueError, match="current evaluation stage"):
        optimization._validate_service_round_refs(
            service_root, state_none_stage, ["knowledge/read-1.json"],
        )

    state_stage_2 = {**state_no_stage, "stage_id": "stage-2"}
    with pytest.raises(ValueError, match="current evaluation stage"):
        optimization._validate_service_round_refs(
            service_root, state_stage_2, ["knowledge/read-1.json"],
        )
    state_stage_1 = {**state_no_stage, "stage_id": "stage-1"}
    assert optimization._validate_service_round_refs(
        service_root, state_stage_1, ["knowledge/read-1.json"],
    ) == ["knowledge/read-1.json"]

    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(read_doc), encoding="utf-8")
    escaped_state = {
        "reference_epoch": 0,
        "contexts": [
            {"path": "knowledge/find-1.json", "kind": "knowledge_search", "round": 1},
            {
                "path": "../outside.json",
                "kind": "delivered_context",
                "round": 1,
                "search_ref": "knowledge/find-1.json",
                "reference_epoch": 0,
            },
        ],
    }
    with pytest.raises(ValueError, match="inside the campaign"):
        optimization._validate_service_round_refs(service_root, escaped_state, ["../outside.json"])

    if os.name == "posix":
        link_path = service_root / "knowledge" / "link-read.json"
        link_path.symlink_to(outside)
        symlink_state = {
            "reference_epoch": 0,
            "contexts": [
                {"path": "knowledge/find-1.json", "kind": "knowledge_search", "round": 1},
                {
                    "path": "knowledge/link-read.json",
                    "kind": "delivered_context",
                    "round": 1,
                    "search_ref": "knowledge/find-1.json",
                    "reference_epoch": 0,
                },
            ],
        }
        with pytest.raises(ValueError, match="Symbolic"):
            optimization._validate_service_round_refs(
                service_root, symlink_state, ["knowledge/link-read.json"],
            )


def test_ordinary_round_citation_refusal_leaves_session_unchanged(session, tmp_path, capsys):
    assert main(["find", "cgroupv2", "--session", str(session), "--limit", "1"]) == 0
    found = json.loads(capsys.readouterr().out)
    hit, = found["items"]
    assert main(hit["read_args"]) == 0
    opened = json.loads(capsys.readouterr().out)
    read_path = opened["reference"]["path"]
    candidate_file = tmp_path / "cand.py"
    candidate_file.write_text("VALUE = 2\n", encoding="utf-8")
    before = _session_bytes(session)
    dirs = _session_dirs(session)
    for bad_ref in (
        found["reference"]["path"],
        f"{read_path}{ITEM_SEP}package:nonexistent",
    ):
        with pytest.raises(SystemExit) as rejected:
            main([
                "benchmarks", "session", "round", "--session", str(session),
                "--candidate", str(candidate_file), "--hypothesis", "Invalid cite",
                "--knowledge-ref", bad_ref,
            ])
        assert rejected.value.code == 2
        capsys.readouterr()
        assert _session_bytes(session) == before
        assert _session_dirs(session) == dirs


def test_sequential_project_round_citation_refusal_and_acceptance(project, capsys):
    repo, _, _, proj_root = project
    start_project(project, capsys)
    assert main(["find", "cgroupv2", "--session", str(proj_root), "--limit", "1"]) == 0
    found = json.loads(capsys.readouterr().out)
    hit, = found["items"]
    assert main(hit["read_args"]) == 0
    opened = json.loads(capsys.readouterr().out)
    valid_ref = f"{opened['reference']['path']}{ITEM_SEP}{hit['material_ref']}"
    before = _session_bytes(proj_root)
    dirs = _session_dirs(proj_root)
    with pytest.raises(SystemExit) as rejected:
        main([
            "session", "round", "--session", str(proj_root), "--candidate", str(repo),
            "--hypothesis", "Invalid sequential project cite",
            "--knowledge-ref", found["reference"]["path"],
        ])
    assert rejected.value.code == 2
    capsys.readouterr()
    assert _session_bytes(proj_root) == before
    assert _session_dirs(proj_root) == dirs
    assert main([
        "session", "round", "--session", str(proj_root), "--candidate", str(repo),
        "--hypothesis", "Valid sequential project cite",
        "--knowledge-ref", valid_ref,
    ]) == 0
    proj_round = json.loads(capsys.readouterr().out)
    assert proj_round["latest_observation"]["knowledge_refs"] == [valid_ref]


def test_service_round_citation_refusal_leaves_session_unchanged(campaign, capsys):
    service.begin(campaign)
    srv_root = campaign["root"]
    assert main(["find", "cgroupv2", "--session", str(srv_root), "--limit", "1"]) == 0
    found = json.loads(capsys.readouterr().out)
    hit, = found["items"]
    assert main(hit["read_args"]) == 0
    opened = json.loads(capsys.readouterr().out)
    srv_read_path = opened["reference"]["path"]
    service.commit(campaign["repo"], version="candidate", a=80, b=80)
    before = _session_bytes(srv_root)
    dirs = _session_dirs(srv_root)
    for bad_args in (
        ["--knowledge-ref", found["reference"]["path"]],
        ["--knowledge-ref", f"{srv_read_path}{ITEM_SEP}package:nonexistent"],
        ["--knowledge-ref", srv_read_path, "--knowledge-ref", srv_read_path],
    ):
        assert service.rejected([
            "session", "round", "--session", str(srv_root),
            "--candidate", str(campaign["repo"]),
            "--hypothesis", "Invalid service cite",
            *bad_args,
        ]) == 2
        capsys.readouterr()
        assert _session_bytes(srv_root) == before
        assert _session_dirs(srv_root) == dirs
    accepted = service.call(
        campaign, "round", "--candidate", campaign["repo"],
        "--hypothesis", "Valid service cite", "--knowledge-ref", srv_read_path,
    )
    assert accepted["latest_observation"]["knowledge_refs"] == [srv_read_path]
