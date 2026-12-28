"""Contract and parity tests for Harness Indexer prepare_read."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from inferrsi.apps.cli import main
from inferrsi.harness.indexer import read as indexer_read
from inferrsi.harness.manager import _state as optimization
from inferrsi.harness.records import atomic_capture, knowledge_capture, service_io
from inferrsi.knowledge import atomic_generation
from inferrsi.knowledge.knowledge_operations import KnowledgeReader
from tests.apps.test_optimization_session import session as session
from tests.apps.test_optimization_session import task as task
from tests.fixtures import service_reuse as service
from tests.fixtures.diagnosis import diagnosis_args
from tests.fixtures.service_reuse import campaign as campaign
from tests.knowledge.test_atomic_generation import build_release, make_author_root, write_json
from tests.knowledge.test_atomic_reader import allow, excerpt


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _session_bytes(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _session_dirs(root):
    return {p.relative_to(root) for p in root.rglob("*") if p.is_dir()}


@pytest.fixture(params=["ordinary", "service"])
def managed_session(request):
    if request.param == "ordinary":
        return request.getfixturevalue("session"), ["benchmarks", "session"]
    entry = request.getfixturevalue("campaign")
    service.call(entry, "start")
    service.diagnose(entry)
    return entry["root"], ["session"]


def _find_knowledge(root, capsys, prefix=()):
    assert main([*prefix, "find", "cgroupv2", "--session", str(root), "--limit", "1"]) == 0
    return json.loads(capsys.readouterr().out)


def _sample_registered_find(*, generation=None, source_snapshot=None, material_args=None):
    hit = {
        "id": "demo-skill",
        "ref": "package:demo-skill",
        "material_ref": "package:demo-skill",
        "revision": "rev-1",
        "title": "Demo Skill",
        "kind": "skill",
        "material_read_args": list(
            material_args
            if material_args is not None
            else ["read", "package:demo-skill", "--revision", "rev-1"]
        ),
    }
    request = {
        "query": "demo",
        "ranking_policy": {"id": "default", "version": 1, "weights": {"title": 2}},
        "context_bytes": 4096,
    }
    if generation is not None:
        request["knowledge_generation"] = generation
    record = {
        "context_id": "find-1",
        "request": request,
        "items": [hit],
    }
    if source_snapshot is not None:
        record["source_snapshot"] = source_snapshot
    return record


def _sample_selection(**overrides):
    base = {
        "search_ref": "knowledge/find-1.json",
        "ref": "package:demo-skill",
        "revision": "rev-1",
        "resource": None,
        "byte_range": None,
        "source_flags": [],
        "layer": None,
        "finding": None,
        "max_bytes": None,
        "material": False,
        "omit_resources": False,
    }
    return {**base, **overrides}


def test_prepare_read_contract_unsealed_and_refusals():
    ticket = optimization._KnowledgeRequest("read-1", "diag-1", 1, 100.0, 1)
    plan = {"ranking_policy": {"id": "default", "version": 1, "weights": {"title": 2}}}
    registered = _sample_registered_find(source_snapshot="knowledge/sources/find-1")
    recorded_retained = []
    recorded_delivery = {}
    pinned_calls = []
    content = "hello world\n"

    class _FakeReader:
        def __init__(self, *, view_override=None, context_override=None):
            self._view_override = view_override or {}
            self._context_override = context_override or {}

        def read_hit(self, hit, *, resource=None, byte_range=None, retained_source=None):
            recorded_retained.append((resource, byte_range, retained_source))
            view = {
                "id": hit["id"],
                "ref": hit["ref"],
                "revision": hit["revision"],
                "kind": hit["kind"],
                "title": hit["title"],
                "entrypoint": "SKILL.md",
                "content_resource": resource or "SKILL.md",
                "body_resource": "SKILL.md",
                "content": content,
                "content_view": "range",
                "content_range": {"start": 0, "end": len(content.encode()), "total_bytes": 24},
                "next_byte_range": [12, 24],
                "sources": [],
                "limitations": [],
                "applicability": {},
                "ignored_extra_field": "drop-me",
                **self._view_override,
            }
            context = {
                "ref": hit["ref"],
                "revision": hit["revision"],
                "content_bytes": len(content.encode("utf-8")),
                "resources": [{"path": view["content_resource"], "content": content}],
                **self._context_override,
            }
            return view, context

    def capture_delivery(**kwargs):
        recorded_delivery.clear()
        recorded_delivery.update(kwargs)
        return {"reference": {"path": "knowledge/read-1.json"}, "context": {"ok": True}}

    def reject_pinned(**kwargs):
        pinned_calls.append(kwargs)
        raise AssertionError("unsealed read must not invoke prepare_pinned")

    prepared = indexer_read.prepare_read(
        ticket,
        registered,
        _sample_selection(resource="references/detail.md", byte_range=[0, 12]),
        reader=_FakeReader(),
        plan=plan,
        prepare_delivery=capture_delivery,
        prepare_pinned=reject_pinned,
        retained_source_for=lambda snap, hit_id: f"{snap}/{hit_id}",
    )
    assert isinstance(prepared, indexer_read.PreparedRead)
    delivery, = prepared
    assert delivery == {"reference": {"path": "knowledge/read-1.json"}, "context": {"ok": True}}
    assert pinned_calls == []
    assert recorded_retained == [
        ("references/detail.md", [0, 12], "knowledge/sources/find-1/demo-skill"),
    ]
    assert "context_bytes" not in recorded_delivery["request"]
    assert recorded_delivery["request"]["search_ref"] == "knowledge/find-1.json"
    assert recorded_delivery["request"]["resource"] == "references/detail.md"
    assert recorded_delivery["request"]["byte_range"] == [0, 12]
    assert recorded_delivery["items"] == [{
        "ref": "package:demo-skill",
        "revision": "rev-1",
        "title": "Demo Skill",
        "kind": "skill",
    }]
    assert "ignored_extra_field" not in recorded_delivery["display"]
    assert recorded_delivery["display"]["next_read_args"] == [
        "read", "package:demo-skill", "--revision", "rev-1",
        "--resource", "references/detail.md",
        "--session", ".", "--search-ref", "knowledge/find-1.json",
        "--byte-range", "12", "24",
    ]

    for bad_selection, pattern in (
        (_sample_selection(ref="package:missing"), "hit and revision"),
        (_sample_selection(revision="rev-wrong"), "hit and revision"),
        (_sample_selection(source_flags=["--store"]), "source arguments"),
        (_sample_selection(source_flags=["--skill-root"]), "source arguments"),
        (_sample_selection(source_flags=["--installed-library"]), "source arguments"),
        (_sample_selection(layer="L0"), "pinned body or --resource"),
        (_sample_selection(finding="id:target"), "pinned body or --resource"),
        (_sample_selection(max_bytes=512), "pinned body or --resource"),
    ):
        with pytest.raises(ValueError, match=pattern):
            indexer_read.prepare_read(
                ticket, registered, bad_selection,
                reader=_FakeReader(), plan=plan,
                prepare_delivery=capture_delivery, prepare_pinned=reject_pinned,
            )

    for flag in ("--skill-root", "--store", "--installed-library"):
        find_with_flag = _sample_registered_find(
            material_args=["read", "package:demo-skill", "--revision", "rev-1", flag],
        )
        with pytest.raises(ValueError, match="source arguments"):
            indexer_read.prepare_read(
                ticket, find_with_flag, _sample_selection(source_flags=[]),
                reader=_FakeReader(), plan=plan,
                prepare_delivery=capture_delivery, prepare_pinned=reject_pinned,
            )

    with pytest.raises(ValueError, match="run Find again before reading"):
        indexer_read.prepare_read(
            ticket, _sample_registered_find(source_snapshot=None), _sample_selection(),
            reader=_FakeReader(), plan=plan,
            prepare_delivery=capture_delivery, prepare_pinned=reject_pinned,
            retained_source_for=lambda snap, hit_id: f"{snap}/{hit_id}",
        )

    for ctx_bad in (
        {"ref": "package:other"},
        {"revision": "rev-other"},
        {"resources": [{"path": "OTHER.md", "content": content}]},
        {"resources": [{"path": "SKILL.md", "content": "tampered"}]},
        {"content_bytes": 999},
    ):
        with pytest.raises(ValueError, match="pinned resource bytes"):
            indexer_read.prepare_read(
                ticket, registered, _sample_selection(),
                reader=_FakeReader(context_override=ctx_bad), plan=plan,
                prepare_delivery=capture_delivery, prepare_pinned=reject_pinned,
            )

    drifted_plan = {"ranking_policy": {"id": "default", "version": 2, "weights": {"title": 2}}}
    with pytest.raises(ValueError, match="ranking policy"):
        indexer_read.prepare_read(
            ticket, registered, _sample_selection(),
            reader=_FakeReader(), plan=drifted_plan,
            prepare_delivery=capture_delivery, prepare_pinned=reject_pinned,
        )


def test_prepare_read_contract_sealed_routing_and_refusals():
    ticket = optimization._KnowledgeRequest("read-sealed", "diag-1", 1, 100.0, 1)
    registered = _sample_registered_find(generation="gen-42")
    pinned_calls = []

    class _FakeSealed:
        generation = "gen-42"

        def retaining_reader(self):
            return "sealed-reader-token"

    class _UnusedReader:
        def read_hit(self, *args, **kwargs):
            raise AssertionError("sealed read must not invoke unsealed reader.read_hit")

    def reject_delivery(**kwargs):
        raise AssertionError("sealed read must not invoke unsealed prepare_delivery")

    def capture_pinned(**kwargs):
        pinned_calls.append(kwargs)
        return {"reference": {"path": "knowledge/read-sealed.json"}, "context": {"sealed": True}}

    default_l0 = indexer_read.prepare_read(
        ticket, registered, _sample_selection(),
        reader=_UnusedReader(), plan={},
        prepare_delivery=reject_delivery, prepare_pinned=capture_pinned,
        sealed_source_for=lambda: _FakeSealed(),
    )
    assert isinstance(default_l0, indexer_read.PreparedRead)
    assert default_l0.delivery["context"] == {"sealed": True}
    assert pinned_calls[-1] == {
        "reader": "sealed-reader-token",
        "reference": "package:demo-skill",
        "revision": "rev-1",
        "layer": "L0",
        "resource": None,
        "finding": None,
        "max_bytes": knowledge_capture.MAX_CONTEXT_CAPTURE_BYTES,
        "context": {},
        "search_ref": "knowledge/find-1.json",
        "knowledge_generation": "gen-42",
    }

    indexer_read.prepare_read(
        ticket,
        registered,
        _sample_selection(resource="references/a.json", finding="id:target", max_bytes=1024),
        reader=_UnusedReader(), plan={},
        prepare_delivery=reject_delivery, prepare_pinned=capture_pinned,
        sealed_source_for=lambda: _FakeSealed(),
    )
    assert pinned_calls[-1]["layer"] == "L3"
    assert pinned_calls[-1]["resource"] == "references/a.json"
    assert pinned_calls[-1]["finding"] == "id:target"
    assert pinned_calls[-1]["max_bytes"] == 1024

    sealed_calls = []

    def fail_sealed_lookup():
        sealed_calls.append(True)
        raise AssertionError("sealed_source_for must not run before hit/revision/source checks")

    for bad_selection, pattern in (
        (_sample_selection(ref="package:missing"), "hit and revision"),
        (_sample_selection(revision="rev-wrong"), "hit and revision"),
        (_sample_selection(source_flags=["--store"]), "source arguments"),
    ):
        with pytest.raises(ValueError, match=pattern):
            indexer_read.prepare_read(
                ticket, registered, bad_selection,
                reader=_UnusedReader(), plan={},
                prepare_delivery=reject_delivery, prepare_pinned=capture_pinned,
                sealed_source_for=fail_sealed_lookup,
            )
    assert sealed_calls == []

    for bad_sealed_for in (None, lambda: None, lambda: SimpleNamespace(generation="gen-other")):
        with pytest.raises(ValueError, match="original Find generation"):
            indexer_read.prepare_read(
                ticket, registered, _sample_selection(),
                reader=_UnusedReader(), plan={},
                prepare_delivery=reject_delivery, prepare_pinned=capture_pinned,
                sealed_source_for=bad_sealed_for,
            )

    for bad_selection in (
        _sample_selection(byte_range=[0, 10]),
        _sample_selection(material=True),
        _sample_selection(omit_resources=True),
    ):
        with pytest.raises(ValueError, match="Sealed session Read accepts"):
            indexer_read.prepare_read(
                ticket, registered, bad_selection,
                reader=_UnusedReader(), plan={},
                prepare_delivery=reject_delivery, prepare_pinned=capture_pinned,
                sealed_source_for=lambda: _FakeSealed(),
            )


@pytest.mark.parametrize("prefix", [[], ["plugin", "invoke", "session_bound"]])
def test_managed_read_parity_continuation_and_idempotent_retry(
    managed_session, capsys, monkeypatch, prefix,
):
    root, command = managed_session
    found = _find_knowledge(root, capsys, prefix)
    hit, = found["items"]
    read_argv = [*prefix, *hit["read_args"], "--byte-range", "0", "32"]

    dispatched = []
    allocate = optimization._knowledge_request

    def capture_ticket(*args, **kwargs):
        issued = allocate(*args, **kwargs)
        dispatched.append(issued)
        return issued

    monkeypatch.setattr(optimization, "_knowledge_request", capture_ticket)
    assert main(read_argv) == 0
    first = json.loads(capsys.readouterr().out)
    read_ticket, = dispatched
    retained = _read_json(root / first["reference"]["path"])
    assert retained["request"]["search_ref"] == found["reference"]["path"]
    assert retained["request"]["byte_range"] == [0, 32]
    assert "context_bytes" not in retained["request"]
    if command == ["session"]:
        service_io.no_fingerprints(first)
    else:
        _, status = knowledge_capture.verify_capture(
            (root / first["reference"]["path"]).read_bytes(),
        )
        assert status == "verified"
        assert retained["request"]["ranking_policy"] == _read_json(
            root / "plan.json"
        )["ranking_policy"]
    if "next_read_args" in first:
        assert main([*prefix, *first["next_read_args"]]) == 0
        second = json.loads(capsys.readouterr().out)
        assert second["content_range"]["start"] == first["content_range"]["end"]

    committed_delivery = {"reference": first["reference"], "context": retained}
    before_retry = _session_bytes(root)
    with optimization._locked(root):
        assert optimization._commit_knowledge(
            root, read_ticket, committed_delivery,
        ) == committed_delivery
        conflicting = {
            **committed_delivery,
            "context": {**retained, "items": []},
        }
        with pytest.raises(ValueError, match="Conflicting knowledge delivery"):
            optimization._commit_knowledge(root, read_ticket, conflicting)
    assert _session_bytes(root) == before_retry


@pytest.mark.parametrize("stale", ["binding", "diagnosis", "epoch", "round"])
def test_uncommitted_read_delivery_must_match_current_ticket(
    managed_session, capsys, monkeypatch, stale,
):
    root, command = managed_session
    found = _find_knowledge(root, capsys)
    hit, = found["items"]
    read_argv = [*hit["read_args"], "--byte-range", "0", "32"]

    pending = []

    def defer(root_arg, ticket, delivery, **options):
        pending.append((ticket, delivery))
        return delivery

    before_deferred = _session_bytes(root)
    dirs_before = _session_dirs(root)
    with monkeypatch.context() as deferred:
        deferred.setattr(optimization, "_commit_knowledge", defer)
        assert main(read_argv) == 0
        capsys.readouterr()
    (ticket, delivery), = pending
    assert _session_bytes(root) == before_deferred
    assert _session_dirs(root) == dirs_before

    binding = ticket.binding
    message = "diagnosis or condition epoch"
    if stale == "binding":
        binding = {**binding, "diagnosis_id": "different-diagnosis"}
    elif stale == "diagnosis":
        assert main(diagnosis_args(root, *command)) == 0
        capsys.readouterr()
    elif stale == "epoch":
        ticket = replace(ticket, reference_epoch=(ticket.reference_epoch or 0) - 1)
        binding = ticket.binding
    else:
        monkeypatch.setattr(
            optimization, "_next_knowledge_round", lambda *_: ticket.round_number + 1,
        )
        message = "earlier round"

    candidate = {**delivery, "context": {**delivery["context"], "diagnosis_binding": binding}}
    before_stale = _session_bytes(root)
    dirs_stale = _session_dirs(root)
    with optimization._locked(root):
        with pytest.raises(ValueError, match=message):
            optimization._commit_knowledge(root, ticket, candidate)
    assert _session_bytes(root) == before_stale
    assert _session_dirs(root) == dirs_stale


@pytest.mark.parametrize("prefix", [[], ["plugin", "invoke", "session_bound"]])
def test_read_cannot_commit_after_final_reserve_starts(
    managed_session, capsys, monkeypatch, prefix,
):
    root, _ = managed_session
    found = _find_knowledge(root, capsys, prefix)
    hit, = found["items"]
    plan = _read_json(root / "plan.json")
    state = _read_json(root / "state.json")
    deadline = (
        optimization._service_deadline(state)
        if plan.get("evaluation_mode") == "service_reuse"
        else state["deadline"]
    )
    reserve_start = deadline - plan["final_reserve_seconds"]
    clock = optimization.time
    now = clock.time()
    assert now < reserve_start
    original_read_hit = KnowledgeReader.read_hit

    def finish_at_reserve(reader, *args, **kwargs):
        nonlocal now
        result = original_read_hit(reader, *args, **kwargs)
        now = reserve_start
        return result

    monkeypatch.setattr(
        optimization,
        "time",
        SimpleNamespace(time=lambda: now, monotonic=clock.monotonic, sleep=clock.sleep),
    )
    before = _session_bytes(root)
    directories = _session_dirs(root)
    with monkeypatch.context() as patched:
        patched.setattr(KnowledgeReader, "read_hit", finish_at_reserve)
        with pytest.raises(SystemExit) as rejected:
            main([*prefix, *hit["read_args"]])
    assert rejected.value.code == 2
    assert "final evaluation is incomplete" in capsys.readouterr().err
    assert _session_bytes(root) == before
    assert _session_dirs(root) == directories

    now = clock.time()
    assert main([*prefix, *hit["read_args"]]) == 0
    opened = json.loads(capsys.readouterr().out)
    assert (root / opened["reference"]["path"]).is_file()


def test_mode_read_cannot_move_a_reference_to_another_task(session, campaign, capsys):
    service.call(campaign, "start")
    service.diagnose(campaign)
    prefix = ["plugin", "invoke", "session_bound"]
    found = _find_knowledge(session, capsys, prefix)
    hit, = found["items"]
    replay = list(hit["read_args"])
    other = campaign["root"]
    replay[replay.index("--session") + 1] = str(other)
    before = [(_session_bytes(root), _session_dirs(root)) for root in (session, other)]
    with pytest.raises(SystemExit):
        main([*prefix, *replay])
    assert "current diagnosis and condition" in capsys.readouterr().err
    assert before == [(_session_bytes(root), _session_dirs(root)) for root in (session, other)]


def test_mode_read_rediscovery_does_not_renew_a_search(campaign, capsys):
    service.call(campaign, "start")
    service.diagnose(campaign)
    root = campaign["root"]
    prefix = ["plugin", "invoke", "session_bound"]
    found = _find_knowledge(root, capsys, prefix)
    hit, = found["items"]
    assert main(["plugin", "capabilities", "--operation-modes", "--session", str(root)]) == 0
    capsys.readouterr()

    # Isolate the epoch change from a full stage transition. All material stays identical.
    state = _read_json(root / "state.json")
    state["reference_epoch"] += 1
    write_json(root / "state.json", state)
    service.diagnose(campaign)
    before, directories = _session_bytes(root), _session_dirs(root)
    with pytest.raises(SystemExit):
        main([*prefix, *hit["read_args"]])
    assert "current diagnosis and condition" in capsys.readouterr().err
    assert (_session_bytes(root), _session_dirs(root)) == (before, directories)
    renewed = _find_knowledge(root, capsys, prefix)
    assert renewed["reference"]["path"] != found["reference"]["path"]
    same, = renewed["items"]
    assert same["revision"] == hit["revision"]
    assert main([*prefix, *same["read_args"]]) == 0
    read = json.loads(capsys.readouterr().out)
    assert (root / read["reference"]["path"]).is_file()


def test_read_refusals_leave_session_unchanged_and_skip_sealed_source_on_unsealed(
    managed_session, capsys, monkeypatch,
):
    root, _ = managed_session
    found = _find_knowledge(root, capsys)
    hit, = found["items"]
    before = _session_bytes(root)
    directories = _session_dirs(root)

    altered_revision = list(hit["read_args"])
    altered_revision[altered_revision.index("--revision") + 1] = "wrong-revision"
    with pytest.raises(SystemExit) as rejected:
        main(altered_revision)
    assert rejected.value.code == 2
    assert "hit and revision" in capsys.readouterr().err
    assert _session_bytes(root) == before
    assert _session_dirs(root) == directories

    original_read_hit = KnowledgeReader.read_hit

    def tampered_read_hit(reader, *args, **kwargs):
        view, context = original_read_hit(reader, *args, **kwargs)
        return view, {**context, "content_bytes": context["content_bytes"] + 1}

    with monkeypatch.context() as patched:
        patched.setattr(KnowledgeReader, "read_hit", tampered_read_hit)
        with pytest.raises(SystemExit) as rejected:
            main(hit["read_args"])
    assert rejected.value.code == 2
    assert "pinned resource bytes" in capsys.readouterr().err
    assert _session_bytes(root) == before
    assert _session_dirs(root) == directories

    sealed_calls = []
    from inferrsi.apps.workflows import session_knowledge

    real_operate = session_knowledge._operate

    def guard_sealed_not_called(args, reader, action, options, *, sealed_source_for):
        def fail_if_called():
            sealed_calls.append(action)
            raise AssertionError("sealed_source_for must not run for unsealed Read")

        return real_operate(args, reader, action, options, sealed_source_for=fail_if_called)

    with monkeypatch.context() as patched:
        patched.setattr(session_knowledge, "_operate", guard_sealed_not_called)
        assert main(hit["read_args"]) == 0
        capsys.readouterr()
    assert sealed_calls == []


def test_sealed_atomic_read_through_prepare_read_preserves_layers_budget_and_refusals(
    session, tmp_path, monkeypatch, capsys,
):
    author = make_author_root(tmp_path)
    original_atom = excerpt("L3")
    original_bytes = original_atom.content["roofline-example.json"]
    original_name = "references/roofline-example.json"
    descriptor_path = author / "compositions/analysis-example.json"
    descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
    fields = descriptor["metadata"]
    fields["sources"].extend(original_atom.metadata["sources"])
    composition = fields["composition"]
    composition["skill"]["resources"][original_name] = "ceiling-l3"
    composition["routes"]["original"] = {"layer": "L3", "required": ["ceiling-l3"]}
    composition["routes"]["steps"].pop("when")
    descriptor["host_original_resources"] = {original_name: "ceiling-l3"}
    write_json(descriptor_path, descriptor)
    generation = build_release(author, tmp_path / "_atomic", permits=allow)
    monkeypatch.setattr(
        atomic_generation,
        "__file__",
        str(tmp_path / "knowledge" / "atomic" / "generation.py"),
    )
    monkeypatch.setenv("INFERRSI_KNOWLEDGE_GENERATION", generation)

    assert main([
        "find", "analysis-example", "--kinds", "skill", "--limit", "1",
        "--session", str(session), "--no-external",
    ]) == 0
    found = json.loads(capsys.readouterr().out)
    hit, = found["items"]

    assert main(hit["read_args"]) == 0
    l0 = json.loads(capsys.readouterr().out)
    assert l0["receipt"]["selection"]["layer"] == "L0"
    assert l0["knowledge_generation"] == generation

    assert main([
        *hit["read_args"], "--resource", original_name,
        "--max-bytes", str(len(original_bytes)),
    ]) == 0
    l3 = json.loads(capsys.readouterr().out)
    assert l3["receipt"]["status"] == "delivered"
    assert l3["receipt"]["selection"]["layer"] == "L3"
    saved = knowledge_capture.read_retained(session, l3["reference"])
    atomic_capture.verify_stored(saved)
    resource, = saved["contexts"][0]["resources"]
    assert hashlib.sha256(knowledge_capture.resource_bytes(resource)).hexdigest() == (
        hashlib.sha256(original_bytes).hexdigest()
    )

    assert main([
        *hit["read_args"], "--resource", original_name,
        "--max-bytes", str(len(original_bytes) - 1),
    ]) == 0
    over_budget = json.loads(capsys.readouterr().out)
    assert over_budget["receipt"]["status"] == "over_budget"
    assert over_budget["reference"]["kind"] == "knowledge_refusal"

    before = _session_bytes(session)
    directories = _session_dirs(session)
    with pytest.raises(SystemExit) as rejected:
        main([*hit["read_args"], "--byte-range", "0", "16"])
    assert rejected.value.code == 2
    assert "Sealed session Read accepts" in capsys.readouterr().err
    assert _session_bytes(session) == before
    assert _session_dirs(session) == directories

    with monkeypatch.context() as env:
        env.delenv("INFERRSI_KNOWLEDGE_GENERATION")
        with pytest.raises(SystemExit) as rejected:
            main(hit["read_args"])
    assert rejected.value.code == 2
    assert "original Find generation" in capsys.readouterr().err
    assert _session_bytes(session) == before
    assert _session_dirs(session) == directories

    bad_rev_args = list(hit["read_args"])
    bad_rev_args[bad_rev_args.index("--revision") + 1] = "wrong-rev"
    with monkeypatch.context() as env:
        env.setenv("INFERRSI_KNOWLEDGE_GENERATION", "nonexistent-generation")
        with pytest.raises(SystemExit) as rejected:
            main(bad_rev_args)
    assert rejected.value.code == 2
    assert "hit and revision" in capsys.readouterr().err
    assert _session_bytes(session) == before
    assert _session_dirs(session) == directories


def test_unmanaged_and_empty_context_read_use_prepare_read(tmp_path, capsys):
    library = tmp_path / "library"
    skill_dir = library / "emptycase"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: emptycase\ndescription: emptycase unmanaged parity check\n---\n"
        "\nSee [Empty](references/empty.md) and [Notes](references/notes.md).\n",
        encoding="utf-8",
    )
    refs = skill_dir / "references"
    refs.mkdir()
    (refs / "empty.md").touch()
    (refs / "notes.md").write_bytes(b"line one\nline two\nline three\n")

    root = tmp_path / "unmanaged"
    assert main(["evidence", "init", "--id", "unmanaged-read", "--directory", str(root)]) == 0
    capsys.readouterr()

    assert main([
        "find", "emptycase unmanaged parity check", "--session", str(root),
        "--skill-root", str(library), "--kinds", "skill", "--limit", "5",
    ]) == 0
    found = json.loads(capsys.readouterr().out)
    hit = next(item for item in found["items"] if item["id"] == "emptycase")

    assert main([*hit["read_args"], "--resource", "references/empty.md"]) == 0
    empty_view = json.loads(capsys.readouterr().out)
    assert empty_view["content"] == ""
    assert empty_view["reference"]["kind"] == "empty_context"
    empty_doc, empty_status = knowledge_capture.verify_capture(
        (root / empty_view["reference"]["path"]).read_bytes(),
    )
    assert empty_status == "verified"
    assert empty_doc["context_bytes_used"] == 0

    assert main([
        *hit["read_args"], "--resource", "references/notes.md", "--byte-range", "0", "9",
    ]) == 0
    page_one = json.loads(capsys.readouterr().out)
    assert page_one["content"] == "line one\n"
    assert "next_read_args" in page_one
    page_doc, page_status = knowledge_capture.verify_capture(
        (root / page_one["reference"]["path"]).read_bytes(),
    )
    assert page_status == "verified"
    assert page_doc["request"]["search_ref"] == found["reference"]["path"]
    assert page_doc["request"]["byte_range"] == [0, 9]

    collected = [page_one["content"]]
    current = page_one
    while "next_read_args" in current:
        assert main(current["next_read_args"]) == 0
        current = json.loads(capsys.readouterr().out)
        collected.append(current["content"])
    assert "".join(collected) == "line one\nline two\nline three\n"
