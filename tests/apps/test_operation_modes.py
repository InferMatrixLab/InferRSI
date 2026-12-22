"""A mode request cannot fall back to a v1 operation, directory or other host."""

import json

import pytest

from inferrsi.apps import cli
from inferrsi.apps.cli import plugin

LOCAL = ["plugin", "invoke", "standalone_local"]
MANAGED = ["plugin", "invoke", "session_bound"]
DISCOVER = ["plugin", "capabilities", "--operation-modes", "--json"]


def call(capsys, *argv, **kwargs):
    assert cli.main(list(argv), **kwargs) == 0
    return json.loads(capsys.readouterr().out)


def reject(capsys, *argv, message="operation mode", **kwargs):
    with pytest.raises(SystemExit) as error:
        cli.main(list(argv), **kwargs)
    assert error.value.code == 2
    streams = capsys.readouterr()
    assert message in streams.err and not streams.out


def selected(document, verb="read", mode="session_bound"):
    group, = [g for g in document["operation_modes"] if g["id"] == f"knowledge.{verb}"]
    entry, = [e for e in group["modes"] if e["mode"] == mode]
    return entry


@pytest.mark.parametrize("guidance", [False, True])
def test_additive_negotiation_is_pure(monkeypatch, tmp_path, capsys, guidance):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", str(int(guidance)))
    legacy = call(capsys, "plugin", "capabilities", "--json")
    assert legacy["protocol_minor"] == int(guidance) and "operation_modes" not in legacy
    view = call(capsys, *DISCOVER)
    plugin.validate_capabilities(view)
    assert view["protocol_minor"] == 2 and view.pop("operation_modes_schema") == 1
    assert {op["id"] for op in view["operation_modes"]} == {"knowledge.find", "knowledge.read"}
    for verb in ("read", "find"):
        assert not selected(view, verb)["available"]
        assert selected(view, verb)["reason_code"] == "session_required"
        local = selected(view, verb, "standalone_local")
        assert local["effect"] == "read_only"
        assert local["requires"] == ["local_library"]
    view.pop("operation_modes")
    assert dict(view, protocol_minor=int(guidance)) == legacy
    scoped = call(capsys, *DISCOVER, "--session", "private")
    assert selected(scoped)["effect"] == "session_write"
    assert selected(scoped)["available"]
    assert not selected(scoped, "find", "standalone_local")["available"]
    assert "private" not in str(scoped)
    assert not list(tmp_path.iterdir())


def test_missing_handler_is_local_to_its_modes(monkeypatch, capsys):
    from inferrsi.apps.cli import operation_modes

    for missing in ("harness", "knowledge"):
        monkeypatch.setattr(operation_modes, "find_spec",
                            lambda name: None if name == f"inferrsi.{missing}" else True)
        reject(capsys, *MANAGED, "find", "q", "--session", "s", message=f"missing_{missing}")
        local = selected(call(capsys, *DISCOVER), "find", "standalone_local")
        assert local["available"] is (missing == "harness")


@pytest.mark.parametrize("fault", [
    "v0", "v1", "schema", "duplicate", "duplicate_group", "collision", "flatten",
    "requires", "requires_version", "missing", "disabled", "effect", "input_schema",
    "output_schema", "available",
])
def test_legacy_validator_alone_cannot_grant_a_mode(fault, monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    original = plugin.capabilities

    def mutated(*args, **kwargs):
        doc = original(*args, **kwargs)
        if "operation_modes" not in doc:
            return doc
        mode = selected(doc)
        group, = [g for g in doc["operation_modes"] if g["id"] == "knowledge.read"]
        if fault in ("v0", "v1"):
            doc["protocol_minor"] = int(fault[-1])
        elif fault == "schema":
            doc["operation_modes_schema"] = True
        elif fault == "duplicate":
            group["modes"].append(dict(mode))
        elif fault == "duplicate_group":
            doc["operation_modes"].append(dict(group))
        elif fault == "collision":
            doc["operations"].append(dict(doc["operations"][0], id=group["id"]))
        elif fault == "flatten":
            group["effect"] = "read_only"
        elif fault == "requires":
            mode["requires"].append("future_grant")
        elif fault == "missing":
            mode["requires"].remove("policy")
        elif fault == "disabled":
            mode.update(available=False, reason_code="unsupported")
        else:
            mode[fault] = "unknown"
        plugin.validate_capabilities(doc)
        return doc

    monkeypatch.setattr(plugin, "capabilities", mutated)
    monkeypatch.setattr(cli, "_session_read", lambda _: pytest.fail("dispatched managed Read"))
    reject(capsys, *MANAGED, "read", "key", "--revision", "r", "--session", "s",
           "--search-ref", "a")
    if fault in {"requires", "requires_version", "missing", "disabled"}:
        monkeypatch.setattr(cli, "run_find", lambda *a, **kw: {"items": [], "no_match": True})
        assert call(capsys, *LOCAL, "find", "q")["no_match"]
        assert call(capsys, "plugin", "capabilities", "--json") == original()
    assert not list(tmp_path.iterdir())


def test_invocations_are_fresh_even_after_null_identity_reconnect(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    doc = call(capsys, *DISCOVER)
    assert doc["content_sha256"] is None
    assert any(a["id"] == "knowledge.directory" for a in doc["cli_actions"])
    original = plugin.capabilities
    events = []

    def rediscover(*args, **kwargs):
        current = original(*args, **kwargs)
        events.append(("discover", current["content_sha256"]))
        current["future"] = True
        if len(events) > 2:
            selected(current, "find", "standalone_local").update(
                available=False, reason_code="unavailable",
            )
        return current

    def dispatch(args, **kwargs):
        assert args.no_external
        events.append(("find", args.query))
        return {"items": [], "no_match": True}

    monkeypatch.setattr(plugin, "capabilities", rediscover)
    monkeypatch.setattr(cli, "run_find", dispatch)
    assert call(capsys, *LOCAL, "find", "x")["no_match"]
    reject(capsys, *LOCAL, "find", "x")
    pin = ["plugin", "invoke", "--expect-runtime", doc["runtime_version"], "a" * 64, *LOCAL[2:]]
    for version, digest in [(doc["runtime_version"], "b" * 64), ("other", "a" * 64)]:
        reject(capsys, *pin, "find", "x", bundle_identity={
            "runtime_version": version, "content_sha256": digest,
        }, message="runtime")
    reject(capsys, *pin, "find", "x", message="runtime")
    assert events[:3] == [("discover", None), ("find", "x"), ("discover", None)]
    assert all(e[0] == "discover" for e in events[3:])
    assert not list(tmp_path.iterdir())


def test_legacy_pins_stay_usable_without_session(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    args = ["find", "vLLM CUDA graph replay", "--limit", "3", "--no-external", "--json"]
    old = call(capsys, *args)
    assert old["items"]
    assert call(capsys, *LOCAL, *args) == old
    read = old["items"][0]["read_args"]
    material = call(capsys, *read)
    assert call(capsys, *LOCAL, *read) == material
    stale = list(read)
    stale[stale.index("--revision") + 1] = "unknown-revision"
    reject(capsys, *LOCAL, *stale, message="revision")
    original = plugin.capabilities

    def closed(*args, **kwargs):
        view = original(*args, **kwargs)
        if "operation_modes" in view:
            selected(view, mode="standalone_local").update(
                available=False, reason_code="missing_knowledge",
            )
        return view

    monkeypatch.setattr(plugin, "capabilities", closed)
    reject(capsys, *LOCAL, *read, message="missing_knowledge")
    assert call(capsys, *read) == material
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("argv", [
    [*LOCAL, "knowledge", "list"], [*LOCAL, "task", "preview"],
    [*LOCAL, "read", "--task", "demo"], [*LOCAL, "read", "unpinned"],
    [*LOCAL, "find", "q", "--external-limit", "2"],
    [*LOCAL, "find", "q", "--session", "s"], [*LOCAL, "find", "--input", "native"],
    [*MANAGED, "find", "q", "--session", "s", "--delegate-indexer"],
    [*MANAGED, "read", "key", "--revision", "r", "--session", "s"],
    [*MANAGED, "read", "--locator", "external", "--session", "s", "--search-ref", "a"],
])
def test_no_cross_scope_or_other_dispatch(monkeypatch, tmp_path, capsys, argv):
    monkeypatch.chdir(tmp_path)
    for name in ("_session_find", "_session_read", "run_find"):
        monkeypatch.setattr(cli, name, lambda *a, **kw: pytest.fail("unexpected dispatch"))
    reject(capsys, *argv)
    reject(capsys, *MANAGED, "find", "q", message="session_required")
    assert not list(tmp_path.iterdir())
