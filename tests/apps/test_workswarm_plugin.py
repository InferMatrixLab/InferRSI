"""Native WorkSwarm packaging, with common runtime journeys in test_codex_plugin."""

import ast
import asyncio
import io
import json
import os
import runpy
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import jsonschema
import pytest

from inferrsi.knowledge.atomic.conditions import CONDITION_FIELDS
from inferrsi.knowledge.atomic.read_contract import DECISION_PURPOSES, DecisionQuery
from tools.plugins.build_workswarm_plugin import PROJECT, build_plugin
from tools.plugins.plugin_bundle import FEEDBACK_SCRIPTS, _io_path
from tools.release.check_release import check_plugin

NATIVE_TOOLS = {
    ("tools/runtime_info_tool.py", "InferRSIRuntimeInfoTool"),
    ("tools/knowledge_tool.py", "InferRSIFindTool"),
    ("tools/knowledge_tool.py", "InferRSIReadTool"),
}


@pytest.mark.parametrize("file, name", sorted(
    (tool["file"], tool["class"])
    for tool in json.loads(
        (PROJECT / "plugins/workswarm/inferrsi/manifest.json").read_text(encoding="utf-8")
    )["tools"]
))
def test_native_validator_can_see_each_tool_in_its_own_class(file, name):
    # WorkSwarm checks the declared class body, not its inherited methods.
    tree = ast.parse((PROJECT / "plugins/workswarm/inferrsi" / file).read_bytes())
    cls, = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name]
    assert any(isinstance(n, ast.AsyncFunctionDef) and n.name == "invoke" for n in cls.body)
    card, = [n for n in ast.walk(cls) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "ToolCard"]
    kwargs = {kw.arg: kw.value for kw in card.keywords}
    assert {"id", "name", "input_params"} <= kwargs.keys()
    params = kwargs["input_params"]
    assert isinstance(params, ast.Dict)
    assert any(isinstance(k, ast.Constant) and k.value == "type"
               and isinstance(v, ast.Constant) and v.value == "object"
               for k, v in zip(params.keys, params.values))


@pytest.fixture
def adapter(monkeypatch):
    class Tool:
        def __init__(self, card):
            self.card = card

    api = SimpleNamespace(Tool=Tool, ToolCard=SimpleNamespace,
                          ToolExposure=SimpleNamespace(DIRECT="direct"))
    monkeypatch.setitem(sys.modules, "openjiuwen.core.foundation.tool", api)
    return runpy.run_path(str(PROJECT / "plugins/workswarm/inferrsi/tools/knowledge_tool.py"))


@pytest.fixture(params=["0", "1"], ids=["default", "standalone_local"])
def find_tool(adapter, request, monkeypatch):
    monkeypatch.setenv("INFERRSI_WORKSWARM_OPERATION_MODES", request.param)
    return adapter["InferRSIFindTool"]()


def test_find_card_describes_the_reader_contract(adapter):
    schema = adapter["InferRSIFindTool"]().card.input_params
    jsonschema.Draft202012Validator.check_schema(schema)
    fields = schema["properties"]
    assert fields["purpose"]["enum"] == list(DECISION_PURPOSES)
    assert set(fields["conditions"]["properties"]) == set(CONDITION_FIELDS)
    validate = jsonschema.Draft202012Validator(schema).validate
    validate({"query": "cache"})
    for purpose in DECISION_PURPOSES:
        validate({"query": "cache", "purpose": purpose})
        for value in (None, "unknown", "known"):
            facts = dict.fromkeys(CONDITION_FIELDS, value)
            decision = DecisionQuery.from_request(facts, purpose)
            validate({"query": "cache", "purpose": decision.purpose, "conditions": decision.target})
    for facts in ({"device": "ascend"}, {"backend": " "}, {"engine_version": 3}):
        with pytest.raises(ValueError):
            DecisionQuery.from_request(facts, "mechanism")
        with pytest.raises(jsonschema.ValidationError):
            validate({"query": "cache", "purpose": "mechanism", "conditions": facts})


@pytest.mark.parametrize("inputs,field", [
    (None, "query"),
    ({}, "query"),
    ({"query": "  "}, "query"),
    ({"query": "x\0y"}, "query"),
    ({"query": "\udfff"}, "query"),
    ({"query": "x" * 1001}, "query"),
    ({"query": "x", "limit": 100}, "limit"),
    ({"query": "x", "path/private.json": 1}, "<invalid key>"),
    ({"query": "x", "conditions": {}}, "purpose"),
    ({"query": "x", "purpose": None}, "purpose"),
    ({"query": "x", "purpose": "lookup"}, "purpose"),
    ({"query": "x", "purpose": "action", "conditions": None}, "conditions"),
    ({"query": "x", "purpose": "action", "conditions": []}, "conditions"),
    ({"query": "x", "purpose": "action", "conditions": "private.json"}, "conditions"),
])
def test_find_reports_bad_arguments_without_dispatch(
    find_tool, adapter, monkeypatch, inputs, field,
):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid Find reached the filesystem or launcher")

    namespace = adapter["_find"].__globals__
    monkeypatch.setitem(namespace, "TemporaryDirectory", unexpected)
    monkeypatch.setitem(namespace, "_run", unexpected)
    response = asyncio.run(find_tool.invoke(inputs))
    assert response["code"] == "invalid_find_arguments"
    assert field in response["error"] and "private.json" not in response["error"]
    assert "matches" not in response and "no_match" not in response
    if field == "conditions":
        message = response["error"]
        assert ("file path" in message) == isinstance(inputs["conditions"], str)
        if inputs["conditions"] is None:
            assert "omit" in message.lower() and "null" in message
            assert response["example"]["conditions"] == {"backend": None}
    jsonschema.validate(response["example"], find_tool.card.input_params)
    if not inputs or not {"purpose", "conditions"}.intersection(inputs):
        assert set(response["example"]) == {"query"}


@pytest.mark.parametrize("facts,field", [
    ({"device": "ascend"}, "device"),
    ({"backend": " \t\n"}, "backend"),
    ({"backend": "ascend", "engine_version": 3}, "engine_version"),
    ({"phase": False}, "phase"),
    ({"quality": []}, "quality"),
    ({"workload": {"task": "private"}}, "workload"),
    ({"model": "\ud800"}, "model"),
    ({1: "private"}, "conditions"),
])
def test_find_renders_a_retryable_example_without_using_the_callers_facts(
    find_tool, adapter, monkeypatch, facts, field,
):
    namespace = adapter["_find"].__globals__
    inputs = {"query": "private query", "purpose": "mechanism", "conditions": facts}

    async def rendered_error():
        result, = [item async for item in find_tool.stream(inputs)]
        return find_tool.render_for_llm(result)

    with monkeypatch.context() as guard:
        guard.setitem(namespace, "TemporaryDirectory", lambda: pytest.fail("wrote conditions"))
        guard.setitem(namespace, "_run", lambda args: pytest.fail("launched Find"))
        rendered = asyncio.run(rendered_error())
    error = json.loads(rendered)
    assert error["code"] == "invalid_find_arguments"
    assert field in error["error"] and "private" not in rendered
    assert "file path" not in error["error"] and "usage:" not in rendered
    if "device" in facts:
        assert all(key in error["error"] for key in CONDITION_FIELDS)

    calls = []

    def launch(args):
        calls.append(args)
        path = Path(args[args.index("--conditions") + 1])
        purpose = args[args.index("--purpose") + 1]
        decision = DecisionQuery.from_request(json.loads(path.read_bytes()), purpose)
        assert decision.target == error["example"]["conditions"]
        assert decision.purpose == error["example"]["purpose"]
        return {"items": []}

    monkeypatch.setitem(namespace, "_run", launch)
    retry = asyncio.run(find_tool.invoke(error["example"]))
    assert retry == {"matches": [], "no_match": True}
    assert len(calls) == 1 and calls[0][-1] == error["example"]["query"]


@pytest.mark.parametrize("purpose", DECISION_PURPOSES)
def test_find_keeps_every_declared_fact_and_unknown_value(
    find_tool, adapter, monkeypatch, purpose,
):
    facts = dict.fromkeys(CONDITION_FIELDS, None)
    facts.update(backend="unknown", engine_version=" v0.34.0rc1 ", workload="多轮对话")
    query = "--backend=cpu"
    request = {"query": query, "purpose": purpose, "conditions": facts.copy()}
    paths = []

    def launch(argv):
        path = Path(argv[argv.index("--conditions") + 1])
        paths.append(path)
        assert json.loads(path.read_bytes()) == facts
        prefix = (["plugin", "invoke", "standalone_local"]
                  if os.environ["INFERRSI_WORKSWARM_OPERATION_MODES"] == "1" else [])
        assert argv == [
            *prefix,
            "find", "--no-external", "--limit", "3", "--json",
            "--purpose", purpose, "--conditions", str(path), "--", query,
        ]
        return {"items": [], "knowledge_generation": "sealed"}

    monkeypatch.setitem(adapter["_find"].__globals__, "_run", launch)
    result = asyncio.run(find_tool.invoke(request))
    assert result == {"matches": [], "no_match": True, "knowledge_generation": "sealed"}
    assert request["conditions"] == facts
    assert len(paths) == 1 and not paths[0].exists()


def test_find_enforces_the_serialized_byte_limit_before_writing(
    find_tool, adapter, monkeypatch,
):
    limit = adapter["TARGET_LIMIT"]
    facts = {"workload": "混合" * 1000}
    used = len(json.dumps(facts, ensure_ascii=False).encode())
    facts["workload"] += "x" * (limit - used)
    request = {"query": "cache", "purpose": "effect", "conditions": facts}
    paths = []

    def launch(args):
        path = Path(args[args.index("--conditions") + 1])
        paths.append(path)
        assert len(path.read_bytes()) == limit
        assert json.loads(path.read_bytes()) == facts
        return {"items": []}

    namespace = adapter["_find"].__globals__
    monkeypatch.setitem(namespace, "_run", launch)
    assert asyncio.run(find_tool.invoke(request))["no_match"] is True
    assert len(paths) == 1 and not paths[0].exists()

    facts["workload"] += "x"
    monkeypatch.setitem(namespace, "TemporaryDirectory", lambda: pytest.fail("wrote conditions"))
    error = asyncio.run(find_tool.invoke(request))
    assert error["code"] == "invalid_find_arguments"
    assert str(limit) in error["error"] and "bytes" in error["error"]
    assert len(paths) == 1


@pytest.mark.parametrize("failure,expected", [
    (ValueError("Record decisions require an installed generation"), "installed generation"),
    (subprocess.TimeoutExpired("find", 180), "timed out"),
    (OSError("failure"), "Could not start"),
    (json.JSONDecodeError("failure", "", 0), "Incompatible"),
])
def test_find_keeps_runtime_failures_distinct_and_cleans_up_the_request(
    find_tool, adapter, monkeypatch, failure, expected,
):
    paths = []

    def launch(args):
        path = Path(args[args.index("--conditions") + 1])
        paths.append(path)
        assert json.loads(path.read_bytes()) == {}
        raise failure

    monkeypatch.setitem(adapter["_find"].__globals__, "_run", launch)
    error = asyncio.run(find_tool.invoke({"query": "cache", "purpose": "procedure"}))
    assert set(error) == {"error"} and expected in error["error"]
    assert len(paths) == 1 and not paths[0].exists()


def test_bundled_find_rejects_bad_facts_then_opens_a_discovery_hit(
    adapter, tmp_path, monkeypatch,
):
    package = build_plugin(tmp_path / "workswarm")
    plugin = _io_path(Path(package["plugin"]))
    module = runpy.run_path(str(plugin / "tools/knowledge_tool.py"))
    find = module["InferRSIFindTool"]()
    read = module["InferRSIReadTool"]()
    cache = tmp_path / "cache"
    monkeypatch.setenv("LOCALAPPDATA", str(cache))
    monkeypatch.delenv("INFERRSI_WORKSWARM_OPERATION_MODES", raising=False)
    query = "performance-ceiling-analysis"
    error = asyncio.run(find.invoke({
        "query": query, "purpose": "mechanism", "conditions": {"device": "ascend"},
    }))
    assert "conditions.device" in error["error"]
    assert not cache.exists()
    unavailable = asyncio.run(find.invoke(error["example"]))
    assert set(unavailable) == {"error"}
    assert "require an installed generation" in unavailable["error"]
    assert cache.is_dir()
    found = asyncio.run(find.invoke({"query": query}))
    match = next(item for item in found["matches"] if item["id"] == query)
    assert not found["no_match"]
    delivered = asyncio.run(read.invoke(match["read"]))
    assert delivered["id"] == query and delivered["content"]


@pytest.mark.parametrize("resource", ["SKILL.md", "--session", "-a=b/../SKILL.md", "--resource=x"])
def test_read_replays_resource_continuation(adapter, monkeypatch, resource):
    from inferrsi.apps.workflows.knowledge import read_continuation

    ref, revision = "package:demo", "sha256:" + "a" * 64
    args = SimpleNamespace(id=ref, resource=resource, skill_root=None, store=None, session=None,
                           search_ref=None, installed_library=False)
    read = adapter["_read"]
    calls = []

    def launch(argv):
        calls.append(argv)
        if len(calls) == 1:
            page = {"revision": revision, "next_byte_range": [1000, 2]}
            return {"next_read_args": read_continuation(args, page)}
        return {"content": "end"}

    monkeypatch.setitem(read.__globals__, "_run", launch)
    request = adapter["_pack_read"](["read", ref, "--revision", revision, "--resource", resource])
    first = read(**request)
    assert read(**first["next_read"]) == {"content": "end"}
    assert calls == [
        ["read", f"--revision={revision}", f"--resource={resource}", "--", ref],
        ["read", f"--revision={revision}", "--omit-resources", f"--resource={resource}",
         "--byte-range", "1000", "2", "--", ref],
    ]


@pytest.mark.parametrize("options", [
    ["--resource=-a", "--resource", "other"],
    ["--resource="],
    ["--resource= "],
    ["--resource-other=-a"],
    ["--layer=core"],
    ["--resource=-a", "--byte-range", "0", "0"],
    ["--resource=-" + "x" * 8192],
])
def test_pack_read_rejects_invalid_options(adapter, options):
    revision = "sha256:" + "a" * 64
    with pytest.raises((KeyError, ValueError)):
        adapter["_pack_read"](["read", "package:demo", "--revision", revision, *options])


def test_find_preserves_readable_matches_and_reports_omissions(adapter, monkeypatch):
    find, read_argv = adapter["_find"], adapter["_read_argv"]
    revision = "sha256:" + "a" * 64
    good = ["read", "package:readable", "--revision", revision]
    result = {
        "items": [
            {"id": "unpinned", "kind": "record", "read_args": ["read", "package:unpinned"]},
            {"id": "readable", "kind": "record", "read_args": good},
        ],
        "omissions": [{"id": "filtered", "reason": "filters", "detail": "not public"}],
        "no_match": False,
    }
    monkeypatch.setitem(find.__globals__, "_run", lambda _args: result)
    found = find("inference memory")
    hit, = found["matches"]
    assert hit["id"] == "readable"
    assert read_argv(hit["read"]["target"]) == ["read", f"--revision={revision}", "--",
                                                 "package:readable"]
    assert found["no_match"] is False and "next_step" in found
    assert found["omissions"] == [{"id": "filtered", "reason": "filters"},
                                  {"id": "unpinned", "reason": "no_pinned_read"}]

    result["items"].pop()
    dropped = find("inference memory")
    assert not dropped["matches"] and dropped["no_match"] is True
    assert dropped["omissions"] == found["omissions"]
    assert "next_step" not in dropped

    result.update(items=[], omissions=[], no_match=True)
    assert find("no matching knowledge") == {"matches": [], "no_match": True}


def test_find_explains_record_scope_without_guessing_target_facts(adapter, monkeypatch):
    find = adapter["_find"]
    result = {"items": [], "no_match": True, "knowledge_generation": "sealed"}
    requests = []

    def launch(args):
        if "--purpose" in args:
            facts = json.loads(Path(args[args.index("--conditions") + 1]).read_bytes())
            requests.append((args[args.index("--purpose") + 1], facts))
        else:
            assert "--conditions" not in args
            requests.append(None)
        return result

    monkeypatch.setitem(find.__globals__, "_run", launch)
    assert "purpose" in find("CUDA streams")["scope_hint"]
    mechanism = find("CUDA streams", purpose="mechanism")
    assert "conditions.backend" in mechanism["scope_hint"]
    with pytest.raises(ValueError, match="conditions.*requires.*purpose"):
        find("CUDA streams", conditions={"backend": "cuda"})
    scoped = find("CUDA streams", purpose="mechanism", conditions={"backend": "ascend"})
    assert "scope_hint" not in scoped and scoped["no_match"] is True
    assert requests == [None, ("mechanism", {}), ("mechanism", {"backend": "ascend"})]


@pytest.mark.parametrize("invalid", [
    "package_type", "skills", "tool_file", "tool_class", "missing_read", "duplicate_tool",
    "missing_tool_module", "tool_syntax", "tool_class_missing",
])
def test_release_validator_requires_native_entrypoints(tmp_path, invalid):
    package = PROJECT / "plugins/workswarm/inferrsi"
    metadata = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    tools = metadata["tools"]
    if invalid in {"package_type", "skills"}:
        metadata[invalid] = "invalid"
    elif invalid in {"tool_file", "tool_class"}:
        tools[-1][invalid.removeprefix("tool_")] = "invalid"
    elif invalid == "missing_read":
        tools.pop()
    elif invalid == "duplicate_tool":
        tools[-1] = tools[-2]
    path = tmp_path / "invalid-native.zip"
    knowledge = "tools/knowledge_tool.py"
    source = (package / knowledge).read_text(encoding="utf-8")
    if invalid == "tool_syntax":
        source = "invalid ="
    elif invalid == "tool_class_missing":
        source = source.replace("class InferRSIReadTool(", "class UnregisteredTool(")
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("inferrsi/manifest.json", json.dumps(metadata))
        archive.writestr("inferrsi/runtime/manifest.json", "{}")
        archive.write(package / "tools/runtime_info_tool.py", "inferrsi/tools/runtime_info_tool.py")
        if invalid != "missing_tool_module":
            archive.writestr(f"inferrsi/{knowledge}", source)
    if invalid == "missing_tool_module":
        with pytest.raises(KeyError, match="knowledge_tool"):
            check_plugin(path, "v0.2.0", "workswarm")
    elif invalid in {"tool_syntax", "tool_class_missing"}:
        with pytest.raises(ValueError, match="WorkSwarm tool module"):
            check_plugin(path, "v0.2.0", "workswarm")
    else:
        with pytest.raises(ValueError, match="both skills and three tools"):
            check_plugin(path, "v0.2.0", "workswarm")


def test_native_manifest_and_shared_launcher(tmp_path):
    result = build_plugin(tmp_path / "native package")
    plugin = _io_path(Path(result["plugin"]))
    metadata = json.loads((plugin / "manifest.json").read_text(encoding="utf-8"))
    assert metadata["id"] == plugin.name == "inferrsi"
    assert metadata["package_type"] == "plugin"
    assert metadata["source"] == "local"
    assert metadata["avatar"] == "assets/infermatrix-icon.png"
    assert (plugin / metadata["avatar"]).read_bytes() == (
        PROJECT / "plugins/inferrsi/assets/infermatrix-icon.png"
    ).read_bytes()
    assert metadata["skills"] == [
        {"dir": "./skills/inferrsi", "mode": "all"},
        {"dir": "./skills/inferrsi-feedback", "mode": "all"},
    ]
    assert metadata["default_init_input"] == metadata["quick_inputs"][0]
    assert len(metadata["tags"]) == len(metadata["quick_inputs"]) == 3
    assert "rails" not in metadata
    assert len(metadata["tools"]) == len(NATIVE_TOOLS)
    assert {(tool["file"], tool["class"]) for tool in metadata["tools"]} == NATIVE_TOOLS
    for file, _ in NATIVE_TOOLS:
        assert (plugin / file).read_bytes() == (
            PROJECT / "plugins/workswarm/inferrsi" / file
        ).read_bytes()
    assert (plugin / "skills/inferrsi/scripts/inferrsi.py").read_bytes() == (
        PROJECT / "plugins/_shared/compact_runtime.py"
    ).read_bytes()
    assert (plugin / "runtime/launcher.py").read_bytes() == (
        PROJECT / "plugins/inferrsi/skills/inferrsi/scripts/inferrsi.py"
    ).read_bytes()
    assert (plugin / "README.md").read_bytes() == (
        PROJECT / "docs/guides/plugins/workswarm-plugin.md"
    ).read_bytes()
    with zipfile.ZipFile(result["archive"]) as archive:
        assert {Path(name).parts[0] for name in archive.namelist()} == {"inferrsi"}
        assert "inferrsi/manifest.json" in archive.namelist()
        assert archive.read("inferrsi/assets/infermatrix-icon.png") == (
            PROJECT / "plugins/inferrsi/assets/infermatrix-icon.png"
        ).read_bytes()
        assert "inferrsi/plugin.json" not in archive.namelist()
        assert not any("marketplace" in name for name in archive.namelist())
        # Reproduce the host's long staging prefix without requiring global long-path policy.
        assert max(map(len, archive.namelist())) + 170 < 260
        assert not any(name.startswith("inferrsi/runtime/inferrsi/")
                       for name in archive.namelist())
        for name in archive.namelist():
            assert archive.read(name) == (plugin / name.removeprefix("inferrsi/")).read_bytes()


@pytest.mark.parametrize("drop", ["avatar_field", "avatar_file"])
def test_release_archive_rejects_missing_avatar(tmp_path, drop):
    result = build_plugin(tmp_path / "native package")
    changed = tmp_path / "missing-avatar.zip"
    manifest_name = "inferrsi/manifest.json"
    icon_name = "inferrsi/assets/infermatrix-icon.png"
    with zipfile.ZipFile(result["archive"]) as source, zipfile.ZipFile(changed, "w") as destination:
        metadata = json.loads(source.read(manifest_name))
        if drop == "avatar_field":
            metadata.pop("avatar")
        destination.writestr(manifest_name, json.dumps(metadata))
        for entry in source.infolist():
            if entry.filename == manifest_name:
                continue
            if drop == "avatar_file" and entry.filename == icon_name:
                continue
            destination.writestr(entry, source.read(entry))
    with pytest.raises(ValueError, match="WorkSwarm avatar"):
        check_plugin(changed, "v0.2.0", "workswarm")


def test_identical_inputs_produce_identical_archives(tmp_path):
    first = build_plugin(tmp_path / "first")
    second = build_plugin(tmp_path / "second")
    assert Path(first["archive"]).read_bytes() == Path(second["archive"]).read_bytes()


@pytest.mark.parametrize("existing", ["directory", "archive"])
def test_builder_preserves_existing_output(tmp_path, existing):
    output = tmp_path / "existing"
    sentinel = output / "user.txt" if existing == "directory" else output.with_suffix(".zip")
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.write_bytes(b"keep")
    with pytest.raises(ValueError, match="already exists"):
        build_plugin(output)
    assert sentinel.read_bytes() == b"keep"


@pytest.mark.parametrize("directory", ["src", "plugins", "docs", "tests", "tools"])
def test_builder_rejects_source_directory_output(tmp_path, directory):
    with pytest.raises(ValueError, match="outside the source"):
        build_plugin(tmp_path / directory / "generated", project=tmp_path)


def test_version_stamp_keeps_canonical_inputs_unchanged(tmp_path):
    project = tmp_path / "source"
    for name in ("plugins/workswarm/inferrsi/manifest.json",
                 "plugins/workswarm/inferrsi/assets/infermatrix-icon.png",
                 "docs/guides/plugins/workswarm-plugin.md",
                 "plugins/_shared/compact_runtime.py",
                 "plugins/workswarm/inferrsi/tools/runtime_info_tool.py",
                 "plugins/workswarm/inferrsi/tools/knowledge_tool.py",
                 "plugins/inferrsi/skills/inferrsi/references/optimization-components.md",
                 "plugins/inferrsi/skills/inferrsi/references/agent-trace.md",
                 "plugins/inferrsi/skills/inferrsi-feedback/SKILL.md",
                 *(f"tools/evidence/{file}" for file in FEEDBACK_SCRIPTS),
                 "plugins/inferrsi/skills/inferrsi/scripts/inferrsi.py", "LICENSE"):
        target = project / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT / name, target)
    source = project / "src/inferrsi/__init__.py"
    source.parent.mkdir(parents=True)
    source.write_text('__version__ = "1.2.3"\n', encoding="utf-8")
    template = project / "plugins/workswarm/inferrsi/manifest.json"
    original = template.read_bytes()
    result = build_plugin(tmp_path / "versioned", project=project, release_version="1.2.3")
    with zipfile.ZipFile(result["archive"]) as archive:
        metadata = json.loads(archive.read("inferrsi/manifest.json"))
        manifest = json.loads(archive.read("inferrsi/runtime/manifest.json"))
        assert metadata["version"] == manifest["plugin_version"] == "1.2.3"
        assert manifest["runtime_version"] == "1.2.3"
        with zipfile.ZipFile(io.BytesIO(archive.read("inferrsi/runtime/payload.zip"))) as payload:
            assert payload.read("inferrsi/__init__.py") == source.read_bytes()
    assert template.read_bytes() == original
    output = tmp_path / "wrong-version"
    with pytest.raises(ValueError, match="match the built runtime"):
        build_plugin(output, project=project, release_version="1.2.4")
    assert not output.exists() and not output.with_suffix(".zip").exists()
