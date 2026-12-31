"""Shared S1 source binding, static evidence and isolated equal-work replay."""

import ast
import json
import subprocess
import sys
import time
from unittest.mock import Mock

import pytest

from inferrsi.harness.evaluator import _l1_timing
from inferrsi.harness.executor import artifact_sandbox
from inferrsi.harness.executor.serving.s1_common import analysis, replay, sources
from inferrsi.harness.records import service_io


def test_cpu_imports_are_independent_of_the_estimators():
    subprocess.run([sys.executable, "-c", """
import sys
from inferrsi.harness.executor.serving.s1_common import sources, analysis, replay
assert not {'torch', 'vllm', 'mindie_agent', 'GenZ'}.intersection(sys.modules)
assert not any(n.endswith(('.gpu_s1', '._mindie')) for n in sys.modules)
"""], check=True)


def test_threshold_branch_and_registration_survive_equal_counts(monkeypatch):
    src = ("LIMIT = 2048\nclass Layer:\n    def run(self, x):\n"
           "        if x.shape[0] >= LIMIT: return x.clone()\n        return x")
    parse = Mock(wraps=ast.parse)
    monkeypatch.setattr(ast, "parse", parse)
    change = analysis.diff(src, src.replace("2048", "3072"))
    assert parse.call_count == 2
    assert change["delta"] == {} and not change["risks"]
    fn = change["symbols"][-1]
    assert fn["symbol"] == "Layer.run"
    assert fn["parent"][0]["when"] == [["GtE", "x.shape[0]", 2048]]
    assert fn["candidate"][0]["when"] == [["GtE", "x.shape[0]", 3072]]
    flip = analysis.diff(src, src.replace(">=", "<"))
    assert flip["delta"] == {} and flip["symbols"][0]["candidate"][0]["when"][0][0] == "Lt"
    binding = analysis.diff("register(f)", "register(g)")["symbols"][0]
    assert binding["symbol"] == "<module>"
    assert [binding[key][0]["args"] for key in ("parent", "candidate")] == [["f"], ["g"]]


def test_operator_callback_analysis_only_follows_explicit_local_bindings():
    source = """
def install(layer):
    def local(x):
        if x.shape[0] < 2048:
            return prepare_shard(x)
    layer._prepare_local_dp_input = local
""" + "\n" * 5000
    target = source.replace("2048", "4096")
    kwargs = dict(callbacks=("_prepare_local_dp_input",), deadline=time.monotonic() + 5)
    assert [s["symbol"] for s in analysis.diff(source, target)["symbols"]] == ["install"]
    _, symbol = analysis.diff(source, target, **kwargs)["symbols"]
    assert symbol["symbol"] == "install._prepare_local_dp_input"
    assert symbol["candidate"][0]["when"] == [["Lt", "x.shape[0]", 4096]]
    rebound = source.replace("    layer.", "    local = other\n    layer.")
    rows = analysis.diff(rebound, rebound.replace("2048", "4096"), **kwargs)["symbols"]
    assert [s["symbol"] for s in rows] == ["install"]


@pytest.mark.parametrize("padding", [0, 5000])
def test_callback_captures_shadowed_values_and_compares_outer_changes(padding):
    body = """
LIMIT = 128
def install(layer):
    LIMIT = 512
    def prepare(hidden_states):
        if hidden_states.shape[0] < LIMIT:
            return prepare_shard(hidden_states)
    layer._prepare_local_dp_input = prepare
""" + "\n" * padding
    options = dict(callbacks=("_prepare_local_dp_input",), deadline=time.monotonic() + 5)
    update = body.replace("512", "2048")
    rows = analysis.diff(body, update, **options)["symbols"]
    symbol, = [s for s in rows if s["symbol"] == "install._prepare_local_dp_input"]
    assert symbol["parent"][0]["when"] == [["Lt", "hidden_states.shape[0]", 512]]
    assert symbol["candidate"][0]["when"] == [["Lt", "hidden_states.shape[0]", 2048]]
    for changed in (update.replace("LIMIT = 2048", "if enabled: LIMIT = 2048"),
                    update + "    if enabled: LIMIT = read_limit()\n",
                    update.replace("install(layer)", "install(layer, LIMIT)")
                    .replace("    LIMIT = 2048\n", "")):
        cb = analysis.diff("", changed, **options)["symbols"][-1]
        assert cb["candidate"][0]["when"][0][-1] == "?"


def test_call_arguments_track_signature_changes_without_callback_indexing():
    before = "def forward(x, /, y, *, flag): return old(x, flag=flag)"
    after = "def forward(y, /, x, *, flag): return new(x, flag=flag)"
    symbol, = analysis.diff(before, after)["symbols"]
    assert all(symbol[side][0]["argument_rebound"] for side in ("parent", "candidate"))
    renamed = before.replace("y,", "other,").replace("old(", "new(")
    assert "argument_rebound" not in analysis.diff(before, renamed)["symbols"][0]["candidate"][0]


@pytest.mark.parametrize("padding", [0, 5000])
def test_default_changes_follow_aliases_and_stay_private(padding):
    before = ("CHUNKS = 1\ndef forward(x, *, chunks=CHUNKS, label='private_a'):\n"
              "    size = chunks\n    return old(x, size, label)")
    after = before.replace("CHUNKS = 1", "CHUNKS = 2").replace("old(", "new(")
    for target in (after, before.replace("private_a", "private_b").replace("old(", "new(")):
        result = analysis.diff(before, target + "\n" * padding, deadline=time.monotonic() + 5)
        row = result["symbols"][-1]
        assert all(row[side][0]["argument_rebound"] for side in ("parent", "candidate"))
        assert "private_" not in json.dumps(result)


@pytest.mark.parametrize(("decorator", "receiver"), [
    ("", "self, "), ("@staticmethod", ""), ("@classmethod", "cls, "),
])
def test_omitted_method_defaults_are_compared_without_exposing_literals(decorator, receiver):
    src = f"""
LABEL = 'private_a'
class Layer:
    {decorator}
    def old({receiver}x, label=LABEL): return x
    {decorator}
    def new({receiver}x, label='private_b'): return x
    def forward(self, x): return self.old(x)
""" + "\n" * 5000
    result = analysis.diff(src, src.replace("self.old", "self.new"), deadline=time.monotonic() + 5)
    row, = result["symbols"]
    assert row["parent"][0]["default_group"] != row["candidate"][0]["default_group"]
    assert "private_" not in json.dumps(result)


def test_caller_parameters_shadow_module_helpers():
    src = ("def old(x, chunks=1): return x\ndef new(x, chunks=2): return x\n"
           "def forward(x, old, new): return old(x)")
    row, = analysis.diff(src, src.replace("return old", "return new"))["symbols"]
    assert all("default_group" not in row[side][0] for side in ("parent", "candidate"))


def test_nested_binding_sites_ignore_blank_lines():
    source = """
def forward(x):
    if enabled:
        def keep(v): return v
    else:
        def keep(v): return quant(v)
    return keep(x)
"""
    assert not analysis.diff(source, "\n" + source, retained_ops=("quant",))["symbols"]


def test_callback_origins_stay_private_and_keep_method_names():
    source = "def forward(x, quant): return "
    result = analysis.diff(source + "quant(x)", source + "x.new_empty(x)", retained_ops=("quant",))
    row, = result["symbols"]
    assert row["parent"][0]["call"] == "?"
    assert row["candidate"][0]["call"] == "x.new_empty"
    assert all(not key.startswith("_") for side in ("parent", "candidate")
               for call in row[side] for key in call)


def test_class_and_installed_callback_defaults_use_their_definition_scope():
    src = """
WIDTH = 99
class Layer:
    WIDTH = 1
    def forward(self, x, chunks=WIDTH): return old(x, chunks)
    WIDTH = 99
def install(layer):
    WIDTH = 1
    def prepare(x, chunks=WIDTH * 2): return old(x, chunks)
    WIDTH = 99
    layer._prepare_local_dp_input = prepare
"""
    target = src.replace("WIDTH = 1", "WIDTH = 2").replace("old(", "new(")
    result = analysis.diff(src, target, callbacks=("_prepare_local_dp_input",))
    changed = {row["symbol"] for row in result["symbols"]
               if any(c.get("argument_rebound") for c in row["candidate"])}
    assert changed == {"Layer.forward", "install._prepare_local_dp_input"}


def test_expanded_helper_calls_respect_the_operation_limit():
    src = ("def keep(x):\n" + "    other(x)\n" * 513 +
           "    quant(x)\ndef forward(x):\n    keep(x)\n    return ")
    for call in ("quant", "other"):
        result = analysis.diff(src + "x", src + call + "(x)", deadline=time.monotonic() + 5,
                               retained_ops=("quant",))
        assert result["truncated"] is (call == "quant")


def test_returned_predicate_and_short_circuit():
    text = ("ROWS = 2048\ndef supported(x):\n    return 0 < x.shape[0] <= ROWS\n"
            "def run(x):\n    return ok or fallback(x)")
    facts = analysis.diff(text, text.replace("2048", "3072").replace("ok", "ready"))
    run, supported = facts["symbols"][-2:]
    assert run["candidate"][-1]["when"] == [["Not", ["Or", "ready"]]]
    assert supported["candidate"][0]["predicate"] == [
        "And", ["Lt", 0, "x.shape[0]"], ["LtE", "x.shape[0]", 3072],
    ]


def test_later_match_edits_do_not_change_earlier_calls_or_expose_literals():
    source = """
def forward(x):
    match x:
        case 0: x.cpu()
        case 'first': opaque(x)
        case _: fallback(x)
"""
    change = analysis.diff(source, source.replace("first", "second"))
    assert not change["delta"] and not change["risks"]
    for side in ("parent", "candidate"):
        assert [c["call"] for c in change["symbols"][0][side]] == ["opaque", "fallback"]
    assert all(value not in json.dumps(change) for value in ("first", "second"))


def test_keyword_names_are_values_in_private_receipts(tmp_path):
    result = analysis.diff("", "f(digest=x, tag='hidden', **options)")
    path = tmp_path / "s1.json"
    path.write_text(json.dumps(result))
    call, = service_io.read(path)["symbols"][0]["candidate"]
    assert call["kwargs"] == [["digest", "x"], ["tag", "?"], ["**", "options"]]


@pytest.mark.parametrize("text", [
    "def f(x):\n    if mode == 'first': return opaque(x)",
    "def f(x):\n    mode = 'first'\n    return opaque(x, mode)",
    "def f(x):\n    mode = 'first'\n    alias = mode\n    return opaque(x, alias)",
    "def f(x):\n    if flag: mode = 'first'\n    else: mode = 'b'\n    return opaque(x, mode)",
    "def f(x):\n    if flag:\n        mode = 'first'\n        alias = mode\n"
    "        return opaque(x, alias)",
    "MODE = 'first'\ndef f(x): return opaque(x, MODE)",
    "def f(x): return opaque(x, mode='first')",
])
def test_matching_keeps_private_syntax_out_of_the_receipt(text):
    change = analysis.diff(text, text.replace("first", "second"), deadline=time.monotonic() + 2)
    assert change["symbols"][-1]["symbol"] == "f"
    assert change["symbols"][-1]["candidate"][0]["call"] == "opaque"
    assert all(value not in json.dumps(change) for value in ("first", "second"))


def test_early_exit_alias_decorator_and_bounded_worker():
    before = ("from ops import f as op\n@first\ndef forward(x, ok):\n"
              "    if not ok: return x\n    return op(x)")
    after = before.replace("import f", "import g").replace("first", "second")
    local = analysis.diff(before, after)
    prior, latest = (local["symbols"][-1][side] for side in ("parent", "candidate"))
    assert [c["call"] for c in prior] == ["first", "ops.f"]
    assert [c["call"] for c in latest] == ["second", "ops.g"]
    assert latest[-1]["when"] == [["Not", ["Not", "ok"]]]
    large = after + "\n" * 4096
    assert analysis.diff(before, large, deadline=time.monotonic() + 4) == local
    with pytest.raises(TimeoutError):
        analysis.diff(before, large, deadline=time.monotonic())
    many = analysis.diff("", "def f(x):\n" + "    do_work(x)\n" * 1000,
                         deadline=time.monotonic() + 4)
    assert many["truncated"] and len(json.dumps(many)) < 65536


def _receipts(root):
    pending = dict(attempt_id="now", kind="round", path="round", reference_epoch=2,
                   stage_id="train", protocol_id="svc", conditions={"tp": 2},
                   pre_check=dict(snapshot_id="current", baseline_id="first"))
    pending["parent"] = dict(pending, attempt_id="kept", kind="candidate", path="kept",
                             pre_check=dict(snapshot_id="old"))
    admission = dict(attempt_id="now", snapshot_id="current")
    handoff = dict(admission, baseline_id="first", route=dict(file_buckets={"new.py": ["R3"]}))
    (root / ".private").mkdir()
    _l1_timing.evidence_path(root, "now", "l0").write_text(json.dumps({"handoff": handoff}))
    return {"candidate_name": "candidate"}, pending, admission


def test_compare_union_and_symmetric_scan(tmp_path):
    plan, pending, admission = _receipts(tmp_path)
    old = dict(attempt_id="kept", snapshot_id="old", baseline_id="first",
               route=dict(file_buckets=dict.fromkeys(["back.py", "same.py", "removed.py"], ["R3"])))
    for source in (None, old):
        if source is not None:
            _l1_timing.evidence_path(tmp_path, "kept", "l0").write_text(
                json.dumps({"handoff": source}))
        pair = sources.compare(tmp_path, plan, pending, admission)
        assert pair.scan == (source is None)
        pair.parent.mkdir(exist_ok=True)
        pair.candidate.mkdir(exist_ok=True, parents=True)
        for directory in (pair.parent, pair.candidate):
            (directory / "same.py").write_text("inherited")
        (pair.parent / "back.py").write_text("kept")
        (pair.candidate / "back.py").write_text("original")
        (pair.parent / "removed.py").write_text("deleted")
        (pair.candidate / "new.py").write_text("new")
        end = time.monotonic() + 2
        paths = sources.scan(pair.parent, pair.candidate, end) if pair.scan else pair.files
        assert list(sources.changes(pair.parent, pair.candidate, paths, end)) == [
            ("back.py", "kept", "original"), ("new.py", None, "new"),
            ("removed.py", "deleted", None),
        ]


@pytest.mark.parametrize("key", ["attempt_id", "snapshot_id", "baseline_id", "reference_epoch",
                                 "conditions", "stage_id", "protocol_id"])
def test_wrong_scope_does_not_fall_back_to_baseline(tmp_path, key):
    plan, pending, admission = _receipts(tmp_path)
    if key in admission:
        admission[key] = "other"
    elif key == "baseline_id":
        old = dict(attempt_id="kept", snapshot_id="old", baseline_id="other")
        _l1_timing.evidence_path(tmp_path, "kept", "l0").write_text(json.dumps({"handoff": old}))
    else:
        pending["parent"][key] = "other"
    with pytest.raises(sources.Mismatch):
        sources.compare(tmp_path, plan, pending, admission)


def test_missing_snapshot_unsafe_paths_and_deadline(tmp_path):
    end = time.monotonic() + 2
    (tmp_path / "a.py").write_text("value = 1")
    with pytest.raises(OSError):
        sources.pair(tmp_path / "absent", tmp_path, "a.py", end)
    with pytest.raises(TimeoutError):
        sources.scan(tmp_path, tmp_path, time.monotonic())
    with pytest.raises(ValueError):
        sources.pair(tmp_path, tmp_path, "../a.py", end)
    (tmp_path / "alias.py").symlink_to("a.py")
    with pytest.raises(ValueError):
        sources.pair(tmp_path, tmp_path, "alias.py", end)


def test_wrong_parent_admission_rejects_its_manifest(tmp_path):
    plan, pending, admission = _receipts(tmp_path)
    old = dict(attempt_id="kept", snapshot_id="old", baseline_id="first")
    _l1_timing.evidence_path(tmp_path, "kept", "l0").write_text(json.dumps({"handoff": old}))
    _l1_timing.evidence_path(tmp_path, "kept", "admission").write_text(
        json.dumps(dict(attempt_id="kept", snapshot_id="elsewhere")))
    with pytest.raises(sources.Mismatch, match="admission_mismatch"):
        sources.compare(tmp_path, plan, pending, admission)


def test_no_implicit_reset_to_an_earlier_epoch(tmp_path):
    plan, pending, admission = _receipts(tmp_path)
    del pending["parent"]["reference_epoch"]
    with pytest.raises(sources.Mismatch, match="parent_scope_changed"):
        sources.compare(tmp_path, plan, pending, admission)


@pytest.fixture
def workload(tmp_path):
    spec = dict(phase="prefill", prefix=8, entry="run.py", parent_batches=[[0], [1]],
                requests=[{"length": 32}, {"length": 64, "arrival_ms": 1}])
    table = [dict(phase="prefill", prefix=8, lengths=x, ms=y)
             for x, y in (([32], 2), ([64], 3), ([32, 64], 3))]
    (tmp_path / "run.py").write_text("def evaluate(*args): return [[0, 1]]")
    return spec, table


def test_both_sides_run_isolated_with_the_same_deadline(tmp_path, workload, monkeypatch):
    end = time.monotonic() + 4
    parent = tmp_path / "parent"
    parent.mkdir()
    calls = []
    real = artifact_sandbox.replay

    def capture(source, args, **options):
        calls.append((args, options["deadline"]))
        return real(source, args, **options)

    monkeypatch.setattr(artifact_sandbox, "replay", capture)
    (tmp_path / "run.py").write_text("import builtins\nbuiltins.used=True\n"
                                     "def evaluate(*args): return [[0, 1]]")
    (parent / "run.py").write_text("import builtins\nassert not hasattr(builtins,'used')\n"
                                    "def evaluate(*args): return [[0], [1]]")
    try:
        result = replay.window(*workload, tmp_path, parent=parent, deadline=end)
    except replay.WindowError as exc:
        if exc.reason == "cpu_isolation_unavailable":
            pytest.skip("bubblewrap unavailable")
        raise
    assert result.candidate_ms == 4 and result.parent_ms == 5
    assert result.candidate_events == [(4, 3, [0, 1])]
    assert calls[0] == calls[1] and calls[0][1] == end


@pytest.mark.parametrize("output, reason", [
    ([[0], [0]], "invalid_decisions"), ([[1]], "invalid_decisions"),
    ([[1, 0]], "uncovered_window"), (None, "missing_decisions"),
])
def test_failed_parent_does_not_yield_a_delta(tmp_path, workload, monkeypatch, output, reason):
    monkeypatch.setattr(artifact_sandbox, "replay", Mock(side_effect=[[[[0, 1]]], [output]]))
    with pytest.raises(replay.WindowError) as exc:
        replay.window(*workload, tmp_path, parent=tmp_path, deadline=time.monotonic() + 1)
    assert (exc.value.side, exc.value.reason) == ("parent", reason)


def test_sandbox_unavailable_never_executes_on_host(tmp_path, workload, monkeypatch):
    start = Mock(side_effect=artifact_sandbox.SandboxUnavailable)
    monkeypatch.setattr(artifact_sandbox, "sandbox_command", start)
    with pytest.raises(replay.WindowError) as exc:
        replay.window(*workload, tmp_path, deadline=time.monotonic() + 1)
    assert exc.value.reason == "cpu_isolation_unavailable"
    start.assert_called_once()


@pytest.mark.parametrize("when", ["before", "probe", "parent"])
def test_window_deadline_identifies_the_expired_side(tmp_path, workload, monkeypatch, when):
    clock = Mock(return_value=0 if when != "before" else 10)
    monkeypatch.setattr(replay, "monotonic", clock)
    monkeypatch.setattr(artifact_sandbox, "time", Mock(monotonic=clock))

    def invoke(work, arguments=None, *, probe=False, **kwargs):
        assert when != "before" and clock() < 10
        if probe:
            if when == "probe":
                clock.return_value = 10
                return None
            return {"ready": True}
        clock.return_value = 10
        return [[0, 1]]

    monkeypatch.setattr(artifact_sandbox, "_invoke", invoke)
    with pytest.raises(replay.WindowError) as exc:
        replay.window(*workload, tmp_path, parent=tmp_path, deadline=10)
    assert exc.value.reason == "deadline"
    assert exc.value.side == ("parent" if when == "parent" else "candidate")


@pytest.mark.parametrize("body, reason", [
    ("raise ValueError", "execution_failed"),
    ("return 'x' * 70000", "response_too_large"),
    ("print('invalid'); return []", "invalid_output"),
    ("import time; time.sleep(5)", "deadline"),
])
def test_diagnose_worker_failure(tmp_path, workload, body, reason):
    source = ("def evaluate(*args): " + body).encode()
    (tmp_path / "run.py").write_bytes(source)
    deadline = time.monotonic() + (1 if reason == "deadline" else 4)
    with pytest.raises(replay.WindowError) as exc:
        replay.window(*workload, tmp_path, deadline=deadline)
    if exc.value.reason == "cpu_isolation_unavailable":
        pytest.skip("bubblewrap unavailable")
    assert (exc.value.side, exc.value.reason) == ("candidate", reason)
    if reason != "deadline":
        assert artifact_sandbox.replay(source, [[]]) == [None]
