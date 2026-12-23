import json
import socket
import subprocess
from hashlib import sha256
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.integrations.mindie import diagnosis as example
from inferrsi.apps.integrations.mindie import navigation, prediction
from inferrsi.apps.integrations.mindie import project as mindie_project
from inferrsi.apps.views.dashboard import dashboard_snapshot
from inferrsi.contracts.json_v1 import decode, encode
from tests.apps.test_mindie_runtime import enabled_navigation as enabled_navigation
from tests.apps.test_mindie_runtime import reader as reader

TARGET = "trial-1"


def output(op="op_0123456789abcdef"):
    return {
        "schema": "mindie.result/1", "outcome": "succeeded", "op_id": op,
        "submission": "not_sent", "is_error": False, "exit_code": 0, "error_code": None,
        "receipt_unconfirmed": False, "degraded": False, "spill": None,
        "payload": {
            "schema": "mindie-sim.predict-step/2", "mode": "step", "phase": "decode",
            "admission_tier": "structural_probe", "span_ms": 45.306954, "span_ns": 45306954,
            "dominant_bottleneck": "hbm_shared", "unconsumed_flags": [], "degraded_warnings": [],
            "digests": {
                "spec_digest": "b422d54b871c60561eb3ecca2540245c736681c44b1a6536a26a9d67ff3d8d0e",
            },
        },
    }


def captured(data=None, *, candidate=TARGET, code=0, argv=None):
    request = prediction.begin(candidate, prediction.VERSION, prediction.REVISION,
                               argv or prediction.COMMAND)
    raw = json.dumps(data or output()).encode() + b"\n"
    binding = prediction.finish(request, code, raw)
    return decode(request)["invocation_id"], binding, raw


def test_two_successful_responses_cannot_be_swapped_before_import(tmp_path):
    first, capture, raw = captured()
    second, other, swapped = captured(output("op_fedcba9876543210"))
    path = tmp_path / "campaign"
    for bad in [(TARGET, first, capture, swapped), (TARGET, second, other, raw),
                (TARGET, first, other, swapped), ("trial-2", first, capture, raw),
                (TARGET, first, capture, raw.rstrip())]:
        with pytest.raises(ValueError):
            example.publish(path, *bad)
        assert not list(tmp_path.iterdir())


def test_dashboard_exposes_a_diagnosis_but_no_gain(tmp_path, monkeypatch, capsys):
    invocation, capture, raw = captured()
    root = tmp_path / "campaign"
    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected subprocess"))
        example.publish(root, TARGET, invocation, capture, raw)
    candidate = decode((root / "candidates" / TARGET / "candidate.json").read_bytes())
    assert "run_id" not in candidate
    ref = candidate["external_record_ref"]
    record_bytes = (root / ref["path"]).read_bytes()
    assert sha256(record_bytes).hexdigest() == ref["sha256"]
    record = decode(record_bytes)
    assert record["candidate_id"] == TARGET and record["metrics"] == []
    assert record["quality"]["verdict"] == "NOT_RUN"
    assert record["performance_verdict"] == "INCONCLUSIVE"
    sources = record["source_refs"]
    assert len(sources) == 2
    for source, expected in zip(sources, [capture, raw]):
        assert (root / source["path"]).read_bytes() == expected
        assert source["sha256"] == sha256(expected).hexdigest()
    html = tmp_path / "dashboard.html"
    assert main(["dashboard", "--input", str(root), "--output", str(html)]) == 0
    capsys.readouterr()
    assert "45.306954" in html.read_text(encoding="utf-8")
    view = dashboard_snapshot(root)["data"]
    row, = view["candidates"]
    assert row["candidate_id"] == TARGET and row["external"]["metrics"] == []
    published = row["external"]["source_refs"]
    assert len(published) == 2 and all(ref["state"] == "present" for ref in published)
    assert row["external"]["quality_verdict"] == "NOT_RUN"
    assert row["external"]["performance_verdict"] == "INCONCLUSIVE"
    assert row["improvement_pct"] is None and view["overview"]["best_improvement_pct"] is None
    assert row["verdict"] == "INCONCLUSIVE"
    event, = record["events"]
    assert event["stage"] == "diagnosis"
    for text in ("decode", "45.306954 ms", "hbm_shared", "structural_probe", "qwen3-32b", "a3"):
        assert text in event["summary"]


@pytest.mark.parametrize("payload, change", [
    (False, {"schema": "mindie.result/2"}),
    (False, {"op_id": ""}),
    (False, {"outcome": "failed"}),
    (False, {"is_error": True}),
    (False, {"error_code": "INVALID_ARGUMENTS"}),
    (False, {"exit_code": 2}),
    (False, {"exit_code": False}),
    (False, {"receipt_unconfirmed": True}),
    (False, {"submission": "sent"}),
    (False, {"degraded": True}),
    (False, {"spill": {"path": "other.json"}}),
    (True, {"schema": "mindie-sim.predict-step/3"}),
    (True, {"phase": "prefill"}),
    (True, {"mode": "full"}),
    (True, {"admission_tier": "other"}),
    (True, {"span_ms": 0}),
    (True, {"span_ms": 45.307}),
    (True, {"span_ns": True}),
    (True, {"dominant_bottleneck": ""}),
    (True, {"unconsumed_flags": ["--tp"]}),
    (True, {"degraded_warnings": ["partial"]}),
    (True, {"digests": {}}),
    pytest.param(True, {"digests": {
        "spec_digest": "adf7d254eaa3a2224333b8c5a5ba087bacc890b1f8efbfc8d308cb42d59a1f7d",
    }}, id="tp2-result-for-tp4-launch"),
])
def test_matching_hash_does_not_make_an_invalid_result_usable(tmp_path, payload, change):
    data = output()
    (data["payload"] if payload else data).update(change)
    with pytest.raises(ValueError):
        example.publish(tmp_path / "new", TARGET, *captured(data))
    assert not list(tmp_path.iterdir())


def test_mismatched_request_and_receipt_even_after_rehashing(tmp_path):
    invocation, capture, raw = captured()
    data = decode(capture)
    request = data["request"]
    for field, value in [
        ("revision", "a" * 40), ("version", "other"),
        ("argv", [*prediction.COMMAND, "--other"]), ("candidate_id", "trial-2"),
    ]:
        original = encode({**request, field: value})
        with pytest.raises(ValueError):
            example.publish(tmp_path / "new", TARGET, invocation,
                            prediction.finish(original, 0, raw), raw)
    for field in ("invocation_id", "request_sha256", "op_id", "stdout_sha256"):
        damaged = encode({**data, "receipt": {**data["receipt"], field: "changed"}})
        with pytest.raises(ValueError):
            example.publish(tmp_path / "new", TARGET, invocation, damaged, raw)
    for name in ("../trial", "/trial", "a\\b", ""):
        with pytest.raises(ValueError):
            example.publish(tmp_path / "new", name, *captured(candidate=name))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("raw", [b"", b"\xff", b'{} {}', b'{"a":0,"a":1}', b'{"a":NaN}', b"[]"])
def test_malformed_stdout_cannot_be_bound(raw):
    request = prediction.begin(TARGET, prediction.VERSION, prediction.REVISION, prediction.COMMAND)
    with pytest.raises(ValueError):
        prediction.finish(request, 0, raw)


def tree(path):
    return {file: file.read_bytes() for file in path.rglob("*") if file.is_file()}


def test_failure_does_not_reuse_a_previous_prediction(tmp_path, monkeypatch):
    previous = tmp_path / "first"
    good = captured()
    example.publish(previous, TARGET, *good)
    before = tree(tmp_path)
    bad = output("op_fedcba9876543210")
    bad.update(outcome="failed", error_code="INVALID_ARGUMENTS", exit_code=2, is_error=True)
    argv = list(prediction.COMMAND)
    argv[argv.index("--tp") + 1] = "0"
    failed = captured(bad, code=2, argv=argv)
    for invalid in (failed, captured(code=2), captured(code=False), (failed[0], good[1], good[2])):
        for root in (previous, tmp_path / "second"):
            with pytest.raises(ValueError):
                example.publish(root, TARGET, *invalid)
    with pytest.raises(OSError):
        example.publish(previous, TARGET, *captured())

    def interrupt(*args):
        raise OSError("publication interrupted")

    monkeypatch.setattr(example, "publish_directory", interrupt)
    with pytest.raises(OSError):
        example.publish(tmp_path / "second", TARGET, *captured())
    assert tree(tmp_path) == before
    assert list(tmp_path.iterdir()) == [previous]


@pytest.mark.parametrize("change", ["capture", "stdout", "record", "candidate"])
def test_dashboard_drops_changed_evidence_or_wrong_candidate(tmp_path, change):
    root = tmp_path / "campaign"
    example.publish(root, TARGET, *captured())
    candidate = root / "candidates" / TARGET / "candidate.json"
    info = decode(candidate.read_bytes())
    record = root / info["external_record_ref"]["path"]
    sources = decode(record.read_bytes())["source_refs"]
    if change == "candidate":
        info["candidate_id"] = "trial-2"
        candidate.write_bytes(encode(info))
        candidate.parent.rename(candidate.parent.with_name("trial-2"))
    else:
        target = record if change == "record" else root / sources[int(change == "stdout")]["path"]
        target.write_bytes(target.read_bytes() + b" ")
    view = dashboard_snapshot(root)["data"]
    row, = view["candidates"]
    assert not row["external"] and row["artifacts"]["external_record"]["state"] == "missing"
    assert row["improvement_pct"] is None and view["overview"]["best_improvement_pct"] is None
    assert "45.306954" not in json.dumps(view)


@pytest.mark.parametrize("enabled,default", [(False, False), (True, False), (True, True)])
def test_prediction_and_knowledge_have_separate_authority(
    enabled_navigation, tmp_path, monkeypatch, capsys, enabled, default,
):
    checkout, _, engine = enabled_navigation
    if not enabled:
        assert main(["mindie", "disable"]) == 0
    if default:
        mindie_project.enable(tmp_path / "adapter.json", "operators",
                              default_find=True, backend="ascend")
    capsys.readouterr()
    real_start = navigation._start
    launches = []

    def only_reader(argv, **kwargs):
        assert str(mindie_project._WORKER) in argv and "sim" not in argv and "predict" not in argv
        launches.append(argv)
        return real_start(argv, **kwargs)

    monkeypatch.setattr(navigation, "_start", only_reader)
    locator = "mindie://operators/units/unit-z@3"

    def knowledge(prefix):
        find = [*prefix, "find", "navigation-native-cards", "--backend", "ascend",
                "--external-source", "mindie-agent", "--json"]
        count = len(launches)
        assert main([*find, "--no-external"]) == 0
        local = json.loads(capsys.readouterr().out)
        assert "external" not in local and len(launches) == count
        assert main([*prefix, "find", "navigation-native-cards", "--json"]) == 0
        ordinary = json.loads(capsys.readouterr().out)
        channels = {e["channel"]: e["state"] for e in ordinary.get("external", [])}
        if default:
            assert channels["mindie-agent"] == "ok" and len(launches) > count
        else:
            assert "mindie-agent" not in channels and len(launches) == count
        assert main(find) == 0
        entry, = json.loads(capsys.readouterr().out)["external"]
        assert entry["state"] == ("ok" if enabled else "not_enabled")
        entry.pop("elapsed_ms", None)
        read = [*prefix, "read", "--locator", locator]
        if enabled:
            assert main(read) == 0 and entry["items"][0]["locator"] == locator
            reply = capsys.readouterr()
            assert json.loads(reply.out)["locator"] == locator
        else:
            with pytest.raises(SystemExit) as error:
                main(read)
            reply = capsys.readouterr()
            assert error.value.code == 2 and "No active MindIE grant" in reply.err
            assert not launches
        return entry, reply.out

    def reject(*args, **kwargs):
        pytest.fail("conversion tried to launch a process, connect or access a grant")

    campaign = tmp_path / "campaign"
    before = knowledge([])
    assert knowledge(["knowledge"]) == before
    assert not campaign.exists()
    protected = [checkout, tmp_path / "home", tmp_path / "knowledge"]
    files = [tree(root) for root in protected], engine.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "Popen", reject)
        patch.setattr(navigation, "_start", reject)
        patch.setattr(socket, "socket", reject)
        for name in ("enable", "disable", "_worker", "_load_grant"):
            patch.setattr(mindie_project, name, reject)
        request, raw, receipt = (str(tmp_path / name) for name in ("request", "raw", "receipt"))
        assert main(["mindie", "request", "--candidate", TARGET, "--output", request]) == 0
        invocation = json.loads(capsys.readouterr().out)["invocation_id"]
        Path(raw).write_bytes(json.dumps(output()).encode())
        common = ["--candidate", TARGET, "--invocation", invocation, "--stdout", raw]
        assert main(["mindie", "bind", *common, "--request", request, "--returncode", "0",
                     "--output", receipt]) == 0
        assert main(["mindie", "import", *common, "--receipt", receipt,
                     "--campaign", str(campaign)]) == 0
        assert main(["mindie", "import", "--sample", "--campaign", str(tmp_path / "sample")]) == 0
        capsys.readouterr()
        with pytest.raises(ValueError):
            example.publish(tmp_path / "invalid", TARGET, *captured(code=2))
    assert ([tree(root) for root in protected], engine.read_bytes()) == files
    published = tree(campaign)
    assert knowledge([]) == knowledge(["knowledge"]) == before
    assert tree(campaign) == published
    assert bool(launches) is enabled
    if enabled:
        assert main(["mindie", "disable"]) == 0
        capsys.readouterr()
        assert dashboard_snapshot(campaign)["data"]["candidates"][0]["external"]["metrics"] == []
        assert tree(campaign) == published
