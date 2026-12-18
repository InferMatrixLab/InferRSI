"""Exercise the opt-in v1 wire format. Synthetic contract data, not a hardware result."""

import json
import shutil
from pathlib import Path

import pytest

from tests.apps.test_cli_startup import _dispatch
from tests.fixtures.service_reuse import begin, call, submit
from tests.fixtures.service_reuse import campaign as campaign

SAMPLES = Path(__file__).parents[1] / "fixtures/stream_pool"


def _sample_names(root):
    """Bind only nondeterministic native identities, independently of the collector."""
    state = json.loads((root / "state.json").read_bytes())
    baseline, candidate = state["attempts"]
    execution = candidate["execution"]
    ready = next(s["result"] for s in execution["steps"] if s["id"] == "ready")
    return {
        "10:42": f"{root.stat().st_dev}:{root.stat().st_ino}",
        "a001": candidate["attempt_id"], "base001": baseline["attempt_id"],
        "native-candidate": candidate["revision"], "native-baseline": baseline["revision"],
        "run-a": execution["binding"]["run_id"], "service-a": execution["binding"]["service_id"],
        "diagnosis-a": candidate["diagnosis_id"], "fixture/campaign": str(root),
        "fixture/workspace": ready["loaded_root"], 12345: ready["owner_pid"],
    }


def _instantiate(value, names):
    if isinstance(value, list):
        return [_instantiate(child, names) for child in value]
    if isinstance(value, dict):
        return {k: _instantiate(v, names) for k, v in value.items()}
    if isinstance(value, str) and value.startswith("rounds/"):
        return value.replace("attempt-a001", "attempt-" + names["a001"])
    return names.get(value, value)


def test_v1_examples_match_the_full_cli_projection(campaign, tmp_path):
    begin(campaign)
    submit(campaign, a=90)
    names = _sample_names(campaign["root"])
    request = _instantiate(json.loads((SAMPLES / "v1-request.json").read_bytes()), names)
    expected = _instantiate(json.loads((SAMPLES / "v1-report.json").read_bytes()), names)
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request))
    result = _dispatch(["stream-pool", "collect", "--request", str(path)])
    assert result["code"] == 2 and not result["stderr"]
    actual = json.loads(result["stdout"])
    assert actual == expected
    # Python equality alone conflates true, 1 and 1.0 in nested evidence.
    assert json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)


def test_collect_help_has_no_pool_imports():
    result = _dispatch(["stream-pool", "collect", "--help"])
    assert result["code"] == 0 and "--session" in result["stdout"]
    assert not any("stream_pool" in name for name in result["modules"])


@pytest.mark.parametrize("version", [None, True, 1.0, "1", 2])
def test_unsupported_request_version_is_rejected(tmp_path, version):
    path = tmp_path / "request.json"
    path.write_text(json.dumps({"version": version, "requests": []}))
    result = _dispatch(["stream-pool", "collect", "--request", str(path)])
    assert result["code"] == 2 and "version 1" in result["stderr"]


def test_collect_preserves_native_results_and_resolves_only_bound_attempt(campaign, tmp_path):
    begin(campaign)
    submit(campaign, a=90)
    root = campaign["root"]
    prefix = ["stream-pool", "collect"]
    args = prefix + ["--session", str(root)]
    first = _dispatch(args)
    assert first["code"] == 0 and not first["stderr"]
    assert "inferrsi.apps.integrations.stream_pool.collect" in first["modules"]
    assert "inferrsi.apps.integrations.stream_pool.local" not in first["modules"]
    assert _dispatch(args + ["--session", str(root)])["stdout"] == first["stdout"]
    report = json.loads(first["stdout"])
    assert report["version"] == 1
    (session,) = report["sessions"]
    assert [r["category"] for r in session["records"]] == ["baseline", "round"]
    candidate = session["records"][1]
    request = {
        "root": root.name, "session_id": session["session_id"], "pool_id": "pool",
        "operation_id": "op1", "slot_id": "A", "slot_generation": 1,
        "source_revision": "source-1", "revision": candidate["revision"],
        "protocol_id": session["protocol_id"], "reference_epoch": session["reference_epoch"],
        "attempt_id": candidate["attempt_id"],
        "run_id": candidate["execution"]["binding"]["run_id"],
    }
    path = tmp_path / "requests.json"
    path.write_text(json.dumps({"version": 1, "requests": [request, request]}))
    bound = _dispatch(prefix + ["--request", str(path)])
    assert bound["code"] == 0 and not bound["stderr"]
    (observed,) = json.loads(bound["stdout"])["sessions"]
    assert observed["records"] == [candidate]
    assert observed["binding"] == {k: v for k, v in request.items() if k != "root"}
    path.write_text(json.dumps({"version": 1, "requests": [{}, request]}))
    partial = _dispatch(prefix + ["--request", str(path)])
    assert partial["code"] == 2
    bad, good = json.loads(partial["stdout"])["sessions"]
    assert bad["gaps"][0]["field"] == "root" and good == observed
    missing = tmp_path / "missing"
    partial = _dispatch(args + ["--session", str(missing)])
    assert partial["code"] == 2 and not missing.exists()
    good, bad = json.loads(partial["stdout"])["sessions"]
    assert good == session and bad["status"] == "quarantined"
    assert not bad["records"]

    pending = {**request, "attempt_id": "waiting"}
    second = {**pending, "operation_id": "op2", "attempt_id": "waiting-2"}
    path.write_text(json.dumps({"version": 1, "requests": [pending, second, pending, {}]}))
    result = _dispatch(prefix + ["--request", str(path)])
    assert result["code"] == 2
    a, b, invalid = json.loads(result["stdout"])["sessions"]
    assert a["status"] == b["status"] == "pending"
    assert [r["request_indices"] for r in (a, b, invalid)] == [[0, 2], [1], [3]]


@pytest.mark.parametrize("kind", ["baseline", "final"])
def test_audit_and_bound_reads_report_missing_precheck(campaign, tmp_path, kind):
    begin(campaign)
    submit(campaign, a=90)
    call(campaign, "final", "--reason", "Completed fixture")
    root = campaign["root"]
    state = json.loads((root / "state.json").read_bytes())
    row = next(a for a in state["attempts"] if a["kind"] == kind)
    request = {
        "root": str(root), "session_id": f"{root.stat().st_dev}:{root.stat().st_ino}",
        "pool_id": "pool", "slot_id": "A", "slot_generation": 1, "operation_id": "op",
        "source_revision": "source", "revision": row["revision"], "attempt_id": row["attempt_id"],
        "reference_epoch": row["reference_epoch"], "protocol_id": state["protocol_id"],
        "run_id": row["execution"]["binding"]["run_id"],
    }
    path = tmp_path / "request.json"
    path.write_text(json.dumps({"version": 1, "requests": [request]}), encoding="utf-8")

    def read(flag, value):
        result = _dispatch(["stream-pool", "collect", flag, str(value)])
        assert result["code"] == 0, result["stdout"]
        session, = json.loads(result["stdout"])["sessions"]
        return next(r for r in session["records"] if r["kind"] == kind)

    before = read("--session", root)
    assert before == read("--request", path)
    assert before["assessment"]["verdict"] == "PASS" and not before["current_eligible"]
    source = f"{row['path']}/execution/precheck/result.json"
    (root / source).unlink()
    after = read("--session", root)
    assert after == read("--request", path)
    gap = {"field": "precheck", "reason_kind": "missing", "reason": "missing_receipt",
           "source": source}
    assert after == {**before, "gaps": [*before["gaps"], gap]}


def test_invalid_unicode_cannot_suppress_independent_results(campaign, tmp_path):
    begin(campaign)
    submit(campaign, a=90)
    root = campaign["root"]
    peer = tmp_path / "bad"
    shutil.copytree(root, peer)
    state = json.loads((peer / "state.json").read_bytes())
    row = state["attempts"][-1]
    row["candidate_id"] = "invalid" + chr(0xD800)
    (peer / "state.json").write_text(json.dumps(state))
    (peer / row["path"] / "observation.json").write_text(json.dumps(row))
    result = _dispatch(["stream-pool", "collect", "--session", str(peer), "--session", str(root)])
    assert result["code"] == 2 and not result["stderr"]
    bad, good = json.loads(result["stdout"])["sessions"]
    assert bad["gaps"][0]["reason"] == "invalid_unicode" and bad["request_indices"] == [0]
    assert good["records"][-1]["current_eligible"]


def test_bound_static_rejection_has_no_runtime_id(campaign, tmp_path):
    campaign["start"] += ["--candidate-static-check"]
    begin(campaign)
    source = campaign["repo"] / "engine.py"
    source.write_text(source.read_text() + "\ndef step(seq_len):\n if seq_len == 463: return 0\n")
    call(campaign, "round", "--candidate", campaign["repo"], "--hypothesis", "Static rejection")
    root = campaign["root"]
    state = json.loads((root / "state.json").read_bytes())
    row = state["attempts"][-1]
    assert row["execution"]["status"] == "not_started"
    request = dict(
        root=root.name, pool_id="pool", slot_id="A", slot_generation=1, operation_id="op",
        session_id=f"{root.stat().st_dev}:{root.stat().st_ino}", attempt_id=row["attempt_id"],
        revision=row["revision"], source_revision="source-v1", reference_epoch=0,
        protocol_id=state["protocol_id"],
    )
    path = tmp_path / "requests.json"
    path.write_text(json.dumps({"version": 1, "requests": [request]}))
    result = _dispatch(["stream-pool", "collect", "--request", str(path)])
    assert result["code"] == 0, result["stdout"]
    (attempt,) = json.loads(result["stdout"])["sessions"][0]["records"]
    assert attempt["assessment"]["verdict"] == "FAIL" and not attempt["current_eligible"]
    assert attempt["cleanup"]["service"] == "not_performed"
    assert attempt["revision"] is None
    assert all(g["field"] != "precheck" for g in attempt["gaps"])
    assert "no_evaluated_revision" in {g["reason"] for g in attempt["gaps"]}
