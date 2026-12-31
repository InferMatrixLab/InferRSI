"""Ordinary search reads complete msprof device totals through the session CLI."""

import hashlib
import json

import pytest

from inferrsi.apps.cli import main
from inferrsi.harness.manager import read_session_records
from inferrsi.harness.profiler.capture import collect_traces
from inferrsi.harness.profiler.decoders import decode_bytes
from inferrsi.harness.records.artifact_primitives import digest
from tests.apps.test_project_optimization import project as project
from tests.apps.test_project_optimization import start_arguments, submit
from tests.fixtures.campaign_intake import approved_start
from tests.fixtures.diagnosis import diagnosis_args
from tests.fixtures.search_profiler import fake_msprof as fake_msprof


def _event(name, duration, index, *, cat="kernel", size=1):
    return {"ph": "X", "cat": cat, "name": name, "pid": 1, "tid": 2,
            "ts": index * 1000, "dur": duration, "args": {"Input Dims": [[size, 8]]}}


def _cases():
    left = [_event(f"Op{i}", i, i) for i in range(101, 133)] + [_event("MatMul", 100, 0)]
    right = [_event("MatMul", 120.5, 1, size=2)]
    top = [("MatMul", 2, 220.5)] + [(f"Op{i}", 1, i) for i in range(132, 117, -1)]
    yield pytest.param([left + right], top, 17, [1], False, id="joined")
    yield pytest.param([left[1:], right], top, 16, [0, 0], False, id="edge-32")
    yield pytest.param([left, right], top, 17, [1, 0], True, id="split-33")
    yield pytest.param([right, left], top, 17, [0, 1], False, id="swapped")
    crowded = [_event(f"Op{i}", i, i) for i in range(133, 165)] + [_event("MatMul", 100, 0, size=2)]
    winner = [("MatMul", 2, 200)] + [(f"Op{i}", 1, i) for i in range(164, 149, -1)]
    yield pytest.param([left, crowded], winner, 49, [1, 1], False, id="below-both-cuts")

    hosts = [_event("Host", 400, i, cat="operator", size=i) for i in range(1, 33)]
    aliases = [_event(name, 100, i) for i, name in enumerate(("a/b", "b c", "other"))]
    yield pytest.param([hosts + left[-16:-1] + aliases], [("other", 3, 300), *top[1:]],
                       0, [18], False, id="host-pressure")
    ties = [_event(f"Tie{i:02}", 10, i) for i in range(17)]
    selected = [(f"Tie{i:02}", 1, 10) for i in range(16)]
    yield pytest.param([ties[1:], ties[:1]], selected, 1, [0, 0], False, id="tie")
    yield pytest.param([ties[:1], ties[1:]], selected, 1, [0, 0], False, id="tie-swapped")
    for cat in ("kernel", "operator"):
        broken = [_event("X", 1500, 0, cat=cat), _event("Y", 1000, 1, cat=cat)]
        yield pytest.param([right, broken], None, None, None, False, id=f"incomplete-{cat}")
    yield pytest.param([right, None], None, None, None, True, id="malformed")


@pytest.mark.parametrize("parts, expected, omitted, display_cuts, check_final", list(_cases()))
def test_msprof_search_readback(
        project, capsys, fake_msprof, parts, expected, omitted, display_cuts, check_final):
    # Leave the CSV in place to check that JSON wins even when a member is malformed.
    with fake_msprof.open("a", encoding="utf-8") as tool:
        for i, part in enumerate(parts):
            data = json.dumps(part) if part is not None else "["
            tool.write(f"(out/'msprof_{i}.json').write_text({data!r})\n")
    root = project[-1]
    args = start_arguments(project, extra=["--profiling", "auto"])
    assert main(approved_start(args, overrides={"protocol.profiling": "yes"})) == 0
    item = json.loads(capsys.readouterr().out)["profiling"]
    plan, state, _ = read_session_records(root)
    assert state["search_profiles"] == [item] and item["formal_evidence"] is False
    key = item["binding"]
    assert key["before_round"] == 1 and key["source_sha256"] == state["best"]["sha256"]
    assert key["plan_digest"] == digest(plan) and item["capture_id"] == digest(key)
    folder = root / "search-profiles" / item["capture_id"]
    path = folder / "receipt.json"
    original = path.read_bytes()
    assert json.loads(original) == item
    if expected is None:
        assert item["available"] is False and item["reason"] == "operator_timing_unavailable"
        assert "operators" not in item and "omitted_operator_names" not in item
    else:
        raw = collect_traces(folder / "traces", 1 << 20, archive=True, pattern="msprof_*.json")
        assert item["raw_sha256"] == hashlib.sha256(raw).hexdigest()
        assert item["available"] is True and item["decoder"] == "msprof-search-v2"
        assert item["omitted_operator_names"] == omitted
        assert item["operators"] == [
            {"name": name, "calls": calls, "total_us": total} for name, calls, total in expected
        ]
        display = decode_bytes(raw, "msprof-tar-v1")["traces"]
        for cut, trace in zip(display_cuts, display, strict=True):
            assert trace["summary"]["coverage"]["omitted_operator_groups"] == cut
            if cut:
                assert len(trace["summary"]["operators"]) == 32
    for _ in range(2):
        assert main(["session", "profile", "--session", str(root), "--round", "0"]) == 0
        assert json.loads(capsys.readouterr().out)["profiling"] == item
        assert path.read_bytes() == original

    if check_final:
        assert main(diagnosis_args(root, "session")) == 0
        capsys.readouterr()
        code, result = submit(project, capsys, 20)
        assert code == 0 and result["best"]["score"] == 20
        _, before, _ = read_session_records(root)
        assert main(["session", "final", "--directory", str(root), "--reason", "Done"]) == 0
        capsys.readouterr()
        _, after, _ = read_session_records(root)
        assert after["final"]["assessment"]["verdict"] == "PASS"
        assert after["final"]["candidate_sha256"] == before["best"]["sha256"]
        assert after["search_profiles"] == before["search_profiles"]
