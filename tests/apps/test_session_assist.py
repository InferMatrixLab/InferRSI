import hashlib
import json

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.integrations import session_assist_sol
from inferrsi.harness.manager import consult_session
from inferrsi.harness.records.knowledge_capture import read_retained
from tests.apps.test_optimization_session import session as session
from tests.apps.test_optimization_session import task as task
from tests.apps.test_project_optimization import project as project
from tests.apps.test_project_optimization import start
from tests.fixtures.diagnosis import diagnosis_args


@pytest.fixture
def assist(monkeypatch, capsys):
    def run(session, question, measurement=None, *, provider):
        monkeypatch.setattr(session_assist_sol, "sol", provider)
        role = "knowledge" if measurement is None else "analysis"
        args = ["session", "assist", role, "--session", str(session), "--question", question]
        if measurement is not None:
            args.extend(["--measurement", measurement])
        assert main(args) == 0
        return json.loads(capsys.readouterr().out)
    return run


def test_direct_client_needs_no_provider():
    assert consult_session(None, "Which source?") == {"status": "disabled"}
    assert consult_session(None, "Why?", measurement="summary") == {"status": "disabled"}


def test_research_returns_a_quote_from_the_scoped_read(session, assist):
    stages = []

    def provider(stage, payload):
        stages.append(stage)
        if stage == "query":
            return "cgroupv2"
        if stage == "select":
            assert payload["hits"] and "read_args" not in payload["hits"][0]
            return 0
        excerpt = payload["excerpts"][0].strip()[:40]
        return {"excerpt": 0, "quote": excerpt, "suggestion": "Inspect this source."}

    result = assist(session, "Where is CPU quota documented?", provider=provider)
    assert stages == ["query", "select", "advise"]
    cite = result["citation"]
    capture = read_retained(session, cite["receipt"])
    resource = next(r for ctx in capture["contexts"] for r in ctx["resources"]
                    if ctx["ref"] == cite["ref"] and ctx["revision"] == cite["revision"]
                    and r["path"] == cite["resource"])
    raw = resource["content"].encode()
    assert raw[cite["start_byte"]:cite["end_byte"]] == cite["quote"].encode()
    assert capture["diagnosis_binding"]["diagnosis_id"] == result["scope"]["diagnosis_id"]


def test_analysis_is_advisory_and_uses_bytes(session, assist):
    measurement = "观测：copy 8 ms; kernel 2 ms"
    before = (session / "state.json").read_bytes()

    def provider(stage, payload):
        assert stage == "advise" and payload["excerpts"] == [measurement]
        return {"excerpt": 0, "quote": "copy 8 ms", "suggestion": "Check copy overlap."}

    result = assist(session, "What should I test?", measurement, provider=provider)
    cite = result["citation"]
    assert cite["sha256"] == hashlib.sha256(measurement.encode()).hexdigest()
    assert measurement.encode()[cite["start_byte"]:cite["end_byte"]] == b"copy 8 ms"
    assert (session / "state.json").read_bytes() == before


def test_analysis_rejects_invented_quote_and_can_abstain(session, capsys, assist):
    def fabricate(stage, payload):
        return {"excerpt": 0, "quote": "GPU saturated", "suggestion": "Edit tiling."}

    with pytest.raises(SystemExit) as error:
        assist(session, "Bottleneck?", "No device trace.", provider=fabricate)
    assert error.value.code == 2
    assert "not in the delivered" in capsys.readouterr().err
    result = assist(session, "Bottleneck?", "No trace.", provider=lambda *_: None)
    assert result["status"] == "no_evidence"


def test_reject_changed_diagnosis_after_inference(session, capsys, assist):
    def change(*_):
        assert main(diagnosis_args(session, "benchmarks", "session")) == 0
        assert json.loads(capsys.readouterr().out)["diagnosis"]
        return None

    with pytest.raises(SystemExit) as error:
        assist(session, "What changed?", "One sample.", provider=change)
    assert error.value.code == 2
    assert "scope changed" in capsys.readouterr().err


def test_project_knowledge_off_rejects_before_query(project, capsys, assist):
    start(project, capsys, extra=("--knowledge", "off"))
    with pytest.raises(SystemExit) as error:
        assist(project[3], "Search?", provider=lambda *_: pytest.fail("called"))
    assert error.value.code == 2
    assert "disabled by the frozen condition" in capsys.readouterr().err


def test_project_analysis_before_diagnosis(project, capsys, assist):
    from tests.apps.test_project_optimization import approved_start, start_arguments

    assert main(approved_start(start_arguments(project))) == 0
    capsys.readouterr()
    result = assist(project[3], "Which control?", "Latency rose.", provider=lambda *_: None)
    assert result["scope"]["diagnosis_id"] is None
    assert not json.loads((project[3] / "state.json").read_bytes()).get("diagnoses")


def test_research_refuses_an_unlisted_hit(session, capsys, assist):
    def provider(stage, payload):
        return "cgroupv2" if stage == "query" else -1

    with pytest.raises(SystemExit) as error:
        assist(session, "Which source?", provider=provider)
    assert error.value.code == 2
    assert "Unknown search hit" in capsys.readouterr().err
