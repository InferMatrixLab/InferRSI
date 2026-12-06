import hashlib
import json

import pytest

from examples import session_assist
from inferrsi.apps.cli import main
from inferrsi.harness.records.knowledge_capture import read_retained
from tests.apps.test_optimization_session import session as session
from tests.apps.test_optimization_session import task as task
from tests.apps.test_project_optimization import project as project
from tests.apps.test_project_optimization import start
from tests.fixtures.diagnosis import diagnosis_args


def test_direct_client_needs_no_provider():
    assert session_assist.research(None, "Which source?") == {"status": "disabled"}
    assert session_assist.analyze(None, "Why?", "summary") == {"status": "disabled"}


def test_research_returns_a_quote_from_the_scoped_read(session):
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

    result = session_assist.research(session, "Where is CPU quota documented?", provider=provider)
    assert stages == ["query", "select", "advise"]
    cite = result["citation"]
    capture = read_retained(session, cite["receipt"])
    resource = next(r for ctx in capture["contexts"] for r in ctx["resources"]
                    if ctx["ref"] == cite["ref"] and ctx["revision"] == cite["revision"]
                    and r["path"] == cite["resource"])
    raw = resource["content"].encode()
    assert raw[cite["start_byte"]:cite["end_byte"]] == cite["quote"].encode()
    assert capture["diagnosis_binding"]["diagnosis_id"] == result["scope"]["diagnosis_id"]


def test_analysis_is_advisory_and_uses_bytes(session):
    measurement = "观测：copy 8 ms; kernel 2 ms"
    before = (session / "state.json").read_bytes()

    def provider(stage, payload):
        assert stage == "advise" and payload["excerpts"] == [measurement]
        return {"excerpt": 0, "quote": "copy 8 ms", "suggestion": "Check copy overlap."}

    result = session_assist.analyze(session, "What should I test?", measurement, provider=provider)
    cite = result["citation"]
    assert cite["sha256"] == hashlib.sha256(measurement.encode()).hexdigest()
    assert measurement.encode()[cite["start_byte"]:cite["end_byte"]] == b"copy 8 ms"
    assert (session / "state.json").read_bytes() == before


def test_analysis_rejects_invented_quote_and_can_abstain(session):
    def fabricate(stage, payload):
        return {"excerpt": 0, "quote": "GPU saturated", "suggestion": "Edit tiling."}

    with pytest.raises(ValueError, match="not in the delivered"):
        session_assist.analyze(session, "Bottleneck?", "No device trace.", provider=fabricate)
    result = session_assist.analyze(session, "Bottleneck?", "No trace.", provider=lambda *_: None)
    assert result["status"] == "no_evidence"


def test_reject_changed_diagnosis_after_inference(session, capsys):
    def change(*_):
        assert main(diagnosis_args(session, "benchmarks", "session")) == 0
        assert json.loads(capsys.readouterr().out)["diagnosis"]
        return None

    with pytest.raises(ValueError, match="scope changed"):
        session_assist.analyze(session, "What changed?", "One sample.", provider=change)


def test_project_knowledge_off_rejects_before_query(project, capsys):
    start(project, capsys, extra=("--knowledge", "off"))
    with pytest.raises(ValueError, match="disabled by the frozen condition"):
        session_assist.research(project[3], "Search?", provider=lambda *_: pytest.fail("called"))


def test_project_analysis_before_diagnosis(project, capsys):
    from tests.apps.test_project_optimization import approved_start, start_arguments

    assert main(approved_start(start_arguments(project))) == 0
    capsys.readouterr()
    result = session_assist.analyze(project[3], "Which control?", "Latency rose.",
                                    provider=lambda *_: None)
    assert result["scope"]["diagnosis_id"] is None
    assert not json.loads((project[3] / "state.json").read_bytes()).get("diagnoses")


def test_research_refuses_an_unlisted_hit(session):
    def provider(stage, payload):
        return "cgroupv2" if stage == "query" else -1

    with pytest.raises(ValueError, match="Unknown search hit"):
        session_assist.research(session, "Which source?", provider=provider)
