import hashlib
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Event, Thread

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.integrations import session_assist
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
        def make_provider(**_):
            return lambda stage, payload, *, deadline: provider(stage, payload)

        monkeypatch.setattr(session_assist, "make_provider", make_provider)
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


@pytest.mark.parametrize("options", [[], ["--limit", "50"]], ids=["default", "explicit"])
def test_knowledge_assistant_uses_find_limit(session, monkeypatch, capsys, options):
    query = "inference"
    assert main(["find", query, "--session", str(session), "--no-external", *options]) == 0
    hits = [hit for hit in json.loads(capsys.readouterr().out)["items"] if hit.get("read_args")]
    assert len(hits) > 5 if options else len(hits) == 5
    stages = []

    def provider(stage, payload, *, deadline):
        stages.append(stage)
        if stage == "query":
            return query
        if stage == "select":
            assert payload["hits"] == [{"title": h["title"][:256],
                                        "summary": (h.get("summary") or "")[:512]} for h in hits]
            return len(hits) - 1
        return {"excerpt": 0, "quote": payload["excerpts"][0][:10], "suggestion": "Read on."}

    monkeypatch.setattr(session_assist, "make_provider", lambda **kwargs: provider)
    assert main(["session", "assist", "knowledge", "--session", str(session),
                 "--question", "Which source?", *options]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["citation"]["revision"] == hits[-1]["revision"]
    assert stages == ["query", "select", "advise"]


def test_invalid_knowledge_limit_rejected_before_model_call(capsys):
    with pytest.raises(SystemExit) as error:
        main(["session", "assist", "knowledge", "--session", ".", "--question", "Why?",
              "--limit", "0"])
    assert error.value.code == 2
    assert "limit must be a positive integer" in capsys.readouterr().err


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
    assert result["measurement"] == {
        "input_bytes": len(measurement.encode()), "sent_bytes": len(measurement.encode()),
        "sent_sha256": hashlib.sha256(measurement.encode()).hexdigest(), "truncated": False,
    }
    cite = result["citation"]
    assert cite["sha256"] == hashlib.sha256(measurement.encode()).hexdigest()
    assert measurement.encode()[cite["start_byte"]:cite["end_byte"]] == b"copy 8 ms"
    assert (session / "state.json").read_bytes() == before


@pytest.mark.parametrize(("prefix", "suffix"), [
    ("a" * 4093 + "测", ""),        # Last code point ends exactly at byte 4096.
    ("a" * 4095, "测量结果"),       # The next code point would straddle the boundary.
    (" " * 4096, "measurement"),    # No usable evidence in the prefix.
])
def test_analysis_reports_bytes_sent_even_without_advice(session, assist, prefix, suffix):
    calls = []

    def abstain(stage, payload):
        calls.append(payload["excerpts"])

    measurement = prefix + suffix
    result = assist(session, "What was measured?", measurement, provider=abstain)
    assert calls == ([[prefix]] if prefix.strip() else [])
    delivered = prefix.encode() if calls else b""
    assert result["status"] == "no_evidence"
    assert result["measurement"] == {
        "input_bytes": len(measurement.encode()), "sent_bytes": len(delivered),
        "sent_sha256": hashlib.sha256(delivered).hexdigest(), "truncated": bool(suffix),
    }


@pytest.mark.parametrize("measurement", ["", "   "])
def test_blank_measurement_skips_model(session, assist, measurement):
    result = assist(session, "Why?", measurement, provider=lambda *_: pytest.fail("called"))
    assert result["status"] == "no_evidence"
    assert result["measurement"] == {
        "input_bytes": len(measurement), "sent_bytes": 0,
        "sent_sha256": hashlib.sha256(b"").hexdigest(), "truncated": bool(measurement),
    }


def test_measurement_byte_limit_still_applies_to_blank_input(session, assist, capsys):
    with pytest.raises(SystemExit) as refused:
        assist(session, "Why?", " " * 65537, provider=lambda *_: pytest.fail("called"))
    assert refused.value.code == 2 and "byte budget" in capsys.readouterr().err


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


def test_knowledge_refuses_a_quote_absent_from_the_pinned_read(session, capsys, assist):
    def fabricate(stage, payload):
        if stage == "query":
            return "cgroupv2"
        if stage == "select":
            return 0
        quote = "A fabricated sentence about this specific device."
        assert payload["excerpts"] and all(quote not in text for text in payload["excerpts"])
        return {"excerpt": 0, "quote": quote, "suggestion": "Inspect the device."}

    with pytest.raises(SystemExit) as error:
        assist(session, "Which source?", provider=fabricate)
    assert error.value.code == 2
    assert "not in the delivered excerpt" in capsys.readouterr().err


def test_knowledge_rechecks_diagnosis_after_advice(session, capsys, assist):
    def change_diagnosis(stage, payload):
        if stage == "query":
            return "cgroupv2"
        if stage == "select":
            return 0
        quote = payload["excerpts"][0].strip()[:40]
        assert main(diagnosis_args(session, "benchmarks", "session")) == 0
        assert json.loads(capsys.readouterr().out)["diagnosis"]
        return {"excerpt": 0, "quote": quote, "suggestion": "Read this source."}

    with pytest.raises(SystemExit) as error:
        assist(session, "Which source?", provider=change_diagnosis)
    assert error.value.code == 2
    assert "scope changed" in capsys.readouterr().err


@pytest.mark.parametrize("role", ["knowledge", "analysis"])
@pytest.mark.parametrize(("options", "model", "effort"), [
    ([], "gpt-6.2-sol", "high"),
    (["--model", "other-codex-model"], "other-codex-model", None),
    (["--model", "other-codex-model", "--effort", "low"], "other-codex-model", "low"),
])
def test_cli_selects_codex_model(session, capsys, monkeypatch, role, options, model, effort):
    actions = iter(["cgroupv2", 0, None] if role == "knowledge" else [None])

    def fake_run(args, *, cwd, deadline, **kwargs):
        assert 0 < deadline - time.monotonic() <= 180
        assert args[args.index("--model") + 1] == model
        settings = [arg for arg in args if arg.startswith("model_reasoning_effort=")]
        expected = [] if effort is None else ["model_reasoning_effort=" + json.dumps(effort)]
        assert settings == expected
        (cwd / "reply.json").write_text(json.dumps({"action": next(actions)}), encoding="utf-8")
        return ""

    monkeypatch.setattr(session_assist, "_run_until", fake_run)
    args = ["session", "assist", role, "--session", str(session), "--question", "Why?", *options]
    if role == "analysis":
        args.extend(["--measurement", "No trace."])
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "no_evidence"
    assert list(actions) == []


@pytest.mark.parametrize("stage", ["query", "select", "advise"])
@pytest.mark.parametrize("invalid_source", ["event", "reply"])
def test_codex_invalid_json_reports_stage(monkeypatch, stage, invalid_source):
    def emit_events(args, *, cwd, **kwargs):
        reply = "{" if invalid_source == "reply" else '{"action": null}'
        (cwd / "reply.json").write_text(reply, encoding="utf-8")
        return "{" if invalid_source == "event" else '{"type": "turn.completed"}'

    monkeypatch.setattr(session_assist, "_run_until", emit_events)
    with pytest.raises(ValueError, match=rf"Invalid JSON.*{stage}.*line 1 column"):
        session_assist.make_provider()(stage, {}, deadline=time.monotonic() + 10)


def test_codex_jsonl_preserves_unicode_line_separator_in_quote(monkeypatch):
    quote = "first sample\u2028second sample"
    advice = {"excerpt": 0, "quote": quote, "suggestion": "Compare the samples."}

    def emit_events(args, *, cwd, **kwargs):
        reply = json.dumps({"action": advice}, ensure_ascii=False)
        (cwd / "reply.json").write_text(reply, encoding="utf-8")
        event = {"item": {"type": "agent_message", "text": reply}}
        return json.dumps(event, ensure_ascii=False) + '\r\n\r\n{"type":"turn.completed"}\n'

    monkeypatch.setattr(session_assist, "_run_until", emit_events)
    provider = session_assist.make_provider()
    assert provider("advise", {"question": "Why?", "excerpts": [quote]},
                    deadline=time.monotonic() + 10) == advice


@pytest.mark.parametrize("role", ["knowledge", "analysis"])
@pytest.mark.parametrize("effort", [None, "low"])
def test_cli_uses_compatible_endpoint_for_every_stage(role, effort, session, capsys):
    calls = []
    actions = iter(["cgroupv2", 0, None] if role == "knowledge" else [None])

    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, self.headers.get("Authorization"), body))
            content = json.dumps({"action": next(actions)})
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": content}}]}).encode())

    with HTTPServer(("127.0.0.1", 0), Endpoint) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            args = ["session", "assist", role, "--session", str(session), "--question", "Why?",
                    "--provider-base-url", f"http://127.0.0.1:{server.server_port}/v1",
                    "--model", "my-deployed-model"]
            if role == "analysis":
                args.extend(["--measurement", "No trace."])
            if effort is not None:
                args.extend(["--effort", effort])
            assert main(args) == 0
        finally:
            server.shutdown()
            thread.join()
    assert json.loads(capsys.readouterr().out)["status"] == "no_evidence"
    assert len(calls) == (3 if role == "knowledge" else 1)
    for path, auth, body in calls:
        assert path == "/v1/chat/completions" and auth is None
        assert body["model"] == "my-deployed-model"
        assert body.get("reasoning_effort") == effort


@pytest.mark.parametrize("role", ["analysis", "knowledge"])
def test_dot_inside_sequential_session(project, monkeypatch, capsys, assist, role):
    from tests.apps.test_project_optimization import approved_start, start_arguments

    root = project[3]
    guard = root.with_name("guard.json")
    guard.write_text('{"max_rounds_without_refresh": 1}')
    args = start_arguments(project, comparison=None,
                           extra=("--reference-guard", str(guard), "--knowledge", "on"))
    assert main(approved_start(args)) == 0
    assert main(["session", "baseline", "--session", str(root)]) == 0
    assert main(diagnosis_args(root, "session")) == 0
    capsys.readouterr()
    monkeypatch.chdir(root)
    measurement = "A sample." if role == "analysis" else None

    def abstain(stage, _):
        return "cgroupv2" if stage == "query" else None

    assert assist(".", "Why?", measurement, provider=abstain)["status"] == "no_evidence"


def test_knowledge_stages_share_the_pre_reserve_deadline(session, capsys, monkeypatch):
    state = json.loads((session / "state.json").read_bytes())
    plan = json.loads((session / "plan.json").read_bytes())
    cutoff = state["deadline"] - plan["final_reserve_seconds"]
    monkeypatch.setattr(time, "time", lambda: cutoff - 1)
    stages = []
    deadlines = []
    actions = iter(["cgroupv2", 0, None])

    def capture(argv, *, stage, cwd, deadline, **kwargs):
        stages.append(stage)
        deadlines.append(deadline)
        (cwd / "reply.json").write_text(json.dumps({"action": next(actions)}))
        return ""

    monkeypatch.setattr(session_assist, "_run_until", capture)
    before = time.monotonic()
    assert main(["session", "assist", "knowledge", "--session", str(session),
                 "--question", "Which control?"]) == 0
    assert stages == ["query", "select", "advise"]
    assert len(set(deadlines)) == 1
    assert before + 1 <= deadlines[0] <= time.monotonic() + 1
    capsys.readouterr()


def test_slow_command_stops_at_deadline(tmp_path):
    with pytest.raises(ValueError, match="advise exceeded its deadline"):
        session_assist._run_until(
            [sys.executable, "-c", "import time; time.sleep(10)"], stage="advise", data="",
            cwd=tmp_path, deadline=time.monotonic() + 0.3,
        )


def test_http_deadline_includes_a_continuously_streaming_body():
    stop = Event()
    started = Event()

    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            started.set()
            for _ in range(120):
                if stop.wait(0.05):
                    break
                try:
                    self.wfile.write(b" ")
                except OSError:
                    break

    with HTTPServer(("127.0.0.1", 0), Endpoint) as server:
        thread = Thread(target=server.handle_request, daemon=True)
        thread.start()
        provider = session_assist.make_provider(
            base_url=f"http://127.0.0.1:{server.server_port}", model="test",
        )
        try:
            with pytest.raises(ValueError, match="advise exceeded its deadline"):
                provider("advise", {"question": "Why?", "excerpts": ["data"]},
                         deadline=time.monotonic() + 2)
            assert started.is_set()
        finally:
            stop.set()
            thread.join(timeout=2)


def test_compatible_endpoint_requires_explicit_model():
    with pytest.raises(ValueError, match="requires --model"):
        session_assist.make_provider(base_url="https://example.org/v1")
