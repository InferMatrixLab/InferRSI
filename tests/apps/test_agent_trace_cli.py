"""Managed tracing is optional and independent of the experiment lifecycle."""

import errno
import json
import multiprocessing
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from inferrsi.apps import cli
from inferrsi.harness.records import agent_trace
from inferrsi.harness.records.artifact_primitives import file_lock


@pytest.fixture
def session(tmp_path):
    (tmp_path / "state.json").write_text('{"pending":{"kind":"round"}}', encoding="utf-8")
    return tmp_path


def _decision(root, work_id="edit"):
    return agent_trace.record_event(
        root, "decision", work_id=work_id, action="delegate", task="candidate", reason="isolated",
    )


def test_cli_records_while_pending_and_report_is_read_only(session, capsys):
    state = (session / "state.json").read_bytes()
    args = ["--session", str(session), "--work-id", "draft"]
    with file_lock(session / ".session.lock"):
        for action, flags in (
            ("decision", ["--task", "analysis", "--action", "delegate", "--reason", "independent"]),
            ("span-start", ["--span-id", "s1", "--actor", "subagent"]),
            ("span-end", ["--span-id", "s1", "--status", "ok"]),
            ("artifact", ["--artifact-id", "a1", "--outcome", "accepted", "--reason", "useful"]),
        ):
            assert cli.main(["trace", action, *args, *flags]) == 0
            assert json.loads(capsys.readouterr().out).keys() == {"event_id", "time"}
        events, invalid = agent_trace.read_events(session)
        assert not invalid and len(events) == 4
        assert cli.main(["trace", "report", "--session", str(session)]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["artifacts"][0]["outcome"] == "accepted"
        assert report["spans"][0]["kind"] == "work"
        assert report["spans"][0]["work_id"] == "draft"
        assert agent_trace.read_events(session) == (events, 0)
    assert (session / "state.json").read_bytes() == state


@pytest.mark.parametrize("prefix", [
    pytest.param([], id="short"),
    pytest.param(["knowledge"], id="namespaced"),
    pytest.param(["plugin", "invoke", "session_bound"], id="plugin"),
])
def test_opt_in_only_and_observed_errors_exclude_raw_input(session, monkeypatch, capsys, prefix):
    argv = ["session", "round", "--session", str(session), "--candidate", "private-path",
            "--hypothesis", "private-hypothesis"]
    monkeypatch.setattr(cli, "_session_command", lambda args: 0)
    assert cli.main(argv) == 0
    assert not (session / agent_trace.FILENAME).exists()
    (session / agent_trace.FILENAME).mkdir()
    assert cli.main(argv) == 0
    assert not list((session / agent_trace.FILENAME).iterdir())
    (session / agent_trace.FILENAME).rmdir()
    _decision(session)
    monkeypatch.setenv("INFERRSI_TRACE_WORK_ID", "edit")
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    for command in ("status", "wait"):
        assert cli.main(["session", command, "--session", str(session)]) == 0
    assert len(agent_trace.read_events(session)[0]) == 1
    assert cli.main(argv) == 0

    def fail(args):
        raise ValueError("private-error")

    monkeypatch.setattr(cli, "_session_find", fail)
    with pytest.raises(SystemExit) as error:
        cli.main([*prefix, "find", "private-query", "--session", str(session)])
    assert error.value.code == 2
    capsys.readouterr()
    monkeypatch.setenv("INFERRSI_TRACE_WORK_ID", "private@example.org")
    monkeypatch.setattr(cli, "_session_read", lambda args: {"text": "private-response"})
    assert cli.main([*prefix, "read", "private-document", "--session", str(session),
                     "--revision", "private-revision", "--search-ref", "private-ref"]) == 0
    events, invalid = agent_trace.read_events(session)
    assert not invalid and len(events) == 7
    starts = {e["command"]: e for e in events if e["type"] == "cli_start"}
    ends = {e["command"]: e for e in events if e["type"] == "cli_end"}
    assert set(starts) == set(ends) == {"session round", "find", "read"}
    assert ends["find"]["status"] == "error" and ends["find"]["exit_code"] == 2
    assert ends["session round"]["status"] == ends["read"]["status"] == "ok"
    for command, start in starts.items():
        assert start["call_id"] == ends[command]["call_id"]
        assert start.get("work_id") == (None if command == "read" else "edit")
    text = (session / agent_trace.FILENAME).read_text(encoding="utf-8")
    assert "private" not in text and session.name not in text


def test_plugin_discovery_and_rejected_modes_do_not_start_calls(session, monkeypatch, capsys):
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    scope = ["--session", str(session)]
    assert cli.main(["plugin", "capabilities", "--operation-modes", "--json", *scope]) == 0
    capsys.readouterr()
    for mode in (["standalone_local"], ["--expect-runtime", "stale", "0" * 64, "session_bound"]):
        with pytest.raises(SystemExit) as error:
            cli.main(["plugin", "invoke", *mode, "find", "private-query", *scope])
        assert error.value.code == 2
    assert not (session / agent_trace.FILENAME).exists()


@pytest.mark.parametrize("failed_event", ["cli_start", "cli_end"])
def test_trace_failure_does_not_retry_or_mask_a_command(session, monkeypatch, failed_event):
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    _decision(session)
    record = agent_trace.record_event
    executed = []

    def write(root, event_type, **fields):
        if event_type == failed_event:
            raise OSError("unavailable")
        return record(root, event_type, **fields)

    monkeypatch.setattr(agent_trace, "record_event", write)
    monkeypatch.setattr(cli, "_session_command", lambda args: executed.append(args.command) or 2)
    assert cli.main(["benchmarks", "session", "final", "--session", str(session)]) == 2
    assert executed == ["benchmarks"]
    events, _ = agent_trace.read_events(session)
    if failed_event == "cli_end":
        assert events[-1]["command"] == "benchmarks session final"
        assert events[-1]["type"] == "cli_start"
    else:
        assert len(events) == 1


@pytest.mark.parametrize("flag", [None, "", "0", "true", "yes", "2"])
def test_previous_trace_and_work_id_cannot_opt_in_a_new_command(session, monkeypatch, flag):
    monkeypatch.delenv("INFERRSI_AGENT_GUIDANCE", raising=False)
    if flag is not None:
        monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", flag)
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    monkeypatch.setenv("INFERRSI_TRACE_WORK_ID", "previous")
    _decision(session)
    path = session / agent_trace.FILENAME
    before = path.read_bytes()
    calls = []
    monkeypatch.setattr(cli, "_session_command", lambda args: calls.append(args.command) or 0)
    assert cli.main(["session", "final", "--session", str(session)]) == 0
    agent_trace.observe_stage(session, "a" * 32, "measuring")
    agent_trace.observe_guidance(session, "status", {"schema_version": 1, "sources": ["plan"]})
    assert calls == ["session"]
    assert path.read_bytes() == before


def _paused_writer(session, limit, checked, resume):
    write = agent_trace.os.write

    def pause(fd, data):
        checked.set()
        assert resume.wait(20)
        return write(fd, data)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(agent_trace, "_LIMIT", limit)
        patch.setattr(agent_trace.os, "write", pause)
        _decision(session, "worker")


def test_processes_cannot_overrun_last_trace_slot(session, monkeypatch):
    first = _decision(session)
    path = session / agent_trace.FILENAME
    prefix = path.read_bytes()
    limit = 2 * len(prefix) + 32
    monkeypatch.setattr(agent_trace, "_LIMIT", limit)
    ctx = multiprocessing.get_context("spawn")
    checked, resume = ctx.Event(), ctx.Event()
    worker = ctx.Process(target=_paused_writer, args=(session, limit, checked, resume))
    worker.start()
    try:
        assert checked.wait(20)
        assert agent_trace.read_events(session) == ([first], 0)
        with pytest.raises(ValueError, match="busy") as busy:
            _decision(session, "client")
        if os.name == "nt":
            assert busy.value.__cause__.__cause__.errno == errno.EACCES
        monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
        monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
        agent_trace.observe_stage(session, "a" * 32, "measuring")
    finally:
        resume.set()
        worker.join(20)
    assert worker.exitcode == 0
    assert path.stat().st_size <= limit
    with pytest.raises(ValueError, match="size limit"):
        _decision(session, "client")
    assert path.read_bytes().startswith(prefix)
    events, invalid = agent_trace.read_events(session)
    assert not invalid and len(events) == 2 and first in events
    assert {event["work_id"] for event in events} == {"edit", "worker"}


def test_trace_writer_rejects_linked_files(session):
    target = session / "other"
    target.touch()
    (session / agent_trace.FILENAME).hardlink_to(target)
    with pytest.raises(ValueError, match="Unsafe"):
        _decision(session)
    assert not target.read_bytes()


def test_parallel_writers_and_untrusted_files(session):
    with ThreadPoolExecutor(max_workers=4) as pool:
        written = list(pool.map(lambda i: _decision(session, f"w{i}"), range(16)))
    path = session / agent_trace.FILENAME
    with path.open("ab") as stream:
        stream.write(b"x" * 4097 + b"\n")
        stream.write(json.dumps({**written[0], "prompt": "private"}).encode() + b"\n")
        stream.write(b"{")
    events, invalid = agent_trace.read_events(session)
    assert invalid == 3 and len(events) == 16
    assert {e["event_id"] for e in events} == {e["event_id"] for e in written}


@pytest.mark.parametrize("bad", ["a/path", "secret-code", "x" * 49, "a\nb", "user@example.org"])
def test_invalid_codes_rejected_before_opt_in(session, bad):
    with pytest.raises(ValueError, match="Invalid trace fields"):
        _decision(session, bad)
    assert not (session / agent_trace.FILENAME).exists()


def test_does_not_create_a_session_or_mix_record_modes(tmp_path):
    with pytest.raises(ValueError, match="managed session"):
        _decision(tmp_path)
    with pytest.raises(SystemExit):
        cli.main(["trace", "--record-ref", "unused", "report", "--session", str(tmp_path)])
    assert not list(tmp_path.iterdir())


def test_no_redirected_trace(session):
    target = session / "other"
    target.mkdir()
    try:
        (session / agent_trace.FILENAME).symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks unavailable")
    with pytest.raises(ValueError):
        _decision(session)
    assert not list(target.iterdir())
    assert agent_trace.read_events(session) == ([], 1)


def _offer(session, start, outcomes):
    start.wait(20)
    outcomes.put(agent_trace.observe_guidance(
        session, "read", {"schema_version": 1, "sources": ["receipt"]},
        once_key=("read", "same-input"),
    ))


def test_a_single_advisory_event_wins_across_processes(session, monkeypatch):
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    ctx = multiprocessing.get_context("spawn")
    start, outcomes = ctx.Event(), ctx.Queue()
    workers = [ctx.Process(target=_offer, args=(session, start, outcomes)) for _ in range(3)]
    before = (session / "state.json").read_bytes()
    with file_lock(session / ".session.lock"):
        for worker in workers:
            worker.start()
        start.set()
        for worker in workers:
            worker.join(30)
            assert worker.exitcode == 0
    assert sum(outcomes.get(timeout=5) for _ in workers) == 1
    assert (session / "state.json").read_bytes() == before
    events, invalid = agent_trace.read_events(session)
    assert not invalid and len(events) == 1 and events[0]["action"] == "read"
    assert "same-input" not in (session / agent_trace.FILENAME).read_text(encoding="utf-8")


def test_unavailable_advisory_journal_preserves_the_original_line(session, monkeypatch):
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    path = session / agent_trace.FILENAME
    for raw in (b"{", b"x" * agent_trace._LIMIT):
        path.write_bytes(raw)
        assert not agent_trace.observe_guidance(
            session, "read", {"schema_version": 1, "sources": ["receipt"]},
            once_key=("read", "cannot-reserve"),
        )
        assert path.read_bytes() == raw
