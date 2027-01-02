"""Offline prompt-cache report for Codex, Claude Code and direct Messages agent logs."""

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "agent_prompt_cache", REPO / "tools" / "evidence" / "agent_prompt_cache.py")
TOOL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(TOOL)
ROUND = "python -m inferrsi session round --session c --hypothesis h"


def at(seconds):
    return f"2026-12-07T10:{seconds // 60:02d}:{seconds % 60:02d}.000Z"


def lines(rows):
    return [json.dumps(row) for row in rows]


def codex_usage(seconds, input_tokens, cached, output, total):
    last = {"input_tokens": input_tokens, "cached_input_tokens": cached,
            "output_tokens": output, "reasoning_output_tokens": 0}
    return {"timestamp": at(seconds), "type": "event_msg", "payload": {
        "type": "token_count",
        "info": {"total_token_usage": {"total_tokens": total}, "last_token_usage": last}}}


def codex_call(seconds, call_id, command):
    return {"timestamp": at(seconds), "type": "response_item", "payload": {
        "type": "function_call", "name": "shell", "call_id": call_id,
        "arguments": json.dumps({"command": ["bash", "-lc", command]})}}


def codex_output(seconds, call_id):
    return {"timestamp": at(seconds), "type": "response_item", "payload": {
        "type": "function_call_output", "call_id": call_id, "output": "{}"}}


def claude_assistant(seconds, message_id, usage, blocks, *, sidechain=False):
    return {"type": "assistant", "sessionId": "s", "timestamp": at(seconds),
            "isSidechain": sidechain, "message": {
                "id": message_id, "model": "claude-test", "usage": usage, "content": blocks}}


def claude_result(seconds, call_id):
    return {"type": "user", "sessionId": "s", "timestamp": at(seconds), "isSidechain": False,
            "message": {"content": [{"type": "tool_result", "tool_use_id": call_id}]}}


def claude_usage(uncached, read, write, output):
    return {"input_tokens": uncached, "cache_read_input_tokens": read,
            "cache_creation_input_tokens": write, "output_tokens": output}


def test_codex_rounds_flag_waits_over_ttl_and_leave_cache_write_unavailable():
    rows = [
        {"timestamp": at(0), "type": "session_meta", "payload": {"id": "x"}},
        {"timestamp": at(0), "type": "turn_context", "payload": {"model": "gpt-test"}},
        {"timestamp": at(1), "type": "event_msg", "payload": {"type": "user_message"}},
        codex_usage(5, 10_000, 0, 100, 10_100),
        codex_usage(6, 10_000, 0, 100, 10_100),
        codex_call(6, "a", ROUND),
        codex_output(906, "a"),
        codex_usage(910, 12_000, 0, 50, 22_150),
        codex_call(911, "b", "cat frozen/TASK.md"),
        codex_output(912, "b"),
        codex_usage(915, 12_500, 11_800, 40, 34_690),
    ]
    report = TOOL.analyze(lines(rows), ttl_seconds=300, campaign="c1")

    assert report["path"] == "codex_rollout" and report["model"] == "gpt-test"
    assert report["campaign"] == "c1" and report["round_count"] == 1
    assert report["unavailable"] == ["cache_write_input_tokens"]
    assert [r["idle_seconds"] for r in report["requests"]] == [None, 901.0, 2.0]
    first_round = report["rounds"][0]
    assert first_round["next_call_idle_seconds"] == 901.0 and first_round["exceeds_ttl"] is True
    assert first_round["next_call_cache_write_input_tokens"] is None
    assert report["requests"][2]["uncached_input_tokens"] == 700
    assert report["total"]["cache_write_input_tokens"] is None
    long_idle, short_idle = report["by_idle"]
    assert long_idle["requests"] == 1 and long_idle["cache_read_ratio"] == 0.0
    assert short_idle["cache_read_ratio"] == round(11_800 / 12_500, 4)


def test_codex_invalid_usage_stays_unknown_and_compaction_is_flagged():
    rows = [
        {"timestamp": at(0), "type": "event_msg", "payload": {"type": "user_message"}},
        codex_usage(1, 100, 200, 5, 105),
        {"timestamp": at(2), "type": "compacted", "payload": {"message": "summary"}},
        codex_usage(3, -1, 0, 5, 200),
    ]
    report = TOOL.analyze(["not json", *lines(rows)])

    first, second = report["requests"]
    assert first["cache_read_input_tokens"] is None and first["uncached_input_tokens"] is None
    assert second["input_tokens"] is None and second["after_compaction"] is True
    assert report["malformed_rows"] == 1 and report["compactions"] == 1
    assert report["rounds"][0]["label"] == "unattributed"


def test_claude_splits_input_three_ways_and_reports_rewrite_after_wait():
    round_call = {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": ROUND}}
    rows = [
        {"type": "mode", "sessionId": "s", "mode": "normal"},
        {"type": "user", "sessionId": "s", "timestamp": at(0), "isSidechain": False,
         "message": {"content": [{"type": "text", "text": "diagnose"}]}},
        claude_assistant(4, "m1", claude_usage(10, 0, 9_000, 1), [{"type": "thinking"}]),
        claude_assistant(5, "m1", claude_usage(10, 0, 9_000, 80), [round_call]),
        claude_assistant(6, "sub", claude_usage(5, 0, 0, 5), [], sidechain=True),
        {**claude_assistant(7, "n1", claude_usage(0, 0, 0, 0), []),
         "message": {"id": "n1", "model": "<synthetic>", "usage": claude_usage(0, 0, 0, 0),
                     "content": []}},
        claude_result(605, "t1"),
        claude_assistant(610, "m2", claude_usage(20, 0, 9_500, 30), []),
        {"type": "system", "sessionId": "s", "subtype": "compact_boundary", "timestamp": at(611)},
        claude_result(612, None),
        claude_assistant(615, "m3", claude_usage(30, 9_400, 100, 10), []),
    ]
    report = TOOL.analyze(lines(rows), ttl_seconds=300)

    assert report["path"] == "claude_code_session" and report["unavailable"] == []
    assert report["sidechain_requests"] == 1 and report["model"] == "claude-test"
    first, second, third = report["requests"]
    assert first["output_tokens"] == 80 and first["input_tokens"] == 9_010
    assert first["uncached_input_tokens"] == 10 and first["cache_write_input_tokens"] == 9_000
    assert second["idle_seconds"] == 601.0 and second["cache_read_ratio"] == 0.0
    assert third["after_compaction"] is True and third["cache_read_input_tokens"] == 9_400
    first_round = report["rounds"][0]
    assert first_round["exceeds_ttl"] is True
    assert first_round["next_call_cache_write_input_tokens"] == 9_500
    assert [r["requests"] for r in report["rounds"]] == [1, 2]


def test_anthropic_agent_events_leave_write_uncached_and_idle_unavailable():
    rows = [
        {"type": "agent.request", "request": 1, "request_bytes": 10},
        {"type": "agent.response", "request": 1, "provider_model": "claude-gw",
         "usage": {"input_tokens": 1_000, "output_tokens": 20, "cached_input_tokens": 900}},
    ]
    report = TOOL.analyze(lines(rows))

    assert report["path"] == "inferrsi_anthropic_agent" and report["model"] == "claude-gw"
    assert set(report["unavailable"]) == {
        "cache_write_input_tokens", "uncached_input_tokens", "idle_seconds"}
    (request,) = report["requests"]
    assert request["cache_read_input_tokens"] == 900 and request["input_tokens"] == 1_000
    assert request["uncached_input_tokens"] is None
    assert request["cache_write_input_tokens"] is None and request["idle_seconds"] is None


def codex_write_usage(seconds, cached, write, total):
    event = codex_usage(seconds, 100, cached, 1, total)
    event["payload"]["info"]["last_token_usage"]["cache_write_input_tokens"] = write
    return event


def codex_write_rows():
    return [
        {"timestamp": at(0), "type": "event_msg", "payload": {"type": "user_message"}},
        codex_write_usage(1, 0, 20, 101),
        codex_call(2, "r", ROUND),
        codex_output(60, "r"),
        codex_write_usage(67, 80, 5, 202),
    ]


def test_codex_keeps_cache_writes_and_explicit_zero():
    report = TOOL.analyze(lines(codex_write_rows()))

    assert [r["cache_write_input_tokens"] for r in report["requests"]] == [20, 5]
    assert report["total"]["cache_write_input_tokens"] == 25
    assert report["total"]["cache_read_ratio"] == 0.4
    assert report["rounds"][0]["next_call_cache_write_input_tokens"] == 5
    assert "cache_write_input_tokens" not in report["unavailable"]

    rows = codex_write_rows()
    rows[1] = codex_write_usage(1, 0, 0, 101)
    del rows[4]["payload"]["info"]["last_token_usage"]["cache_write_input_tokens"]
    first, second = TOOL.analyze(lines(rows))["requests"]
    assert first["cache_write_input_tokens"] == 0 and second["cache_write_input_tokens"] is None
    report = TOOL.analyze(lines(rows))
    assert report["partial"] == ["cache_write_input_tokens"]
    assert report["total"]["cache_write_input_tokens"] is None


@pytest.mark.parametrize("dropped", [(1,), (1, 4)])
def test_codex_missing_cumulative_total_is_counted_and_flagged(dropped):
    rows = codex_write_rows()
    for index in dropped:
        del rows[index]["payload"]["info"]["total_token_usage"]
    report = TOOL.analyze(lines(rows))

    assert report["total"]["requests"] == 2 and report["total"]["cache_read_ratio"] == 0.4
    assert report["incomplete_input"] is True
    assert report["dedup_unverified_requests"] == len(dropped)
    assert [r["dedup_unverified"] for r in report["requests"]] == [
        index in dropped for index in (1, 4)]


def test_codex_repeated_cumulative_total_counts_once():
    rows = codex_write_rows()
    rows.insert(2, codex_write_usage(1, 0, 20, 101))
    report = TOOL.analyze(lines(rows))

    assert report["total"]["requests"] == 2 and report["repeated_token_counts"] == 1
    assert report["incomplete_input"] is False


def test_codex_repeat_after_unverified_event_still_counts_once():
    rows = codex_write_rows()
    unverified = codex_write_usage(30, 40, 1, 0)
    del unverified["payload"]["info"]["total_token_usage"]
    rows[2:2] = [unverified, codex_write_usage(31, 0, 20, 101)]
    report = TOOL.analyze(lines(rows))

    assert report["total"]["requests"] == 3 and report["repeated_token_counts"] == 1
    assert report["dedup_unverified_requests"] == 1


def test_sanitized_report_has_relative_times_only():
    report = TOOL.analyze(lines(codex_write_rows()), sanitized=True)

    assert report["sanitized"] is True
    assert [r["relative_seconds"] for r in report["requests"]] == [0.0, 66.0]
    assert all("timestamp" not in r for r in report["requests"])
    assert "2026-" not in json.dumps(report)


@pytest.mark.parametrize("alias", ["same", "symlink", "relative"])
def test_cli_refuses_to_overwrite_the_input_log(tmp_path, monkeypatch, alias):
    log = tmp_path / "rollout.jsonl"
    log.write_text("\n".join(lines(codex_write_rows())) + "\n", encoding="utf-8")
    original = log.read_bytes()
    target = log
    if alias == "symlink":
        target = tmp_path / "link.jsonl"
        target.symlink_to(log)
    elif alias == "relative":
        monkeypatch.chdir(tmp_path)
        target = Path(".") / "rollout.jsonl"

    with pytest.raises(SystemExit):
        TOOL.main([str(log), "-o", str(target)])
    assert log.read_bytes() == original


def test_cli_writes_report_and_rejects_unknown_format(tmp_path):
    log = tmp_path / "rollout.jsonl"
    log.write_text("\n".join(lines([codex_usage(1, 10, 5, 1, 11)])) + "\n", encoding="utf-8")
    target = tmp_path / "report.json"

    assert TOOL.main([str(log), "--campaign", "c", "-o", str(target)]) == 0
    report = json.loads(target.read_text(encoding="utf-8"))
    assert report["total"]["cache_read_ratio"] == 0.5 and report["campaign"] == "c"

    unknown = tmp_path / "unknown.jsonl"
    unknown.write_text('{"x": 1}\n', encoding="utf-8")
    with pytest.raises(SystemExit):
        TOOL.main([str(unknown)])
