"""Tests for Antigravity transcript attribution via read_window."""

from __future__ import annotations

import json

from inferrsi.apps.views.codex_search import read_window


def _write_jsonl(path, *rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _user_input(step_index: int, text: str) -> dict:
    return {
        "step_index": step_index,
        "source": "USER_EXPLICIT",
        "type": "USER_INPUT",
        "status": "DONE",
        "created_at": "2026-12-03T04:00:00Z",
        "content": text,
    }


def _planner(
    step_index: int, *, content: str | None = None, tool_calls: list | None = None
) -> dict:
    row = {
        "step_index": step_index,
        "source": "MODEL",
        "type": "PLANNER_RESPONSE",
        "status": "DONE",
        "created_at": "2026-12-03T04:00:01Z",
    }
    if content is not None:
        row["content"] = content
    if tool_calls is not None:
        row["tool_calls"] = tool_calls
    return row


def _generic(step_index: int, content: str, *, truncated_fields: list[str] | None = None) -> dict:
    row = {
        "step_index": step_index,
        "source": "MODEL",
        "type": "GENERIC",
        "status": "DONE",
        "created_at": "2026-12-03T04:00:02Z",
        "content": content,
    }
    if truncated_fields is not None:
        row["truncated_fields"] = truncated_fields
    return row


def test_antigravity_run_command_and_read_file_attribution(tmp_path):
    corpus = tmp_path / "knowledge"
    corpus.mkdir()
    note = corpus / "note.md"
    note.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")

    trace = tmp_path / "conv-123" / ".system_generated" / "logs" / "transcript.jsonl"
    _write_jsonl(
        trace,
        _user_input(0, "Inspect note.md"),
        _planner(
            1,
            tool_calls=[
                {
                    "name": "run_command",
                    "args": {"CommandLine": json.dumps(f"cat {note}")},
                },
                {
                    "name": "read_file",
                    "args": {
                        "Path": json.dumps(str(note)),
                        "StartLine": "2",
                        "EndLine": "3",
                    },
                },
            ],
        ),
        _generic(
            2,
            "Created At: 2026-12-03T04:00:02Z\n"
            "Completed At: 2026-12-03T04:00:02Z\n"
            "Command exited with code 0.\n\n"
            "Command output:\n"
            "alpha\nbeta\ngamma\n",
        ),
        _generic(
            3,
            "Created At: 2026-12-03T04:00:02Z\n"
            "Completed At: 2026-12-03T04:00:02Z\n"
            "Showing lines 2-3 of 3\n"
            "2: beta\n"
            "3: gamma\n",
        ),
        _planner(4, content="Verified beta and gamma from note.md."),
    )

    window, events, decisions, uncertain, details = read_window(
        trace, (1, 5), corpus, archive=True
    )

    assert window == {"session": "conv-123", "lines": [1, 5], "archive": True}
    assert len(events) == 2
    assert events[0]["delivery"]["state"] == "visible"
    assert events[0]["delivery"]["runtime_truncated"] is False
    assert events[0]["delivery"]["return_line"] == 3
    assert events[1]["delivery"]["state"] == "visible"
    assert events[1]["delivery"]["runtime_truncated"] is False
    assert events[1]["delivery"]["return_line"] == 4
    assert decisions == {5: "Verified beta and gamma from note.md."}
    assert not uncertain
    assert not details


def test_antigravity_truncated_output_is_marked_uncertain(tmp_path):
    corpus = tmp_path / "knowledge"
    corpus.mkdir()
    note = corpus / "note.md"
    note.write_text("line1\nline2\n", encoding="utf-8")

    trace = tmp_path / "transcript.jsonl"
    _write_jsonl(
        trace,
        _user_input(0, "Read note"),
        _planner(
            1,
            tool_calls=[
                {
                    "name": "run_command",
                    "args": {"CommandLine": json.dumps(f"cat {note}")},
                }
            ],
        ),
        _generic(
            2,
            "Created At: 2026-12-03T04:00:02Z\n"
            "Completed At: 2026-12-03T04:00:02Z\n"
            "The tool's output was truncated due to being too long.\n"
            "Command exited with code 0.\n\n"
            "Command output:\n"
            "line1\n",
            truncated_fields=["content"],
        ),
    )

    window, events, _, uncertain, details = read_window(
        trace, (1, 3), corpus, archive=True
    )

    assert window["session"] == "transcript"
    assert len(events) == 1
    assert events[0]["delivery"]["runtime_truncated"] is True
    assert uncertain == [3]
    assert any(detail["reason"] == "command_output_incomplete" for detail in details)
