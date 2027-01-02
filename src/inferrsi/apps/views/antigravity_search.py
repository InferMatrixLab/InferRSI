"""Extract bounded, attributable retrieval evidence from Antigravity transcripts."""

from __future__ import annotations

import json
import os
import re
import shlex
from collections import deque
from pathlib import Path

from inferrsi.harness.records.campaign_records import _identifier

from .codex_tool_returns import _output_lines, _path

_ANTIGRAVITY_STEP_TYPES = frozenset(("USER_INPUT", "PLANNER_RESPONSE", "GENERIC"))
_EXIT_CODE_RE = re.compile(r"(?:^|\n)Command exited with code (-?\d+)\.")
_SHOWING_LINES_RE = re.compile(r"(?:^|\n)Showing lines (\d+)-(\d+) of (\d+)\n")
_NUMBERED_LINE_RE = re.compile(r"^\d+: (.*)$")
_COMMAND_OUTPUT_MARKER = "\nCommand output:\n"


def is_antigravity_row(row: object) -> bool:
    """Return True when a parsed JSONL row matches Antigravity's step envelope."""
    return (
        isinstance(row, dict)
        and type(row.get("step_index")) is int
        and row.get("type") in _ANTIGRAVITY_STEP_TYPES
    )


def _session_id(trace: Path) -> str:
    """Derive a stable session identifier from an Antigravity transcript path."""
    parent = trace.parent
    if parent.name == "logs" and parent.parent.name == ".system_generated":
        candidate = parent.parent.parent.name
    else:
        candidate = trace.stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", candidate).strip("-") or "antigravity-session"
    return _identifier(cleaned, "session ID")


def _decode_arg_str(value: object) -> str | None:
    """Decode an Antigravity tool-call argument that may be JSON-string-encoded."""
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if len(stripped) >= 2 and stripped[0] == '"' and stripped[-1] == '"':
        try:
            decoded = json.loads(stripped)
        except ValueError:
            return value
        if isinstance(decoded, str):
            return decoded
    return value


def _decode_arg_int(value: object) -> int | None:
    """Decode an integer tool-call argument from int or JSON-encoded string."""
    if type(value) is int:
        return value
    text = _decode_arg_str(value)
    if text is None:
        return None
    try:
        return int(text.strip())
    except ValueError:
        return None


def _is_truncated(row: dict, content: str) -> bool:
    truncated_fields = row.get("truncated_fields")
    if isinstance(truncated_fields, list) and "content" in truncated_fields:
        return True
    return (
        "The tool's output was truncated" in content
        or "Partial read (" in content
        or "truncated at the " in content
    )


def _trusted_cwd(args: dict, result_row: dict) -> str | None:
    """Return an absolute working directory only when explicitly recorded in the transcript."""
    for source in (args, result_row):
        for key in ("Cwd", "cwd", "workdir", "WorkingDirectory"):
            raw = _decode_arg_str(source.get(key))
            resolved = _path(raw)
            if resolved is not None:
                return str(resolved)
    return None


def _all_file_operands_absolute(command_line: str) -> bool:
    """Return True only when a simple command's non-option file operands are all absolute."""
    try:
        tokens = shlex.split(command_line)
    except ValueError:
        return False
    if not tokens:
        return False
    tool = Path(tokens[0]).name
    if tool not in ("cat", "sed", "nl", "rg"):
        return False
    operands = [tok for tok in tokens[1:] if tok and not tok.startswith("-")]
    if tool == "sed" and len(operands) >= 2:
        # Skip the sed script expression (e.g. "1,5p").
        operands = operands[1:]
    elif tool == "rg" and len(operands) >= 2:
        # Skip the search pattern.
        operands = operands[1:]
    return bool(operands) and all(_path(tok) is not None for tok in operands)


def _parse_run_command(call: dict, result_row: dict) -> tuple[dict, bool] | None:
    args = call.get("args")
    if not isinstance(args, dict):
        return None
    command_line = _decode_arg_str(args.get("CommandLine"))
    content = result_row.get("content")
    if not command_line or not isinstance(content, str):
        return None
    exit_match = _EXIT_CODE_RE.search(content)
    if exit_match is None:
        return None
    exit_code = int(exit_match.group(1))
    marker_idx = content.find(_COMMAND_OUTPUT_MARKER, exit_match.end())
    if marker_idx == -1:
        output = ""
    else:
        output = content[marker_idx + len(_COMMAND_OUTPUT_MARKER):]
    cwd = _trusted_cwd(args, result_row)
    if cwd is None and _all_file_operands_absolute(command_line):
        cwd = os.path.sep
    step_index = result_row.get("step_index")
    item = {
        "type": "CommandExecution",
        "id": f"ag-step-{step_index}",
        "cwd": cwd,
        "command": ["/bin/bash", "-lc", command_line],
        "exit_code": exit_code,
        "aggregated_output": output,
    }
    return item, _is_truncated(result_row, content)


def _parse_read_file(call: dict, result_row: dict) -> tuple[dict, bool] | None:
    args = call.get("args")
    if not isinstance(args, dict):
        return None
    path_str = _decode_arg_str(args.get("Path"))
    content = result_row.get("content")
    if not path_str or not isinstance(content, str):
        return None
    showing = _SHOWING_LINES_RE.search(content)
    if showing is None:
        return None
    shown_start = int(showing.group(1))
    shown_end = int(showing.group(2))
    total_lines = int(showing.group(3))
    raw_body = content[showing.end():]
    stripped_lines = []
    for line in _output_lines(raw_body):
        match = _NUMBERED_LINE_RE.match(line)
        stripped_lines.append(match.group(1) if match else line)
    body = ("\n".join(stripped_lines) + "\n") if stripped_lines else ""
    req_start = _decode_arg_int(args.get("StartLine"))
    req_end = _decode_arg_int(args.get("EndLine"))
    if (req_start is not None or req_end is not None
            or shown_start > 1 or shown_end < total_lines):
        argv = ["sed", "-n", f"{shown_start},{shown_end}p", path_str]
    else:
        argv = ["cat", path_str]
    resolved_path = _path(path_str)
    cwd = _trusted_cwd(args, result_row)
    if cwd is None and resolved_path is not None:
        cwd = str(resolved_path.parent)
    step_index = result_row.get("step_index")
    item = {
        "type": "CommandExecution",
        "id": f"ag-step-{step_index}",
        "cwd": cwd,
        "command": argv,
        "exit_code": 0,
        "aggregated_output": body,
    }
    return item, _is_truncated(result_row, content)


def read_window(trace: Path, lines: tuple[int, int], corpus: Path, *, archive=False,
                selections=None, excerpts=None, capture_outputs=None, exec_returns=None,
                collect_returns=None):
    """Return window, events, full transient decisions, uncertainty and detail."""
    from . import codex_search

    first, last = lines
    if first < 1 or last < first or not corpus.is_absolute():
        raise ValueError("expected a positive inclusive line range and absolute knowledge root")
    corpus = Path(os.path.normpath(corpus))
    selected_passages = selections or {}
    session = _session_id(trace)

    events, decisions, uncertain, unresolved_details = [], {}, [], []
    commands, joins, seen = [], {}, set()
    pending_calls: deque[tuple[int, dict]] = deque()

    with trace.open("rb") as stream:
        number = 0
        while number < last:
            raw = stream.readline()
            if not raw:
                raise ValueError("round boundary exceeds the available trace")
            number += 1
            row = json.loads(raw)
            if not is_antigravity_row(row):
                continue
            row_type = row.get("type")
            if row_type == "PLANNER_RESPONSE":
                text = row.get("content")
                if first <= number <= last and isinstance(text, str) and text.strip():
                    decisions[number] = text
                pending_calls.clear()
                tool_calls = row.get("tool_calls")
                if isinstance(tool_calls, list):
                    for call in tool_calls:
                        if isinstance(call, dict):
                            pending_calls.append((number, call))
                continue
            if row_type != "GENERIC" or not pending_calls:
                continue
            call_line, call = pending_calls.popleft()
            if number < first:
                continue
            tool_name = call.get("name")
            parsed = None
            if tool_name == "run_command":
                parsed = _parse_run_command(call, row)
            elif tool_name == "read_file":
                parsed = _parse_read_file(call, row)
            if parsed is None:
                continue
            item, truncated = parsed
            event_id = _identifier(item.get("id"), "command event ID")
            if event_id in seen:
                continue
            seen.add(event_id)
            event, complete, spec = codex_search._command(item, corpus)
            if spec and spec.get("capture") and capture_outputs and (
                    "reference", *spec["capture"]) in capture_outputs:
                spec = {**spec, "kind": "captured_search",
                        "tool": event["tool"], "action": event["action"]}
                event, complete = None, False
            output = item.get("aggregated_output", "")
            aggregate_lines = _output_lines(output, keepends=True)
            joins[event_id] = {
                "state": "visible",
                "runtime_truncated": truncated,
                "line_indexes": {i: i for i, line in enumerate(aggregate_lines) if line.strip()},
                "aggregate_lines": aggregate_lines,
                "call_line": call_line,
                "return_line": number,
            }
            commands.append((number, item, event_id, event, complete, spec))
            if event is not None:
                events.append(dict(event, trace_line=number, event_id=event_id))
            if not complete or truncated:
                uncertain.append(number)

    window = {"session": session, "lines": [first, last]}
    if archive:
        window["archive"] = True

    reviewed_commands = (commands if archive else [
        row for row in commands if row[-1] and row[-1]["kind"] in ("knowledge", "captured_search")
    ])
    event_by_line = {event["trace_line"]: event for event in events}
    for line, item, event_id, event, complete, spec in reviewed_commands:
        if spec and spec["kind"] == "captured_search":
            join = joins.get(event_id, {})
            if codex_search._matched_capture(spec, item, join, capture_outputs):
                if line in uncertain:
                    uncertain.remove(line)
                if spec["tool"] == "collect" and collect_returns is not None:
                    collect_returns.setdefault(spec["context_id"], join["return_line"])
            elif archive:
                unresolved_details.append(codex_search._detail(
                    f"file-{line}", line, spec.get("action", "search"), "capture_unverified",
                    {"tool": spec["tool"]},
                ))
            continue
        if event is None:
            if not complete and archive:
                action, compound = codex_search._rough_action(item)
                detail = codex_search._detail(
                    f"file-{line}", line, action, "unsupported_or_compound_command",
                    command_item=item,
                )
                if compound:
                    detail["description"] = (
                        "Compound file operation; review its call and result before citing."
                    )
                unresolved_details.append(detail)
            continue
        public_event = event_by_line[line]
        public_id = f"file-{line}"
        if archive:
            public_event["id"] = public_id
            public_event["event_id"] = public_id
        join = joins.get(event_id, {"state": "unknown", "runtime_truncated": None,
                                    "reason": "outer_call_not_unique"})
        delivery, problem, selection_issues = codex_search._delivery(
            public_event, spec, join, corpus, line, selected_passages, excerpts or {}
        )
        if (delivery["state"] == "unknown" or not complete
                or delivery["runtime_truncated"]):
            if line not in uncertain:
                uncertain.append(line)
        if not archive:
            public_event["delivery"] = {
                key: delivery[key] for key in ("state", "return_line", "runtime_truncated",
                                               "visible_refs", "visible_resources")
                if key in delivery
            }
            continue
        public_event["delivery"] = delivery
        for issue in selection_issues:
            unresolved_details.append(codex_search._detail(
                public_id, line, public_event["action"], issue["reason"], public_event,
                selection=issue.get("selection"),
            ))
        reason = None
        if not complete or delivery["runtime_truncated"]:
            reason = "command_output_incomplete"
        elif problem:
            reason = problem
        elif delivery["state"] == "unknown":
            reason = join.get("reason", "output_missing_or_too_large")
        if reason:
            excerpt = delivery["passages"][0] if delivery["passages"] else None
            unresolved_details.append(codex_search._detail(
                public_id, line, public_event["action"], reason, public_event, excerpt
            ))

    if archive:
        event_lines = {event["trace_line"] for event in events}
        for event_line, requested in selected_passages.items():
            if event_line not in event_lines and requested:
                unresolved_details.append(codex_search._detail(
                    None, event_line, "unknown", "requested_passage_not_visible"
                ))
    return window, events, decisions, sorted(uncertain), unresolved_details
