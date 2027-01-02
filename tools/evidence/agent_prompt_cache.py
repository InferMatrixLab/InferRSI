#!/usr/bin/env python3
"""Report prompt-cache use per request and per round from one recorded agent log.

    python tools/evidence/agent_prompt_cache.py LOG.jsonl
        [--format auto|codex|claude|anthropic-agent] [--campaign ID] [--model ID]
        [--ttl-seconds 300] [--sanitized] [-o report.json]

Offline and read-only: it reads one existing log and writes a JSON report. It refuses to
write the report over the log. ``--sanitized`` replaces absolute timestamps with seconds
since the first request, so a summary can be shared; prompts, tool contents and paths are
never copied into any report.

Codex repeats a ``token_count`` event without a new request; a repeat is recognized by an
unchanged cumulative total, compared with the last event that carried one. An event without
that total cannot be told apart from a repeat, so it is counted, flagged
``dedup_unverified`` and the report is marked ``incomplete_input``. Codex input already
includes cached tokens, and a cache-write count is kept as recorded when an event carries
it. Claude Code logs one response as one row per content block with the same message id,
and writes local ``<synthetic>`` notices that are not API calls. The direct Messages agent
folds cache writes into ``input_tokens`` and drops their count.

Every report names the path that produced its requests. Codex rollouts, Claude Code
sessions and the InferRSI direct Messages agent (``anthropic_agent.py`` events) count
tokens differently, so one report never mixes paths. Uncached input, cache-read and
cache-write are reported separately. A value the log does not carry is ``null``: a field
no request carries is listed under ``unavailable``, and one only some requests carry under
``partial``. It is never derived or set to zero.

A request's idle time runs from the previous response to the last tool result or user
message before it. Rounds end at each ``session round`` tool result; for each round the
report gives the idle time before the next agent call, whether it exceeds the cache TTL,
and the cache-write tokens of that call.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

ROUND_CALL = re.compile(r"\bsession\W+round\b")
CODEX_CALLS = ("function_call", "custom_tool_call")
CODEX_OUTPUTS = ("function_call_output", "custom_tool_call_output")
FIELDS = ("input_tokens", "uncached_input_tokens", "cache_read_input_tokens",
          "cache_write_input_tokens", "output_tokens")
PATHS = {"codex": "codex_rollout", "claude": "claude_code_session",
         "anthropic-agent": "inferrsi_anthropic_agent"}
UNAVAILABLE = {"codex": [],
               "claude": [],
               "anthropic-agent": ["cache_write_input_tokens", "uncached_input_tokens",
                                   "idle_seconds"]}


def _time(value):
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _rows(lines, counts):
    for raw in lines:
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            row = None
        if isinstance(row, dict):
            yield row
        else:
            counts["malformed_rows"] += 1


def _request(at, timestamp, *, total, read, write, output, model=None):
    if None not in (read, total) and read > total:
        read = None
    uncached = (total - read - (write or 0)
                if None not in (total, read) and write is not None else None)
    return {"event": "request", "at": at, "timestamp": timestamp, "model": model, "usage": {
        "input_tokens": total, "uncached_input_tokens": uncached,
        "cache_read_input_tokens": read, "cache_write_input_tokens": write,
        "output_tokens": output}}


def _codex_events(rows, counts):
    previous_total, model = None, None
    for row in rows:
        payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
        kind, kind_row, at = payload.get("type"), row.get("type"), _time(row.get("timestamp"))
        if kind_row == "turn_context" and isinstance(payload.get("model"), str):
            model = payload["model"]
        elif kind_row == "compacted" or kind == "context_compacted":
            yield {"event": "compaction"}
        elif kind_row == "response_item" and kind in CODEX_CALLS:
            text = json.dumps([payload.get("arguments"), payload.get("input")])
            if ROUND_CALL.search(text) and payload.get("call_id"):
                yield {"event": "round_call", "id": payload["call_id"]}
        elif kind_row == "response_item" and kind in CODEX_OUTPUTS:
            yield {"event": "input", "at": at, "id": payload.get("call_id")}
        elif kind_row == "event_msg" and kind == "user_message":
            yield {"event": "input", "at": at, "id": None}
        elif kind_row == "event_msg" and kind == "token_count":
            info = payload.get("info") if isinstance(payload.get("info"), dict) else {}
            total, last = info.get("total_token_usage"), info.get("last_token_usage")
            if not isinstance(last, dict):
                continue
            unverified = not isinstance(total, dict)
            if not unverified and total == previous_total:
                counts["repeated_token_counts"] += 1
                continue
            previous_total = previous_total if unverified else total
            if "cache_write_input_tokens" in last:
                counts["codex_write_fields"] += 1
            event = _request(at, row.get("timestamp"), total=_count(last.get("input_tokens")),
                             read=_count(last.get("cached_input_tokens")),
                             write=_count(last.get("cache_write_input_tokens")),
                             output=_count(last.get("output_tokens")), model=model)
            event["dedup_unverified"] = unverified
            usage = event["usage"]
            usage["uncached_input_tokens"] = (
                usage["input_tokens"] - usage["cache_read_input_tokens"]
                if None not in (usage["input_tokens"], usage["cache_read_input_tokens"])
                else None)
            yield event


def _claude_events(rows, counts):
    requests = {}
    for row in rows:
        kind, at = row.get("type"), _time(row.get("timestamp"))
        if kind == "system" and row.get("subtype") == "compact_boundary":
            yield {"event": "compaction"}
            continue
        message = row.get("message") if isinstance(row.get("message"), dict) else {}
        content = message.get("content") if isinstance(message.get("content"), list) else []
        if row.get("isSidechain"):
            if kind == "assistant" and message.get("id") not in requests:
                requests[message.get("id")] = None
                counts["sidechain_requests"] += 1
            continue
        if kind == "assistant" and message.get("model") == "<synthetic>":
            continue
        if kind == "assistant" and isinstance(message.get("usage"), dict):
            usage = message["usage"]
            parts = [_count(usage.get(key)) for key in
                     ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")]
            event = _request(at, row.get("timestamp"),
                             total=None if None in parts else sum(parts), read=parts[1],
                             write=parts[2], output=_count(usage.get("output_tokens")),
                             model=message.get("model"))
            if message.get("id") in requests:
                requests[message["id"]]["usage"] = event["usage"]
            else:
                requests[message.get("id")] = event
                yield event
            for block in content:
                if (isinstance(block, dict) and block.get("type") == "tool_use"
                        and ROUND_CALL.search(json.dumps(block.get("input")))):
                    yield {"event": "round_call", "id": block.get("id")}
        elif kind == "user" and not row.get("isMeta"):
            ids = [block.get("tool_use_id") for block in content
                   if isinstance(block, dict) and block.get("type") == "tool_result"]
            for call_id in ids or [None]:
                yield {"event": "input", "at": at, "id": call_id}


def _anthropic_agent_events(rows, counts):
    for row in rows:
        if row.get("type") != "agent.response" or not isinstance(row.get("usage"), dict):
            continue
        usage = row["usage"]
        yield _request(None, None, total=_count(usage.get("input_tokens")),
                       read=_count(usage.get("cached_input_tokens")), write=None,
                       output=_count(usage.get("output_tokens")),
                       model=row.get("provider_model"))


def _detect(lines):
    for raw in lines:
        try:
            row = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(row, dict):
            continue
        if "payload" in row:
            return "codex"
        if "sessionId" in row:
            return "claude"
        if str(row.get("type", "")).startswith("agent."):
            return "anthropic-agent"
    raise ValueError("Cannot detect the log format; pass --format")


def _ratio(part, whole):
    return round(part / whole, 4) if part is not None and whole else None


def _aggregate(requests, label):
    totals = {}
    for field in FIELDS:
        values = [request[field] for request in requests]
        totals[field] = sum(values) if values and None not in values else None
    return {"label": label, "requests": len(requests), **totals,
            "cache_read_ratio": _ratio(totals["cache_read_input_tokens"],
                                       totals["input_tokens"])}


def analyze(lines, *, log_format: str = "auto", ttl_seconds: float = 300.0,
            campaign: str | None = None, model: str | None = None,
            sanitized: bool = False) -> dict:
    """Build one report for one log; every row comes from the same producing path."""
    lines = list(lines)
    if log_format == "auto":
        log_format = _detect(lines)
    counts = {"malformed_rows": 0, "sidechain_requests": 0, "repeated_token_counts": 0,
              "codex_write_fields": 0}
    parse = {"codex": _codex_events, "claude": _claude_events,
             "anthropic-agent": _anthropic_agent_events}[log_format]
    events = list(parse(_rows(lines, counts), counts))
    requests, rounds, current, round_calls = [], [], [], set()
    last_response = last_input = first_at = None
    compactions = 0
    waiting = None
    models = set()
    for event in events:
        if event["event"] == "compaction":
            compactions += 1
        elif event["event"] == "round_call":
            round_calls.add(event["id"])
        elif event["event"] == "input":
            last_input = event["at"]
            if event["id"] is not None and event["id"] in round_calls:
                waiting = {**_aggregate(current, f"round {len(rounds) + 1}"),
                           "next_call_idle_seconds": None, "exceeds_ttl": None,
                           "next_call_cache_write_input_tokens": None}
                rounds.append(waiting)
                current = []
        else:
            idle = (round(last_input - last_response, 3)
                    if None not in (last_input, last_response) and last_input >= last_response
                    else None)
            if first_at is None:
                first_at = event["at"]
            when = ({"relative_seconds": None if None in (event["at"], first_at)
                     else round(event["at"] - first_at, 3)}
                    if sanitized else {"timestamp": event["timestamp"]})
            request = {"index": len(requests) + 1, **when,
                       "idle_seconds": idle, "after_compaction": compactions > 0,
                       "dedup_unverified": event.get("dedup_unverified", False),
                       **event["usage"],
                       "cache_read_ratio": _ratio(event["usage"]["cache_read_input_tokens"],
                                                  event["usage"]["input_tokens"])}
            if event.get("model"):
                models.add(event["model"])
            if waiting is not None:
                waiting.update(next_call_idle_seconds=idle,
                               exceeds_ttl=None if idle is None else idle > ttl_seconds,
                               next_call_cache_write_input_tokens=(
                                   request["cache_write_input_tokens"]))
                waiting = None
            requests.append(request)
            current.append(request)
            last_response = event["at"]
    if current:
        rounds.append(_aggregate(current, "after last round" if rounds else "unattributed"))
    timed = [r for r in requests if r["idle_seconds"] is not None]
    unavailable = list(UNAVAILABLE[log_format])
    if log_format == "codex" and not counts["codex_write_fields"]:
        unavailable.append("cache_write_input_tokens")
    unverified = sum(r["dedup_unverified"] for r in requests)
    partial = [field for field in FIELDS if field not in unavailable
               and 0 < sum(r[field] is None for r in requests) < len(requests)]
    del counts["codex_write_fields"]
    return {
        "schema_version": 1,
        "path": PATHS[log_format],
        "campaign": campaign,
        "model": model or (sorted(models)[0] if len(models) == 1 else sorted(models) or None),
        "round_count": len(round_calls),
        "ttl_seconds": ttl_seconds,
        "sanitized": sanitized,
        "unavailable": unavailable,
        "partial": partial,
        "incomplete_input": unverified > 0,
        "dedup_unverified_requests": unverified,
        **counts, "compactions": compactions,
        "total": _aggregate(requests, "all requests"),
        "by_idle": [
            _aggregate([r for r in timed if r["idle_seconds"] > ttl_seconds],
                       f"idle > {ttl_seconds:g}s"),
            _aggregate([r for r in timed if r["idle_seconds"] <= ttl_seconds],
                       f"idle <= {ttl_seconds:g}s")],
        "rounds": rounds,
        "requests": requests,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("log", type=Path, help="one recorded agent log (JSONL)")
    parser.add_argument("--format", choices=("auto", *PATHS), default="auto")
    parser.add_argument("--campaign", help="campaign ID to record in the report")
    parser.add_argument("--model", help="model ID, when the log does not record it")
    parser.add_argument("--ttl-seconds", type=float, default=300.0,
                        help="cache lifetime used to flag long idle gaps")
    parser.add_argument("--sanitized", action="store_true",
                        help="report times relative to the first request instead of timestamps")
    parser.add_argument("-o", "--output", type=Path, help="write the JSON report here")
    args = parser.parse_args(argv)
    if not args.ttl_seconds > 0:
        parser.error("--ttl-seconds must be positive")
    if (args.output and args.output.exists() and args.log.exists()
            and args.output.samefile(args.log)):
        parser.error("--output must not be the input log")
    with args.log.open(encoding="utf-8", errors="replace") as stream:
        try:
            report = analyze(stream, log_format=args.format, ttl_seconds=args.ttl_seconds,
                             campaign=args.campaign, model=args.model,
                             sanitized=args.sanitized)
        except ValueError as error:
            parser.error(str(error))
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
