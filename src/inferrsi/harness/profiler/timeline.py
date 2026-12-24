"""Service spans retain their native clock and session identity."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Span:
    kind: str
    request: str
    name: str
    start_ns: int
    end_ns: int
    clock: str


class TimelineAdapter(Protocol):
    def spans(self, document: dict): ...


class OmniLedger:
    """vLLM-Omni SessionPerfLedger.snapshot(), in session-relative monotonic ns."""

    @staticmethod
    def session(document, session_id):
        if "duplex_session_metrics" not in document:
            if session_id is not None:
                raise ValueError("session selection requires multiplexed duplex metrics")
            return document
        matches = [
            row
            for row in document["duplex_session_metrics"]
            if str(row.get("session_id")) == session_id
        ]
        if len(matches) != 1:
            raise ValueError("select one session ID from the Omni benchmark ledger")
        # The benchmark omits the snapshot's constant clock, version and display names.
        # Its server_stats retains the native session-relative ns values.
        stats = matches[0]["server_stats"]
        return {
            **stats,
            "schema_version": 1,
            "clock": {"source": "CLOCK_MONOTONIC", "unit": "ns", "origin": "session_opened"},
            "stages": [
                {"stage_id": s["stage_id"], "name": s.get("name", f"stage{s['stage_id']}")}
                for s in stats["stages"]
            ],
        }

    def spans(self, document):
        try:
            yield from self._spans(document)
        except (KeyError, TypeError, IndexError) as error:
            raise ValueError("malformed Omni session ledger") from error

    def _spans(self, document):
        if document.get("schema_version") != 1 or document.get("clock") != {
            "source": "CLOCK_MONOTONIC",
            "unit": "ns",
            "origin": "session_opened",
        }:
            raise ValueError("unsupported vLLM-Omni session ledger or clock")
        stages = {s["stage_id"]: s["name"] for s in document["stages"]}
        if len(stages) != len(document["stages"]):
            raise ValueError("duplicate stage IDs")
        clock = "CLOCK_MONOTONIC/session_opened"
        for turn in document["turns"]:
            request = f"{turn['epoch']}/{turn['turn_id']}"
            for chunk in turn["chunks"]:
                start, end = chunk["submitted_ns"], chunk["done_ns"]
                if end is not None:
                    yield _span("request", request, str(chunk["seq"]), start, end, clock)
                for work in chunk["stage_work"]:
                    name = stages[work["stage_id"]]
                    intervals = work["spans"]
                    for begin, duration in intervals:
                        if type(duration) is not int or duration < 0:
                            raise ValueError("invalid ledger step duration")
                        yield _span("step", request, name, begin, begin + duration, clock)
                    # Preserve disjoint busy intervals instead of charging scheduling gaps.
                    for begin, finish in union((t, t + d) for t, d in intervals):
                        yield _span("stage", request, name, begin, finish, clock)


def _span(kind, request, name, start, end, clock):
    if (
        type(start) is not int
        or type(end) is not int
        or not 0 <= start <= end
        or not isinstance(name, str)
        or not 0 < len(name) <= 256
    ):
        raise ValueError("invalid ledger span")
    return Span(kind, request, name, start, end, clock)


def union(intervals):
    previous = None
    for start, end in sorted(intervals):
        if previous is None or start > previous[1]:
            if previous is not None:
                yield previous
            previous = start, end
        else:
            previous = previous[0], max(previous[1], end)
    if previous is not None:
        yield previous
