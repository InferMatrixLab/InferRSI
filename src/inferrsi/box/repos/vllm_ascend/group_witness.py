"""Request-scoped Python execution proof in an EngineCore or worker main loop."""

import sys
from threading import get_ident

from ...protocol import BoxError, fields


def external_id(command):
    return f"box-{command.transaction_id}"


def matches_request(command, req_id):
    prefix = external_id(command) + "-"
    if not isinstance(req_id, str) or not req_id.startswith(prefix):
        return False
    suffix = req_id[len(prefix) :]
    return len(suffix) == 8 and suffix.isascii() and suffix.isalnum()


def request_ids_from_core(frame):
    return [
        entry.request_id for group in frame.f_locals["outputs"].values() for entry in group.outputs
    ]


def request_ids_from_worker(frame):
    return frame.f_locals["input_batch"].req_ids


def completion_payload(result, internal_id):
    """Serialize the actual output fields observed by the request collector."""
    completion = result.outputs[0]
    spans = completion.weight_versions
    return {
        "external_id": result.request_id,
        "internal_id": internal_id,
        "token_ids": list(completion.token_ids),
        "text": completion.text,
        "weight_versions": None
        if spans is None
        else [{"version": span.version, "start": span.start, "end": span.end} for span in spans],
    }


def _valid_spans(spans, count):
    return spans is None or (
        isinstance(spans, list)
        and all(
            isinstance(span, dict)
            and set(span) == {"version", "start", "end"}
            and isinstance(span["version"], str)
            and type(span["start"]) is int
            and type(span["end"]) is int
            and 0 <= span["start"] <= span["end"] <= count
            for span in spans
        )
        and all(a["end"] == b["start"] for a, b in zip(spans, spans[1:]))
    )


class GroupWitness:
    def __init__(self, owner, request_ids):
        self.owner = owner
        self.request_ids = request_ids
        self.command = None

    def arm(self, command, targets):
        if self.command is not None:
            raise BoxError("in_doubt", "participant already has an armed request")
        self.command = command
        self.codes = {
            id(binding.function.__code__): (name, binding.function.__globals__)
            for name, binding in targets.items()
        }
        self.bindings = {name: binding.describe() for name, binding in targets.items()}
        self.thread = get_ident()
        self.previous = sys.getprofile()
        self.calls = {name: {} for name in targets}
        self.invalid = False
        self.profile = self._profile
        sys.setprofile(self.profile)
        return {"request_id": command.operation_id, "external_id": external_id(command)}

    def _matches(self, req_id):
        return matches_request(self.command, req_id)

    def _profile(self, frame, event, arg):
        if event == "call":
            binding = self.codes.get(id(frame.f_code))
            if (
                binding is not None
                and frame.f_globals is binding[1]
                and frame.f_locals.get("self") is self.owner
            ):
                ids = self.request_ids(frame)
                if ids:
                    if len(ids) != 1 or not self._matches(ids[0]):
                        self.invalid = True
                    else:
                        calls = self.calls[binding[0]]
                        calls[ids[0]] = calls.get(ids[0], 0) + 1
        if self.previous is not None:
            self.previous(frame, event, arg)

    def finish(self, command, targets, output):
        arm = self.command
        if arm is None or get_ident() != self.thread or sys.getprofile() is not self.profile:
            raise BoxError("in_doubt", "participant lost the admitted observation thread")
        sys.setprofile(self.previous)
        try:
            output = fields(
                output,
                {"external_id", "internal_id", "token_ids", "text", "weight_versions"},
            )
            internal_id = output["internal_id"]
            if (
                not self._same_request(arm, command)
                or self.invalid
                or output["external_id"] != external_id(command)
                or not self._matches(internal_id)
                or not isinstance(output["text"], str)
                or not isinstance(output["token_ids"], list)
                or not output["token_ids"]
                or any(type(token) is not int or token < 0 for token in output["token_ids"])
                or not _valid_spans(output["weight_versions"], len(output["token_ids"]))
                or self.bindings != {name: binding.describe() for name, binding in targets.items()}
                or any(calls.keys() - {internal_id} for calls in self.calls.values())
            ):
                raise BoxError(
                    "in_doubt", "participant execution does not match request completion"
                )
            witnesses = {}
            for name, binding in self.bindings.items():
                calls = self.calls[name].get(internal_id, 0)
                witnesses[name] = {**binding, "hit": calls > 0, "calls": calls}
            return {
                "request_id": command.operation_id,
                "internal_id": internal_id,
                "output": output,
                "completed": True,
                "witnesses": witnesses,
            }
        finally:
            self.command = None

    @staticmethod
    def _same_request(arm, command):
        from dataclasses import replace

        return replace(arm, phase=command.phase) == command
