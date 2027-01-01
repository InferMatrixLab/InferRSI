"""Project-authorized MindIE navigation for standalone Find."""

from __future__ import annotations

import hashlib
import os
import queue
import signal
import subprocess
import threading
import time
from contextlib import ExitStack, suppress
from pathlib import Path

from ....knowledge.atomic.channels import ChannelHit, ChannelRequest, ChannelResult, ChannelStatus
from ..project_binding import checkout_identity, grant_digest, matches_checkout
from . import project
from .context import MAX_BYTES, UNIT_REFERENCE, _parse, delivered_units

_TOKEN_BUDGET = 8000
_NATIVE_LIMIT = 20
_NOT_ENABLED = ChannelStatus(
    "not_enabled", detail="No active MindIE grant matches the captured project checkout.",
    fix="Enable MindIE knowledge for the current project.",
)
_WORKER_ERRORS = {
    "The project reader supports mindie-knowledge 0.13.13": ChannelStatus(
        "version_mismatch", detail="MindIE navigation requires mindie-knowledge 0.13.13.",
    ),
    "The installed MindIE domain differs from the project grant": ChannelStatus(
        "rejected", detail="The installed MindIE domain differs from the project grant.",
    ),
    "The approved MindIE domain has no synced graded catalog": ChannelStatus(
        "unreachable", detail="The approved MindIE domain has no synced graded catalog.",
    ),
    "The MindIE snapshot changed. Re-enable the project reader": ChannelStatus(
        "rejected", detail="The MindIE snapshot changed. Re-enable the project reader.",
    ),
    "MindIE requires an exact reference in the approved snapshot": ChannelStatus(
        "rejected", detail="MindIE requires an exact reference in the approved snapshot.",
    ),
}
_UNREACHABLE = ChannelStatus("unreachable", detail="The approved MindIE reader is unavailable.")
_BAD_RESPONSE = ChannelStatus("rejected", detail="MindIE returned invalid navigation data.")


class _NavigationFailure(ValueError):
    def __init__(self, status: ChannelStatus):
        super().__init__(status.detail)
        self.status = status


def _start(argv, *, cwd, env):
    if os.name == "nt":
        from ._windows_worker import WindowsWorker

        return WindowsWorker(argv, cwd=cwd, env=env)
    return subprocess.Popen(
        argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        cwd=cwd, env=env, start_new_session=os.name == "posix",
    )


def _stop(process) -> None:
    if os.name == "nt":
        process.stop()
        return
    try:
        if os.name == "posix":
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
    finally:
        if process.poll() is None:
            with suppress(ProcessLookupError):
                process.kill()
        process.wait(timeout=2)


def _exchange(start, stop, arguments: bytes, request: ChannelRequest) -> tuple[int, bytes]:
    """Read a bounded pipe and reap the worker on deadline or excess output."""
    process = request.start(start, stop)
    output: queue.Queue[bytes] = queue.Queue(maxsize=1)

    def write_input():
        with suppress(OSError), process.stdin as stream:
            stream.write(arguments)

    def read_output():
        try:
            with process.stdout as stream:
                raw = stream.read(MAX_BYTES + 1)
        except OSError:
            raw = b""
        output.put(raw)

    try:
        threading.Thread(target=write_input, daemon=True).start()
        threading.Thread(target=read_output, daemon=True).start()
        raw = output.get(timeout=request.remaining())
        if len(raw) > MAX_BYTES:
            raise _NavigationFailure(
                ChannelStatus("rejected", detail="MindIE navigation output exceeded 2 MiB.")
            )
        return process.wait(timeout=request.remaining()), raw
    except (queue.Empty, subprocess.TimeoutExpired):
        raise TimeoutError from None
    finally:
        request.finish(process)


def _navigation_results(
    payload: dict, *, domain: str, limit: int,
) -> tuple[tuple[ChannelHit, ...], dict[str, int]]:
    # The pinned graded repository returns ordered cards in navigation mode.
    rows = payload.get("cards")
    if not isinstance(rows, list):
        raise _NavigationFailure(_BAD_RESPONSE)
    hits = {}
    withheld_refs = {"condition_unknown": set(), "mismatched": set()}
    valid = False
    for row in rows:
        ref = row.get("ref") if isinstance(row, dict) else None
        match = UNIT_REFERENCE.fullmatch(ref) if isinstance(ref, str) and len(ref) <= 256 else None
        if match is None or match["domain"] != domain:
            continue
        revision = row.get("revision")
        if ("revision" in row and (type(revision) is not int or str(revision) != match["revision"])
                or "id" in row and row["id"] != match["id"]):
            continue
        status = row.get("match_status")
        if status not in ("matched", "mismatched", "condition_unknown"):
            continue
        valid = True
        if status == "matched":
            if ref not in hits and len(hits) < limit:
                hits[ref] = ChannelHit(
                    ref, match["id"], score=None, score_scale="", revision=match["revision"],
                    status=status, read_args=("read", "--locator", ref),
                )
        else:
            withheld_refs[status].add(ref)
    if rows and not valid:
        raise _NavigationFailure(_BAD_RESPONSE)
    # v0.13.13 filters conditions before scoring. Its counts describe the
    # native condition gate for this domain, not the number of lexical hits.
    excluded = payload.get("excluded_conditions", {})
    if not isinstance(excluded, dict):
        raise _NavigationFailure(_BAD_RESPONSE)
    withheld = {}
    for reason, upstream in (("condition_unknown", "unknown"), ("mismatched", "mismatch")):
        count = excluded.get(upstream, len(withheld_refs[reason]))
        if type(count) is not int or count < 0:
            raise _NavigationFailure(_BAD_RESPONSE)
        withheld[reason] = count
    return tuple(hits.values()), withheld


class MindieNavigationChannel:
    name = "mindie-agent"
    backend = project.FIND_BACKEND
    navigation_only = True
    accepts_platform = False

    def __init__(
        self, *, root: Path | None = None, expected_checkout: dict | None = None,
        expected_grant_sha256: str | None = None,
    ):
        self._root = None
        self._checkout = None
        self._grant = None
        try:
            self._root = project.project_root(root)
            self._checkout = (
                expected_checkout.copy() if expected_checkout is not None
                else checkout_identity(self._root)
            )
            grant = project._load_grant(self._root)
            if expected_grant_sha256 is None or grant_digest(grant) == expected_grant_sha256:
                self._grant = grant
        except (OSError, ValueError, RuntimeError):
            pass

    @property
    def declared_backend(self) -> str | None:
        return self._grant.get("default_find_backend") if self._grant is not None else None

    def _approved(self) -> dict:
        if self._root is None or self._checkout is None or self._grant is None:
            raise _NavigationFailure(_NOT_ENABLED)
        try:
            current = project._load_grant(self._root)
        except (OSError, ValueError, RuntimeError):
            raise _NavigationFailure(_NOT_ENABLED) from None
        if current != self._grant or not matches_checkout(self._root, self._checkout):
            raise _NavigationFailure(_NOT_ENABLED)
        return self._grant

    def assert_current(self) -> None:
        self._approved()

    def _run(self, action: str, arguments: dict, request: ChannelRequest) -> dict:
        request.remaining()
        grant = self._approved()
        workspace = ExitStack()

        def start():
            with ExitStack() as preparing:
                argv, cwd, environment = preparing.enter_context(
                    project._worker_context(grant, action),
                )
                self._approved()
                request.remaining()
                process = _start(argv, cwd=cwd, env=environment)
                # Only the request's serialized cleanup owns the workspace after launch.
                workspace.enter_context(preparing.pop_all())
                return process

        def stop(process):
            try:
                _stop(process)
            finally:
                workspace.close()

        try:
            code, raw = _exchange(start, stop, project._json(arguments), request)
        except TimeoutError:
            raise
        except (OSError, subprocess.SubprocessError):
            raise _NavigationFailure(_UNREACHABLE) from None
        request.remaining()
        try:
            payload = _parse(raw)
        except ValueError:
            raise _NavigationFailure(_BAD_RESPONSE) from None
        if (code or payload.get("isError") or payload.get("error")
                or payload.get("status") in ("error", "failed", "inactive", "denied")):
            error = payload.get("error")
            status = _WORKER_ERRORS.get(error) if isinstance(error, str) else None
            raise _NavigationFailure(status or _UNREACHABLE)
        return payload

    def describe(self, *, request: ChannelRequest) -> ChannelStatus:
        try:
            payload = self._run("describe", {}, request)
            if payload.get("domain") != self._approved()["domain"]:
                return _BAD_RESPONSE
        except _NavigationFailure as exc:
            return exc.status
        return ChannelStatus("ok")

    def search(
        self, query: str, *, platform: str | None, limit: int, request: ChannelRequest,
    ) -> ChannelResult:
        try:
            domain = self._approved()["domain"]
            limit = min(limit, _NATIVE_LIMIT)
            arguments = {
                "query": query, "limit": limit, "token_budget": _TOKEN_BUDGET,
                "conditions": {}, "include_unknown": False,
            }
            project._check_arguments("query", arguments, domain)
            payload = self._run("query", {**arguments, "include_archived": False}, request)
            self._approved()
            hits, withheld = _navigation_results(payload, domain=domain, limit=limit)
        except _NavigationFailure as exc:
            return ChannelResult(self.name, exc.status)
        return ChannelResult(self.name, ChannelStatus("ok"), hits, withheld=withheld)

    def read(self, locator: str, *, expected_sha256: str | None = None,
             expected_revision: str | None = None) -> str:
        return self.read_page(
            locator, expected_sha256=expected_sha256, expected_revision=expected_revision,
        )["text"]

    def read_page(
        self, locator: str, *, page: int = 1, expected_sha256: str | None = None,
        expected_revision: str | None = None, request: ChannelRequest | None = None,
    ) -> dict:
        domain = self._approved()["domain"]
        match = UNIT_REFERENCE.fullmatch(locator)
        if (match is None or match["domain"] != domain
                or expected_revision not in (None, match["revision"]) or page != 1):
            raise ValueError("MindIE Read requires an exact approved reference and page 1")
        owns_request = request is None
        if request is None:
            request = ChannelRequest(time.monotonic() + 20)
        try:
            payload = self._run(
                "explain", {"refs": [locator], "conditions": {}, "known_refs": [],
                            "token_budget": 16000}, request,
            )
            rows, _, _ = delivered_units(payload, domain, [locator])
            body = next((row[4] for row in rows if row[0] == "units" and row[2] == locator), None)
            if body is None:
                raise ValueError("MindIE did not deliver the requested revision")
            digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
            if expected_sha256 not in (None, digest):
                raise ValueError("MindIE content digest changed")
            self._approved()
            request.remaining()
            return {"state": "ok", "locator": locator, "revision": match["revision"],
                    "text": body, "page": 1, "pages": 1, "has_more": False,
                    "card_sha256": digest, "result": payload}
        finally:
            if owns_request:
                request.cancel()
