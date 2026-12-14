"""Durable, attempt-scoped Box transaction evidence."""

import hashlib
from pathlib import Path
from uuid import UUID

from inferrsi.box.protocol import (
    MUTATIONS,
    RESULT_CODES,
    BoxError,
    decode,
    encode,
    identifier,
    validate_failure_diagnostics,
    validate_late_rpc,
)

from .atomic_json import durable_write_json, sync_directory
from .evidence import bounded_record_bytes
from .service_io import safe_path

_LIMIT = 64 * 1024


class AttemptTransactions:
    def __init__(self, root: Path, attempt: str, attempt_id: str):
        self.root = root
        self.attempt = attempt
        self.attempt_id = identifier(attempt_id)
        self.directory = safe_path(root, f"{attempt}/box-transactions")

    def __call__(self, event, command, result):
        transaction = command.transaction_id
        binding = {
            "schema_version": 1, "session": self.root.name, "attempt": self.attempt,
            "attempt_id": self.attempt_id, "operation": command.operation,
            "operation_id": command.operation_id, "transaction_id": transaction,
        }
        if event == "dispatch":
            self.directory.mkdir(mode=0o700, exist_ok=True)
            sync_directory(self.directory.parent)
            document = {**binding, "event": event}
            name = f"{transaction}-dispatch.json"
        else:
            dispatch, digest = self._read(f"{transaction}-dispatch.json")
            if dispatch != {**binding, "event": "dispatch"}:
                raise ValueError("Box dispatch belongs to another attempt or operation")
            if any(result[key] != binding[key] for key in (
                "operation", "operation_id", "transaction_id",
            )):
                raise ValueError("Box receipt belongs to another operation")
            document = {
                **binding, "event": event, "dispatch_sha256": digest,
                "code": result["code"], "phase": result["phase"],
            }
            diagnostics = validate_failure_diagnostics(
                result["details"], command.operation_id, transaction,
            )
            if diagnostics is not None:
                document["failure_diagnostics"] = diagnostics
            if event == "late" and "late_rpc" in result["details"]:
                document["late_rpc"] = validate_late_rpc(result["details"]["late_rpc"])
            suffix = "-" + hashlib.sha256(encode(document)).hexdigest() if event == "late" else ""
            name = f"{transaction}-{event}{suffix}.json"
        path = safe_path(self.directory, name)
        try:
            durable_write_json(path, document, exclusive=True)
        except FileExistsError:
            retained, _ = self._read(name)
            if retained != document:
                raise ValueError("Box transaction already holds different evidence") from None
            # The earlier write can fail after linking the record and before syncing the directory.
            sync_directory(path.parent)

    def _read(self, name):
        relative = f"{self.attempt}/box-transactions/{name}"
        raw, _ = bounded_record_bytes(self.root, relative, _LIMIT)
        if raw is None:
            raise ValueError("Box transaction record is missing or unreadable")
        try:
            document = decode(raw)
        except BoxError as error:
            raise ValueError("Invalid Box transaction record") from error
        if (document.get("session"), document.get("attempt"), document.get("attempt_id")) != (
            self.root.name, self.attempt, self.attempt_id,
        ):
            raise ValueError("Box transaction record belongs to another attempt")
        return document, hashlib.sha256(raw).hexdigest()

    def _reference(self, name):
        document, sha256 = self._read(name)
        transaction = document.get("transaction_id")
        if not isinstance(transaction, str) or UUID(transaction).hex != transaction:
            raise ValueError("Invalid Box transaction ID")
        event = document.get("event")
        suffix = "-" + hashlib.sha256(encode(document)).hexdigest() if event == "late" else ""
        if (event not in ("dispatch", "settled", "late")
                or name != f"{transaction}-{event}{suffix}.json"
                or document.get("operation") not in (*MUTATIONS, "reset_respawn")):
            raise ValueError("Invalid Box transaction record")
        operation = identifier(document.get("operation_id"))
        if event != "dispatch":
            dispatch, digest = self._read(f"{transaction}-dispatch.json")
            if (document.get("dispatch_sha256") != digest
                    or dispatch.get("event") != "dispatch"
                    or any(document[key] != dispatch[key] for key in (
                        "operation", "operation_id", "transaction_id",
                    ))
                    or not isinstance(document.get("code"), str)
                    or document["code"] not in RESULT_CODES
                    or document.get("phase") not in ("rejected", "committed", "rolled_back",
                                                     "in_doubt")):
                raise ValueError("Box transaction result does not match its dispatch")
            try:
                validate_failure_diagnostics(document, operation, transaction)
                if "late_rpc" in document:
                    if event != "late" or document["code"] != "in_doubt":
                        raise BoxError("conflict", "late worker RPC cannot prove settlement")
                    validate_late_rpc(document["late_rpc"])
            except BoxError as error:
                raise ValueError("Invalid retained Box failure diagnostics") from error
        return {
            "operation_id": operation, "transaction_id": transaction,
            "event": event, "path": f"{self.attempt}/box-transactions/{name}", "sha256": sha256,
        }, document

    def snapshot(self):
        if not self.directory.exists():
            return [], False
        references, dispatched, settled = [], set(), set()
        for path in sorted(self.directory.glob("*.json")):
            reference, document = self._reference(path.name)
            references.append(reference)
            if reference["event"] == "dispatch":
                dispatched.add(reference["transaction_id"])
            elif reference["event"] == "settled" and document["phase"] != "in_doubt":
                settled.add(reference["transaction_id"])
        return references, bool(dispatched - settled)

    def verify(self, references):
        for reference in references:
            actual, _ = self._reference(Path(reference["path"]).name)
            if actual != reference:
                raise ValueError("Retained Box transaction evidence changed")
