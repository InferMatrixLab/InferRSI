"""Aggregate worker ranks at one safe point."""

from __future__ import annotations

from dataclasses import asdict, replace
from itertools import islice

from ...patch import module_key, module_role
from ...protocol import (
    DIAGNOSTIC_CODES,
    BoxError,
    decode,
    encode,
    pack_failure_diagnostics,
    receipt,
    valid_bindings,
    validate_receipt_header,
)
from .owned import remaining

_MAX_PARTICIPANT_REASON_CHARS = 256
_MAX_FINISH_DIAGNOSTIC_CHARS = 2048
_MAX_COMMIT_ERROR_ENTRIES = 16


def valid_class_witness(value):
    return isinstance(value, str) and len(value) == 64 and all(
        c in "0123456789abcdef" for c in value
    )


def class_witness_disagrees(prepared, rejected, refusal):
    witnesses = {}
    for label, frame in prepared.items():
        if label not in rejected:
            witnesses.setdefault(frame["role"], set()).add(frame["result"].get("class_witness"))
    return any(len(group) > 1 for group in witnesses.values()) or (
        refusal is not None and decode(refusal)["code"] == "restart_required"
        and any(witnesses.get(frame["role"], set()) - {None} for frame in rejected.values())
    )


def class_witness_rejection(command, rejected):
    details = {"reason": "participants did not agree on the class update witness"}
    refusals = {}
    for label, frame in islice(rejected.items(), _MAX_COMMIT_ERROR_ENTRIES):
        refusal_details = decode(frame["result"]["rejection"]).get("details")
        reason = bounded_participant_reason(
            refusal_details.get("reason") if isinstance(refusal_details, dict) else None
        )
        if reason:
            refusals[label] = reason
    if refusals:
        details["prepare_refusals"] = refusals
    return encode(receipt(command, command.expected, "binding_mismatch", details=details))


def _truncate_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[: limit - 3]}..."


def bounded_participant_reason(value: object) -> str:
    return (
        _truncate_text(" ".join(value.split()), _MAX_PARTICIPANT_REASON_CHARS)
        if isinstance(value, str) else ""
    )


def _collect_commit_errors(committed, replies) -> dict[str, str]:
    errors: dict[str, str] = {}
    omitted = 0
    for label, frame in committed.items():
        if frame["error"] is not None:
            detail = _truncate_text(
                " ".join(str(frame["error"]).split()),
                _MAX_PARTICIPANT_REASON_CHARS,
            )
        elif label in replies:
            reply = replies[label]
            if reply["code"] == "ok" and reply["phase"] == "committed":
                continue
            raw_reason = " ".join(str((reply.get("details") or {}).get("reason") or "").split())
            text = f"{reply['code']}: {raw_reason}" if raw_reason else str(reply["code"])
            detail = _truncate_text(text, _MAX_PARTICIPANT_REASON_CHARS)
        else:
            continue
        if len(errors) < _MAX_COMMIT_ERROR_ENTRIES:
            errors[label] = detail
        else:
            omitted += 1
    if omitted:
        errors["__truncated__"] = f"{omitted} additional participant commit error(s) omitted"
    return errors


def _require(proof, reason):
    if not proof:
        raise BoxError("in_doubt", reason)


def failure_entry(command, phase, frame, reason, code, fields=()):
    return {
        "phase": phase, "role": frame["role"], "rank": frame["rank"],
        "operation_id": command.operation_id, "transaction_id": command.transaction_id,
        "code": code if isinstance(code, str) and code in DIAGNOSTIC_CODES else "in_doubt",
        "reason": reason, "mismatched_fields": list(fields),
        **({"identity": frame["identity"]} if "identity" in frame else {}),
    }


def _require_settled(reason, failures):
    if failures:
        raise BoxError("in_doubt", reason, failure_diagnostics=pack_failure_diagnostics(failures))


def _retain_failures(error, failures):
    detail = error.failure_diagnostics or {"entries": [], "omitted_count": 0}
    error.failure_diagnostics = pack_failure_diagnostics(
        [*detail["entries"], *failures], detail["omitted_count"],
    )


def _identity_next(command):
    return replace(
        command.expected,
        generation=command.expected.generation + 1,
        activation_id=command.transaction_id,
    )


class Participants:
    def __init__(self, workers):
        self.workers = workers

    @classmethod
    def from_workers(cls, workers):
        """Build a worker-only participant coordinator."""
        return cls(workers)

    def call(self, action, command, *args, role=None):
        if role == "core":
            raise BoxError(
                "restart_required", "native HTTP control plane only supports worker role"
            )
        expected = asdict(command.expected)
        next_id = asdict(_identity_next(command))
        valid = (
            (expected, next_id)
            if action == "commit"
            else (next_id,)
            if action in {"rollback", "finalize"}
            else (expected,)
        )
        return self.workers.call(action, command, *args, valid_identities=valid)

    def _replies(self, command, phase, frames, *, field=None):
        replies, failures = {}, []
        for label, frame in frames.items():
            raw = frame["result"] if field is None else frame["result"][field]
            if raw is None:
                failures.append(failure_entry(
                    command, phase, frame, "missing_receipt", frame.get("error"),
                ))
                continue
            try:
                reply, identity = validate_receipt_header(command, raw)
                if asdict(identity) != frame["identity"]:
                    raise BoxError("conflict", "inner receipt differs from RPC identity",
                                   mismatched_fields=("identity",))
            except BoxError as error:
                fields = error.mismatched_fields
                failures.append(failure_entry(
                    command, phase, frame, "field_mismatch" if fields else "decode_error",
                    error.code, fields,
                ))
            else:
                if reply["code"] == "in_doubt":
                    failures.append(failure_entry(
                        command, phase, frame, "participant_in_doubt", "in_doubt",
                    ))
                else:
                    reply["details"].pop("failure_diagnostics", None)
                    replies[label] = reply
        _require_settled("participant returned an incompatible command receipt", failures)
        return replies

    def _rejection(self, command, phase, frames, *, field=None):
        replies = self._replies(command, phase, frames, field=field)
        result = next(iter(replies.values()))
        _require_settled(
            "participant did not prove a clean refusal",
            [failure_entry(command, phase, frames[label], "field_mismatch", reply["code"],
                           ("code", "phase"))
             for label, reply in replies.items() if reply["phase"] != "rejected"],
        )
        result["details"]["participants"] = self._evidence(frames, replies)
        return encode(result)

    def _evidence(self, frames, replies):
        return {
            label: {
                "rank": frame["rank"],
                "pid": frame["pid"],
                "role": frame["role"],
                "device": frame["device"],
                "code": replies[label]["code"] if label in replies else frame["error"],
                "phase": replies[label]["phase"] if label in replies else frame["phase"],
                "operation_id": frame["operation_id"],
                "transaction_id": frame["transaction_id"],
                "instance_id": frame["identity"]["instance_id"],
                "generation": frame["identity"]["generation"],
                "activation_id": frame["identity"]["activation_id"],
            }
            for label, frame in frames.items()
        }

    def source(self, command):
        key = command.payload["module"]
        role, _ = module_role(key)
        frames = self.call("source", command, role=role)
        replies = self._replies(command, "source", frames)
        if any(reply["code"] != "ok" for reply in replies.values()):
            _require(
                all(reply["code"] != "ok" for reply in replies.values()),
                "rank source availability is inconsistent",
            )
            return self._rejection(command, "source", frames), command.expected
        value = next(iter(replies.values()))
        details = value["details"]
        attested = (
            details["source_hash"],
            _fingerprints(details["bindings"]),
            details["patch_stack"],
            details.get("structure_hash"),
        )
        _require(
            all(
                (
                    proof["source_hash"],
                    _fingerprints(proof["bindings"]),
                    proof["patch_stack"],
                    proof.get("structure_hash"),
                )
                == attested
                for proof in (reply["details"] for reply in replies.values())
            ),
            "worker source or code fingerprint differs across ranks",
        )
        details["module"] = key
        details["participants"] = self._evidence(frames, replies)
        return encode(value), command.expected

    def prepare(self, command):
        """Leave votes pending until the owner has collected every group's vote."""
        prepared = self.call("prepare", command)
        rejected, failures = {}, []
        for label, frame in prepared.items():
            result = frame["result"]
            if isinstance(result, dict) and set(result) == {"rejection"}:
                rejected[label] = frame
                continue
            fields = []
            if not isinstance(result, dict):
                fields.append("result")
            else:
                if result.get("authorized") != command.transaction_id:
                    fields.append("authorized")
                if set(result) - {"authorized", "capture_plan", "release_old", "class_witness"}:
                    fields.append("result")
                if type(result.get("release_old", False)) is not bool:
                    fields.append("release_old")
                if "class_witness" in result and not valid_class_witness(result["class_witness"]):
                    fields.append("class_witness")
            if fields:
                failures.append(failure_entry(
                    command, "prepare", frame, "field_mismatch", "conflict", fields,
                ))
        _require_settled("participant did not authorize this transaction", failures)
        result = (
            self._rejection(command, "prepare", rejected, field="rejection") if rejected else None
        )
        if class_witness_disagrees(prepared, rejected, result):
            result = class_witness_rejection(command, rejected)
        if result is None:
            plans = {label: (f["result"].get("capture_plan"), f["result"].get("release_old", False))
                     for label, f in prepared.items() if f["role"] == "worker"}
            if plans:
                first = next(iter(plans.values()))
                _require_settled(
                    "workers did not agree on the recapture plan",
                    [failure_entry(command, "prepare", prepared[label],
                                   "field_mismatch", "conflict",
                                   [key for key, value, expected in zip(
                                       ("capture_plan", "release_old"), plan, first
                                   ) if value != expected])
                     for label, plan in plans.items() if plan != first],
                )
        return result, frozenset(rejected)

    def abort_prepare(self, command, rejected):
        cancelled = self.call("cancel_prepare", command)
        _require_settled(
            "preflight cancellation was not verified by all participants",
            [failure_entry(command, "cancel_prepare", frame, "field_mismatch", "conflict",
                           ("result",))
             for label, frame in cancelled.items()
             if frame["result"] is not (label not in rejected)],
        )

    def finalize(self, command):
        finalized = self.call("finalize", command)
        _require_settled(
            "commit finalization did not reach every participant",
            [failure_entry(command, "finalize", frame, "field_mismatch", "conflict",
                           ("result",))
             for frame in finalized.values() if frame["result"] is not True],
        )

    def commit(self, command, cache_enabled, *, allow_rollback=False):
        """Retain reversal state until a separate finalize decision."""
        committed = self.call("commit", command, cache_enabled)
        failures = [failure_entry(command, "commit", frame, "missing_receipt", frame["error"])
                    for frame in committed.values() if frame["error"] is not None]
        try:
            replies = self._replies(
                command, "commit", {k: f for k, f in committed.items() if f["error"] is None},
            )
        except BoxError as error:
            _retain_failures(error, failures)
            raise
        settled = _identity_next(command)
        if len(replies) == len(committed) and all(
            r["code"] == "ok" and r["phase"] == "committed" for r in replies.values()
        ):
            result = encode(self._mutation_receipt(command, committed, replies, "ok", settled))
            return result, settled
        failures.extend(failure_entry(
            command, "commit", committed[label], "field_mismatch", reply["code"], ("code", "phase"),
        ) for label, reply in replies.items()
                        if reply["code"] != "ok" or reply["phase"] != "committed")
        if not allow_rollback:
            reason = (
                "commit failed after prefix cache reset" if cache_enabled else "group commit failed"
            )
            _require_settled(reason, failures)
            raise BoxError("in_doubt", reason)
        try:
            reversed_frames = self.call("rollback", command)
            reversed_replies = self._replies(command, "rollback", reversed_frames)
            _require_settled(
                "a participant did not verify rollback",
                [failure_entry(
                    command, "rollback", reversed_frames[label], "field_mismatch", reply["code"],
                    ("code", "phase") if reply["code"] != "rolled_back"
                    else ("restored_request_state",),
                ) for label, reply in reversed_replies.items()
                 if reply["code"] != "rolled_back"
                 or reply["details"].get("restored_request_state") is not True],
            )
            doc = self._mutation_receipt(
                command, reversed_frames, reversed_replies, "rolled_back", settled
            )
        except BoxError as error:
            _retain_failures(error, failures)
            raise
        doc["details"]["commit_errors"] = _collect_commit_errors(committed, replies)
        doc["details"]["failure_diagnostics"] = pack_failure_diagnostics(failures)
        return encode(doc), settled

    def mutate(self, command, cache_enabled, reset_cache, isolated, *, force_reset_cache=False):
        refusal, rejected = self.prepare(command)
        if refusal is not None:
            self.abort_prepare(command, rejected)
            return refusal, command.expected
        remaining(command.deadline)
        _require(not isolated(), "mutation control was isolated before commit")
        if cache_enabled or force_reset_cache:
            _require(reset_cache() is True, "engine did not reset the idle prefix cache")

        result, settled = self.commit(
            command, cache_enabled, allow_rollback=not (cache_enabled or force_reset_cache),
        )
        if decode(result)["code"] == "ok":
            self.finalize(command)
        return result, settled

    def _mutation_receipt(self, command, frames, replies, code, settled):
        canonical, groups, bindings, hashes, structures = None, {}, {}, {}, {}
        class_proofs = {"class_branches": {}, "annotation_writes": {}}
        participants = self._evidence(frames, replies)
        expected_identity = asdict(settled)
        phase = "commit" if code == "ok" else "rollback"
        for label, reply in replies.items():
            proof, role = reply["details"], frames[label]["role"]

            def mismatch(reason, names):
                _require_settled(reason, [failure_entry(
                    command, phase, frames[label], "field_mismatch", "conflict", names,
                )])

            if reply["identity"] != expected_identity:
                mismatch("mutation did not advance activation", ("identity",))
            if invalid := [key for key, valid in (
                ("patch_stack", isinstance(proof.get("patch_stack"), list)),
                ("source_hashes", isinstance(proof.get("source_hashes"), dict)),
                ("bindings", isinstance(proof.get("bindings"), dict)
                 and all(valid_bindings(items) for items in proof["bindings"].values())),
                ("structure_hashes", isinstance(proof.get("structure_hashes", {}), dict)),
            ) if not valid]:
                mismatch("participant did not supply mutation proof", invalid)
            canonical = canonical or proof
            if differences := [key for key in ("patch_stack", "reset_items")
                               if proof.get(key) != canonical.get(key)]:
                mismatch("participant stack or reset items disagree", differences)
            graph = proof.get("graphs")
            for extra in ("graphs", "triton", "instance_repairs", "buffer_attachments"):
                if proof.get(extra) is not None:
                    participants[label][extra] = proof[extra]
            managed_sig: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...] = ()
            if graph is not None:
                if not isinstance(graph, dict) or (graph and any(
                    not isinstance(graph.get(field), list)
                    for field in ("captured_sizes", "eager_sizes")
                )):
                    mismatch("worker graph receipt did not report sizes", ("graphs",))
                raw_managed = graph.get("managed_graphs")
                if raw_managed is not None:
                    if not isinstance(raw_managed, dict):
                        mismatch("worker graph receipt reported invalid managed_graphs",
                                 ("graphs",))
                    managed_items = []
                    for name, info in sorted(raw_managed.items()):
                        if not (
                            isinstance(name, str)
                            and bool(name)
                            and isinstance(info, dict)
                            and isinstance(info.get("captured_sizes"), list)
                            and isinstance(info.get("eager_sizes"), list)
                            and all(type(size) is int for size in info["captured_sizes"])
                            and all(type(size) is int for size in info["eager_sizes"])
                        ):
                            mismatch("worker graph reported invalid managed_graphs entry",
                                     ("graphs",))
                        managed_items.append(
                            (name, tuple(info["captured_sizes"]), tuple(info["eager_sizes"]))
                        )
                    managed_sig = tuple(managed_items)
            sig = (
                proof["source_hashes"],
                (
                    graph["captured_sizes"],
                    graph["eager_sizes"],
                    bool(graph.get("graphs_released", False)),
                    managed_sig,
                )
                if graph
                else None,
                {name: _fingerprints(items) for name, items in proof["bindings"].items()},
                proof.get("structure_hashes"),
                proof.get("runtime_targets"),
                proof.get("first_bindings"),
                proof.get("class_branches", {}),
                proof.get("annotation_writes", {}),
            )
            participants[label].update(
                source_hashes=sig[0],
                code_hashes=sig[2],
                structure_hashes=sig[3] or {},
                abstain=proof.get("abstain", False),
            )
            if role in groups:
                names = ("source_hashes", "graphs", "bindings", "structure_hashes",
                         "runtime_targets", "first_bindings", "class_branches", "annotation_writes")
                if differences := [key for key, value, expected in zip(names, sig, groups[role])
                                   if value != expected]:
                    mismatch("workers disagree on source or code fingerprint", differences)
            else:
                groups[role] = sig
                for name, item in proof["bindings"].items():
                    bindings[module_key(role, name)] = item
                for name, item in proof["source_hashes"].items():
                    hashes[module_key(role, name)] = item
                for name, item in (sig[3] or {}).items():
                    structures[module_key(role, name)] = item
                for key, proofs in class_proofs.items():
                    proofs.update({module_key(role, name): item
                                   for name, item in proof.get(key, {}).items()})
        has_structures = any(sig[3] is not None for sig in groups.values())
        details = {
            **canonical,
            "bindings": bindings,
            "source_hashes": hashes,
            **({"structure_hashes": structures} if has_structures else {}),
            **{key: proof for key, proof in class_proofs.items() if proof},
            "participants": participants,
        }
        if any(sig[4] is not None for sig in groups.values()):
            details["runtime_targets"] = {
                module_key(role, name): targets
                for role, sig in groups.items() for name, targets in (sig[4] or {}).items()
            }
            details["first_bindings"] = sorted({
                module_key(role, name) for role, sig in groups.items() for name in (sig[5] or ())
            })
        details.pop("abstain", None)
        details.pop("instance_repairs", None)  # Each participant owns its own instance census.
        phase = "committed" if code == "ok" else "rolled_back"
        return receipt(command, settled, code, phase=phase, details=details)

    def arm(self, command, external_ids, *, allow_unobserved: bool = False):
        frames = self.call("arm", command, external_ids)
        rejected = {k: f for k, f in frames.items() if set(f["result"]) == {"rejection"}}
        if rejected:
            result = self._rejection(command, "arm", rejected, field="rejection")
        else:
            _require(
                all(f["result"]["external_ids"] == list(external_ids) for f in frames.values()),
                "participant armed a different inference workload",
            )
            if allow_unobserved or any(f["result"]["observed"] for f in frames.values()):
                return None
            result = encode(
                receipt(
                    command,
                    command.expected,
                    "invalid_request",
                    details={"reason": "no managed module is registered for witness observation"},
                )
            )
        disarmed = self.call("cancel_arm", command)
        _require(
            all(f["result"] is True for f in disarmed.values()),
            "check arming was not cancelled by all participants",
        )
        return result

    def finish(self, command, output, policy):
        frames = self.call("finish", command, output)
        replies = self._replies(command, "finish", frames)
        bad = []
        for label, r in replies.items():
            if (
                r["code"] == "ok"
                and r["phase"] == "observed"
                and r["details"]["output"] == output
            ):
                continue
            raw_reason = str((r.get("details") or {}).get("reason", ""))
            short_reason = _truncate_text(raw_reason, _MAX_PARTICIPANT_REASON_CHARS)
            bad.append(f"{label}:{r['code']}({short_reason})")
        summary = _truncate_text("; ".join(bad), _MAX_FINISH_DIAGNOSTIC_CHARS)
        _require(
            not bad,
            f"participant did not observe the completed workload: {summary}",
        )
        canonical = next(iter(replies.values()))["details"]
        participants = self._evidence(frames, replies)
        roles, hashes = {"worker": [], "core": []}, {}
        for label, reply in replies.items():
            frame, details = frames[label], reply["details"]
            observations, role = details["witnesses"], frame["role"]
            roles[role].append((frame["rank"] if role == "worker" else "core", observations))
            for name, digest in details["source_hashes"].items():
                key = module_key(role, name)
                _require(hashes.setdefault(key, digest) == digest, "witness source differs by rank")
            _require(
                all(
                    type(item["calls"]) is int
                    and item["calls"] >= 0
                    and item["hit"] is (item["calls"] > 0)
                    and item["rank"] == frame["rank"]
                    and item["pid"] == frame["pid"]
                    and item["device"] == frame["device"]
                    for item in observations.values()
                ),
                "participant witness lost its rank or request evidence",
            )
            participants[label]["witnesses"] = {
                module_key(role, target): item["calls"] for target, item in observations.items()
            }
            triton = {
                module_key(role, target): {
                    k: item[k]
                    for k in ("triton_launches", "compiled_cache_entries", "launch_sites")
                }
                for target, item in observations.items()
                if "triton_launches" in item
            }
            if triton:
                participants[label]["triton_witnesses"] = triton
            if "replay_buckets" in details:
                participants[label]["replay_buckets"] = details["replay_buckets"]
            if any("replay_calls" in item for item in observations.values()):
                participants[label]["graph_witnesses"] = {
                    module_key(role, target): {
                        k: item[k] for k in ("eager_calls", "replay_calls", "capture_calls")
                    }
                    for target, item in observations.items()
                }
        witnesses = {
            module_key(role, target): proof
            for role, observations in roles.items()
            if observations
            for target, proof in _merge_witnesses(observations, policy).items()
        }
        details = {
            **canonical,
            "witnesses": witnesses,
            "source_hashes": hashes,
            "participants": participants,
            "witness_policy": policy,
        }
        observed = command.payload["input"].get("observe_targets")
        if observed:
            details["observed_targets"] = observed
        return (
            encode(receipt(command, command.expected, "ok", phase="observed", details=details)),
            command.expected,
        )

    def abort(self, command):
        frames = self.call("abort_arm", command, "native HTTP workload failed")
        return self._rejection(command, "abort_arm", frames), command.expected


def _fingerprints(bindings):
    return {name: proof["code_hash"] for name, proof in bindings.items()}


def _merge_witnesses(observations, policy):
    first = observations[0][1]
    expected = _fingerprints(first)
    _require(
        all(_fingerprints(items) == expected for _, items in observations),
        "witness code fingerprints differ across ranks",
    )
    result = {}
    for target, witness in first.items():
        counts = [items[target]["calls"] for _, items in observations]
        total, minimum = sum(counts), min(counts)
        entry = {
            **witness,
            "calls": total,
            "hit": total > 0,
            "total_calls": total,
            "min_calls": minimum,
            "ranks_hit": [rank for (rank, _), count in zip(observations, counts) if count],
            "expected_ranks": [rank for rank, _ in observations],
            "witness_uneven": len(set(counts)) > 1,
            "policy_satisfied": (minimum if policy == "all_ranks" else total) > 0,
        }
        if "replay_calls" in witness:
            for kind in ("eager_calls", "replay_calls", "capture_calls"):
                entry[kind] = sum(items[target][kind] for _, items in observations)
        if "triton_launches" in witness:
            for kind in ("triton_launches", "compiled_cache_entries"):
                entry[kind] = sum(items[target][kind] for _, items in observations)
            entry.pop("launch_sites", None)
        result[target] = entry
    return result
