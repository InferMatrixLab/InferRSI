"""Aggregate worker ranks at one safe point."""

from __future__ import annotations

from dataclasses import asdict, replace

from ...patch import module_key, module_role
from ...protocol import RESULT_CODES, BoxError, decode, encode, receipt
from .owned import remaining

_MAX_PARTICIPANT_REASON_CHARS = 256
_MAX_FINISH_DIAGNOSTIC_CHARS = 2048
_MAX_COMMIT_ERROR_ENTRIES = 16


def _truncate_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[: limit - 3]}..."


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
        frames = self.workers.call(action, command, *args, valid_identities=valid)
        remaining(command.deadline)
        return frames

    def _replies(self, command, frames, *, field=None):
        expected = asdict(command.expected)
        replies = {}
        for label, frame in frames.items():
            reply = decode(frame["result"] if field is None else frame["result"][field])
            _require(
                reply["operation"] == command.operation
                and reply["operation_id"] == command.operation_id
                and reply["transaction_id"] == command.transaction_id
                and reply["deadline"] == command.deadline
                and reply["requested"] == expected
                and reply["identity"] == frame["identity"]
                and reply["code"] in RESULT_CODES
                and reply["phase"] != "in_doubt",
                "participant returned an incompatible command receipt",
            )
            replies[label] = reply
        return replies

    def _rejection(self, command, frames, *, field=None):
        replies = self._replies(command, frames, field=field)
        result = next(iter(replies.values()))
        _require(
            all(reply["phase"] == "rejected" for reply in replies.values()),
            "participant did not prove a clean refusal",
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
        replies = self._replies(command, frames)
        if any(reply["code"] != "ok" for reply in replies.values()):
            _require(
                all(reply["code"] != "ok" for reply in replies.values()),
                "rank source availability is inconsistent",
            )
            return self._rejection(command, frames), command.expected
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

    def mutate(self, command, cache_enabled, reset_cache, isolated, *, force_reset_cache=False):
        prepared = self.call("prepare", command)
        rejected = {k: v for k, v in prepared.items() if set(v["result"]) == {"rejection"}}
        for label, frame in prepared.items():
            if label not in rejected:
                _require(
                    frame["result"].get("authorized") == command.transaction_id
                    and set(frame["result"]) <= {"authorized", "capture_plan", "release_old"}
                    and type(frame["result"].get("release_old", False)) is bool,
                    "participant did not authorize this transaction",
                )
        if rejected:
            result = self._rejection(command, rejected, field="rejection")
            cancelled = self.call("cancel_prepare", command)
            _require(
                all(frame["result"] is (k not in rejected) for k, frame in cancelled.items()),
                "preflight cancellation was not verified by all participants",
            )
            return result, command.expected

        plans = [
            (f["result"].get("capture_plan"), f["result"].get("release_old", False))
            for f in prepared.values()
            if f["role"] == "worker"
        ]
        _require(all(p == plans[0] for p in plans), "workers did not agree on the recapture plan")
        remaining(command.deadline)
        _require(not isolated(), "mutation control was isolated before commit")
        if cache_enabled or force_reset_cache:
            _require(reset_cache() is True, "engine did not reset the idle prefix cache")

        committed = self.call("commit", command, cache_enabled)
        replies = self._replies(command, {k: f for k, f in committed.items() if f["error"] is None})
        settled = _identity_next(command)
        if len(replies) == len(committed) and all(
            r["code"] == "ok" and r["phase"] == "committed" for r in replies.values()
        ):
            result = encode(self._mutation_receipt(command, committed, replies, "ok", settled))
            finalized = self.call("finalize", command)
            _require(
                all(frame["result"] is True for frame in finalized.values()),
                "commit finalization did not reach every participant",
            )
            return result, settled
        _require(
            not (cache_enabled or force_reset_cache), "commit failed after prefix cache reset"
        )
        reversed_frames = self.call("rollback", command)
        reversed_replies = self._replies(command, reversed_frames)
        _require(
            all(
                r["code"] == "rolled_back"
                and r["phase"] == "rolled_back"
                and r["details"]["restored_request_state"] is True
                for r in reversed_replies.values()
            ),
            "a participant did not verify rollback",
        )
        doc = self._mutation_receipt(
            command, reversed_frames, reversed_replies, "rolled_back", settled
        )
        doc["details"]["commit_errors"] = _collect_commit_errors(committed, replies)
        return encode(doc), settled

    def _mutation_receipt(self, command, frames, replies, code, settled):
        canonical, groups, bindings, hashes, structures = None, {}, {}, {}, {}
        participants = self._evidence(frames, replies)
        expected_identity = asdict(settled)
        for label, reply in replies.items():
            proof, role = reply["details"], frames[label]["role"]
            _require(reply["identity"] == expected_identity, "mutation did not advance activation")
            canonical = canonical or proof
            _require(
                (proof["patch_stack"], proof.get("reset_items"))
                == (canonical["patch_stack"], canonical.get("reset_items")),
                "participant stack or reset items disagree",
            )
            graph = proof.get("graphs")
            for extra in ("graphs", "triton", "instance_repairs"):
                if proof.get(extra) is not None:
                    participants[label][extra] = proof[extra]
            managed_sig: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...] = ()
            if graph is not None:
                raw_managed = graph.get("managed_graphs")
                if raw_managed is not None:
                    _require(
                        isinstance(raw_managed, dict),
                        "worker graph receipt reported invalid managed_graphs",
                    )
                    managed_items = []
                    for name, info in sorted(raw_managed.items()):
                        _require(
                            isinstance(name, str)
                            and bool(name)
                            and isinstance(info, dict)
                            and isinstance(info.get("captured_sizes"), list)
                            and isinstance(info.get("eager_sizes"), list)
                            and all(type(size) is int for size in info["captured_sizes"])
                            and all(type(size) is int for size in info["eager_sizes"]),
                            "worker graph receipt reported invalid managed_graphs entry",
                        )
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
                proof.get("structure_hashes", {}),
                proof.get("runtime_targets"),
                proof.get("first_bindings"),
            )
            participants[label].update(
                source_hashes=sig[0],
                code_hashes=sig[2],
                structure_hashes=sig[3],
                abstain=proof.get("abstain", False),
            )
            if role in groups:
                _require(groups[role] == sig, "workers disagree on source or code fingerprint")
            else:
                groups[role] = sig
                for name, item in proof["bindings"].items():
                    bindings[module_key(role, name)] = item
                for name, item in proof["source_hashes"].items():
                    hashes[module_key(role, name)] = item
                for name, item in sig[3].items():
                    structures[module_key(role, name)] = item
        details = {
            **canonical,
            "bindings": bindings,
            "source_hashes": hashes,
            **({"structure_hashes": structures} if structures else {}),
            "participants": participants,
        }
        details.pop("abstain", None)
        details.pop("instance_repairs", None)  # Each participant owns its own instance census.
        phase = "committed" if code == "ok" else "rolled_back"
        return receipt(command, settled, code, phase=phase, details=details)

    def arm(self, command, external_ids):
        frames = self.call("arm", command, external_ids)
        rejected = {k: f for k, f in frames.items() if set(f["result"]) == {"rejection"}}
        if rejected:
            result = self._rejection(command, rejected, field="rejection")
        else:
            _require(
                all(f["result"]["external_ids"] == list(external_ids) for f in frames.values()),
                "participant armed a different inference workload",
            )
            if any(f["result"]["observed"] for f in frames.values()):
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
        replies = self._replies(command, frames)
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
        return self._rejection(command, frames), command.expected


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
