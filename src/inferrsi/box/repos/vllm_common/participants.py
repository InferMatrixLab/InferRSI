"""Aggregate the native EngineCore and its worker ranks at one safe point."""

from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import asdict, replace
from types import SimpleNamespace

from ...patch import module_key, module_role
from ...protocol import RESULT_CODES, BoxError, Identity, decode, encode, receipt
from .config import VllmConfig
from .core_hook import remaining
from .worker_base import WorkerService, group_frame


def _require(proof, reason):
    if not proof:
        raise BoxError("in_doubt", reason)


class WorkerGroup:
    def __init__(self, core, raw):
        self.core = core
        self.process_group = os.getpgrp()
        config = VllmConfig.from_dict(raw["config"])
        expected = Identity.parse(raw["identity"])
        parallel = getattr(getattr(core, "vllm_config", None), "parallel_config", None)
        world_size = config.effective_engine_args()["tensor_parallel_size"]
        if parallel is not None and (
            parallel.world_size != world_size
            or parallel.tensor_parallel_size != world_size
            or any(
                getattr(parallel, key, 1) != 1
                for key in (
                    "data_parallel_size",
                    "pipeline_parallel_size",
                    "prefill_context_parallel_size",
                    "decode_context_parallel_size",
                )
            )
        ):
            raise BoxError("restart_required", "native Box requires one DP/PP/context group")
        self.ranks = frozenset(range(world_size))
        results = core.collective_rpc(
            "box_boot",
            args=(raw["identity"], raw["config"], True),
            timeout=remaining(raw["deadline"]),
        )
        for value in results:
            if "error" in value:
                error = value["error"]
                raise BoxError(error["code"], error["reason"])
        self.boot = self._index(results)
        pids = {item["pid"] for item in self.boot.values()}
        _require(len(pids) == world_size and os.getpid() not in pids, "worker PIDs are not unique")
        for value in self.boot.values():
            _require(
                type(value["pid"]) is int
                and value["pid"] > 0
                and os.getpgid(value["pid"]) == self.process_group
                and Identity.parse(value["identity"]) == expected
                and value["prefix_cache_enabled"] is config.prefix_caching_enabled,
                "worker did not prove boot ownership or cache policy",
            )

    def _index(self, values):
        _require(isinstance(values, list), "worker replies did not provide a rank list")
        indexed = {}
        for item in values:
            rank = item["rank"]
            _require(
                type(rank) is int and rank in self.ranks and rank not in indexed,
                "worker RPC did not cover each distinct rank",
            )
            indexed[rank] = item
        _require(set(indexed) == self.ranks, "worker RPC omitted one or more ranks")
        return dict(sorted(indexed.items()))

    def call(self, action, command, *args):
        replies = self.core.collective_rpc(
            "box_group_rpc",
            args=(action, command.wire(), *args),
            timeout=remaining(command.deadline),
        )
        remaining(command.deadline)
        frames = self._index(replies)
        for rank, frame in frames.items():
            boot = self.boot[rank]
            _require(
                frame["pid"] == boot["pid"]
                and frame["device"] == boot["device"]
                and frame["role"] == "worker"
                and os.getpgid(frame["pid"]) == self.process_group,
                "worker RPC came from an unbound process",
            )
        return {f"workers/rank{rank}": frame for rank, frame in frames.items()}


class _CoreBackend:
    def validate_worker(self, worker, config):
        pass

    def device_context(self, worker):
        return nullcontext()

    def synchronize(self, worker):
        pass


def _identity_next(command):
    return replace(
        command.expected,
        generation=command.expected.generation + 1,
        activation_id=command.transaction_id,
    )


class Participants:
    def __init__(self, core, raw):
        self.workers = WorkerGroup(core, raw)
        config = VllmConfig.from_dict(raw["config"])
        state = SimpleNamespace(model_runner=core, rank=None, device="cpu")
        self.local = WorkerService(
            state,
            _CoreBackend(),
            config,
            Identity.parse(raw["identity"]),
            native_http=True,
            role="core",
            prefix_cache_enabled=config.prefix_caching_enabled,
        )

    def call(self, action, command, *args, role=None):
        frames = self.workers.call(action, command, *args) if role != "core" else {}
        if role != "worker":
            frames["core"] = group_frame(self.local, action, command.wire(), *args)
        remaining(command.deadline)
        expected = asdict(command.expected)
        next_identity = asdict(_identity_next(command))
        for frame in frames.values():
            identities = (
                (expected, next_identity)
                if action == "commit"
                else (next_identity,)
                if action in {"rollback", "finalize"}
                else (expected,)
            )
            _require(
                frame["phase"] == action
                and frame["operation_id"] == command.operation_id
                and frame["transaction_id"] == command.transaction_id
                and frame["requested"] == expected
                and frame["identity"] in identities,
                "worker RPC returned stale command or activation evidence",
            )
            if frame["error"] is not None and not (
                action == "commit" and frame["error"] in {"worker_error", "rebuild_failed"}
            ):
                raise BoxError("in_doubt", "participant did not settle its RPC")
        return frames

    def _replies(self, command, frames, *, field=None):
        replies = {}
        for label, frame in frames.items():
            raw = frame["result"] if field is None else frame["result"][field]
            reply = decode(raw)
            _require(
                reply["operation"] == command.operation
                and reply["operation_id"] == command.operation_id
                and reply["transaction_id"] == command.transaction_id
                and reply["deadline"] == command.deadline
                and reply["requested"] == asdict(command.expected)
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
            return self._rejection(command, frames)
        value = next(iter(replies.values()))
        details = value["details"]
        attested = (
            details["source_hash"],
            _fingerprints(details["bindings"]),
            details["patch_stack"],
        )
        _require(
            all(
                (proof["source_hash"], _fingerprints(proof["bindings"]), proof["patch_stack"])
                == attested
                for proof in (reply["details"] for reply in replies.values())
            ),
            "worker source or code fingerprint differs across ranks",
        )
        details["module"] = key
        details["participants"] = self._evidence(frames, replies)
        return encode(value)

    def mutate(self, command, cache_enabled, reset_cache, isolated):
        prepared = self.call("prepare", command)
        rejected = {
            label: frame
            for label, frame in prepared.items()
            if set(frame["result"]) == {"rejection"}
        }
        for label, frame in prepared.items():
            if label not in rejected:
                value = frame["result"]
                _require(
                    value.get("authorized") == command.transaction_id
                    and set(value) <= {"authorized", "capture_plan"},
                    "participant did not authorize this transaction",
                )
        if rejected:
            result = self._rejection(command, rejected, field="rejection")
            cancelled = self.call("cancel_prepare", command)
            _require(
                all(
                    frame["result"] is (label not in rejected) for label, frame in cancelled.items()
                ),
                "preflight cancellation was not verified by all participants",
            )
            return result

        worker_plans = [
            frame["result"].get("capture_plan")
            for frame in prepared.values()
            if frame["role"] == "worker"
        ]
        _require(
            all(plan == worker_plans[0] for plan in worker_plans),
            "workers did not agree on the recapture plan",
        )
        remaining(command.deadline)
        _require(not isolated(), "mutation control was isolated before commit")
        if cache_enabled:
            _require(reset_cache() is True, "engine did not reset the idle prefix cache")

        committed = self.call("commit", command, cache_enabled)
        replies = self._replies(
            command, {label: frame for label, frame in committed.items() if frame["error"] is None}
        )
        if len(replies) == len(committed) and all(
            reply["code"] == "ok" and reply["phase"] == "committed" for reply in replies.values()
        ):
            result = self._mutation_result(command, committed, replies, "ok")
            finalized = self.call("finalize", command)
            _require(
                all(frame["result"] is True for frame in finalized.values()),
                "commit finalization did not reach every participant",
            )
            return result
        _require(not cache_enabled, "commit failed after prefix cache reset")
        reversed_frames = self.call("rollback", command)
        reversed_replies = self._replies(command, reversed_frames)
        _require(
            all(
                reply["code"] == "rolled_back"
                and reply["phase"] == "rolled_back"
                and reply["details"]["restored_request_state"] is True
                for reply in reversed_replies.values()
            ),
            "a participant did not verify rollback",
        )
        value = decode(
            self._mutation_result(command, reversed_frames, reversed_replies, "rolled_back")
        )
        value["details"]["commit_errors"] = {
            label: frame["error"]
            for label, frame in committed.items()
            if frame["error"] is not None
        }
        return encode(value)

    def _mutation_result(self, command, frames, replies, code):
        canonical = None
        groups = {}
        bindings, hashes = {}, {}
        participants = self._evidence(frames, replies)
        for label, reply in replies.items():
            frame = frames[label]
            proof = reply["details"]
            role = frame["role"]
            expected_identity = asdict(_identity_next(command))
            _require(reply["identity"] == expected_identity, "mutation did not advance activation")
            alignment = (proof["patch_stack"], proof.get("reset_items"))
            if canonical is None:
                canonical = proof
            _require(
                alignment == (canonical["patch_stack"], canonical.get("reset_items")),
                "participant stack or reset items disagree",
            )
            graph = proof.get("graphs")
            if graph is not None:
                participants[label]["graphs"] = graph
            if "triton" in proof:
                participants[label]["triton"] = proof["triton"]
            signature = (
                proof["source_hashes"],
                (graph["captured_sizes"], graph["eager_sizes"]) if graph else None,
                {name: _fingerprints(items) for name, items in proof["bindings"].items()},
            )
            participants[label].update(
                {
                    "source_hashes": signature[0],
                    "code_hashes": signature[2],
                    "abstain": proof.get("abstain", False),
                }
            )
            if role in groups:
                _require(
                    groups[role] == signature, "workers disagree on source or code fingerprint"
                )
            else:
                groups[role] = signature
                bindings.update(
                    {module_key(role, name): item for name, item in proof["bindings"].items()}
                )
                hashes.update(
                    {module_key(role, name): item for name, item in proof["source_hashes"].items()}
                )
        details = {
            **canonical,
            "bindings": bindings,
            "source_hashes": hashes,
            "participants": participants,
        }
        details.pop("abstain", None)
        phase = "committed" if code == "ok" else "rolled_back"
        return encode(receipt(command, _identity_next(command), code, phase=phase, details=details))

    def arm(self, command, external_ids):
        frames = self.call("arm", command, external_ids)
        rejected = {
            label: frame for label, frame in frames.items() if set(frame["result"]) == {"rejection"}
        }
        if rejected:
            result = self._rejection(command, rejected, field="rejection")
        else:
            _require(
                all(
                    frame["result"]["external_ids"] == list(external_ids)
                    for frame in frames.values()
                ),
                "participant armed a different inference workload",
            )
            if any(frame["result"]["observed"] for frame in frames.values()):
                return None
            result = encode(
                receipt(
                    command,
                    command.expected,
                    "invalid_request",
                    details={
                        "reason": "no managed module is registered for witness observation",
                    },
                )
            )
        disarmed = self.call("cancel_arm", command)
        _require(
            all(frame["result"] is True for frame in disarmed.values()),
            "check arming was not cancelled by all participants",
        )
        return result

    def finish(self, command, output, policy):
        frames = self.call("finish", command, output)
        replies = self._replies(command, frames)
        _require(
            all(
                reply["code"] == "ok"
                and reply["phase"] == "observed"
                and reply["details"]["output"] == output
                for reply in replies.values()
            ),
            "participant did not observe the completed workload",
        )
        canonical = next(iter(replies.values()))["details"]
        participants = self._evidence(frames, replies)
        roles = {"worker": [], "core": []}
        hashes = {}
        for label, reply in replies.items():
            frame = frames[label]
            details = reply["details"]
            observations = details["witnesses"]
            role = frame["role"]
            rank = frame["rank"] if role == "worker" else "core"
            roles[role].append((rank, observations))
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
                    kind: item[kind]
                    for kind in ("triton_launches", "compiled_cache_entries", "launch_sites")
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
                        kind: item[kind]
                        for kind in ("eager_calls", "replay_calls", "capture_calls")
                    }
                    for target, item in observations.items()
                }

        witnesses = {
            module_key(role, target): proof
            for role, observations in roles.items()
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
        return encode(receipt(command, command.expected, "ok", phase="observed", details=details))

    def abort(self, command):
        frames = self.call("abort_arm", command, "native HTTP workload failed")
        return self._rejection(command, frames)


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
        total = sum(counts)
        minimum = min(counts)
        result[target] = {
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
                result[target][kind] = sum(items[target][kind] for _, items in observations)
        if "triton_launches" in witness:
            for kind in ("triton_launches", "compiled_cache_entries"):
                result[target][kind] = sum(items[target][kind] for _, items in observations)
            result[target].pop("launch_sites", None)
    return result
