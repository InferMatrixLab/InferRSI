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
from .worker_base import WorkerService, rpc_error_code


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

    def call(self, action, command, *args, valid_identities):
        replies = self.core.collective_rpc(
            "box_group_rpc",
            args=(action, command.wire(), *args),
            timeout=remaining(command.deadline),
        )
        remaining(command.deadline)
        expected = asdict(command.expected)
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
            _require(
                frame["phase"] == action
                and frame["operation_id"] == command.operation_id
                and frame["transaction_id"] == command.transaction_id
                and frame["requested"] == expected
                and frame["identity"] in valid_identities,
                "worker RPC returned stale command or activation evidence",
            )
            if frame["error"] is not None and not (
                action == "commit" and frame["error"] in {"worker_error", "rebuild_failed"}
            ):
                raise BoxError("in_doubt", "participant did not settle its RPC")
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

    @classmethod
    def from_workers(cls, workers):
        """Build a worker-only participant coordinator without an EngineCore hook."""
        instance = cls.__new__(cls)
        instance.workers = workers
        instance.local = None
        return instance

    def _call_local(self, action, command, *args):
        """Invoke the in-process core participant directly with a typed Command."""
        error = None
        try:
            result = self.local.dispatch(action, command, *args)
        except Exception as exc:
            result, error = None, rpc_error_code(exc)
            if not (action == "commit" and error in {"worker_error", "rebuild_failed"}):
                raise BoxError("in_doubt", "participant did not settle its RPC") from exc
        return {
            "role": "core",
            "rank": None,
            "pid": os.getpid(),
            "device": "cpu",
            "phase": action,
            "operation_id": command.operation_id,
            "transaction_id": command.transaction_id,
            "identity": asdict(self.local.endpoint.identity),
            "result": result,
            "error": error,
            "local": True,
        }

    def call(self, action, command, *args, role=None):
        expected = asdict(command.expected)
        next_id = asdict(_identity_next(command))
        valid = (
            (expected, next_id)
            if action == "commit"
            else (next_id,)
            if action in {"rollback", "finalize"}
            else (expected,)
        )
        frames = (
            self.workers.call(action, command, *args, valid_identities=valid)
            if role != "core"
            else {}
        )
        if role != "worker" and self.local is not None:
            frames["core"] = self._call_local(action, command, *args)
        remaining(command.deadline)
        return frames

    def _replies(self, command, frames, *, field=None):
        expected = asdict(command.expected)
        replies = {}
        for label, frame in frames.items():
            reply = decode(frame["result"] if field is None else frame["result"][field])
            if frame.get("local"):
                _require(
                    reply["code"] != "in_doubt" and reply["phase"] != "in_doubt",
                    "core participant entered in_doubt",
                )
            else:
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
        doc["details"]["commit_errors"] = {
            k: f["error"] for k, f in committed.items() if f["error"] is not None
        }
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
        _require(
            all(
                r["code"] == "ok" and r["phase"] == "observed" and r["details"]["output"] == output
                for r in replies.values()
            ),
            "participant did not observe the completed workload",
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
