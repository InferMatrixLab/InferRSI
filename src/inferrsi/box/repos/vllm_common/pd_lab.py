"""One Box transaction boundary across two private native services and a proxy."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from time import monotonic
from uuid import uuid4

from ...patch import (
    CompoundPatchSpec,
    install_rebuild,
    install_specs,
    install_summary,
    uninstall_rebuild,
)
from ...protocol import BoxError, Command, Identity, decode, encode, receipt, source_hash
from .config import parse_workload, source_payload
from .http_lab import _remaining
from .participants import _fingerprints, _identity_next, bounded_participant_reason
from .pd_proxy import COMPLETION, PDProxy, matches, native_id, require

P, D = "prefill", "decode"
_PREPARE_REFUSAL_CODES = frozenset(
    {
        "restart_required",
        "invalid_request",
        "no_change",
        "base_mismatch",
        "binding_mismatch",
        "unsafe_point",
    }
)
_REFUSAL_PARTICIPANT_FIELDS = ("rank", "pid", "role", "device", "code", "phase")
_MAX_REFUSAL_PARTICIPANTS = 32


def _bounded_refusal_participants(raw_participants: dict) -> tuple[dict, list[str], bool]:
    bounded: dict[str, dict] = {}
    worker_codes: list[str] = []
    unrecognized = False
    for index, (label, info) in enumerate(raw_participants.items()):
        if not isinstance(label, str) or not isinstance(info, dict):
            unrecognized = True
            continue
        raw_code = info.get("code")
        raw_phase = info.get("phase")
        if (
            not isinstance(raw_code, str)
            or raw_code not in _PREPARE_REFUSAL_CODES
            or (raw_phase is not None and raw_phase != "rejected")
        ):
            unrecognized = True
        else:
            worker_codes.append(raw_code)
        if index < _MAX_REFUSAL_PARTICIPANTS:
            entry = {}
            for field in _REFUSAL_PARTICIPANT_FIELDS:
                value = info.get(field)
                if isinstance(value, str):
                    entry[field] = bounded_participant_reason(value)
                elif type(value) is int:
                    entry[field] = value
            bounded[bounded_participant_reason(label)] = entry
    return bounded, worker_codes, unrecognized


def _prepare_refusal_summary(votes) -> tuple[str, dict]:
    codes: list[str] = []
    reasons: list[tuple[str, str]] = []
    refusals: dict[str, dict] = {}
    unrecognized = False
    for name, (refusal, _) in votes.items():
        if refusal is None:
            continue
        parsed = None
        if isinstance(refusal, (bytes, bytearray)):
            try:
                parsed = decode(refusal)
            except (BoxError, ValueError, TypeError, KeyError):
                parsed = None
        raw_code = parsed.get("code") if isinstance(parsed, dict) else None
        if (
            not isinstance(parsed, dict)
            or parsed.get("phase") != "rejected"
            or not isinstance(raw_code, str)
            or raw_code not in _PREPARE_REFUSAL_CODES
        ):
            unrecognized = True
            continue
        side_codes = [raw_code]
        entry: dict = {"code": raw_code}
        bad_part = False
        raw_details = parsed.get("details")
        if isinstance(raw_details, dict):
            clean_reason = bounded_participant_reason(raw_details.get("reason"))
            if clean_reason:
                entry["reason"] = clean_reason
                reasons.append((name, clean_reason))
            raw_participants = raw_details.get("participants")
            if raw_participants is not None:
                if isinstance(raw_participants, dict):
                    bounded_parts, worker_codes, bad_part = _bounded_refusal_participants(
                        raw_participants
                    )
                    if bounded_parts:
                        entry["participants"] = bounded_parts
                    side_codes.extend(worker_codes)
                else:
                    bad_part = True
            if bad_part:
                unrecognized = True
        if bad_part or len(set(side_codes)) > 1:
            entry["code"] = "restart_required"
        codes.extend(side_codes)
        refusals[name] = entry
    code = codes[0] if not unrecognized and codes and len(set(codes)) == 1 else "restart_required"
    extra: dict = {}
    if refusals:
        extra["refusals"] = refusals
    if reasons:
        unique = list(dict.fromkeys(reason for _, reason in reasons))
        combined = (
            unique[0]
            if len(unique) == 1
            else "; ".join(f"{name}: {reason}" for name, reason in reasons)
        )
        extra["reason"] = bounded_participant_reason(combined)
    return code, extra


def _is_none_compilation_mode(value) -> bool:
    if type(value) is int:
        return value == 0
    return isinstance(value, str) and value.strip().upper() == "NONE"


def valid_decode_compilation_config(compilation) -> bool:
    if isinstance(compilation, str):
        try:
            compilation = json.loads(compilation)
        except json.JSONDecodeError:
            return False
    if not isinstance(compilation, dict) or any(
        not isinstance(key, str) or not key for key in compilation
    ):
        return False
    if "mode" not in compilation or not _is_none_compilation_mode(compilation["mode"]):
        return False
    if compilation.get("cudagraph_mode") != "FULL_DECODE_ONLY":
        return False
    level = compilation.get("level")
    if level is not None and not (type(level) is int and level == 0):
        return False
    if "use_cudagraph" in compilation and compilation["use_cudagraph"] is not True:
        return False
    return True


def _side_engine_args(side) -> dict:
    config = getattr(side, "config", None)
    effective = getattr(config, "effective_engine_args", None)
    args = effective() if callable(effective) else getattr(config, "engine_args", None)
    return args if isinstance(args, dict) else {}


def _side_graph_enabled(role: str, side) -> bool:
    args = _side_engine_args(side)
    if args.get("enforce_eager", True) is not False:
        return False
    return role == D and valid_decode_compilation_config(args.get("compilation_config"))


def _validate_side_graph_mode(role: str, side) -> bool:
    args = _side_engine_args(side)
    enforce_eager = args.get("enforce_eager", True)
    require(type(enforce_eager) is bool, "PD enforce_eager must be a boolean")
    if enforce_eager:
        return False
    require(role == D, "PD prefill must remain eager")
    require(
        valid_decode_compilation_config(args.get("compilation_config")),
        "PD decode non-eager requires mode=NONE and FULL_DECODE_ONLY",
    )
    return True


def _has_positive_replays(row) -> bool:
    buckets = row.get("replay_buckets")
    return (
        isinstance(buckets, dict)
        and bool(buckets)
        and all(type(count) is int and count > 0 for count in buckets.values())
    )


def _positive_int(value) -> bool:
    return type(value) is int and value > 0


def _has_valid_captured_replays(row, captured_sizes) -> bool:
    buckets = row.get("replay_buckets") if isinstance(row, dict) else None
    if (
        not isinstance(buckets, dict)
        or not buckets
        or not isinstance(captured_sizes, (list, tuple, set, frozenset))
        or not captured_sizes
        or any(not _positive_int(size) for size in captured_sizes)
    ):
        return False
    allowed = {str(size) for size in captured_sizes}
    return all(
        isinstance(bucket, str) and bucket in allowed and _positive_int(count)
        for bucket, count in buckets.items()
    )


def _all_rank_graph_captured_sizes(side_details) -> dict[int, frozenset[int]]:
    participants = side_details.get("participants")
    if not isinstance(participants, dict) or not participants:
        return {}
    by_rank: dict[int, frozenset[int]] = {}
    for row in participants.values():
        if not isinstance(row, dict):
            return {}
        rank = row.get("rank")
        graphs = row.get("graphs")
        sizes = graphs.get("captured_sizes") if isinstance(graphs, dict) else None
        if (
            type(rank) is not int
            or not isinstance(sizes, list)
            or not sizes
            or any(not _positive_int(size) for size in sizes)
        ):
            return {}
        by_rank[rank] = frozenset(sizes)
    return by_rank


def _side_rank_witnesses_zero(participants, target: str) -> bool:
    if not isinstance(participants, dict) or not participants:
        return False
    for row in participants.values():
        if not isinstance(row, dict):
            return False
        rank_witnesses = row.get("witnesses")
        if not isinstance(rank_witnesses, dict) or target not in rank_witnesses:
            return False
        count = rank_witnesses[target]
        if type(count) is not int or count != 0:
            return False
    return True


def _triton_capture_proved(row, target: str) -> bool:
    graphs = row.get("graphs")
    graph_triton = graphs.get("triton") if isinstance(graphs, dict) else None
    top_triton = row.get("triton")
    is_triton = (isinstance(top_triton, dict) and target in top_triton) or (
        isinstance(graph_triton, dict) and target in graph_triton
    )
    if not is_triton:
        return True
    entry = graph_triton.get(target) if isinstance(graph_triton, dict) else None
    return (
        isinstance(entry, dict)
        and _positive_int(entry.get("triton_launches"))
        and _positive_int(entry.get("compiled_cache_entries"))
    )


def _all_rank_graph_captured_targets(side_details) -> frozenset[str]:
    participants = side_details.get("participants")
    if not isinstance(participants, dict) or not participants:
        return frozenset()
    per_rank: list[set[str]] = []
    for row in participants.values():
        if not isinstance(row, dict):
            return frozenset()
        graphs = row.get("graphs")
        recorded = graphs.get("recorded_capture_calls") if isinstance(graphs, dict) else None
        if not isinstance(recorded, dict):
            return frozenset()
        per_rank.append(
            {
                target
                for target, count in recorded.items()
                if isinstance(target, str)
                and _positive_int(count)
                and _triton_capture_proved(row, target)
            }
        )
    return frozenset(set.intersection(*per_rank)) if per_rank else frozenset()


def _side_triton_cache_ready(participants, target: str) -> bool:
    if not isinstance(participants, dict) or not participants:
        return False
    for row in participants.values():
        if not isinstance(row, dict):
            return False
        triton = row.get("triton_witnesses")
        if not isinstance(triton, dict) or target not in triton:
            return False
        entry = triton[target]
        if not (isinstance(entry, dict) and _positive_int(entry.get("compiled_cache_entries"))):
            return False
    return True


def _ranks(side, details, *, abstain=False, role=None):
    return {
        f"{side}/workers/rank0:{row['rank']}": {
            **row,
            "side": side,
            **({"pd_role": role} if role is not None else {}),
            "dp_rank": 0,
            "tp_rank": row["rank"],
            "abstain": abstain,
        }
        for row in details["participants"].values()
    }


def _merge_witness_sample(previous, sample):
    require(previous["code_hash"] == sample["code_hash"], "PD witness binding drift")
    calls = previous["calls"] + sample["calls"]
    merged = dict(
        sample,
        calls=calls,
        hit=calls > 0,
        policy_satisfied=previous["policy_satisfied"] and sample["policy_satisfied"],
    )
    if "total_calls" in sample or "total_calls" in previous:
        merged["total_calls"] = previous.get("total_calls", previous["calls"]) + sample.get(
            "total_calls", sample["calls"]
        )
    if "replay_calls" in sample or "replay_calls" in previous:
        merged["eager_calls"] = previous.get("eager_calls", previous["calls"]) + sample.get(
            "eager_calls", sample["calls"]
        )
        merged["replay_calls"] = previous.get("replay_calls", 0) + sample.get("replay_calls", 0)
        merged["capture_calls"] = previous.get("capture_calls", 0) + sample.get("capture_calls", 0)
    if "triton_launches" in sample or "triton_launches" in previous:
        merged["triton_launches"] = previous.get("triton_launches", 0) + sample.get(
            "triton_launches", 0
        )
        merged["compiled_cache_entries"] = previous.get(
            "compiled_cache_entries", 0
        ) + sample.get("compiled_cache_entries", 0)
    return merged


def _merge_participant_observation(previous, current):
    merged = {**previous, **current}
    if "witnesses" in previous or "witnesses" in current:
        prev_w = previous.get("witnesses") or {}
        cur_w = current.get("witnesses") or {}
        merged["witnesses"] = {
            k: prev_w.get(k, 0) + cur_w.get(k, 0) for k in dict.fromkeys((*prev_w, *cur_w))
        }
    if "replay_buckets" in previous or "replay_buckets" in current:
        prev_b = previous.get("replay_buckets") or {}
        cur_b = current.get("replay_buckets") or {}
        merged["replay_buckets"] = {
            k: prev_b.get(k, 0) + cur_b.get(k, 0) for k in dict.fromkeys((*prev_b, *cur_b))
        }
    return merged


def _verify_transfers(records, receipts, *, prefill_names=(P,), decode_names=(D,)):
    """Join independently generated engine IDs and native request IDs across xPyD instances."""
    sent = {name: dict(receipts[name]["requests"]) for name in prefill_names}
    received = {name: dict(receipts[name]["requests"]) for name in decode_names}
    total_sent = sum(len(rows) for rows in sent.values())
    total_received = sum(len(rows) for rows in received.values())
    require(len(records) == total_sent == total_received, "unaccounted PD traffic")
    by_producer = {}
    for d_name, rows in received.items():
        mapping = {row["remote_request_id"]: key for key, row in rows.items()}
        require(len(mapping) == len(rows), "duplicate PD remote_request_id")
        by_producer[d_name] = mapping
    for record in records:
        p_name = record.get("prefill_name", prefill_names[0] if len(prefill_names) == 1 else None)
        d_name = record.get("decode_name", decode_names[0] if len(decode_names) == 1 else None)
        require(p_name in sent and d_name in received, "unknown PD transfer instance")
        p_id = record["p_req_id"]
        d_id = by_producer[d_name].get(p_id)
        offered = sent[p_name].pop(p_id, {})
        require(
            record["remote_engine_id"] == receipts[p_name]["engine_id"]
            and offered.get("finished_sending") is True
            and offered.get("offered_blocks") == sum(map(len, record["remote_block_ids"]))
            and matches(d_id, record["d_prefix"])
            and record.get("d_req_id", d_id) == d_id,
            "stale PD transfer",
        )
        row = received[d_name].pop(d_id)
        require(
            row["failed"] is False
            and row.get("external_tokens", 0) > 0
            and row["consumed"] is True
            and row["status"] in ("FINISHED_STOPPED", "FINISHED_LENGTH_CAPPED"),
            "failed, cancelled or recomputed PD transfer",
        )
        record["d_req_id"] = d_id
    require(
        all(not rows for rows in sent.values()) and all(not rows for rows in received.values()),
        "unaccounted PD traffic",
    )


def _handoff(record, workers):
    proofs = []
    for rank, state in workers.items():
        rows = state.get("kv_handoff_witness")
        if not isinstance(rows, list) or len(rows) != 1:
            return None
        row = rows[0]
        if not (
            row.get("request_id") == record["d_req_id"]
            and row.get("remote_request_id") == record["p_req_id"]
            and row.get("remote_engine_id") == record["remote_engine_id"]
            and row.get("failed") is False
            and type(row.get("tp_rank")) is int
            and row["tp_rank"] == rank
            and type(row.get("bytes_transferred")) is int
            and row["bytes_transferred"] > 0
            and type(row.get("num_blocks")) is int
            and row["num_blocks"] == sum(map(len, record["remote_block_ids"]))
        ):
            return None
        proofs.append(row)
    return proofs or None


class DisaggregatedPDLab:
    """A single, serialized xPyD Box coordinator. Managed sides never self-resume."""

    reset_items = ("requests", "prefix_cache", "connector")

    def __init__(
        self, prefill, decode_side, lease_id, *, timeout, cleanup_resources, observe_sides=False
    ):
        self.prefill_sides = dict(prefill) if isinstance(prefill, dict) else {P: prefill}
        self.decode_sides = dict(decode_side) if isinstance(decode_side, dict) else {D: decode_side}
        require(
            bool(self.prefill_sides)
            and bool(self.decode_sides)
            and set(self.prefill_sides).isdisjoint(self.decode_sides),
            "PD lab requires non-empty disjoint prefill and decode sides",
        )
        self.prefill_names = tuple(self.prefill_sides)
        self.decode_names = tuple(self.decode_sides)
        self._is_legacy_1p1d = self.prefill_names == (P,) and self.decode_names == (D,)
        self.side_roles = {
            **dict.fromkeys(self.prefill_names, P),
            **dict.fromkeys(self.decode_names, D),
        }
        self.sides = {**self.prefill_sides, **self.decode_sides}
        self.lease_id, self.timeout = lease_id, timeout
        self.cleanup_resources = cleanup_resources
        self._observe_sides = bool(observe_sides)
        self.cleanup_proof = self.proxy = self._identity = None
        self._isolated = False
        self._process = self._owner = None
        first_prefill = self.prefill_sides[self.prefill_names[0]]
        self._auto_bind_modules = bool(getattr(first_prefill.config, "auto_bind_modules", False))
        self._base_targets = set(first_prefill.config.allowed_targets or ())
        self.targets = set(self._base_targets)
        self.graph_sides = frozenset(
            name
            for name, side in self.sides.items()
            if _side_graph_enabled(self.side_roles[name], side)
        )
        self.attempted = set()
        self.loaded = {}
        self.active = {}
        self._active_meta = {}
        self._graph_captured_targets: dict[str, frozenset[str]] = {}
        self._graph_captured_sizes: dict[str, dict[int, frozenset[int]]] = {}
        self._sources = {}
        self._structure_hashes = {}
        self._parent_output = None

    @property
    def isolated(self):
        return self._isolated or (self.proxy is not None and self.proxy.state == "ISOLATED")

    def healthy(self):
        if self.isolated or (self.proxy and not self.proxy.thread.is_alive()):
            return False
        try:
            return all(side.healthy() for side in self.sides.values())
        except OSError:
            return False

    def isolate(self):
        self._isolated = True
        if self.proxy:
            self.proxy.isolate()

    def start(self, deadline):
        if self.attempted:
            raise BoxError("restart_required", "PD restart needs fresh leases and domains")
        try:
            self.graph_sides = frozenset(
                name
                for name, side in self.sides.items()
                if _validate_side_graph_mode(self.side_roles[name], side)
            )
            require(
                not self.graph_sides or self.graph_sides == frozenset(self.decode_names),
                "PD decode instances disagree on graph mode",
            )
            require(
                all(
                    bool(getattr(side.config, "auto_bind_modules", False))
                    == self._auto_bind_modules
                    for side in self.sides.values()
                ),
                "PD instances disagree on auto_bind_modules mode",
            )
            for name, side in self.sides.items():
                self.attempted.add(name)
                side.start(deadline)
                require(
                    _validate_side_graph_mode(self.side_roles[name], side)
                    == (name in self.graph_sides),
                    "PD side graph mode changed during start",
                )
                ranks = side.startup["workers"]
                if self._auto_bind_modules:
                    require(
                        side.config.allowed_modules is None
                        and all(w["managed_modules"] == [] for w in ranks),
                        "PD auto-bind boot must start without managed modules",
                    )
                    modules = set()
                else:
                    modules = set(ranks[0]["managed_modules"])
                    require(
                        bool(modules) and all(set(w["managed_modules"]) == modules for w in ranks),
                        "PD ranks disagree on loaded bindings",
                    )
                if name in self.graph_sides or any("graphs_enabled" in w for w in ranks):
                    require(
                        all(
                            w.get("graphs_enabled") is (name in self.graph_sides)
                            for w in ranks
                        ),
                        "PD workers disagree with configured graph mode",
                    )
                self.loaded[name] = modules
                if hasattr(side, "managed_modules"):
                    side.managed_modules = set(modules)
            first_prefill = self.prefill_sides[self.prefill_names[0]]
            instance_ids = {side._identity.instance_id for side in self.sides.values()}
            if self._auto_bind_modules:
                require(
                    all(
                        side.config.model == first_prefill.config.model
                        for side in self.sides.values()
                    )
                    and len(instance_ids) == len(self.sides),
                    "unresolved PD group binding",
                )
            else:
                all_loaded = set().union(*self.loaded.values())
                require(
                    all(
                        side.config.model == first_prefill.config.model
                        for side in self.sides.values()
                    )
                    and all(
                        set(side.config.allowed_modules)
                        == set(first_prefill.config.allowed_modules)
                        for side in self.sides.values()
                    )
                    and all(
                        self.loaded[n] == self.loaded[self.prefill_names[0]]
                        for n in self.prefill_names
                    )
                    and all(
                        self.loaded[n] == self.loaded[self.decode_names[0]]
                        for n in self.decode_names
                    )
                    and all_loaded == set(first_prefill.config.allowed_modules)
                    and len(instance_ids) == len(self.sides),
                    "unresolved PD group binding",
                )
            self._process, self._owner = first_prefill._process, first_prefill._owner
            self._identity = Identity(uuid4().hex, self.lease_id, "pd", 0, uuid4().hex)
            self._drain(deadline)
            for side in self.sides.values():
                side.workers(deadline)
            engine_ids = {side.engine_id for side in self.sides.values()}
            require(len(engine_ids) == len(self.sides), "ambiguous PD engine identity")
            self._seed_sources(deadline)
            producers = {name: self.prefill_sides[name].engine_id for name in self.prefill_names}
            self.proxy = PDProxy(
                self.prefill_sides,
                self.decode_sides,
                producers,
                self.timeout,
                self.healthy,
                observe_sides=self._observe_sides,
            )
            self.base_url = self.proxy.listen()
            if self._observe_sides:
                self._verify_observer_isolation(deadline)
            self._resume(deadline)
            return self._identity
        except Exception as error:
            self.isolate()
            raise BoxError(
                "restart_required", f"PD preflight rejected ({type(error).__name__})"
            ) from error

    def cleanup(self, deadline):
        if self.cleanup_proof is not None:
            return self.cleanup_proof["domain_empty"]
        self.isolate()
        proof = {}
        try:
            proof["proxy_closed"] = self.proxy is None or self.proxy.close(deadline)
        except Exception:
            proof["proxy_closed"] = False
        for name in (*self.decode_names, *self.prefill_names):
            side = self.sides[name]
            uds = side._uds_path
            try:
                side.cleanup(deadline)
            except Exception:
                proof[name] = {"domain_empty": False}
            else:
                proof[name] = {
                    **(side.cleanup_proof or {"domain_empty": name not in self.attempted}),
                    "uds_closed": uds is None or not uds.exists(),
                }
        try:
            proof["resources"] = self.cleanup_resources(deadline)
        except Exception:
            proof["resources"] = {}
        proof["domain_empty"] = proof["proxy_closed"] is True and all(
            proof[name].get("domain_empty") is True
            and proof[name].get("uds_closed") is True
            and proof["resources"].get(name, {}).get("hbm_released") is True
            and proof["resources"].get(name, {}).get("transport_closed") is True
            for name in self.sides
        )
        self.cleanup_proof = proof
        return proof["domain_empty"]

    def _drain(self, deadline):
        started = monotonic()
        if self.proxy:
            self.proxy.drain(deadline)
        proofs = {}
        for name in (*self.decode_names, *self.prefill_names):
            begin = monotonic()
            proofs[name] = self.sides[name].pause(deadline)
            proofs[name]["seconds"] = monotonic() - begin
        _verify_transfers(
            self.proxy.records if self.proxy else [],
            proofs,
            prefill_names=self.prefill_names,
            decode_names=self.decode_names,
        )
        self.last_drain = {
            name: {**proof, "requests": len(proof["requests"])} for name, proof in proofs.items()
        }
        self.last_drain["seconds"] = monotonic() - started

    def _resume(self, deadline, *, serving=False):
        for side in self.sides.values():
            side.resume(deadline)
        self.proxy.resume(self._identity.generation, serving=serving)

    def _verify_observer_isolation(self, deadline):
        from urllib.parse import urlsplit

        from .http_lab import _http_connection, _read_bounded

        for url in self.proxy.side_urls.values():
            port = urlsplit(url).port
            require(type(port) is int and port > 0, "invalid PD observer port")
            for method, path, body in (
                ("GET", "/is_paused", None),
                ("GET", "/openapi.json", None),
                ("POST", "/v1/chat/completions", b"{}"),
                ("POST", "/v1/completions", b"{}"),
                ("POST", "/collective_rpc", b"{}"),
                ("POST", "/pause?mode=wait", None),
                ("POST", "/resume", None),
                ("POST", "/reset_prefix_cache", None),
                ("POST", "/start_profile", b"{}"),
                ("POST", "/stop_profile", b"{}"),
            ):
                headers = {"Content-Type": "application/json"} if body is not None else {}
                with _http_connection(port, deadline) as channel:
                    channel.request(method, path, body=body, headers=headers)
                    with channel.getresponse() as resp:
                        _read_bounded(resp)
                        require(
                            resp.status == 403,
                            f"PD side observer failed isolation on {method} {path}",
                        )

    @property
    def profiler_active(self) -> bool:
        return any(side.profiler_active for side in self.decode_sides.values())

    def start_profile(self, deadline, cancellation=None) -> None:
        if self.isolated:
            raise BoxError("in_doubt", "PD control plane is isolated")
        if self.profiler_active:
            raise BoxError("invalid_request", "PD profiler session is already active")
        started = []
        try:
            for side in self.decode_sides.values():
                side.start_profile(deadline, cancellation=cancellation)
                started.append(side)
        except BaseException:
            for side in started:
                try:
                    side.stop_profile(deadline, cancellation=cancellation)
                except BaseException:
                    pass
            self.isolate()
            raise

    def stop_profile(self, deadline, cancellation=None) -> None:
        if self.isolated:
            raise BoxError("in_doubt", "PD control plane is isolated")
        if not self.profiler_active:
            raise BoxError("invalid_request", "PD profiler session is not active")
        first_error = None
        for side in self.decode_sides.values():
            if not side.profiler_active:
                continue
            try:
                side.stop_profile(deadline, cancellation=cancellation)
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            self.isolate()
            raise first_error

    @property
    def side_urls(self) -> dict[str, str]:
        return dict(self.proxy.side_urls) if self.proxy is not None else {}

    def is_paused(self, deadline):
        return any(side.is_paused(deadline) for side in self.sides.values())

    def open_cold_serving(self, deadline, *, open_stage=True):
        """Transition a freshly booted cold PD lab from PROBING to SERVING."""
        if self.isolated or self.proxy is None or self.active:
            raise BoxError("in_doubt", "PD cold serving requires a clean booted lab")
        self._drain(deadline)
        self._resume(deadline, serving=True)
        if open_stage:
            require(self.proxy.begin("cold"), "PD cold serving could not open admission stage")

    def set_witness_instrumentation(self, enabled, identity, *, deadline, cancellation=None):
        if (
            type(enabled) is not bool
            or not self._auto_bind_modules
            or self.isolated
            or self._identity != identity
        ):
            raise BoxError("in_doubt", "PD instrumentation switch does not match active service")
        serving = self.proxy is not None and self.proxy.state == "SERVING"
        group_activation = asdict(self._identity)
        results = []
        try:
            self._budget(deadline, cancellation)
            for side in self.sides.values():
                side._active_cancellation = cancellation
            self._drain(deadline)
            for name, side in self.sides.items():
                workers = side.startup["workers"]
                expected = {worker["rank"]: worker["pid"] for worker in workers}
                side_activation = asdict(side._identity)
                replies = side._collective_rpc(
                    "box_set_instrumentation_json",
                    [json.dumps({"identity": side_activation, "enabled": enabled})],
                    deadline=deadline,
                    cancellation=cancellation,
                )
                require(
                    len(replies) == len(expected)
                    and all(
                        isinstance(reply, dict)
                        and type(reply.get("rank")) is int
                        and type(reply.get("pid")) is int
                        and reply.get("identity") == side_activation
                        and type(reply["identity"]["generation"]) is int
                        and reply.get("enabled") is enabled
                        and reply.get("reset_items") == list(side.config.reset_items)
                        for reply in replies
                    )
                    and {reply.get("rank"): reply.get("pid") for reply in replies} == expected,
                    "PD instrumentation switch did not verify every worker",
                )
                for reply in sorted(replies, key=lambda item: item["rank"]):
                    results.append(
                        {
                            "side": name,
                            "rank": reply["rank"],
                            "pid": reply["pid"],
                            "enabled": reply["enabled"],
                            "identity": group_activation,
                            "side_identity": reply["identity"],
                            "reset_items": list(self.reset_items),
                        }
                    )
            self._resume(deadline, serving=serving)
        except BaseException:
            self.isolate()
            raise
        finally:
            for side in self.sides.values():
                side._active_cancellation = None
        return results

    def begin_inference_stage(self, stage):
        return self.proxy.begin(stage)

    def finish_inference_stage(self, stage, deadline, *, audit=None):
        return self.proxy.finish(stage, deadline, audit=audit)

    def request_success_total(self, deadline):
        # Scheduler receipts are checked against *all* proxy admissions at the next barrier.
        return None

    def _group(self):
        return dict(
            group_generation=self._identity.generation,
            proxy_epoch=self.proxy.epoch,
            **{name: asdict(side._identity) for name, side in self.sides.items()},
        )

    def _observe_module(self, command, *, seed=False):
        module = command.payload["module"]
        details, ranks = None, {}
        for name, side in self.sides.items():
            if module not in self.loaded[name]:
                continue
            payload = source_payload(side.config, module) if seed else command.payload
            raw, _ = side._participants.source(
                replace(command, expected=side._identity, payload=payload)
            )
            reply = decode(raw)
            require(reply["code"] == "ok", "PD source unavailable")
            item = reply["details"]
            require(item["registered"] is True, "unregistered PD binding")
            require(
                item.get("patch_stack") == [k for k, sides in self.active.items() if name in sides],
                "PD source patch stack drifted",
            )
            if details is not None:
                require(
                    details["source_hash"] == item["source_hash"]
                    and _fingerprints(details["bindings"]) == _fingerprints(item["bindings"]),
                    "PD source differs across roles",
                )
            else:
                details = item
            previous = self._sources.get((name, module))
            current = (item["source_hash"], item["bindings"])
            if previous is not None:
                require(current == previous, "PD source drifted without a mutation")
            self._sources[name, module] = current
            ranks.update(
                _ranks(name, item, role=None if self._is_legacy_1p1d else self.side_roles[name])
            )
        return details, ranks

    def _seed_sources(self, deadline):
        for module in sorted(set().union(*self.loaded.values())):
            probe = Command(
                "source", uuid4().hex, uuid4().hex, deadline, self._identity, {"module": module}
            )
            details, _ = self._observe_module(probe, seed=True)
            require(details is not None, "unresolved PD module source")

    def _source(self, command):
        if command.payload.get("delta") and any(
            command.payload["module"] in self.loaded[name]
            and not getattr(side.config, "allow_source_deltas", False)
            for name, side in self.sides.items()
        ):
            return receipt(command, self._identity, "restart_required")
        details, ranks = self._observe_module(command)
        if details is None:
            return receipt(command, self._identity, "restart_required")
        return receipt(
            command,
            self._identity,
            "ok",
            phase="observed",
            details={
                **details,
                "patch_stack": list(self.active),
                "participants": ranks,
                "pd_group": self._group(),
            },
        )

    def _uninstall_removed(self, patch_id) -> list[str]:
        keys = list(self.active)
        if not keys or patch_id not in (None, *keys):
            return []
        if patch_id is None:
            return [keys[-1]]
        return keys[keys.index(patch_id) :]

    @staticmethod
    def _is_valid_pd_auto_module(module: str) -> bool:
        return (
            module.startswith("vllm_ascend.")
            and module != "vllm_ascend.distributed.kv_transfer"
            and not module.startswith("vllm_ascend.distributed.kv_transfer.")
        )

    def _build_install_commands(
        self, command, patch_id, edits, side_modules, rebuild, sizes, release_old
    ):
        result = {}
        for name, side in self.sides.items():
            identity = side._identity
            allowed = side_modules[name]
            local = tuple(
                replace(edit, instance_id=identity.instance_id, generation=identity.generation)
                for edit in edits
                if edit.module in allowed
            )
            if local:
                if name in self.graph_sides and not rebuild:
                    raise BoxError(
                        "restart_required",
                        "PD decode graph edits require rebuild=['recapture']",
                    )
                payload = CompoundPatchSpec(patch_id, local).payload()
                if name in self.graph_sides:
                    payload["rebuild"] = ["recapture"]
                    if sizes is not None:
                        payload["sizes"] = list(sizes)
                    if release_old:
                        payload["release_old"] = True
                result[name] = replace(
                    command,
                    expected=identity,
                    payload=payload,
                )
        return result

    def _discover_auto_install_commands(self, command, deadline):
        rebuild, sizes, release_old = install_rebuild(command.payload)
        patch_id, edits = install_specs(command.payload)
        side_modules: dict[str, set[str]] = {name: set() for name in self.sides}
        for edit in edits:
            loaded_on: set[str] = set()
            ref_hash = ref_bindings = None
            for name, side in self.sides.items():
                if edit.module in self.loaded[name]:
                    src_hash, src_bindings = self._sources[name, edit.module]
                    if ref_hash is None:
                        ref_hash, ref_bindings = src_hash, src_bindings
                    else:
                        require(
                            src_hash == ref_hash
                            and _fingerprints(src_bindings) == _fingerprints(ref_bindings),
                            "PD source differs across roles",
                        )
                    loaded_on.add(name)
                    continue
                probe = Command(
                    "source",
                    uuid4().hex,
                    uuid4().hex,
                    deadline,
                    side._identity,
                    source_payload(side.config, edit.module),
                )
                raw, _ = side._participants.source(probe)
                reply = decode(raw)
                if reply["code"] == "ok":
                    item = reply["details"]
                    require(item.get("registered") is False, "PD unregistered module state drift")
                    if ref_hash is None:
                        ref_hash, ref_bindings = item["source_hash"], item["bindings"]
                    else:
                        require(
                            item["source_hash"] == ref_hash
                            and _fingerprints(item["bindings"]) == _fingerprints(ref_bindings),
                            "PD source differs across roles",
                        )
                    loaded_on.add(name)
                else:
                    reason = (reply.get("details") or {}).get("reason", "")
                    if (
                        reply["code"] == "restart_required"
                        and reply["phase"] == "rejected"
                        and reason == f"module {edit.module!r} is not loaded in the worker"
                    ):
                        continue
                    code = (
                        reply["code"]
                        if reply["phase"] == "rejected"
                        and reply["code"]
                        in ("invalid_request", "restart_required", "binding_mismatch")
                        else "restart_required"
                    )
                    raise BoxError(code, reason or "PD module source rejected")
            p_hits = loaded_on & set(self.prefill_names)
            d_hits = loaded_on & set(self.decode_names)
            if (p_hits and p_hits != set(self.prefill_names)) or (
                d_hits and d_hits != set(self.decode_names)
            ):
                raise BoxError(
                    "restart_required",
                    "PD instances of the same role disagree on loaded module",
                )
            if not loaded_on:
                raise BoxError(
                    "restart_required",
                    f"edited PD module {edit.module!r} is not loaded on any side",
                )
            for name in loaded_on:
                side_modules[name].add(edit.module)
        return self._build_install_commands(
            command, patch_id, edits, side_modules, rebuild, sizes, release_old
        )

    def _commands(self, command):
        if command.operation == "install":
            rebuild, sizes, release_old = install_rebuild(command.payload)
            patch_id, edits = install_specs(command.payload)
            has_rebuild_opts = bool(set(command.payload) & {"rebuild", "sizes", "release_old"})
            all_loaded = set().union(*self.loaded.values()) if self.loaded else set()
            if (
                patch_id in self.active
                or (not self._auto_bind_modules and self._parent_output is None)
                or any(
                    edit.action != "edit"
                    or edit.role != "worker"
                    or edit.stage_id is not None
                    or edit.instance_id != self._identity.instance_id
                    or edit.generation != self._identity.generation
                    or (
                        not self._is_valid_pd_auto_module(edit.module)
                        if self._auto_bind_modules
                        else (not edit.targets or edit.module not in all_loaded)
                    )
                    for edit in edits
                )
                or any(
                    (name, mod) not in self._sources
                    for name in self.sides
                    for mod in self.loaded[name]
                )
                or (not self.graph_sides and has_rebuild_opts)
            ):
                return {}
            if self._auto_bind_modules:
                return None
            return self._build_install_commands(
                command, patch_id, edits, self.loaded, rebuild, sizes, release_old
            )
        if command.operation == "uninstall":
            rebuild, sizes = uninstall_rebuild(command.payload)
            has_rebuild_opts = bool(set(command.payload) & {"rebuild", "sizes"})
            removed = self._uninstall_removed(command.payload["patch_id"])
            if not removed or (not self.graph_sides and has_rebuild_opts):
                return {}
            names = [
                name
                for name in self.sides
                if any(name in self.active[pid] for pid in removed)
            ]
            if rebuild and not (set(names) & self.graph_sides):
                raise BoxError(
                    "invalid_request",
                    "uninstall rebuild requires a graph-bearing patch",
                )
            result = {}
            for name in names:
                side_first = next(pid for pid in removed if name in self.active[pid])
                payload = {"patch_id": side_first}
                if name in self.graph_sides and rebuild:
                    payload["rebuild"] = ["recapture"]
                    if sizes is not None:
                        payload["sizes"] = list(sizes)
                result[name] = replace(
                    command,
                    expected=self.sides[name]._identity,
                    payload=payload,
                )
            return result
        return {
            name: replace(command, expected=self.sides[name]._identity) for name in self.sides
        }

    def _budget(self, deadline, cancellation):
        _remaining(deadline, cancellation)
        require(self.healthy(), "PD participant unavailable")
        for side in self.sides.values():
            side.phase_deadline = deadline

    def _mutation(self, command, cancellation):
        try:
            commands = self._commands(command)
        except BoxError as error:
            if error.code in ("invalid_request", "restart_required"):
                return receipt(
                    command, self._identity, error.code, details={"reason": str(error)}
                )
            raise
        if commands == {}:
            return receipt(command, self._identity, "restart_required")
        start = monotonic()
        budget = _remaining(command.deadline, cancellation)
        drain, prepare, commit = (start + budget * f for f in (0.40, 0.65, 0.85))
        serving = self.proxy.state == "SERVING"
        self._drain(drain)
        self._budget(prepare, cancellation)
        if commands is None:
            try:
                commands = self._discover_auto_install_commands(command, prepare)
            except BoxError as error:
                if error.code in ("invalid_request", "restart_required", "binding_mismatch"):
                    self._resume(command.deadline, serving=serving)
                    return receipt(
                        command,
                        self._identity,
                        error.code,
                        details={"reason": str(error), "pd_group": self._group()},
                    )
                raise
            if not commands:
                self._resume(command.deadline, serving=serving)
                return receipt(command, self._identity, "restart_required")
        votes = {
            name: self.sides[name]._participants.prepare(cmd) for name, cmd in commands.items()
        }
        if any(refusal is not None for refusal, _ in votes.values()):
            for name, (_, rejected) in votes.items():
                self.sides[name]._participants.abort_prepare(commands[name], rejected)
            self._resume(command.deadline, serving=serving)
            refusal_code, refusal_details = _prepare_refusal_summary(votes)
            return receipt(
                command,
                self._identity,
                refusal_code,
                details={"pd_group": self._group(), "aborted": True, **refusal_details},
            )
        prepared = monotonic()
        _remaining(prepare, cancellation)
        self._budget(commit, cancellation)
        results = {}
        for name, cmd in commands.items():
            side = self.sides[name]
            raw, identity = side._participants.commit(cmd, side.config.prefix_caching_enabled)
            reply = decode(raw)
            require(reply["code"] == "ok" and identity == _identity_next(cmd), "partial PD commit")
            results[name] = reply["details"]
        committed = monotonic()
        _remaining(commit, cancellation)
        self._budget(command.deadline, cancellation)
        details = self._merge(command, commands, results)
        for name, cmd in commands.items():
            side = self.sides[name]
            side._participants.finalize(cmd)
            side._identity = _identity_next(cmd)
        self._identity = _identity_next(command)
        for side in self.sides.values():
            side.workers(command.deadline)
        self._resume(command.deadline)
        now = monotonic()
        details.update(
            pd_group=self._group(),
            drain=self.last_drain,
            elapsed_seconds=now - start,
            phase_seconds={
                "prepare": prepared - start - self.last_drain["seconds"],
                "commit": committed - prepared,
                "finalize": now - committed,
            },
        )
        return receipt(command, self._identity, "ok", phase="committed", details=details)

    def _merge(self, command, commands, results):
        bindings, hashes, structures, ranks, details = {}, {}, {}, {}, {}
        graph_sig = None
        removed = (
            self._uninstall_removed(command.payload["patch_id"])
            if command.operation == "uninstall"
            else []
        )
        removed_set = set(removed)
        runtime_targets: dict[str, list[str]] = {}
        annotation_writes: dict[str, dict] = {}
        first_bindings_by_side: dict[str, tuple[str, ...]] = {}
        next_graph_captured: dict[str, frozenset[str]] = dict(self._graph_captured_targets)
        next_graph_sizes: dict[str, dict[int, frozenset[int]]] = dict(
            self._graph_captured_sizes
        )
        any_structures = any("structure_hashes" in item for item in results.values())
        all_structures = bool(results) and all(
            isinstance(item.get("structure_hashes"), dict) for item in results.values()
        )
        require(
            not any_structures or all_structures,
            "PD mutating sides disagree on structure_hashes presence",
        )
        for name, side in self.sides.items():
            if name in results:
                item = results[name]
                current_stack = [k for k, roles in self.active.items() if name in roles]
                expected_loaded = set(self.loaded[name])
                removed_fb: set[str] = set()
                if command.operation == "install":
                    patch_id = install_specs(command.payload)[0]
                    expected = [*current_stack, patch_id]
                    if self._auto_bind_modules:
                        side_fb = item.get("first_bindings") or []
                        side_rt = item.get("runtime_targets") or {}
                        side_aw = item.get("annotation_writes") or {}
                        local_mods = {
                            edit.module for edit in install_specs(commands[name].payload)[1]
                        }
                        require(
                            isinstance(side_fb, list)
                            and all(isinstance(m, str) for m in side_fb)
                            and set(side_fb).isdisjoint(self.loaded[name])
                            and set(side_fb) <= local_mods
                            and isinstance(side_rt, dict)
                            and set(side_rt) == local_mods
                            and isinstance(side_aw, dict),
                            "PD auto-bind install did not prove runtime targets",
                        )
                        for mod, targets in side_rt.items():
                            if mod in runtime_targets:
                                require(
                                    runtime_targets[mod] == targets,
                                    "PD runtime_targets disagree across sides",
                                )
                            else:
                                runtime_targets[mod] = list(targets)
                        for mod, writes in side_aw.items():
                            if mod in annotation_writes:
                                require(
                                    annotation_writes[mod] == writes,
                                    "PD annotation_writes disagree across sides",
                                )
                            else:
                                annotation_writes[mod] = writes
                        first_bindings_by_side[name] = tuple(sorted(side_fb))
                        expected_loaded |= set(side_fb)
                elif command.operation == "uninstall":
                    expected_removed = [
                        pid for pid in reversed(removed) if name in self.active[pid]
                    ]
                    require(
                        item.get("removed_patch_ids") == expected_removed,
                        "unexpected PD uninstall",
                    )
                    expected = [pid for pid in current_stack if pid not in removed_set]
                    removed_fb = {
                        mod
                        for pid in removed
                        for mod in self._active_meta.get(pid, {})
                        .get("first_bindings", {})
                        .get(name, ())
                    }
                    expected_loaded -= removed_fb
                else:
                    expected = current_stack
                require(
                    item.get("patch_stack") == expected
                    and item.get("reset_items") == list(side.config.reset_items),
                    "PD side did not prove its stack and reset",
                )
                require(
                    set(item["source_hashes"]) == expected_loaded
                    and set(item["bindings"]) == expected_loaded,
                    "PD module set changed",
                )
                self.loaded[name] = set(expected_loaded)
                if hasattr(side, "managed_modules"):
                    side.managed_modules = set(expected_loaded)
                for mod in removed_fb:
                    self._sources.pop((name, mod), None)
                    self._structure_hashes.pop((name, mod), None)
                side_structures = item.get("structure_hashes")
                if all_structures:
                    require(
                        set(side_structures) == expected_loaded,
                        "PD structure_hashes mismatch",
                    )
                for module in self.loaded[name]:
                    self._sources[name, module] = (
                        item["source_hashes"][module],
                        item["bindings"][module],
                    )
                    if all_structures:
                        self._structure_hashes[name, module] = side_structures[module]
                ranks.update(
                    _ranks(
                        name, item, role=None if self._is_legacy_1p1d else self.side_roles[name]
                    )
                )
                if name in self.graph_sides and command.operation in ("install", "uninstall"):
                    graphs = item.get("graphs")
                    require(
                        isinstance(graphs, dict)
                        and isinstance(graphs.get("captured_sizes"), list)
                        and isinstance(graphs.get("eager_sizes"), list)
                        and all(
                            type(size) is int and size > 0 for size in graphs["captured_sizes"]
                        )
                        and all(
                            type(size) is int and size > 0 for size in graphs["eager_sizes"]
                        ),
                        "PD graph side did not prove graph state",
                    )
                    side_payload = commands[name].payload
                    if side_payload.get("rebuild"):
                        require(
                            bool(graphs["captured_sizes"]),
                            "PD graph side did not capture any sizes",
                        )
                    if side_payload.get("sizes") is not None:
                        require(
                            graphs["captured_sizes"] == sorted(side_payload["sizes"]),
                            "PD graph side captured unexpected sizes",
                        )
                    if command.operation == "install" and side_payload.get("release_old"):
                        require(
                            graphs.get("release_old") is True,
                            "PD graph side did not prove release_old",
                        )
                    if command.operation == "install" or side_payload.get("rebuild"):
                        next_graph_captured[name] = _all_rank_graph_captured_targets(item)
                        next_graph_sizes[name] = _all_rank_graph_captured_sizes(item)
                    sig = (
                        tuple(graphs["captured_sizes"]),
                        tuple(graphs["eager_sizes"]),
                        bool(graphs.get("release_old", False)),
                    )
                    if graph_sig is None:
                        graph_sig = sig
                        details["graphs"] = graphs
                    else:
                        require(
                            sig == graph_sig,
                            "PD graph decode instances disagree on captured graph sizes",
                        )
                elif name not in self.graph_sides:
                    require(
                        item.get("graphs") is None,
                        "unexpected eager PD graph receipt",
                    )
            else:
                expected_abstain_stack = [
                    k for k, roles in self.active.items() if name in roles and k not in removed_set
                ]
                # Re-observe the actual unchanged worker group while admission is closed.
                if self.loaded[name]:
                    for module in self.loaded[name]:
                        source = replace(
                            command,
                            operation="source",
                            operation_id=uuid4().hex,
                            transaction_id=uuid4().hex,
                            expected=side._identity,
                            payload=source_payload(side.config, module),
                        )
                        raw, _ = side._participants.source(source)
                        reply = decode(raw)
                        observed = reply["details"]
                        require(
                            reply["code"] == "ok"
                            and observed.get("registered") is True
                            and observed.get("patch_stack") == expected_abstain_stack,
                            "unsettled abstention",
                        )
                        require(
                            (observed["source_hash"], observed["bindings"])
                            == self._sources[name, module],
                            "PD abstaining binding drifted",
                        )
                        if "structure_hash" in observed:
                            prev_sh = self._structure_hashes.get((name, module))
                            if prev_sh is not None:
                                require(
                                    observed["structure_hash"] == prev_sh,
                                    "PD abstaining structure hash drifted",
                                )
                            self._structure_hashes[name, module] = observed["structure_hash"]
                        for key, value in _ranks(
                            name,
                            observed,
                            abstain=True,
                            role=None if self._is_legacy_1p1d else self.side_roles[name],
                        ).items():
                            row = ranks.setdefault(key, value)
                            row.setdefault("source_hashes", {})[module] = observed["source_hash"]
                            row.setdefault("bindings", {})[module] = observed["bindings"]
                            row.setdefault("code_hashes", {})[module] = _fingerprints(
                                observed["bindings"]
                            )
                else:
                    require(
                        self._auto_bind_modules and not expected_abstain_stack,
                        "unsettled abstention",
                    )
                    for worker in side.startup["workers"]:
                        ranks[f"{name}/workers/rank0:{worker['rank']}"] = {
                            "rank": worker["rank"],
                            "pid": worker["pid"],
                            **({"device": worker["device"]} if "device" in worker else {}),
                            "side": name,
                            **(
                                {"pd_role": self.side_roles[name]}
                                if not self._is_legacy_1p1d
                                else {}
                            ),
                            "dp_rank": 0,
                            "tp_rank": worker["rank"],
                            "abstain": True,
                            "activation_id": side._identity.activation_id,
                        }
            for module in self.loaded[name]:
                digest, proof = self._sources[name, module]
                require(
                    hashes.setdefault(module, digest) == digest
                    and _fingerprints(bindings.setdefault(module, proof)) == _fingerprints(proof),
                    "PD commit disagrees across roles",
                )
                if all_structures:
                    require(
                        (name, module) in self._structure_hashes,
                        "PD structure_hashes missing for loaded module",
                    )
                    sh = self._structure_hashes[name, module]
                    require(
                        structures.setdefault(module, sh) == sh,
                        "PD structure hash disagrees across roles",
                    )
        if command.operation == "install":
            patch_id, edits = install_specs(command.payload)
            require(
                all(hashes[edit.module] == edit.candidate_hash for edit in edits),
                "PD candidate hash mismatch",
            )
            if self._auto_bind_modules:
                new_targets = {
                    f"{mod}:{target}" for mod, ts in runtime_targets.items() for target in ts
                }
                details["runtime_targets"] = runtime_targets
                details["first_bindings"] = sorted(
                    {mod for mods in first_bindings_by_side.values() for mod in mods}
                )
                if annotation_writes:
                    details["annotation_writes"] = annotation_writes
            else:
                new_targets = {
                    f"{edit.module}:{target}" for edit in edits for target in edit.targets
                }
            self.active[patch_id] = tuple(commands)
            self._active_meta[patch_id] = {
                "targets": new_targets,
                "first_bindings": first_bindings_by_side,
                "prev_graph_captured": dict(self._graph_captured_targets),
                "prev_graph_sizes": dict(self._graph_captured_sizes),
            }
            self._graph_captured_targets = next_graph_captured
            self._graph_captured_sizes = next_graph_sizes
            self.targets = set(new_targets)
            details.update(install_summary(command.payload))
        elif command.operation == "uninstall":
            details["removed_patch_ids"] = list(reversed(removed))
            restored_captured = dict(
                self._active_meta.get(removed[0], {}).get("prev_graph_captured", {})
            )
            restored_sizes = dict(
                self._active_meta.get(removed[0], {}).get("prev_graph_sizes", {})
            )
            for pid in removed:
                self.active.pop(pid, None)
                self._active_meta.pop(pid, None)
            if self.active:
                top_pid = next(reversed(self.active))
                self.targets = set(self._active_meta[top_pid]["targets"])
                for name in self.graph_sides:
                    if name in results and commands[name].payload.get("rebuild"):
                        restored_captured[name] = next_graph_captured[name]
                        restored_sizes[name] = next_graph_sizes[name]
                self._graph_captured_targets = restored_captured
                self._graph_captured_sizes = restored_sizes
            else:
                self.targets = set(self._base_targets)
                self._graph_captured_targets = {}
                self._graph_captured_sizes = {}
        return dict(
            details,
            bindings=bindings,
            source_hashes=hashes,
            **({"structure_hashes": structures} if all_structures else {}),
            participants=ranks,
            patch_stack=list(self.active),
            reset_items=list(self.reset_items),
        )

    def _capture_proved_on_side(
        self, s_name: str, item: dict, target: str, sample: dict
    ) -> bool:
        participants = item.get("participants")
        rank_sizes = self._graph_captured_sizes.get(s_name)
        if (
            not self.active
            or s_name not in self.graph_sides
            or not item.get("all_ranks_replayed")
            or not isinstance(participants, dict)
            or not participants
            or not rank_sizes
            or target not in self._graph_captured_targets.get(s_name, frozenset())
            or sample.get("hit") is not False
            or type(sample.get("calls")) is not int
            or sample["calls"] != 0
            or sample.get("witness_uneven", False) is not False
            or not _side_rank_witnesses_zero(participants, target)
            or not all(
                isinstance(row, dict)
                and type(row.get("rank")) is int
                and _has_valid_captured_replays(row, rank_sizes.get(row["rank"]))
                for row in participants.values()
            )
        ):
            return False
        if "compiled_cache_entries" in sample or "triton_launches" in sample:
            return _positive_int(
                sample.get("compiled_cache_entries")
            ) and _side_triton_cache_ready(participants, target)
        return True

    def _probe_pairs(self) -> tuple[tuple[str, str], ...]:
        count = max(len(self.prefill_names), len(self.decode_names))
        return tuple(
            (
                self.prefill_names[i % len(self.prefill_names)],
                self.decode_names[i % len(self.decode_names)],
            )
            for i in range(count)
        )

    def _check(self, command):
        name, options = parse_workload(command, native_http=True)
        if (
            name != "generate"
            or options["multi"]
            or options["stream"]
            or options["observe_targets"]
        ):
            return receipt(command, self._identity, "restart_required")
        deadline = command.deadline
        start = monotonic()
        self._drain(deadline)
        pairs = self._probe_pairs()
        first_output = None
        all_proofs = []
        all_handoffs_ok = True
        records = []
        side_obs = {}
        for idx, (p_name, d_name) in enumerate(pairs):
            pair_cmd = (
                command
                if len(pairs) == 1
                else replace(
                    command,
                    operation_id=f"{command.operation_id}-{idx}",
                    transaction_id=f"{command.transaction_id}-{idx}",
                )
            )
            p_side = self.sides[p_name]
            d_side = self.sides[d_name]
            key = self.proxy.arm(p_name, d_name)
            prefix = native_id(COMPLETION, key)
            pair_commands = {
                p_name: replace(pair_cmd, expected=p_side._identity),
                d_name: replace(pair_cmd, expected=d_side._identity),
            }
            for s_name, side in ((p_name, p_side), (d_name, d_side)):
                require(
                    side._participants.arm(
                        pair_commands[s_name],
                        (key,),
                        allow_unobserved=self._auto_bind_modules and not self.loaded[s_name],
                    )
                    is None,
                    "PD arm refused",
                )
            d_side.workers(deadline, "arm", prefix)
            self._resume(deadline)
            payload = {
                **d_side.config.default_sampling_params,
                **options["sampling_params"],
                "prompt": options["prompts"][0],
                "stream": False,
                "return_token_ids": True,
                "n": 1,
            }
            delivered = []
            record = self.proxy.forward(
                COMPLETION,
                payload,
                deadline,
                lambda raw, stream: delivered.append(json.loads(raw)),
                probe=key,
            )
            records.append(record)
            self._drain(deadline)
            (response,) = delivered
            (choice,) = response["choices"]
            output = dict(
                external_id=key,
                internal_id=response["id"],
                token_ids=choice["token_ids"],
                text=choice["text"],
            )
            require(
                isinstance(output["token_ids"], list)
                and output["token_ids"]
                and all(type(i) is int and i >= 0 for i in output["token_ids"])
                and isinstance(output["text"], str),
                "missing PD output",
            )
            if first_output is None:
                first_output = output
            else:
                require(
                    (output["text"], output["token_ids"])
                    == (first_output["text"], first_output["token_ids"]),
                    "PD probe output diverged across instances",
                )
            observed = d_side.workers(deadline, "finish", prefix)
            pair_proof = _handoff(record, observed)
            if pair_proof is None:
                all_handoffs_ok = False
            else:
                all_proofs.extend(pair_proof)
            for s_name, side in ((p_name, p_side), (d_name, d_side)):
                raw, _ = side._participants.finish(pair_commands[s_name], output, "all_ranks")
                item = decode(raw)["details"]
                require(
                    item["output"] == output and set(item["source_hashes"]) == self.loaded[s_name],
                    "PD observation drift",
                )
                for mod, digest in item["source_hashes"].items():
                    require(digest == self._sources[s_name, mod][0], "PD probe source mismatch")
                all_ranks_replayed = (
                    s_name in self.graph_sides
                    and bool(item["participants"])
                    and all(_has_positive_replays(row) for row in item["participants"].values())
                )
                graph_replayed = all_ranks_replayed and not self.active
                if s_name not in side_obs:
                    side_obs[s_name] = {
                        "participants": dict(item["participants"]),
                        "witnesses": dict(item["witnesses"]),
                        "source_hashes": dict(item["source_hashes"]),
                        "graph_replayed": graph_replayed,
                        "all_ranks_replayed": all_ranks_replayed,
                    }
                else:
                    prev = side_obs[s_name]
                    prev["graph_replayed"] = prev["graph_replayed"] and graph_replayed
                    prev["all_ranks_replayed"] = (
                        prev["all_ranks_replayed"] and all_ranks_replayed
                    )
                    for p_key, p_row in item["participants"].items():
                        if p_key in prev["participants"]:
                            prev["participants"][p_key] = _merge_participant_observation(
                                prev["participants"][p_key], p_row
                            )
                        else:
                            prev["participants"][p_key] = p_row
                    for target, sample in item["witnesses"].items():
                        if target in prev["witnesses"]:
                            prev["witnesses"][target] = _merge_witness_sample(
                                prev["witnesses"][target], sample
                            )
                        else:
                            prev["witnesses"][target] = sample
        ranks, witnesses, hashes = {}, {}, {}
        accepted = all_handoffs_ok and bool(all_proofs)
        role_samples: dict[str, dict[str, list[tuple[dict, bool, bool]]]] = {}
        for s_name in self.sides:
            require(s_name in side_obs, "PD probe missed an enrolled instance")
            item = side_obs[s_name]
            role = self.side_roles[s_name]
            ranks.update(
                _ranks(
                    s_name,
                    item,
                    role=None if self._is_legacy_1p1d else role,
                )
            )
            for mod, digest in item["source_hashes"].items():
                hashes[mod] = digest
            graph_replayed = item["graph_replayed"]
            for target, sample in item["witnesses"].items():
                capture_proved = self._capture_proved_on_side(s_name, item, target, sample)
                role_samples.setdefault(target, {}).setdefault(role, []).append(
                    (sample, graph_replayed, capture_proved)
                )
                previous = witnesses.get(target)
                witnesses[target] = (
                    _merge_witness_sample(previous, sample) if previous else dict(sample)
                )
            for target in self.targets:
                if target.partition(":")[0] in self.loaded[s_name]:
                    accepted &= target in item["witnesses"]
        for target, by_role in role_samples.items():
            mod_name = target.partition(":")[0]
            expected_by_role: dict[str, int] = {}
            for s_name in self.sides:
                if mod_name in self.loaded[s_name]:
                    r = self.side_roles[s_name]
                    expected_by_role[r] = expected_by_role.get(r, 0) + 1
            all_roles = dict.fromkeys((*expected_by_role, *by_role))
            proved_roles = [
                r
                for r in all_roles
                if len(by_role.get(r, ())) == expected_by_role.get(r, len(by_role.get(r, ())))
                and by_role.get(r)
                and all(sample["policy_satisfied"] is True for sample, _, _ in by_role[r])
            ]
            capture_proved_roles = [
                r
                for r in all_roles
                if len(by_role.get(r, ())) == expected_by_role.get(r, len(by_role.get(r, ())))
                and by_role.get(r)
                and all(cp for _, _, cp in by_role[r])
            ]
            replayed_roles = [
                r
                for r in all_roles
                if len(by_role.get(r, ())) == expected_by_role.get(r, len(by_role.get(r, ())))
                and by_role.get(r)
                and all(gr for _, gr, _ in by_role[r])
            ]
            unreached_roles = [
                r
                for r in all_roles
                if len(by_role.get(r, ())) == expected_by_role.get(r, len(by_role.get(r, ())))
                and by_role.get(r)
                and all(
                    not gr
                    and not cp
                    and sample["hit"] is False
                    and sample["calls"] == 0
                    and not sample.get("witness_uneven", False)
                    for sample, gr, cp in by_role[r]
                )
            ]
            any_partial = any(
                r not in proved_roles
                and r not in capture_proved_roles
                and r not in replayed_roles
                and r not in unreached_roles
                for r in all_roles
            )
            satisfied = (bool(proved_roles) or bool(capture_proved_roles)) and not any_partial
            witnesses[target]["policy_satisfied"] = satisfied
            if bool(capture_proved_roles) and not proved_roles and not any_partial:
                witnesses[target]["graph_capture_proved"] = True
            if target in self.targets:
                all_roles_replayed = bool(all_roles) and len(replayed_roles) == len(all_roles)
                if not all_roles_replayed:
                    accepted &= satisfied
        for target in self.targets:
            if target not in role_samples:
                accepted = False
        if not self.active:
            actual = first_output["text"], first_output["token_ids"]
            if self._parent_output is None:
                self._parent_output = actual
            require(
                actual == self._parent_output and accepted,
                "PD parent output or handoff not restored",
            )
        self._resume(deadline, serving=accepted)
        details = dict(
            request_id=command.operation_id,
            witnesses=witnesses,
            participants=ranks,
            witness_policy="all_ranks",
            source_hashes=hashes,
            output=first_output,
            completed=accepted,
            token_count=len(first_output["token_ids"]),
            token_ids_sha256=source_hash(
                json.dumps(first_output["token_ids"], separators=(",", ":"))
            ),
            text_sha256=source_hash(first_output["text"]),
            kv_handoff_witness=all_proofs if all_handoffs_ok else None,
            transfer=records[0],
            **({"transfers": records} if len(records) > 1 else {}),
            pd_group=self._group(),
            drain=self.last_drain,
            elapsed_seconds=monotonic() - start,
        )
        if not accepted:
            # Keep external admission closed. The owner must uninstall and probe the parent.
            return receipt(command, self._identity, "workload_error", details=details)
        return receipt(command, self._identity, "ok", phase="observed", details=details)

    def exchange(self, data, deadline, cancellation):
        try:
            command = Command.parse(data)
            require(
                command.expected == self._identity and command.deadline == deadline,
                "stale PD command",
            )
            self._budget(deadline, cancellation)
            for side in self.sides.values():
                side._active_cancellation = cancellation
            if command.operation == "source":
                result = self._source(command)
            elif command.operation == "check":
                result = self._check(command)
            else:
                result = self._mutation(command, cancellation)
            _remaining(deadline, cancellation)
            require(self.healthy(), "PD group lost before settlement")
            return encode(result)
        except BaseException:
            self.isolate()
            raise
        finally:
            for side in self.sides.values():
                side._active_cancellation = None
