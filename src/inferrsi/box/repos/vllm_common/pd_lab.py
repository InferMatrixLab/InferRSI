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
from .config import parse_workload
from .http_lab import _remaining
from .participants import _fingerprints, _identity_next
from .pd_proxy import COMPLETION, PDProxy, matches, native_id, require

P, D = "prefill", "decode"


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


def _side_graph_enabled(name: str, side) -> bool:
    args = _side_engine_args(side)
    if args.get("enforce_eager", True) is not False:
        return False
    return name == D and valid_decode_compilation_config(args.get("compilation_config"))


def _validate_side_graph_mode(name: str, side) -> bool:
    args = _side_engine_args(side)
    enforce_eager = args.get("enforce_eager", True)
    require(type(enforce_eager) is bool, "PD enforce_eager must be a boolean")
    if enforce_eager:
        return False
    require(name == D, "PD prefill must remain eager")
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


def _ranks(side, details, *, abstain=False):
    return {
        f"{side}/workers/rank0:{row['rank']}": {
            **row,
            "side": side,
            "dp_rank": 0,
            "tp_rank": row["rank"],
            "abstain": abstain,
        }
        for row in details["participants"].values()
    }


def _verify_transfers(records, receipts):
    """Join independently generated engine IDs and native request IDs, including random suffixes."""
    sent = dict(receipts[P]["requests"])
    received = dict(receipts[D]["requests"])
    require(len(records) == len(sent) == len(received), "unaccounted PD traffic")
    by_producer = {row["remote_request_id"]: key for key, row in received.items()}
    require(len(by_producer) == len(received), "duplicate PD remote_request_id")
    for record in records:
        p_id = record["p_req_id"]
        d_id = by_producer.get(p_id)
        offered = sent.pop(p_id, {})
        require(
            record["remote_engine_id"] == receipts[P]["engine_id"]
            and offered.get("finished_sending") is True
            and offered.get("offered_blocks") == sum(map(len, record["remote_block_ids"]))
            and matches(d_id, record["d_prefix"])
            and record.get("d_req_id", d_id) == d_id,
            "stale PD transfer",
        )
        row = received.pop(d_id)
        require(
            row["failed"] is False
            and row.get("external_tokens", 0) > 0
            and row["consumed"] is True
            and row["status"] in ("FINISHED_STOPPED", "FINISHED_LENGTH_CAPPED"),
            "failed, cancelled or recomputed PD transfer",
        )
        record["d_req_id"] = d_id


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
    """A single, serialized search-only Box. The two Labs never self-resume."""

    reset_items = ("requests", "prefix_cache", "connector")

    def __init__(self, prefill, decode_side, lease_id, *, timeout, cleanup_resources):
        self.sides = {P: prefill, D: decode_side}
        self.lease_id, self.timeout = lease_id, timeout
        self.cleanup_resources = cleanup_resources
        self.cleanup_proof = self.proxy = self._identity = None
        self._isolated = False
        self._process = self._owner = None
        self.targets = set(prefill.config.allowed_targets or ())
        self.graph_sides = frozenset(
            name for name, side in self.sides.items() if _side_graph_enabled(name, side)
        )
        self.attempted = set()
        self.loaded = {}
        self.active = {}
        self._sources = {}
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
                if _validate_side_graph_mode(name, side)
            )
            for name, side in self.sides.items():
                self.attempted.add(name)
                side.start(deadline)
                require(
                    _validate_side_graph_mode(name, side) == (name in self.graph_sides),
                    "PD side graph mode changed during start",
                )
                ranks = side.startup["workers"]
                modules = frozenset(ranks[0]["managed_modules"])
                require(
                    modules and all(set(w["managed_modules"]) == modules for w in ranks),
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
            prefill, decode_side = self.sides.values()
            require(
                prefill.config.model == decode_side.config.model
                and self.loaded[P] | self.loaded[D] == set(prefill.config.allowed_modules)
                and prefill._identity.instance_id != decode_side._identity.instance_id,
                "unresolved PD group binding",
            )
            self._process, self._owner = prefill._process, prefill._owner
            self._identity = Identity(uuid4().hex, self.lease_id, "pd", 0, uuid4().hex)
            self._drain(deadline)
            for side in self.sides.values():
                side.workers(deadline)
            require(prefill.engine_id != decode_side.engine_id, "ambiguous PD engine identity")
            self._seed_sources(deadline)
            self.proxy = PDProxy(
                prefill, decode_side, prefill.engine_id, self.timeout, self.healthy
            )
            self.base_url = self.proxy.listen()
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
        for name in (D, P):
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
            and proof["resources"][name].get("transport_closed") is True
            for name in (P, D)
        )
        self.cleanup_proof = proof
        return proof["domain_empty"]

    def _drain(self, deadline):
        started = monotonic()
        if self.proxy:
            self.proxy.drain(deadline)
        proofs = {}
        for name in (D, P):
            begin = monotonic()
            proofs[name] = self.sides[name].pause(deadline)
            proofs[name]["seconds"] = monotonic() - begin
        _verify_transfers(self.proxy.records if self.proxy else [], proofs)
        self.last_drain = {
            name: {**proof, "requests": len(proof["requests"])} for name, proof in proofs.items()
        }
        self.last_drain["seconds"] = monotonic() - started

    def _resume(self, deadline, *, serving=False):
        for side in self.sides.values():
            side.resume(deadline)
        self.proxy.resume(self._identity.generation, serving=serving)

    def is_paused(self, deadline):
        return any(side.is_paused(deadline) for side in self.sides.values())

    def begin_inference_stage(self, stage):
        return self.proxy.begin(stage)

    def finish_inference_stage(self, stage, deadline):
        return self.proxy.finish(stage, deadline)

    def request_success_total(self, deadline):
        # Scheduler receipts are checked against *all* proxy admissions at the next barrier.
        return None

    def _group(self):
        return dict(
            group_generation=self._identity.generation,
            proxy_epoch=self.proxy.epoch,
            **{name: asdict(side._identity) for name, side in self.sides.items()},
        )

    def _observe_module(self, command):
        module = command.payload["module"]
        details, ranks = None, {}
        for name, side in self.sides.items():
            if module not in self.loaded[name]:
                continue
            raw, _ = side._participants.source(replace(command, expected=side._identity))
            reply = decode(raw)
            require(reply["code"] == "ok", "PD source unavailable")
            item = reply["details"]
            require(item["registered"] is True, "unregistered PD binding")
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
            ranks.update(_ranks(name, item))
        return details, ranks

    def _seed_sources(self, deadline):
        for module in sorted(self.loaded[P] | self.loaded[D]):
            probe = Command(
                "source", uuid4().hex, uuid4().hex, deadline, self._identity, {"module": module}
            )
            details, _ = self._observe_module(probe)
            require(details is not None, "unresolved PD module source")

    def _source(self, command):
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

    def _commands(self, command):
        if command.operation == "install":
            rebuild, sizes, release_old = install_rebuild(command.payload)
            patch_id, edits = install_specs(command.payload)
            has_rebuild_opts = bool(set(command.payload) & {"rebuild", "sizes", "release_old"})
            if (
                self.active
                or self._parent_output is None
                or any(
                    not edit.targets
                    or edit.action != "edit"
                    or edit.role != "worker"
                    or edit.stage_id is not None
                    or edit.instance_id != self._identity.instance_id
                    or edit.generation != self._identity.generation
                    or edit.module not in self.loaded[P] | self.loaded[D]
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
            result = {}
            for name, side in self.sides.items():
                identity = side._identity
                local = tuple(
                    replace(edit, instance_id=identity.instance_id, generation=identity.generation)
                    for edit in edits
                    if edit.module in self.loaded[name]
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
        if command.operation == "uninstall":
            rebuild, sizes = uninstall_rebuild(command.payload)
            has_rebuild_opts = bool(set(command.payload) & {"rebuild", "sizes"})
            if (
                not self.active
                or command.payload["patch_id"] not in (None, *self.active)
                or (not self.graph_sides and has_rebuild_opts)
            ):
                return {}
            names = next(iter(self.active.values()))
            if rebuild and not (set(names) & self.graph_sides):
                raise BoxError(
                    "invalid_request",
                    "uninstall rebuild requires a graph-bearing patch",
                )
            patch_id = command.payload["patch_id"]
            result = {}
            for name in names:
                payload = {"patch_id": patch_id}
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
        if not commands:
            return receipt(command, self._identity, "restart_required")
        start = monotonic()
        budget = _remaining(command.deadline, cancellation)
        drain, prepare, commit = (start + budget * f for f in (0.40, 0.65, 0.85))
        serving = self.proxy.state == "SERVING"
        self._drain(drain)
        self._budget(prepare, cancellation)
        votes = {
            name: self.sides[name]._participants.prepare(cmd) for name, cmd in commands.items()
        }
        if any(refusal is not None for refusal, _ in votes.values()):
            for name, (_, rejected) in votes.items():
                self.sides[name]._participants.abort_prepare(commands[name], rejected)
            self._resume(command.deadline, serving=serving)
            return receipt(
                command,
                self._identity,
                "restart_required",
                details={"pd_group": self._group(), "aborted": True},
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
        bindings, hashes, ranks, details = {}, {}, {}, {}
        for name, side in self.sides.items():
            if name in results:
                item = results[name]
                expected = [k for k, roles in self.active.items() if name in roles]
                if command.operation == "install":
                    expected = [install_specs(command.payload)[0]]
                elif command.operation == "uninstall":
                    require(item.get("removed_patch_ids") == expected, "unexpected PD uninstall")
                    expected = []
                require(
                    item.get("patch_stack") == expected
                    and item.get("reset_items") == list(side.config.reset_items),
                    "PD side did not prove its stack and reset",
                )
                require(
                    set(item["source_hashes"]) == self.loaded[name]
                    and set(item["bindings"]) == self.loaded[name],
                    "PD module set changed",
                )
                for module in self.loaded[name]:
                    self._sources[name, module] = (
                        item["source_hashes"][module],
                        item["bindings"][module],
                    )
                ranks.update(_ranks(name, item))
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
                    details["graphs"] = graphs
                elif name not in self.graph_sides:
                    require(
                        item.get("graphs") is None,
                        "unexpected eager PD graph receipt",
                    )
            else:
                # Re-observe the actual unchanged worker group while admission is closed.
                for module in self.loaded[name]:
                    source = replace(
                        command,
                        operation="source",
                        operation_id=uuid4().hex,
                        transaction_id=uuid4().hex,
                        expected=side._identity,
                        payload={"module": module},
                    )
                    raw, _ = side._participants.source(source)
                    reply = decode(raw)
                    observed = reply["details"]
                    require(
                        reply["code"] == "ok"
                        and observed.get("registered") is True
                        and observed.get("patch_stack") == [],
                        "unsettled abstention",
                    )
                    require(
                        (observed["source_hash"], observed["bindings"])
                        == self._sources[name, module],
                        "PD abstaining binding drifted",
                    )
                    for key, value in _ranks(name, observed, abstain=True).items():
                        row = ranks.setdefault(key, value)
                        row.setdefault("source_hashes", {})[module] = observed["source_hash"]
                        row.setdefault("bindings", {})[module] = observed["bindings"]
                        row.setdefault("code_hashes", {})[module] = _fingerprints(
                            observed["bindings"]
                        )
            for module in self.loaded[name]:
                digest, proof = self._sources[name, module]
                require(
                    hashes.setdefault(module, digest) == digest
                    and _fingerprints(bindings.setdefault(module, proof)) == _fingerprints(proof),
                    "PD commit disagrees across roles",
                )
        if command.operation == "install":
            patch_id, edits = install_specs(command.payload)
            require(
                all(hashes[edit.module] == source_hash(edit.source) for edit in edits),
                "PD candidate hash mismatch",
            )
            self.active[patch_id] = tuple(commands)
            self.targets = {f"{edit.module}:{target}" for edit in edits for target in edit.targets}
            details.update(install_summary(command.payload))
        elif command.operation == "uninstall":
            details["removed_patch_ids"] = list(self.active)
            self.active.clear()
            self.targets = set(self.sides[P].config.allowed_targets)
        return dict(
            details,
            bindings=bindings,
            source_hashes=hashes,
            participants=ranks,
            patch_stack=list(self.active),
            reset_items=list(self.reset_items),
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
        key = self.proxy.arm()
        prefix = native_id(COMPLETION, key)
        commands = {
            name: replace(command, expected=side._identity) for name, side in self.sides.items()
        }
        for name, side in self.sides.items():
            require(side._participants.arm(commands[name], (key,)) is None, "PD arm refused")
        decoder = self.sides[D]
        decoder.workers(deadline, "arm", prefix)
        self._resume(deadline)
        payload = {
            **decoder.config.default_sampling_params,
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
        observed = decoder.workers(deadline, "finish", prefix)
        proof = _handoff(record, observed)
        ranks, witnesses, hashes = {}, {}, {}
        accepted = proof is not None
        for name, side in self.sides.items():
            raw, _ = side._participants.finish(commands[name], output, "all_ranks")
            item = decode(raw)["details"]
            require(
                item["output"] == output and set(item["source_hashes"]) == self.loaded[name],
                "PD observation drift",
            )
            ranks.update(_ranks(name, item))
            for mod, digest in item["source_hashes"].items():
                require(digest == self._sources[name, mod][0], "PD probe source mismatch")
                hashes[mod] = digest
            graph_replayed = (
                name in self.graph_sides
                and not self.active
                and bool(item["participants"])
                and all(_has_positive_replays(row) for row in item["participants"].values())
            )
            for target, sample in item["witnesses"].items():
                if target in self.targets and not graph_replayed:
                    accepted &= sample["policy_satisfied"] is True
                previous = witnesses.get(target)
                if previous:
                    require(
                        previous["code_hash"] == sample["code_hash"], "PD witness binding drift"
                    )
                    calls = previous["calls"] + sample["calls"]
                    merged = dict(
                        sample,
                        calls=calls,
                        hit=calls > 0,
                        policy_satisfied=previous["policy_satisfied"]
                        and sample["policy_satisfied"],
                    )
                    if "replay_calls" in sample or "replay_calls" in previous:
                        merged["eager_calls"] = previous.get(
                            "eager_calls", previous["calls"]
                        ) + sample.get("eager_calls", sample["calls"])
                        merged["replay_calls"] = previous.get("replay_calls", 0) + sample.get(
                            "replay_calls", 0
                        )
                        merged["capture_calls"] = previous.get("capture_calls", 0) + sample.get(
                            "capture_calls", 0
                        )
                    sample = merged
                witnesses[target] = sample
            for target in self.targets:
                if target.partition(":")[0] in self.loaded[name]:
                    accepted &= target in item["witnesses"]
        if not self.active:
            actual = output["text"], output["token_ids"]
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
            output=output,
            completed=accepted,
            token_count=len(output["token_ids"]),
            token_ids_sha256=source_hash(json.dumps(output["token_ids"], separators=(",", ":"))),
            text_sha256=source_hash(output["text"]),
            kv_handoff_witness=proof,
            transfer=record,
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
