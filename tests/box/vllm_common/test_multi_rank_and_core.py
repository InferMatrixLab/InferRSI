"""Atomic worker-group transactions, witnesses, and fail-closed core-role refusal on native HTTP."""

import json
from dataclasses import asdict, replace
from threading import Event
from time import monotonic
from types import SimpleNamespace

import pytest
from test_native_http_lab import (
    FIXTURE_DIR,
    MODULE,
    TARGET,
    _fixture_state,
    _launch_http,
    _ok,
    _patch,
    _status,
    _visible,
)

from inferrsi.box.patch import CompoundPatchSpec, PatchSpec, SourceDelta
from inferrsi.box.protocol import BoxError, Command, Identity, decode, encode, receipt, source_hash
from inferrsi.box.repos.vllm_common import http_lab
from inferrsi.box.repos.vllm_common.participants import (
    Participants,
    class_witness_disagrees,
    class_witness_rejection,
)
from inferrsi.harness.records.box_transactions import AttemptTransactions


def test_two_rank_delta_preflight_and_reversal(tmp_path):
    parent = (FIXTURE_DIR / "native_fixture.py").read_text(encoding="utf-8")
    old = "return value + 1"
    new = "def local(): return value + 6\n    return local()"
    start = parent.encode().index(old.encode())
    delta = SourceDelta(((start, start + len(old), new),), source_hash(parent.replace(old, new, 1)))
    lab, box = _launch_http(
        tmp_path, "Ascend", ranks=2, enable_prefix_caching=False,
        source_bases={MODULE: parent}, frozen_captures=True,
    )
    try:
        source = _ok(box.source(MODULE))
        assert "source" not in source
        identity = box.identity
        patch = PatchSpec("edit", MODULE, identity.instance_id, identity.generation,
                          source["source_hash"], ("render_token",), delta)
        result = box.install(patch, operation_id="stale-delta")
        assert result["code"] == "base_mismatch", result
        assert box.identity == identity and _ok(box.source(MODULE))["patch_stack"] == []
        _visible(lab, [1, 2])
        assert box.install(replace(patch, patch_id="commit-fault"))["code"] == "rolled_back"
        _visible(lab, [1, 2])
        _ok(box.install(replace(patch, generation=box.identity.generation)))
        _visible(lab, [6, 7])
        _ok(box.uninstall())
        _visible(lab, [1, 2])
    finally:
        assert box.close()


def test_worker_multi_rank_compound_and_core_role_refusal(tmp_path):
    lab, box = _launch_http(tmp_path, "Cuda", ranks=4)
    try:
        pids = {worker["pid"] for worker in lab.startup["workers"]}
        assert len(pids) == 4
        worker_patch = _patch(box, "worker-edit")
        before = _ok(box.source(MODULE))["bindings"]["render_token"]["code_hash"]
        installed = _ok(box.install(worker_patch))
        ranks = installed["participants"]
        assert set(ranks) == {f"workers/rank{rank}" for rank in range(4)}
        assert all(ranks[f"workers/rank{rank}"]["abstain"] is False for rank in range(4))
        assert (
            len(
                {
                    ranks[f"workers/rank{rank}"]["code_hashes"][MODULE]["render_token"]
                    for rank in range(4)
                }
            )
            == 1
        )
        assert installed["bindings"][MODULE]["render_token"]["code_hash"] != before
        _visible(lab, [6, 7])
        _ok(box.uninstall())
        _visible(lab, [1, 2])

        # EngineCore role edits fail closed cleanly without isolating the live service.
        core_src = box.source(MODULE, role="core")
        assert core_src["code"] == "restart_required" and core_src["phase"] == "rejected"
        core_patch = PatchSpec(
            patch_id="core-edit",
            module=MODULE,
            targets=("core_value",),
            source=_ok(box.source(MODULE))["source"].replace(
                "return value\n", "return value + 20\n", 1
            ),
            base_hash=_ok(box.source(MODULE))["source_hash"],
            instance_id=box.identity.instance_id,
            generation=box.identity.generation,
            role="core",
        )
        core_inst = box.install(core_patch)
        assert core_inst["code"] == "restart_required" and core_inst["phase"] == "rejected"
        assert not box.isolated
        _visible(lab, [1, 2])

        # Worker-only compound transaction installs, survives reset_state, and uninstalls cleanly.
        compound = CompoundPatchSpec("compound", (_patch(box, "worker"),))
        installed = _ok(box.install(compound))
        assert installed["patch_stack"] == ["compound"]
        assert {edit["module"] for edit in installed["edits"]} == {MODULE}
        _visible(lab, [6, 7])
        _ok(box.reset())
        _visible(lab, [6, 7])
        _ok(box.uninstall("compound"))
        _visible(lab, [1, 2])
    finally:
        assert box.close()


def test_sparse_rank_witness_and_zero_control(tmp_path):
    lab, box = _launch_http(tmp_path, "Cuda", ranks=4)
    try:
        check = {"prompt": "sparse", "sampling_params": {"max_tokens": 2}}
        witness = _ok(box.check("generate", check))["witnesses"][TARGET]
        assert witness["total_calls"] == 4
        assert witness["min_calls"] == 0
        assert witness["ranks_hit"] == [1, 3]
        assert witness["expected_ranks"] == [0, 1, 2, 3]
        assert witness["witness_uneven"] is True
        assert witness["policy_satisfied"] is True
        witness = _ok(
            box.check(
                "generate",
                {
                    **check,
                    "witness_policy": "all_ranks",
                },
            )
        )["witnesses"][TARGET]
        assert witness["policy_satisfied"] is False
        witness = _ok(box.check("tokenize", {"prompt": "negative"}))["witnesses"][TARGET]
        assert witness["total_calls"] == 0
        assert witness["witness_uneven"] is False
    finally:
        assert box.close()


def test_preflight_refusal_and_partial_commit_reversal(tmp_path):
    lab, box = _launch_http(tmp_path, "Cuda", ranks=4, enable_prefix_caching=False)
    try:
        patch = _patch(box, "valid")
        refused = box.install(patch, operation_id="preflight-no")
        assert (refused["code"], refused["phase"]) == ("restart_required", "rejected")
        assert refused["details"]["participants"]["workers/rank1"]["phase"] == "rejected"
        assert not box.isolated
        _visible(lab, [1, 2])
        reversed_group = box.install(replace(patch, patch_id="commit-fault"))
        assert reversed_group["code"] == "rolled_back", reversed_group
        assert reversed_group["phase"] == "rolled_back"
        assert reversed_group["identity"]["generation"] == refused["identity"]["generation"] + 1
        assert reversed_group["details"]["restored_request_state"] is True
        [failure] = reversed_group["details"]["failure_diagnostics"]["entries"]
        assert (failure["phase"], failure["rank"], failure["code"]) == ("commit", 0, "worker_error")
        assert set(reversed_group["details"]["participants"]) == {
            f"workers/rank{rank}" for rank in range(4)
        }
        assert not box.isolated
        _visible(lab, [1, 2])
        _ok(box.install(_patch(box, "after-fault")))
        _visible(lab, [6, 7])
    finally:
        assert box.close()


@pytest.mark.parametrize(("fault", "phase", "reason", "fields"), [
    ("inner-mismatch", "commit", "field_mismatch", ["operation_id", "transaction_id"]),
    ("inner-decode", "commit", "decode_error", []),
    ("inner-in-doubt", "prepare", "participant_in_doubt", []),
    ("cancel-fault", "cancel_prepare", "field_mismatch", ["result"]),
    ("finalize-fault", "finalize", "field_mismatch", ["result"]),
])
def test_mutation_failure_diagnostics_use_the_bound_rank(tmp_path, fault, phase, reason, fields):
    _, box = _launch_http(tmp_path, "Ascend", ranks=2)
    try:
        before = box.identity
        result = box.install(_patch(box, "valid"), operation_id=fault)
        assert (result["code"], result["phase"]) == ("in_doubt", "in_doubt")
        assert box.identity == before and box.isolated
        diagnostics = result["details"]["failure_diagnostics"]
        assert diagnostics["omitted_count"] == 0
        [item] = diagnostics["entries"]
        assert (item["rank"], item["role"], item["phase"], item["reason"]) == (
            1, "worker", phase, reason,
        )
        assert item["mismatched_fields"] == fields
        assert item["operation_id"] == fault
        assert item["transaction_id"] == result["transaction_id"]
    finally:
        assert box.close()


def test_malformed_rollback_proof_preserves_commit_failure(tmp_path):
    _, box = _launch_http(tmp_path, "Ascend", ranks=2, enable_prefix_caching=False)
    try:
        before = box.identity
        result = box.install(_patch(box, "valid"), operation_id="malformed-rollback")
        assert (result["code"], result["phase"]) == ("in_doubt", "in_doubt")
        entries = result["details"]["failure_diagnostics"]["entries"]
        assert [(row["phase"], row["rank"], row["code"], row["mismatched_fields"])
                for row in entries] == [
            ("rollback", 1, "conflict", ["bindings"]),
            ("commit", 0, "worker_error", []),
        ]
        assert box.identity == before and box.isolated
    finally:
        assert box.close()


@pytest.mark.parametrize(("phase", "expiry"), [
    ("commit", "cancellation"), ("commit", "deadline"), ("rollback", "cancellation"),
])
def test_completed_worker_reply_after_expiry_is_archived(tmp_path, monkeypatch, phase, expiry):
    _, box = _launch_http(tmp_path, "Ascend", ranks=2, enable_prefix_caching=False)
    try:
        patch = _patch(box, "commit-fault" if phase == "rollback" else "late")
        (tmp_path / "attempt").mkdir()
        transactions = AttemptTransactions(tmp_path, "attempt", "attempt-id")
        box.transaction_recorder = transactions
        cancellation = Event()
        read, clock = http_lab._read_bounded, http_lab.monotonic
        before = box.identity

        with monkeypatch.context() as context:
            def read_phase(response, *, limit):
                raw = read(response, limit=limit)
                try:
                    results = json.loads(raw).get("results", [])
                except (ValueError, AttributeError):
                    return raw
                if results and all(
                    isinstance(row, dict) and row.get("phase") == phase for row in results
                ):
                    if expiry == "cancellation":
                        cancellation.set()
                    else:
                        context.setattr(http_lab, "monotonic", lambda: clock() + 120)
                return raw

            context.setattr(http_lab, "_read_bounded", read_phase)
            result = box.install(patch, operation_id=f"late-{phase}", cancellation=cancellation)
        assert result["code"] == result["phase"] == "in_doubt"
        assert box.identity == before and box.isolated
        state = _fixture_state(tmp_path)
        assert state["commit_rpc_calls"] == 1
        assert state["finalize_rpc_calls"] == 0
        references, uncertain = transactions.snapshot()
        assert uncertain and [row["event"] for row in references] == ["dispatch", "late", "settled"]
        [late_ref] = [row for row in references if row["event"] == "late"]
        assert late_ref["transaction_id"] == result["transaction_id"]
        late = json.loads((tmp_path / late_ref["path"]).read_bytes())
        ranks = [0] if phase == "rollback" else [0, 1]
        assert late["late_rpc"] == {"phase": phase, "ranks": ranks, "omitted_count": 0}
        if phase == "rollback":
            diagnostics = result["details"]["failure_diagnostics"]
            assert late["failure_diagnostics"] == diagnostics
            assert [(row["phase"], row["rank"], row["code"], row["mismatched_fields"])
                    for row in diagnostics["entries"]] == [
                ("rollback", 1, "conflict", ["rank"]),
                ("commit", 0, "worker_error", []),
            ]
        else:
            assert "failure_diagnostics" not in late
    finally:
        assert box.close()


def test_three_replies_from_one_worker_count_both_discarded_frames(monkeypatch):
    identity = Identity("instance", "lease", "worker", 0, "parent")
    command = Command("reset_state", "op", "txn", monotonic() + 5, identity, {})
    expected = asdict(identity)
    frame = {
        "pid": 10, "rank": 0, "device": "0", "role": "worker", "phase": "prepare",
        "operation_id": "op", "transaction_id": "txn", "requested": expected,
        "identity": expected, "result": None, "error": None,
    }
    lab = SimpleNamespace(
        _active_cancellation=None, _collective_rpc=lambda *_args, **_kwargs: [frame] * 3,
    )
    monkeypatch.setattr(http_lab.os, "getpgid", lambda _pid: 42, raising=False)
    group = http_lab._HttpWorkerGroup(lab, {0: {"pid": 10, "device": "0"}}, 42, 1)

    with pytest.raises(BoxError, match="participant did not settle") as error:
        group.call("prepare", command, valid_identities=(expected,))
    diagnostics = error.value.failure_diagnostics
    assert diagnostics["omitted_count"] == 2
    [entry] = diagnostics["entries"]
    assert (entry["rank"], entry["reason"], entry["mismatched_fields"]) == (
        0, "field_mismatch", ["pid"],
    )


@pytest.mark.parametrize(
    "case", ["missing-rank", "repeated-rank", "wrong-pid", "stale-transaction"]
)
def test_invalid_rank_reply_isolates_and_respawn_rebinds(case, tmp_path):
    lab, box = _launch_http(tmp_path, "Cuda", ranks=4)
    try:
        before = {worker["pid"] for worker in lab.startup["workers"]}
        failed = box.source(MODULE, operation_id=case)
        assert failed["code"] == "in_doubt"
        if case == "repeated-rank":
            [entry] = failed["details"]["failure_diagnostics"]["entries"]
            assert (entry["rank"], entry["reason"], entry["mismatched_fields"]) == (
                1, "field_mismatch", ["rank"],
            )
        assert box.source(MODULE)["code"] == "in_doubt"
        assert _status(lab, "/tokenize", {"prompt": "closed"}) == 503
        assert _ok(box.reset("respawn"))["old_domain_empty"]
        after = {worker["pid"] for worker in lab.startup["workers"]}
        assert before.isdisjoint(after)
        _visible(lab, [1, 2])
    finally:
        assert box.close()


def test_structural_fingerprints_and_partial_commit_undo(tmp_path):
    lab, box = _launch_http(
        tmp_path, "Cuda", ranks=4, enable_prefix_caching=False, structural=True
    )
    try:
        parent = _ok(box.source(MODULE))
        old_hash = parent["structure_hash"]

        def patch(name):
            worker = _patch(box, name)
            body = worker.source.replace("return value + 6", "return structural_helper(value)")
            source = (
                body
                + """\n
STRUCTURAL_TABLE = dict(zip(("z", "b", "k"), range(3)))

def structural_helper(value, choices=STRUCTURAL_TABLE):
    return value + len(choices)
"""
            )
            return replace(worker, targets=(), source=source)

        rejected = box.install(patch("refused"), operation_id="preflight-no")
        assert rejected["code"] == "restart_required"
        assert _ok(box.source(MODULE))["structure_hash"] == old_hash
        assert box.install(patch("commit-fault"))["code"] == "rolled_back"
        assert _ok(box.source(MODULE))["structure_hash"] == old_hash
        _visible(lab, [1, 2])

        installed = _ok(box.install(patch("structural")))
        structure = installed["structure_hashes"][MODULE]
        assert structure != old_hash
        assert {
            proof["structure_hashes"][MODULE]
            for label, proof in installed["participants"].items()
            if label.startswith("workers/")
        } == {structure}
        _visible(lab, [3, 4])
        assert box.uninstall(operation_id="uninstall-fault")["code"] == "rolled_back"
        assert _ok(box.source(MODULE))["structure_hash"] == structure
        _visible(lab, [3, 4])
        _ok(box.uninstall())
        assert _ok(box.source(MODULE))["structure_hash"] == old_hash
        _visible(lab, [1, 2])

        assert box.install(patch("undo-loss"))["code"] == "in_doubt"
        assert box.source(MODULE)["code"] == "in_doubt"
        assert _status(lab, "/tokenize", {"prompt": "closed"}) == 503
    finally:
        assert box.close()


@pytest.mark.parametrize("non_tail", [False, True])
def test_partial_rank_instance_repairs_reverse_in_the_worker(tmp_path, non_tail):
    lab, box = _launch_http(
        tmp_path, "Cuda", ranks=2, enable_prefix_caching=False, structural=True
    )
    try:

        def repair(name):
            worker = _patch(box, name)
            base = _ok(box.source(MODULE))["source"]
            fields = ["self.base_offset = 0", "self.extra = 5"]
            if non_tail:
                fields.reverse()
            source = base.replace("self.base_offset = 0", "\n        ".join(fields)).replace(
                "return token + self.base_offset", "return token + self.base_offset + self.extra"
            )
            return replace(worker, source=source, targets=(), repairs={"TokenLayer": {}})

        before = _ok(box.source(MODULE))["structure_hash"]
        if non_tail:
            refused = box.install(repair("dependent"), operation_id="dependent-store")
            assert refused["code"] == "restart_required", refused
            assert set(refused["details"]["participants"]) == {"workers/rank1"}
            assert _ok(box.source(MODULE))["structure_hash"] == before
            _visible(lab, [1, 2])
            # Each retry requires the inserted field to be absent on every rank.
        fault = box.install(repair("commit-fault"))
        assert fault["code"] == "rolled_back", fault
        assert _ok(box.source(MODULE))["structure_hash"] == before
        _visible(lab, [1, 2])
        installed = _ok(box.install(repair("installed")))
        assert set(installed["participants"]) == {"workers/rank0", "workers/rank1"}
        for rank in range(2):
            assert installed["participants"][f"workers/rank{rank}"]["instance_repairs"] == {
                f"{MODULE}:TokenLayer.__init__": {"instances": 1, "field_writes": 1},
            }
        _visible(lab, [6, 7])
        assert box.uninstall(operation_id="uninstall-fault")["code"] == "rolled_back"
        _visible(lab, [6, 7])
        _ok(box.uninstall())
        _visible(lab, [1, 2])
        assert _ok(box.source(MODULE))["structure_hash"] == before
    finally:
        assert box.close()


def test_dataclass_tail_fields_settle_on_two_workers(tmp_path):
    lab, box = _launch_http(
        tmp_path, "Cuda", ranks=2, enable_prefix_caching=False, structural=True
    )
    try:
        baseline = _ok(box.source(MODULE))
        source = baseline["source"].replace(
            "    offset: int = field(default=0)\n",
            "    offset: int = field(default=0)\n"
            "    limit: int | None = None\n"
            "    cache: dict = field(default_factory=dict)\n",
        ).replace(
            "return token + self.offset",
            "return token + self.offset + (5 if self.limit is None else self.limit)"
            " + len(self.cache)",
        )

        def edit(name):
            return replace(_patch(box, name), source=source, targets=())

        denied = box.install(edit("denied"), operation_id="preflight-no")
        assert denied["code"] == "restart_required" and not box.isolated, denied
        failed = box.install(edit("commit-fault"))
        assert failed["code"] == "rolled_back" and not box.isolated, failed
        assert _ok(box.source(MODULE))["structure_hash"] == baseline["structure_hash"]
        _visible(lab, [1, 2])

        result = _ok(box.install(edit("dataclass")))
        assert set(result["participants"]) == {"workers/rank0", "workers/rank1"}
        for rank in result["participants"].values():
            assert rank["instance_repairs"] == {
                f"{MODULE}:TokenMetadata.__init__": {"instances": 1, "field_writes": 2},
            }
        _visible(lab, [6, 7])
        _ok(box.uninstall())
        _visible(lab, [1, 2])
        assert _ok(box.source(MODULE))["structure_hash"] == baseline["structure_hash"]

        lost = box.install(edit("undo-loss"))
        assert lost["code"] == "in_doubt" and box.isolated, lost
        assert _status(lab, "/tokenize", {"prompt": "closed"}) == 503
    finally:
        assert box.close()


def test_two_worker_annotation_witness_and_rollback(tmp_path, monkeypatch):
    lab, box = _launch_http(
        tmp_path, "Cuda", ranks=2, enable_prefix_caching=False, structural=True,
    )
    try:
        parent = box.identity
        baseline = _ok(box.source(MODULE))
        candidate = baseline["source"].replace("offset: int = field(default=0)",
                                                "offset: int | None = field(default=0)")
        mutation = replace(_patch(box, "existing-annotation"), source=candidate, targets=())
        call = http_lab._HttpWorkerGroup.call

        def conflicting_witness(group, action, command, *args, **kwargs):
            frames = call(group, action, command, *args, **kwargs)
            if action == "prepare":
                result = frames["workers/rank1"]["result"]
                assert "class_witness" in result
                result["class_witness"] = "a" * 64
            return frames

        with monkeypatch.context() as context:
            context.setattr(http_lab._HttpWorkerGroup, "call", conflicting_witness)
            refused = box.install(mutation)
        assert (refused["code"], refused["phase"]) == ("binding_mismatch", "rejected"), refused
        assert box.identity == parent and not box.isolated
        assert _fixture_state(tmp_path).get("commit_rpc_calls", 0) == 0

        failed = box.install(replace(mutation, patch_id="commit-fault"))
        assert failed["code"] == "rolled_back" and not box.isolated, failed
        assert _ok(box.source(MODULE))["structure_hash"] == baseline["structure_hash"]
        _visible(lab, [1, 2])

        installed = _ok(box.install(replace(mutation, generation=box.identity.generation)))
        assert installed["annotation_writes"] == {
            MODULE: {"TokenMetadata.offset": ["class", "field", "constructor"]},
        }
        assert len(installed["participants"]) == 2
        _ok(box.uninstall())
        assert _ok(box.source(MODULE))["structure_hash"] == baseline["structure_hash"]
    finally:
        assert box.close()


@pytest.mark.parametrize("rejected_role", ["worker", "core"])
def test_class_witness_disagreement_is_scoped_to_the_participant_role(rejected_role):
    parent = Identity("w", "lease", "test", 0, "parent")
    command = Command("install", "operation", "transaction", monotonic() + 10, parent, {})
    refusal = encode(receipt(command, parent, "restart_required"))
    rejected = {"other": {"role": rejected_role, "result": {"rejection": refusal}}}
    prepared = {"first": {"role": "worker", "result": {"class_witness": "a" * 64}},
                **rejected}
    assert class_witness_disagrees(prepared, rejected, refusal) is (rejected_role == "worker")



def test_class_witness_rejection_keeps_the_refusing_rank_reason():
    parent = Identity("w", "lease", "test", 0, "parent")
    command = Command("install", "operation", "transaction", monotonic() + 10, parent, {})
    refusal = encode(receipt(command, parent, "restart_required", details={
        "reason": "class guard inputs require restart",
    }))
    result = decode(class_witness_rejection(command, {
        "workers/rank1": {"result": {"rejection": refusal}},
    }))
    assert result["code"] == "binding_mismatch"
    assert result["details"]["prepare_refusals"] == {
        "workers/rank1": "class guard inputs require restart",
    }


@pytest.mark.parametrize("invalid_details", [None, []])
def test_class_witness_rejection_tolerates_missing_refusal_diagnostics(invalid_details):
    parent = Identity("w", "lease", "test", 0, "parent")
    command = Command("install", "operation", "transaction", monotonic() + 10, parent, {})
    refusal = receipt(command, parent, "restart_required")
    if invalid_details is None:
        del refusal["details"]
    else:
        refusal["details"] = invalid_details
    result = decode(class_witness_rejection(command, {
        "workers/rank1": {"result": {"rejection": encode(refusal)}},
    }))
    assert result["code"] == "binding_mismatch"
    assert "prepare_refusals" not in result["details"]


def test_class_and_runtime_proofs_use_the_same_participant_module_keys(monkeypatch):
    parent = Identity("w", "lease", "test", 0, "parent")
    command = Command("install", "operation", "transaction", monotonic() + 10, parent, {})
    settled = replace(parent, generation=1, activation_id=command.transaction_id)
    frames = {"worker": {"role": "worker"}, "core": {"role": "core"}}
    controller = Participants(None)
    monkeypatch.setattr(controller, "_evidence", lambda *_: {label: {} for label in frames})
    proofs = {
        label: receipt(command, settled, "ok", phase="committed", details={
            "patch_stack": ["patch"],
            "source_hashes": {"model": "a" * 64},
            "bindings": {"model": {}},
            "runtime_targets": {"model": ["run"] if label == "worker" else []},
            "first_bindings": ["model"],
            **({"annotation_writes": {"model": {"Fields.total": ["class"]}}}
               if label == "core" else {}),
        })
        for label in frames
    }
    details = controller._mutation_receipt(command, frames, proofs, "ok", settled)["details"]
    assert details["runtime_targets"] == {"model": ["run"], "core@model": []}
    assert details["first_bindings"] == ["core@model", "model"]
    assert details["annotation_writes"] == {"core@model": {"Fields.total": ["class"]}}


def test_participants_mutation_receipt_preserves_empty_structure_hashes(monkeypatch):
    parent = Identity("w", "lease", "test", 1, "parent")
    command = Command(
        "uninstall", "op-un", "tx-un", monotonic() + 10, parent, {"patch_id": "p1"}
    )
    settled = replace(parent, generation=2, activation_id=command.transaction_id)
    frames = {
        "workers/rank0": {"role": "worker", "rank": 0},
        "workers/rank1": {"role": "worker", "rank": 1},
    }
    controller = Participants(None)
    monkeypatch.setattr(controller, "_evidence", lambda *_: {label: {} for label in frames})

    # Uninstalling the sole first-bound module emits an explicit empty structure_hashes dict.
    empty_proofs = {
        label: receipt(command, settled, "ok", phase="committed", details={
            "patch_stack": [],
            "removed_patch_ids": ["p1"],
            "source_hashes": {},
            "bindings": {},
            "structure_hashes": {},
        })
        for label in frames
    }
    details = controller._mutation_receipt(command, frames, empty_proofs, "ok", settled)["details"]
    assert details["structure_hashes"] == {}

    # When workers omit structure_hashes, the aggregated receipt continues to omit it.
    omitted_proofs = {
        label: receipt(command, settled, "ok", phase="committed", details={
            "patch_stack": [],
            "removed_patch_ids": ["p1"],
            "source_hashes": {},
            "bindings": {},
        })
        for label in frames
    }
    omitted = controller._mutation_receipt(
        command, frames, omitted_proofs, "ok", settled
    )["details"]
    assert "structure_hashes" not in omitted

    # Disagreement on presence of structure_hashes across ranks fails closed.
    mixed = {
        "workers/rank0": empty_proofs["workers/rank0"],
        "workers/rank1": omitted_proofs["workers/rank1"],
    }
    with pytest.raises(BoxError) as exc:
        controller._mutation_receipt(command, frames, mixed, "ok", settled)
    assert exc.value.code == "in_doubt"
