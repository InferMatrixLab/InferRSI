"""Five-interface CPU conformance and failure-isolation tests."""

import gc
from dataclasses import replace
from time import monotonic
from uuid import uuid4

import pytest

from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import MAX_SOURCE_BYTES, Command, decode, source_hash

MODULE = "fixture_model"


def details(receipt, code="ok"):
    assert receipt["code"] == code, receipt["details"]
    return receipt["details"]


def candidate(box, patch_id, *edits, targets=("transform",)):
    current = details(box.source(MODULE))
    identity = box.identity
    source = current["source"]
    for old, new in edits:
        assert old in source
        source = source.replace(old, new, 1)
    return PatchSpec(
        patch_id,
        MODULE,
        identity.instance_id,
        identity.generation,
        current["source_hash"],
        targets,
        source,
    )


def test_five_operations_on_the_same_worker(managed, launch):
    box, owner = managed
    initial = box.identity
    source = details(box.source(MODULE))
    assert source["source_hash"] == source_hash(source["source"])
    assert source["bindings"]["transform"]["verified_aliases"] == 1
    assert source["bindings"]["Model.step"]["verified_aliases"] == 1
    first = details(box.check("run", {"value": 3}))
    assert first["output"]["value"] == [4, 6]
    assert first["output"]["boot_events"] == ["default", "decorator"]
    assert first["output"]["pid"] == owner.process.pid

    a = candidate(
        box,
        "a",
        ("return value + 1", "return value + 10"),
        ("return value * 2", "return value * 3"),
        targets=("transform", "Model.step"),
    )
    install_a = box.install(a, operation_id="install-a")
    assert details(install_a)["patch_stack"] == ["a"]
    assert box.install(a, operation_id="install-a") == install_a
    assert box.install(replace(a, patch_id="else"), operation_id="install-a")["code"] == "conflict"
    after_a = details(box.source(MODULE))
    assert after_a["source"] == a.source
    for name in ("transform", "Model.step"):
        assert after_a["bindings"][name]["binding_id"] == source["bindings"][name]["binding_id"]
        assert after_a["bindings"][name]["code_hash"] != source["bindings"][name]["code_hash"]
    check_a = box.check("run", {"value": 3})
    assert details(check_a)["output"] == {**first["output"], "value": [13, 9]}
    assert details(check_a)["witnesses"][f"{MODULE}:Model.step"] == {"hit": True, "calls": 1}
    assert box.accept_evidence(check_a)
    skipped = details(box.check("skip"))
    assert skipped["completed"] is True
    assert skipped["witnesses"][f"{MODULE}:transform"] == {"hit": False, "calls": 0}

    b = candidate(box, "b", ("return value + 10", "return value + 20"))
    assert details(box.install(b))["patch_stack"] == ["a", "b"]
    check_b = box.check("run", {"value": 3})
    assert details(check_b)["output"] == {**first["output"], "value": [23, 9]}
    independent, _ = launch(b.source)
    cold = details(independent.check("run", {"value": 3}))["output"]
    assert cold["pid"] != first["output"]["pid"]
    assert {**cold, "pid": first["output"]["pid"]} == details(check_b)["output"]
    assert details(box.source(MODULE))["source"] == b.source
    b_activation = box.identity
    assert box.install(a)["code"] == "base_mismatch"
    assert box.identity == b_activation
    assert details(box.source(MODULE))["patch_stack"] == ["a", "b"]
    assert details(box.uninstall())["removed_patch_ids"] == ["b"]
    assert details(box.source(MODULE))["source"] == a.source
    assert details(box.check("run", {"value": 3}))["output"]["value"] == [13, 9]
    assert box.identity.activation_id != check_a["identity"]["activation_id"]
    assert not box.accept_evidence(check_a)
    assert box.diagnostics[-1]["reason"] == "inadmissible_evidence"
    assert box.diagnostics[-1]["operation_id"] == check_a["operation_id"]

    assert details(box.install(replace(b, generation=box.identity.generation)))["patch_stack"] == [
        "a",
        "b",
    ]
    assert details(box.uninstall("a"))["removed_patch_ids"] == ["b", "a"]
    restored = details(box.source(MODULE))
    assert restored["source_hash"] == source["source_hash"]
    assert restored["bindings"] == source["bindings"]
    assert restored["patch_stack"] == []
    assert details(box.check("run", {"value": 3}))["output"]["value"] == [4, 6]

    assert details(box.install(replace(a, generation=box.identity.generation)))["patch_stack"] == [
        "a"
    ]
    current = box.identity
    repeated = details(box.check("run", {"value": 3}))["output"]
    assert repeated["requests"] == 1
    repeated = details(box.check("run", {"value": 3}))["output"]
    assert repeated["cache_hit"] is True and repeated["requests"] == 2
    assert repeated["random"] != first["output"]["random"]
    state = details(box.reset())
    assert state["reset_items"] == ["requests", "prefix_cache", "rng"]
    assert state["patch_stack"] == ["a"]
    assert box.identity.instance_id == initial.instance_id
    assert box.identity.generation == current.generation + 1
    assert details(box.source(MODULE))["bindings"] == after_a["bindings"]
    assert details(box.check("run", {"value": 3}))["output"] == {
        **first["output"],
        "value": [13, 9],
    }

    old_worker = owner.process
    final_check = box.check("run", {"value": 3})
    old_identity = box.identity
    assert details(box.reset("respawn"))["old_domain_empty"] is True
    assert old_worker.poll() is not None
    assert box.identity.instance_id != old_identity.instance_id
    assert box.identity.generation == 0
    final_source = details(box.source(MODULE))
    assert final_source["source"] == source["source"] and final_source["patch_stack"] == []
    assert not box.accept_evidence(final_check)
    assert box.check("skip", expected=old_identity)["code"] == "stale_instance"
    assert box.install(a)["code"] == "stale_instance"


@pytest.mark.parametrize(
    ("old", "new", "targets"),
    [
        ("self.original = 9", "self.original = 10", ("Model.__init__",)),
        ("return value * 2", "self.new_field = value\n        return value * 2", ("Model.step",)),
        ("return value * 2", "return self.original * value", ("Model.step",)),
        ("return value + 1", "return value + newly_imported(value)", ("transform",)),
        (
            "return value + 1",
            "global marker\n    marker = 99\n    return value + 1",
            ("transform",),
        ),
        ("return value + 1", "import math\n    return math.sqrt(value)", ("transform",)),
        ("= default()", "= 8", ("transform",)),
        ("@register", "@other", ("transform",)),
        (
            "return marker + value",
            "marker = 99\n    return marker + value",
            ("read_global",),
        ),
        (
            "return len(namespace) + value",
            "namespace['marker'] = 99\n    return len(namespace) + value",
            ("read_namespace",),
        ),
        ("marker = 0", "marker = 1", ("transform",)),
        ("return value + 1", "yield value + 1", ("transform",)),
    ],
)
def test_unsafe_candidate_does_not_publish_changes(managed, old, new, targets):
    box, _ = managed
    current = box.identity
    baseline = details(box.source(MODULE))
    patch = candidate(box, "unsafe", (old, new), targets=targets)
    assert box.install(patch)["code"] == "restart_required"
    assert box.identity == current
    actual = details(box.source(MODULE))
    assert {k: actual[k] for k in ("source", "bindings", "patch_stack")} == {
        k: baseline[k] for k in ("source", "bindings", "patch_stack")
    }
    assert details(box.check("run", {"value": 3}))["output"]["marker"] == 0


def test_explicit_target_local_capture_round_trip(managed):
    box, _ = managed
    original = details(box.source(MODULE))["bindings"]["transform"]
    patch = candidate(
        box,
        "local",
        ("return value + 1", "def closure():\n        return value + 2\n    return closure()"),
    )
    assert details(box.check("run", {"value": 3}))["output"]["value"] == [4, 6]
    result = box.install(patch)
    if gc.get_freeze_count() and result["code"] == "restart_required":
        assert (
            details(result, "restart_required")["reason"]
            == "cannot enumerate nested objects on this heap"
        )
    else:
        details(result)
        check = details(box.check("run", {"value": 3}))
        assert check["output"]["value"] == [5, 6]
        assert check["witnesses"][f"{MODULE}:transform"] == {"hit": True, "calls": 1}
        details(box.uninstall())
    assert details(box.check("run", {"value": 3}))["output"]["value"] == [4, 6]
    assert details(box.source(MODULE))["bindings"]["transform"] == original


def test_no_change_active_frame_and_binding_drift(managed):
    box, _ = managed
    original = box.identity
    patch = candidate(box, "change", ("return value + 1", "return value + 2"))
    empty = replace(patch, source=details(box.source(MODULE))["source"] + "\n# Comment only\n")
    assert box.install(empty)["code"] == "no_change"
    assert details(box.check("hold"))["output"] is True
    assert box.install(patch)["code"] == "unsafe_point"
    assert box.identity == original
    assert details(box.check("release"))["output"] is True
    assert details(box.install(patch))["patch_stack"] == ["change"]
    assert box.check("break_binding")["code"] == "binding_mismatch"
    assert box.source(MODULE)["code"] == "binding_mismatch"
    assert box.uninstall()["code"] == "binding_mismatch"
    assert details(box.reset("respawn"))["patch_stack"] == []


def test_rollback_restores_code_and_state(managed):
    box, _ = managed
    original = details(box.source(MODULE))
    before = details(box.check("run", {"value": 3}))["output"]
    patch = candidate(box, "fault", ("return value + 1", "return value + 2"))
    current = box.identity
    details(box.check("arm_failure", "rollback"))
    assert details(box.install(patch), "rolled_back")["patch_stack"] == []
    assert box.identity.generation == current.generation + 1
    actual = details(box.source(MODULE))
    assert actual["source"] == original["source"] and actual["bindings"] == original["bindings"]
    after = details(box.check("run", {"value": 3}))["output"]
    assert after["requests"] == 2 and after["cache_hit"] is True
    assert after["random"] != before["random"]
    assert after["value"] == before["value"]


def test_endpoint_lost_after_write_requires_owner_cleanup(managed, monkeypatch):
    box, owner = managed
    patch = candidate(box, "fatal", ("return value + 1", "return value + 2"))
    details(box.check("arm_failure", "exit"))
    old = box.identity
    interrupted = box.install(patch, operation_id="fatal")
    assert interrupted["code"] == "in_doubt"
    assert box.install(patch, operation_id="fatal") == interrupted
    assert box.identity == old and box.isolated
    assert box.source(MODULE)["code"] == "in_doubt"
    cleanup = owner.cleanup
    monkeypatch.setattr(owner, "cleanup", lambda _: False)
    assert box.reset("respawn")["code"] == "in_doubt"
    assert owner.launches == 1
    monkeypatch.setattr(owner, "cleanup", cleanup)
    assert details(box.reset("respawn"))["old_domain_empty"] is True
    assert box.identity.instance_id != old.instance_id
    assert details(box.check("run", {"value": 3}))["output"]["value"] == [4, 6]


def test_bad_wire_frames_are_structured_and_worker_survives(managed):
    box, owner = managed
    command = Command(
        "check",
        "raw",
        uuid4().hex,
        monotonic() + 5,
        box.identity,
        {
            "workload": "skip",
            "input": 19,
        },
    )
    data = command.wire()

    def raw(payload):
        return decode(owner.exchange(payload, monotonic() + 5, None))["code"]

    assert raw(data.replace(b'"input":19', b'"input":1e400')) == "malformed"
    assert raw(data.replace(b'"schema_version":1', b'"schema_version":2')) == "unsupported_version"
    assert raw(data.replace(b'"schema_version":1', b'"schema_version":1,"schema_version":1')) == (
        "malformed"
    )
    assert raw(b'{"schema_version":1,"dead') == "malformed"
    patch = candidate(box, "big", ("return value + 1", "return value + 2"))
    assert box.install(replace(patch, source="x" * (MAX_SOURCE_BYTES + 1)))["code"] == "oversize"
    assert details(box.check("skip"))["completed"] is True


def test_exchange_in_doubt_preserves_box_error_reason(managed, monkeypatch):
    from inferrsi.box.protocol import BoxError

    box, owner = managed

    def raise_in_doubt(_data, _deadline, _cancel):
        raise BoxError("in_doubt", "workers/rank0:binding_mismatch(a managed declaration changed)")

    monkeypatch.setattr(owner, "exchange", raise_in_doubt)
    result = box.check("skip")
    assert result["code"] == "in_doubt"
    assert "binding_mismatch" in result["details"]["reason"]
    assert "a managed declaration changed" in result["details"]["reason"]


def test_participant_group_finish_includes_worker_error_reason():
    from dataclasses import asdict

    from inferrsi.box.protocol import BoxError, Command, Identity, encode, receipt
    from inferrsi.box.repos.vllm_common.participants import Participants

    ident = Identity("inst-1", "lease-1", "worker-0", 1, "act-1")
    cmd = Command("check", "op-1", "tx-1", monotonic() + 10, ident, {})
    bad_reply = encode(
        receipt(
            cmd,
            ident,
            "binding_mismatch",
            phase="rejected",
            details={"reason": "a managed declaration changed"},
        )
    )

    class _StubGroup(Participants):
        def __init__(self):
            pass

        def call(self, action, *args):
            assert action == "finish"
            return {
                "workers/rank0": {
                    "result": bad_reply,
                    "role": "worker",
                    "rank": 0,
                    "pid": 1,
                    "identity": asdict(ident),
                }
            }

    with pytest.raises(BoxError) as exc_info:
        _StubGroup().finish(cmd, {"text": "ok"}, "any_rank")
    assert exc_info.value.code == "in_doubt"
    assert "workers/rank0:binding_mismatch(a managed declaration changed)" in str(exc_info.value)


def test_in_doubt_diagnostic_reasons_are_bounded_below_wire_limit(managed, monkeypatch):
    from dataclasses import asdict

    from inferrsi.box.protocol import (
        MAX_MESSAGE_BYTES,
        BoxError,
        Command,
        Identity,
        encode,
        receipt,
    )
    from inferrsi.box.repos.vllm_common.participants import Participants

    ident = Identity("inst-1", "lease-1", "worker-0", 1, "act-1")
    cmd = Command("check", "op-1", "tx-1", monotonic() + 10, ident, {})
    huge_reason = "x" * 10_000
    bad_reply = encode(
        receipt(
            cmd,
            ident,
            "binding_mismatch",
            phase="rejected",
            details={"reason": huge_reason},
        )
    )

    class _LargeGroup(Participants):
        def __init__(self):
            pass

        def call(self, action, *args):
            return {
                f"workers/rank{rank}": {
                    "result": bad_reply,
                    "role": "worker",
                    "rank": rank,
                    "pid": rank + 1,
                    "identity": asdict(ident),
                }
                for rank in range(32)
            }

    with pytest.raises(BoxError) as exc_info:
        _LargeGroup().finish(cmd, {"text": "ok"}, "any_rank")
    assert len(str(exc_info.value)) <= 2200
    assert str(exc_info.value).endswith("...")

    box, owner = managed
    monkeypatch.setattr(
        owner,
        "exchange",
        lambda _d, _dl, _c: (_ for _ in ()).throw(BoxError("in_doubt", "y" * 20_000)),
    )
    result = box.check("skip")
    assert result["code"] == "in_doubt"
    assert len(result["details"]["reason"]) == 4096
    assert result["details"]["reason"].endswith("...")
    assert len(encode(result)) < MAX_MESSAGE_BYTES


def test_rollback_preserves_bounded_exception_reason_and_participant_commit_errors(managed):
    from dataclasses import asdict

    from inferrsi.box.kernel.transaction import _rollback_reason
    from inferrsi.box.protocol import (
        MAX_MESSAGE_BYTES,
        BoxError,
        Command,
        Identity,
        encode,
        receipt,
    )
    from inferrsi.box.repos.vllm_common.participants import (
        _MAX_COMMIT_ERROR_ENTRIES,
        _MAX_PARTICIPANT_REASON_CHARS,
        _collect_commit_errors,
    )

    # 1. Single-participant live commit exception (e.g. NameError in default expression)
    #    must surface the exception type and message in rolled_back details.reason.
    box, _ = managed
    bad_patch = candidate(
        box,
        "name-error",
        (
            "def read_namespace(value):\n"
            "    namespace = globals()\n"
            "    return len(namespace) + value\n",
            "def read_namespace(value):\n"
            "    namespace = globals()\n"
            "    return len(namespace) + value\n\n"
            "def _bad_helper(x=UNDEFINED_ROLLBACK_SYMBOL):\n"
            "    return x\n",
        ),
        targets=(),
    )
    rolled = box.install(bad_patch)
    assert rolled["code"] == "rolled_back", rolled
    assert rolled["phase"] == "rolled_back"
    assert not box.isolated
    reason = rolled["details"]["reason"]
    assert "NameError" in reason and "UNDEFINED_ROLLBACK_SYMBOL" in reason
    assert len(reason) <= 256

    # 2. _rollback_reason bounds oversized / multiline / broken-__str__ exceptions and BoxErrors.
    huge_exc = NameError("line1\n" + ("z" * 1000))
    bounded = _rollback_reason(huge_exc)
    assert bounded.startswith("NameError: line1 ")
    assert "\n" not in bounded and len(bounded) == 256 and bounded.endswith("...")
    assert _rollback_reason(BoxError("deadline_exceeded", "expired")) == (
        "deadline_exceeded: expired"
    )
    assert _rollback_reason(BoxError("unsafe_point", "unsafe_point")) == "unsafe_point"

    class _BrokenStrError(RuntimeError):
        def __str__(self):
            raise RuntimeError("boom")

    assert _rollback_reason(_BrokenStrError()) == "_BrokenStrError"

    # 3. _collect_commit_errors captures protocol rolled_back replies (frame["error"] is None)
    #    alongside RPC transport errors, skips healthy committed ranks, and bounds size/count.
    ident = Identity("inst-1", "lease-1", "worker-0", 1, "act-1")
    cmd = Command("install", "op-2", "tx-2", monotonic() + 10, ident, {})
    ok_reply = receipt(cmd, ident, "ok", phase="committed", details={"patch_stack": []})
    rb_reply = receipt(
        cmd,
        ident,
        "rolled_back",
        phase="rolled_back",
        details={"reason": "NameError: name 'MissingMeta' is not defined"},
    )
    committed = {
        "workers/rank0": {"error": None},
        "workers/rank1": {"error": None},
        "workers/rank2": {"error": "rebuild_failed"},
    }
    replies = {"workers/rank0": rb_reply, "workers/rank1": ok_reply}
    errors = _collect_commit_errors(committed, replies)
    assert errors == {
        "workers/rank0": "rolled_back: NameError: name 'MissingMeta' is not defined",
        "workers/rank2": "rebuild_failed",
    }

    # Oversized multi-rank failure stays strictly bounded below MAX_MESSAGE_BYTES.
    many_committed = {f"workers/rank{i}": {"error": None} for i in range(32)}
    huge_rb = receipt(
        cmd,
        ident,
        "rolled_back",
        phase="rolled_back",
        details={"reason": "q" * 10_000},
    )
    many_replies = {f"workers/rank{i}": huge_rb for i in range(32)}
    many_errors = _collect_commit_errors(many_committed, many_replies)
    assert len(many_errors) == _MAX_COMMIT_ERROR_ENTRIES + 1
    assert "__truncated__" in many_errors
    assert "16 additional" in many_errors["__truncated__"]
    for key, val in many_errors.items():
        if key != "__truncated__":
            assert len(val) == _MAX_PARTICIPANT_REASON_CHARS and val.endswith("...")
    assert len(encode({"commit_errors": many_errors, "id": asdict(ident)})) < MAX_MESSAGE_BYTES

    # 4. End-to-end Participants.mutate() rollback path preserves worker rolled_back reason
    #    in doc["details"]["commit_errors"] even when frame["error"] is None.
    from inferrsi.box.repos.vllm_common.participants import Participants

    next_ident = Identity("inst-1", "lease-1", "worker-0", 2, "tx-2")
    commit_rb = encode(
        receipt(
            cmd,
            next_ident,
            "rolled_back",
            phase="rolled_back",
            details={"reason": "NameError: name 'MissingMeta' is not defined"},
        )
    )
    reversed_ok = encode(
        receipt(
            cmd,
            next_ident,
            "rolled_back",
            phase="rolled_back",
            details={
                "reason": "group commit reversed",
                "restored_request_state": True,
                "patch_stack": [],
                "reset_items": ["kv"],
                "bindings": {"mod": {"fn": {
                    "binding_id": "b1", "code_hash": "a" * 64, "verified_aliases": 0,
                }}},
                "source_hashes": {"mod": "b" * 64},
            },
        )
    )

    class _RollbackGroup(Participants):
        def __init__(self):
            pass

        def call(self, action, *args):
            base = {
                "role": "worker",
                "rank": 0,
                "pid": 11,
                "device": "npu:0",
                "identity": asdict(next_ident),
                "operation_id": cmd.operation_id,
                "transaction_id": cmd.transaction_id,
                "error": None,
            }
            if action == "prepare":
                return {"workers/rank0": {**base, "result": {"authorized": cmd.transaction_id}}}
            if action == "commit":
                return {"workers/rank0": {**base, "result": commit_rb}}
            if action == "rollback":
                return {"workers/rank0": {**base, "result": reversed_ok}}
            raise AssertionError(f"unexpected action {action}")

    raw_doc, settled = _RollbackGroup().mutate(
        cmd, cache_enabled=False, reset_cache=lambda: True, isolated=lambda: False
    )
    doc = decode(raw_doc)
    assert settled == next_ident
    assert doc["code"] == "rolled_back" and doc["phase"] == "rolled_back"
    assert doc["details"]["commit_errors"] == {
        "workers/rank0": "rolled_back: NameError: name 'MissingMeta' is not defined"
    }
