"""Atomic worker-group transactions, witnesses, and fail-closed core-role refusal on native HTTP."""

from dataclasses import replace

import pytest
from test_native_http_lab import (
    MODULE,
    TARGET,
    _launch_http,
    _ok,
    _patch,
    _status,
    _visible,
)

from inferrsi.box.patch import CompoundPatchSpec, PatchSpec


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
        assert box.install(patch, operation_id="preflight-no")["code"] == "restart_required"
        assert not box.isolated
        _visible(lab, [1, 2])
        reversed_group = box.install(replace(patch, patch_id="commit-fault"))
        assert reversed_group["code"] == "rolled_back", reversed_group
        assert set(reversed_group["details"]["participants"]) == {
            f"workers/rank{rank}" for rank in range(4)
        }
        assert not box.isolated
        _visible(lab, [1, 2])
        _ok(box.install(_patch(box, "after-fault")))
        _visible(lab, [6, 7])
    finally:
        assert box.close()


@pytest.mark.parametrize(
    "case", ["missing-rank", "repeated-rank", "wrong-pid", "stale-transaction"]
)
def test_invalid_rank_reply_isolates_and_respawn_rebinds(case, tmp_path):
    lab, box = _launch_http(tmp_path, "Cuda", ranks=4)
    try:
        before = {worker["pid"] for worker in lab.startup["workers"]}
        assert box.source(MODULE, operation_id=case)["code"] == "in_doubt"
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
