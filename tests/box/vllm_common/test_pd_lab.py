"""Barrier, admission and transfer failures independent of accelerator hardware."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from inferrsi.box.protocol import BoxError
from inferrsi.box.repos.vllm_ascend.pd import PDHttpSide
from inferrsi.box.repos.vllm_common.pd_lab import (
    D,
    DisaggregatedPDLab,
    P,
    _handoff,
    _verify_transfers,
)
from inferrsi.box.repos.vllm_common.pd_proxy import COMPLETION, PDProxy, _PDStream


def test_gap_drains_and_admission_is_generation_bound():
    proxy = PDProxy(None, None, "engine", 3, lambda: True)
    offered, consume = Event(), Event()
    deadline = monotonic() + 5
    url = proxy.listen() + COMPLETION
    proxy.resume(1, serving=True)
    assert proxy.begin("first")

    def gap(path, body, deadline, deliver, key, generation):
        offered.set()
        assert consume.wait(3)
        deliver(b"done", False)
        return {"ext_id": key, "group_generation": generation}

    def request():
        with urlopen(Request(url, data=b"{}"), timeout=4) as response:
            return response.read()

    proxy._transfer = gap
    try:
        with ThreadPoolExecutor(2) as pool:
            admitted = pool.submit(request)
            assert offered.wait(3)
            finish = pool.submit(proxy.finish, "first", deadline)
            with proxy.condition:
                assert proxy.condition.wait_for(lambda: proxy.stage is None, timeout=1)
            try:
                assert proxy.active == 1 and not finish.done() and proxy.completed == 0
                with pytest.raises(HTTPError) as caught:
                    request()
                assert caught.value.code == 503
            finally:
                consume.set()
            assert admitted.result() == b"done" and finish.result() == 1
        proxy.drain(deadline)
        assert proxy.state == "QUIESCED" and proxy.records[0]["ext_id"].startswith("pd-g1-")
        key = proxy.arm()
        proxy.resume(1)
        with pytest.raises(HTTPError) as caught:
            request()
        assert caught.value.code == 503
        proxy.forward(COMPLETION, {}, deadline, lambda *_: None, probe=key)
        with pytest.raises(BoxError, match="unarmed"):
            proxy.forward(COMPLETION, {}, deadline, lambda *_: None, probe=key)
        proxy.drain(deadline)
        proxy.resume(2, serving=True)
        assert proxy.begin("next")
        with pytest.raises(BoxError, match="closed"):
            proxy.forward(COMPLETION, {}, deadline, lambda *_: None, stage="first")
        assert proxy.finish("next", deadline) == 0
    finally:
        assert proxy.close(deadline)


@pytest.mark.parametrize("error", [BrokenPipeError, ConnectionResetError, KeyboardInterrupt])
def test_disconnect_or_coordinator_exit_cannot_credit_a_request(error):
    proxy = PDProxy(None, None, "engine", 3, lambda: True)
    proxy.resume(1, serving=True)
    assert proxy.begin("stage")

    def lost(*args):
        raise error

    proxy._transfer = lost
    with pytest.raises(error):
        proxy.forward(COMPLETION, {}, monotonic() + 1, None, stage="stage")
    assert proxy.state == "ISOLATED"
    assert not proxy.records and proxy.completed == proxy.active == 0
    with pytest.raises(BoxError):
        proxy.resume(2, serving=True)


def test_stream_requires_the_current_request_and_terminal_frame():
    tracker = _PDStream("cmpl-current")
    with pytest.raises(BoxError):
        tracker.feed(b'data: {"id":"cmpl-old","choices":[{"finish_reason":"stop"}]}\n')
    tracker = _PDStream("cmpl-current")
    tracker.feed(b'data: {"id":"cmpl-current","choices":[{"finish_reason":"stop"}]}\n')
    assert not tracker.completed
    tracker.feed(b"data: [DONE]\n")
    tracker.finish()
    assert tracker.completed


@pytest.mark.parametrize("fault", ["noop", "ignored_flag", "expired", "replay", "wrong_engine"])
def test_http_200_cannot_prove_connector_reset(tmp_path, fault):
    side = object.__new__(PDHttpSide)
    side.config = SimpleNamespace(pd_role="kv_producer")
    side.sequence, side.engine_id = 4, "producer"
    side._uds_path = tmp_path / "v.sock"
    side._active_cancellation = None
    side._pause_and_quiesce = lambda *args, **kwargs: None
    side.workers = lambda *args: {}
    path = tmp_path / "pull.json"
    row = dict(
        version=1,
        sequence=5,
        role="kv_producer",
        engine_id="producer",
        failure=None,
        requests={},
        clean=True,
        pending=dict.fromkeys(
            (
                "send",
                "recv",
                "batch",
                "recv_info",
                "owners",
                "owned_blocks",
                "delayed",
                "renewed",
                "finished",
            ),
            0,
        ),
    )
    path.write_text(json.dumps(row))

    def reset(method, route, **kwargs):
        assert method == "POST" and route.endswith("?reset_external=true")
        assert not path.exists()
        if fault == "expired":
            row["failure"] = "expired"
        elif fault == "replay":
            row["sequence"] -= 1
        elif fault == "wrong_engine":
            row["engine_id"] = "old"
        if fault not in {"ignored_flag", "noop"}:
            path.write_text(json.dumps(row))
        return 200, {"success": True}

    side._request_json = reset
    with pytest.raises(BoxError):
        side.pause(monotonic() + 1)


def test_reset_external_must_be_supported_by_the_actual_route(monkeypatch):
    from inferrsi.box.repos.vllm_common.http_lab import NativeHttpVllmLab

    monkeypatch.setattr(NativeHttpVllmLab, "_probe_openapi", lambda *_: None)
    side = object.__new__(PDHttpSide)
    paths = {
        "/pause": {
            "post": {"parameters": [{"name": k, "in": "query"} for k in ("mode", "clear_cache")]}
        },
        "/reset_prefix_cache": {
            "post": {"parameters": [{"name": "reset_connector", "in": "query"}]}
        },
    }
    side._request_json = lambda *args, **kwargs: (200, {"paths": paths})
    with pytest.raises(BoxError, match="connector reset"):
        side._probe_openapi(monotonic() + 1)


def test_late_transfer_and_zero_byte_recompute_have_no_handoff():
    record = dict(p_req_id="p", d_prefix="d", remote_engine_id="producer", remote_block_ids=[[1]])
    producer = dict(
        engine_id="producer", requests={"p": dict(finished_sending=True, offered_blocks=1)}
    )
    row = dict(
        remote_request_id="p",
        consumed=True,
        failed=False,
        status="FINISHED_STOPPED",
        external_tokens=4,
    )
    with pytest.raises(BoxError, match="stale"):
        _verify_transfers([record], {P: producer, D: {"requests": {"d-old": row}}})
    _verify_transfers([record], {P: producer, D: {"requests": {"d-00000000": row}}})
    witness = dict(
        request_id="d-00000000",
        remote_request_id="p",
        remote_engine_id="producer",
        failed=False,
        num_blocks=1,
        bytes_transferred=128,
        tp_rank=0,
    )
    for changed in (
        {"bytes_transferred": 0},
        {"remote_request_id": "old"},
        {"tp_rank": 1},
        {"request_id": "d-00000001"},
        {"failed": True},
        {"num_blocks": 2},
    ):
        assert not _handoff(record, {0: {"kv_handoff_witness": [{**witness, **changed}]}})
    assert _handoff(record, {0: {"kv_handoff_witness": [witness]}}) == [witness]


def test_one_failed_role_or_incomplete_cleanup_is_group_wide():
    def side(ok):
        return SimpleNamespace(
            config=SimpleNamespace(allowed_targets=()),
            _uds_path=None,
            healthy=lambda: ok,
            cleanup=lambda _: None,
            cleanup_proof={"domain_empty": ok},
        )

    resources = dict(hbm_released=True, transport_closed=True)
    lab = DisaggregatedPDLab(
        side(True),
        side(False),
        "lease",
        timeout=5,
        cleanup_resources=lambda _: {P: resources, D: resources},
    )
    assert not lab.healthy()
    assert not lab.cleanup(monotonic() + 1)
    assert lab.isolated and not lab.cleanup_proof["domain_empty"]
    assert lab.cleanup_proof[P]["domain_empty"]


def test_verify_transfers_rejects_duplicate_remote_request_id():
    records = [
        dict(p_req_id="p1", d_prefix="d1", remote_engine_id="producer", remote_block_ids=[[1]]),
        dict(p_req_id="p2", d_prefix="d2", remote_engine_id="producer", remote_block_ids=[[2]]),
    ]
    producer = dict(
        engine_id="producer",
        requests={
            "p1": dict(finished_sending=True, offered_blocks=1),
            "p2": dict(finished_sending=True, offered_blocks=1),
        },
    )
    row = dict(
        remote_request_id="p1",
        consumed=True,
        failed=False,
        status="FINISHED_STOPPED",
        external_tokens=4,
    )
    with pytest.raises(BoxError, match="duplicate"):
        _verify_transfers(
            records, {P: producer, D: {"requests": {"d1-00000001": row, "d2-00000002": row}}}
        )


def test_proxy_get_returns_503_when_decode_backend_drops():
    class DroppingDecode:
        def _request_raw(self, *args, **kwargs):
            raise OSError("decode uds gone")

    proxy = PDProxy(None, DroppingDecode(), "engine", 3, lambda: True)
    deadline = monotonic() + 5
    url = proxy.listen() + "/health"
    proxy.resume(1, serving=True)
    try:
        with pytest.raises(HTTPError) as caught:
            urlopen(url, timeout=4)
        assert caught.value.code == 503
    finally:
        assert proxy.close(deadline)


def test_start_seeds_sources_and_rejects_cross_role_divergence():
    from inferrsi.box.protocol import Identity, encode, receipt

    def make_side(role_name, engine_id, loaded, hashes):
        identity = Identity(f"inst-{role_name}", "lease", "worker-0", 0, f"act-{role_name}")

        class FakeParticipants:
            def source(self, cmd):
                mod = cmd.payload["module"]
                doc = receipt(
                    cmd,
                    identity,
                    "ok",
                    phase="observed",
                    details={
                        "registered": True,
                        "source_hash": hashes[mod],
                        "bindings": {f"{mod}:f": {"code_hash": hashes[mod]}},
                        "patch_stack": [],
                        "participants": {
                            "workers/rank0": {
                                "rank": 0,
                                "pid": 100,
                                "activation_id": f"act-{role_name}",
                            }
                        },
                    },
                )
                return encode(doc), identity

        return SimpleNamespace(
            config=SimpleNamespace(
                model="m",
                allowed_modules=("vllm_ascend.p", "vllm_ascend.d", "vllm_ascend.s"),
                allowed_targets=("vllm_ascend.p:f", "vllm_ascend.d:f", "vllm_ascend.s:f"),
            ),
            _identity=identity,
            _process=SimpleNamespace(pid=100),
            _owner={"pid": 100},
            _uds_path=None,
            _participants=FakeParticipants(),
            engine_id=engine_id,
            startup={"workers": [{"rank": 0, "pid": 100, "managed_modules": list(loaded)}]},
            start=lambda _deadline: identity,
            pause=lambda _deadline: {"engine_id": engine_id, "requests": {}, "clean": True},
            workers=lambda _deadline: {},
            resume=lambda _deadline: None,
            healthy=lambda: True,
            cleanup=lambda _deadline: None,
            cleanup_proof={"domain_empty": True},
        )

    resources = dict(hbm_released=True, transport_closed=True)
    p_side = make_side(
        P,
        "eng-p",
        ("vllm_ascend.p", "vllm_ascend.s"),
        {"vllm_ascend.p": "hp", "vllm_ascend.s": "hs"},
    )
    d_side = make_side(
        D,
        "eng-d",
        ("vllm_ascend.d", "vllm_ascend.s"),
        {"vllm_ascend.d": "hd", "vllm_ascend.s": "hs"},
    )
    lab = DisaggregatedPDLab(
        p_side, d_side, "lease", timeout=5, cleanup_resources=lambda _: {P: resources, D: resources}
    )
    deadline = monotonic() + 5
    try:
        lab.start(deadline)
        assert (P, "vllm_ascend.p") in lab._sources
        assert (D, "vllm_ascend.d") in lab._sources
        assert (P, "vllm_ascend.s") in lab._sources
        assert (D, "vllm_ascend.s") in lab._sources
    finally:
        assert lab.cleanup(deadline)

    p_bad = make_side(
        P,
        "eng-p",
        ("vllm_ascend.p", "vllm_ascend.s"),
        {"vllm_ascend.p": "hp", "vllm_ascend.s": "hs-a"},
    )
    d_bad = make_side(
        D,
        "eng-d",
        ("vllm_ascend.d", "vllm_ascend.s"),
        {"vllm_ascend.d": "hd", "vllm_ascend.s": "hs-b"},
    )
    bad_lab = DisaggregatedPDLab(
        p_bad, d_bad, "lease", timeout=5, cleanup_resources=lambda _: {P: resources, D: resources}
    )
    with pytest.raises(BoxError, match="PD preflight rejected"):
        bad_lab.start(deadline)
    assert bad_lab.isolated
    assert bad_lab.cleanup(deadline)


def _make_fake_pd_side(
    role_name,
    engine_id,
    loaded,
    hashes,
    *,
    engine_args=None,
    graphs_enabled=None,
    prepare_refusal=None,
    commit_fail=False,
    omit_graph_receipt=False,
):
    from inferrsi.box.protocol import Identity, encode, receipt, source_hash
    from inferrsi.box.repos.vllm_common.participants import _identity_next

    identity = Identity(f"inst-{role_name}", "lease", "worker-0", 0, f"act-{role_name}")
    state = {
        "hashes": dict(hashes),
        "stack": [],
        "prepared": [],
        "aborted": [],
        "committed": [],
        "finalized": [],
    }
    side_box = {}

    class FakeParticipants:
        def source(self, cmd):
            mod = cmd.payload["module"]
            digest = state["hashes"][mod]
            doc = receipt(
                cmd,
                side_box["side"]._identity,
                "ok",
                phase="observed",
                details={
                    "registered": True,
                    "source_hash": digest,
                    "bindings": {f"{mod}:f": {"code_hash": digest}},
                    "patch_stack": list(state["stack"]),
                    "participants": {
                        "workers/rank0": {
                            "rank": 0,
                            "pid": 100,
                            "activation_id": side_box["side"]._identity.activation_id,
                        }
                    },
                },
            )
            return encode(doc), side_box["side"]._identity

        def prepare(self, cmd):
            state["prepared"].append(cmd)
            if prepare_refusal is not None:
                return b"refused", frozenset({"workers/rank0"})
            return None, frozenset()

        def abort_prepare(self, cmd, rejected):
            state["aborted"].append((cmd, rejected))

        def commit(self, cmd, _cache_enabled):
            state["committed"].append(cmd)
            if commit_fail:
                raise BoxError("in_doubt", "injected decode graph capture failure")
            next_id = _identity_next(cmd)
            details = {
                "reset_items": ["requests"],
                "participants": {
                    "workers/rank0": {
                        "rank": 0,
                        "pid": 100,
                        "activation_id": next_id.activation_id,
                    }
                },
            }
            if cmd.operation == "install":
                patch_id = cmd.payload["patch_id"]
                for edit in cmd.payload["edits"]:
                    state["hashes"][edit["module"]] = source_hash(edit["source"])
                state["stack"] = [patch_id]
                if graphs_enabled and not omit_graph_receipt:
                    sizes = cmd.payload.get("sizes") or [1, 2]
                    graphs = {
                        "captured_sizes": sorted(sizes),
                        "eager_sizes": [s for s in (1, 2) if s not in sizes],
                        **({"release_old": True} if cmd.payload.get("release_old") else {}),
                    }
                    details["graphs"] = graphs
                    details["participants"]["workers/rank0"]["graphs"] = graphs
            elif cmd.operation == "uninstall":
                details["removed_patch_ids"] = list(state["stack"])
                state["hashes"] = dict(hashes)
                state["stack"] = []
                if graphs_enabled and not omit_graph_receipt:
                    sizes = cmd.payload.get("sizes") or [1, 2]
                    graphs = {
                        "captured_sizes": sorted(sizes),
                        "eager_sizes": [s for s in (1, 2) if s not in sizes],
                        **({"release_old": True} if cmd.payload.get("rebuild") else {}),
                    }
                    details["graphs"] = graphs
                    details["participants"]["workers/rank0"]["graphs"] = graphs
            details["patch_stack"] = list(state["stack"])
            details["source_hashes"] = dict(state["hashes"])
            details["bindings"] = {
                mod: {f"{mod}:f": {"code_hash": digest}}
                for mod, digest in state["hashes"].items()
            }
            doc = receipt(cmd, next_id, "ok", phase="committed", details=details)
            return encode(doc), next_id

        def finalize(self, cmd):
            state["finalized"].append(cmd)

    worker_entry = {"rank": 0, "pid": 100, "managed_modules": list(loaded)}
    if graphs_enabled is not None:
        worker_entry["graphs_enabled"] = graphs_enabled

    side = SimpleNamespace(
        config=SimpleNamespace(
            model="m",
            allowed_modules=("vllm_ascend.p", "vllm_ascend.d", "vllm_ascend.s"),
            allowed_targets=("vllm_ascend.p:f", "vllm_ascend.d:f", "vllm_ascend.s:f"),
            engine_args=dict(engine_args or {}),
            prefix_caching_enabled=False,
            reset_items=("requests",),
        ),
        _identity=identity,
        _process=SimpleNamespace(pid=100),
        _owner={"pid": 100},
        _uds_path=None,
        _participants=FakeParticipants(),
        engine_id=engine_id,
        startup={"workers": [worker_entry]},
        start=lambda _deadline: identity,
        pause=lambda _deadline: {"engine_id": engine_id, "requests": {}, "clean": True},
        workers=lambda _deadline, *args: {},
        resume=lambda _deadline: None,
        healthy=lambda: True,
        cleanup=lambda _deadline: None,
        cleanup_proof={"domain_empty": True},
        state=state,
    )
    side_box["side"] = side
    return side


def test_disaggregated_pd_lab_forwards_recapture_only_to_decode_and_fails_closed():
    from inferrsi.box.patch import CompoundPatchSpec, PatchSpec
    from inferrsi.box.protocol import Command, decode, source_hash

    resources = dict(hbm_released=True, transport_closed=True)
    p_mods = ("vllm_ascend.p", "vllm_ascend.s")
    d_mods = ("vllm_ascend.d", "vllm_ascend.s")
    p_hashes = {"vllm_ascend.p": "hp", "vllm_ascend.s": "hs"}
    d_hashes = {"vllm_ascend.d": "hd", "vllm_ascend.s": "hs"}
    decode_args = {
        "enforce_eager": False,
        "compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
    }
    deadline = monotonic() + 10

    # 1. Start rejects illegal prefill non-eager or worker graphs_enabled mismatch.
    bad_p = _make_fake_pd_side(
        P, "eng-p", p_mods, p_hashes, engine_args=decode_args, graphs_enabled=False
    )
    ok_d = _make_fake_pd_side(
        D, "eng-d", d_mods, d_hashes, engine_args=decode_args, graphs_enabled=True
    )
    bad_lab = DisaggregatedPDLab(
        bad_p, ok_d, "lease", timeout=5, cleanup_resources=lambda _: {P: resources, D: resources}
    )
    with pytest.raises(BoxError, match="PD preflight rejected"):
        bad_lab.start(deadline)
    assert bad_lab.isolated and bad_lab.cleanup(deadline)

    p_ok = _make_fake_pd_side(
        P, "eng-p", p_mods, p_hashes, engine_args={"enforce_eager": True}, graphs_enabled=False
    )
    for bad_flag in (False, None):
        d_mismatch = _make_fake_pd_side(
            D, "eng-d", d_mods, d_hashes, engine_args=decode_args, graphs_enabled=bad_flag
        )
        mismatch_lab = DisaggregatedPDLab(
            p_ok,
            d_mismatch,
            "lease",
            timeout=5,
            cleanup_resources=lambda _: {P: resources, D: resources},
        )
        with pytest.raises(BoxError, match="PD preflight rejected"):
            mismatch_lab.start(deadline)
        assert mismatch_lab.isolated and mismatch_lab.cleanup(deadline)

    # Also reject eager prefill reporting graphs_enabled=True or mixed-rank decode omission.
    p_claiming_graph = _make_fake_pd_side(
        P, "eng-p", p_mods, p_hashes, engine_args={"enforce_eager": True}, graphs_enabled=True
    )
    d_ok_graph = _make_fake_pd_side(
        D, "eng-d", d_mods, d_hashes, engine_args=decode_args, graphs_enabled=True
    )
    bad_p_flag_lab = DisaggregatedPDLab(
        p_claiming_graph,
        d_ok_graph,
        "lease",
        timeout=5,
        cleanup_resources=lambda _: {P: resources, D: resources},
    )
    with pytest.raises(BoxError, match="PD preflight rejected"):
        bad_p_flag_lab.start(deadline)
    assert bad_p_flag_lab.isolated and bad_p_flag_lab.cleanup(deadline)

    d_mixed = _make_fake_pd_side(
        D, "eng-d", d_mods, d_hashes, engine_args=decode_args, graphs_enabled=True
    )
    d_mixed.startup["workers"].append({"rank": 1, "pid": 101, "managed_modules": list(d_mods)})
    mixed_rank_lab = DisaggregatedPDLab(
        p_ok,
        d_mixed,
        "lease",
        timeout=5,
        cleanup_resources=lambda _: {P: resources, D: resources},
    )
    with pytest.raises(BoxError, match="PD preflight rejected"):
        mixed_rank_lab.start(deadline)
    assert mixed_rank_lab.isolated and mixed_rank_lab.cleanup(deadline)

    # 2. Mixed eager-Prefill + ACLGraph-Decode lifecycle.
    p_side = _make_fake_pd_side(
        P, "eng-p", p_mods, p_hashes, engine_args={"enforce_eager": True}, graphs_enabled=False
    )
    d_side = _make_fake_pd_side(
        D, "eng-d", d_mods, d_hashes, engine_args=decode_args, graphs_enabled=True
    )
    lab = DisaggregatedPDLab(
        p_side, d_side, "lease", timeout=5, cleanup_resources=lambda _: {P: resources, D: resources}
    )
    try:
        lab.start(deadline)
        assert lab.graph_sides == frozenset({D})
        lab._parent_output = ("ok", [1])

        def send(op, payload):
            op_id = f"op-{op}-{len(p_side.state['committed'])}-{len(d_side.state['committed'])}"
            cmd = Command(op, op_id, f"tx-{op}", deadline, lab._identity, payload)
            return decode(lab.exchange(cmd.wire(), deadline, None))

        def make_patch(patch_id, module, src, base_hash):
            return CompoundPatchSpec(
                patch_id,
                (
                    PatchSpec(
                        patch_id,
                        module,
                        lab._identity.instance_id,
                        lab._identity.generation,
                        base_hash,
                        ("f",),
                        src,
                    ),
                ),
            ).payload()

        # 2a. Decode-touching edit WITHOUT rebuild fails closed without isolating.
        no_rebuild = send("install", make_patch("p1", "vllm_ascend.s", "def f(): return 2\n", "hs"))
        assert no_rebuild["code"] == "restart_required" and no_rebuild["phase"] == "rejected"
        assert not lab.isolated and not p_side.state["prepared"] and not d_side.state["prepared"]

        # 2b. Invalid rebuild syntax fails closed with invalid_request without isolating.
        bad_syntax = send(
            "install",
            {
                **make_patch("p1b", "vllm_ascend.s", "def f(): return 2\n", "hs"),
                "release_old": True,
            },
        )
        assert bad_syntax["code"] == "invalid_request" and bad_syntax["phase"] == "rejected"
        assert not lab.isolated

        # 2c. Shared edit WITH rebuild + sizes + release_old forwards recapture ONLY to decode.
        shared_src = "def f(): return 2\n"
        shared_res = send(
            "install",
            {
                **make_patch("p2", "vllm_ascend.s", shared_src, "hs"),
                "rebuild": ["recapture"],
                "sizes": [1],
                "release_old": True,
            },
        )
        assert shared_res["code"] == "ok" and shared_res["phase"] == "committed"
        assert shared_res["details"]["source_hashes"]["vllm_ascend.s"] == source_hash(shared_src)
        assert shared_res["details"]["graphs"] == {
            "captured_sizes": [1],
            "eager_sizes": [2],
            "release_old": True,
        }
        p_install_payload = p_side.state["committed"][-1].payload
        d_install_payload = d_side.state["committed"][-1].payload
        assert not (set(p_install_payload) & {"rebuild", "sizes", "release_old"})
        assert d_install_payload["rebuild"] == ["recapture"]
        assert d_install_payload["sizes"] == [1]
        assert d_install_payload["release_old"] is True

        # 2d. Shared uninstall WITH rebuild + sizes forwards recapture ONLY to decode.
        un_shared = send("uninstall", {"patch_id": "p2", "rebuild": ["recapture"], "sizes": [1]})
        assert un_shared["code"] == "ok" and un_shared["phase"] == "committed"
        assert un_shared["details"]["graphs"]["captured_sizes"] == [1]
        assert p_side.state["committed"][-1].payload == {"patch_id": "p2"}
        assert d_side.state["committed"][-1].payload == {
            "patch_id": "p2",
            "rebuild": ["recapture"],
            "sizes": [1],
        }

        # 2e. Prefill-only edit while profile passes rebuild/sizes/release_old: prefill strips them,
        # decode abstains, and uninstall with rebuild fails closed on the non-graph patch.
        d_commits_before = len(d_side.state["committed"])
        p_only = send(
            "install",
            {
                **make_patch("p3", "vllm_ascend.p", "def f(): return 3\n", "hp"),
                "rebuild": ["recapture"],
                "sizes": [1],
                "release_old": True,
            },
        )
        assert p_only["code"] == "ok"
        assert "graphs" not in p_only["details"]
        assert len(d_side.state["committed"]) == d_commits_before
        p_only_payload = p_side.state["committed"][-1].payload
        assert not (set(p_only_payload) & {"rebuild", "sizes", "release_old"})

        bad_un_p = send("uninstall", {"patch_id": "p3", "rebuild": ["recapture"]})
        assert bad_un_p["code"] == "invalid_request" and not lab.isolated
        ok_un_p = send("uninstall", {"patch_id": "p3"})
        assert ok_un_p["code"] == "ok" and "graphs" not in ok_un_p["details"]
    finally:
        assert lab.cleanup(deadline)


def test_disaggregated_pd_lab_pure_eager_rejects_rebuild_and_decode_capture_fault_isolates():
    from inferrsi.box.patch import CompoundPatchSpec, PatchSpec
    from inferrsi.box.protocol import Command, decode

    resources = dict(hbm_released=True, transport_closed=True)
    p_mods = ("vllm_ascend.p", "vllm_ascend.s")
    d_mods = ("vllm_ascend.d", "vllm_ascend.s")
    p_hashes = {"vllm_ascend.p": "hp", "vllm_ascend.s": "hs"}
    d_hashes = {"vllm_ascend.d": "hd", "vllm_ascend.s": "hs"}
    deadline = monotonic() + 10

    # 1. Pure eager PD keeps rejecting rebuild/sizes/release_old on install & uninstall.
    ep = _make_fake_pd_side(P, "eng-p", p_mods, p_hashes)
    ed = _make_fake_pd_side(D, "eng-d", d_mods, d_hashes)
    eager_lab = DisaggregatedPDLab(
        ep, ed, "lease", timeout=5, cleanup_resources=lambda _: {P: resources, D: resources}
    )
    try:
        eager_lab.start(deadline)
        assert eager_lab.graph_sides == frozenset()
        eager_lab._parent_output = ("ok", [1])
        patch_payload = CompoundPatchSpec(
            "p-eager",
            (
                PatchSpec(
                    "p-eager",
                    "vllm_ascend.s",
                    eager_lab._identity.instance_id,
                    eager_lab._identity.generation,
                    "hs",
                    ("f",),
                    "def f(): return 2\n",
                ),
            ),
        ).payload()
        cmd = Command(
            "install", "op-eager-rb", "tx-1", deadline, eager_lab._identity,
            {**patch_payload, "rebuild": ["recapture"]},
        )
        res = decode(eager_lab.exchange(cmd.wire(), deadline, None))
        assert res["code"] == "restart_required" and res["phase"] == "rejected"
        assert not eager_lab.isolated

        # Normal eager install works, then uninstall with rebuild is rejected cleanly.
        cmd_ok = Command(
            "install", "op-eager-ok", "tx-2", deadline, eager_lab._identity, patch_payload
        )
        assert decode(eager_lab.exchange(cmd_ok.wire(), deadline, None))["code"] == "ok"
        cmd_un_rb = Command(
            "uninstall", "op-eager-un-rb", "tx-3", deadline, eager_lab._identity,
            {"patch_id": "p-eager", "rebuild": ["recapture"]},
        )
        un_res = decode(eager_lab.exchange(cmd_un_rb.wire(), deadline, None))
        assert un_res["code"] == "restart_required" and not eager_lab.isolated
    finally:
        assert eager_lab.cleanup(deadline)

    # 2. Decode prepare refusal aborts BOTH sides cleanly without isolating.
    decode_args = {
        "enforce_eager": False,
        "compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
    }
    ap = _make_fake_pd_side(
        P, "eng-p", p_mods, p_hashes, engine_args={"enforce_eager": True}, graphs_enabled=False
    )
    ad = _make_fake_pd_side(
        D,
        "eng-d",
        d_mods,
        d_hashes,
        engine_args=decode_args,
        graphs_enabled=True,
        prepare_refusal=True,
    )
    abort_lab = DisaggregatedPDLab(
        ap, ad, "lease", timeout=5, cleanup_resources=lambda _: {P: resources, D: resources}
    )
    try:
        abort_lab.start(deadline)
        abort_lab._parent_output = ("ok", [1])
        patch_payload = CompoundPatchSpec(
            "p-abort",
            (
                PatchSpec(
                    "p-abort",
                    "vllm_ascend.s",
                    abort_lab._identity.instance_id,
                    abort_lab._identity.generation,
                    "hs",
                    ("f",),
                    "def f(): return 2\n",
                ),
            ),
        ).payload()
        cmd = Command(
            "install", "op-abort", "tx-abort", deadline, abort_lab._identity,
            {**patch_payload, "rebuild": ["recapture"]},
        )
        res = decode(abort_lab.exchange(cmd.wire(), deadline, None))
        assert res["code"] == "restart_required" and res["details"]["aborted"] is True
        assert len(ap.state["aborted"]) == 1 and len(ad.state["aborted"]) == 1
        assert not ap.state["committed"] and not ad.state["committed"] and not abort_lab.isolated
    finally:
        assert abort_lab.cleanup(deadline)

    # 3. Decode commit capture failure or missing graphs proof isolates the entire PD group.
    for fault_kwargs in ({"commit_fail": True}, {"omit_graph_receipt": True}):
        fp = _make_fake_pd_side(
            P, "eng-p", ("vllm_ascend.p", "vllm_ascend.s"),
            {"vllm_ascend.p": "hp", "vllm_ascend.s": "hs"},
            engine_args={"enforce_eager": True}, graphs_enabled=False,
        )
        fd = _make_fake_pd_side(
            D, "eng-d", ("vllm_ascend.d", "vllm_ascend.s"),
            {"vllm_ascend.d": "hd", "vllm_ascend.s": "hs"},
            engine_args=decode_args, graphs_enabled=True, **fault_kwargs,
        )
        fault_lab = DisaggregatedPDLab(
            fp, fd, "lease", timeout=5, cleanup_resources=lambda _: {P: resources, D: resources}
        )
        try:
            fault_lab.start(deadline)
            fault_lab._parent_output = ("ok", [1])
            patch_payload = CompoundPatchSpec(
                "p-fail",
                (
                    PatchSpec(
                        "p-fail",
                        "vllm_ascend.s",
                        fault_lab._identity.instance_id,
                        fault_lab._identity.generation,
                        "hs",
                        ("f",),
                        "def f(): return 2\n",
                    ),
                ),
            ).payload()
            cmd = Command(
                "install", "op-fail", "tx-fail", deadline, fault_lab._identity,
                {**patch_payload, "rebuild": ["recapture"]},
            )
            with pytest.raises(BoxError):
                fault_lab.exchange(cmd.wire(), deadline, None)
            assert fault_lab.isolated
            assert not fp.state["finalized"] and not fd.state["finalized"]
        finally:
            assert fault_lab.cleanup(deadline)
