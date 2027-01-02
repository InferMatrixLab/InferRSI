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
        assert proxy.begin("audited")
        with pytest.raises(HTTPError) as caught:
            urlopen(Request(url, data=b"[]"), timeout=4)
        assert caught.value.code == 400
        assert request() == b"done"
        audit = {}
        assert proxy.finish("audited", deadline, audit=audit) == 1
        assert audit == {"admitted_requests_delta": 2, "failed_requests_delta": 1, "in_flight": 0}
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
            cleanup=lambda _deadline: True,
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


def test_pd_delta_source_checks_capabilities_and_each_side_stack():
    from inferrsi.box.protocol import Command, Identity

    mod = "vllm_ascend.s"
    p, d = (_make_fake_pd_side(role, role, (mod,), {mod: "hash"}) for role in (P, D))
    lab = DisaggregatedPDLab(p, d, "lease", timeout=5, cleanup_resources=None)
    lab._identity = Identity("group", "lease", "worker", 0, "parent")
    lab.loaded = {P: {mod}, D: {mod}}
    lab.proxy = SimpleNamespace(epoch=0)
    probe = Command("source", "op", "tx", monotonic() + 5, lab._identity,
                    {"module": mod, "delta": True})
    p.config.allow_source_deltas = True
    assert lab._source(probe)["code"] == "restart_required" and not lab._isolated
    d.config.allow_source_deltas = True
    d.state["stack"] = ["unexpected"]
    with pytest.raises(BoxError, match="stack"):
        lab._seed_sources(probe.deadline)
    lab.active = {"unexpected": (D,)}
    assert lab._source(probe)["code"] == "ok"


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


def test_pd_proxy_xpyd_round_robin_arm_and_health():
    for p_count, d_count in ((1, 2), (2, 1), (2, 2), (2, 3)):
        prefills = {f"prefill-{i}": None for i in range(p_count)}
        decodes = {f"decode-{j}": None for j in range(d_count)}
        producers = {name: f"eng-{name}" for name in prefills}
        proxy = PDProxy(prefills, decodes, producers, 3, lambda: True)
        seen = [proxy._next_serving_pair() for _ in range(p_count * d_count)]
        assert len(seen) == len(set(seen)) == p_count * d_count
        assert {p for p, _ in seen} == set(prefills)
        assert {d for _, d in seen} == set(decodes)

    class HealthSide:
        def __init__(self, status=200):
            self.status = status

        def _request_raw(self, method, path, *, deadline):
            return self.status, b"{}"

    p0, p1 = HealthSide(200), HealthSide(200)
    d0, d1 = HealthSide(200), HealthSide(200)
    proxy = PDProxy(
        {"prefill-0": p0, "prefill-1": p1},
        {"decode-0": d0, "decode-1": d1},
        {"prefill-0": "eng-p0", "prefill-1": "eng-p1"},
        3,
        lambda: True,
    )
    deadline = monotonic() + 5
    url = proxy.listen()
    try:
        # Probe targeting selects explicit (prefill_name, decode_name) and rejects unknown names.
        with pytest.raises(BoxError, match="unknown instance"):
            proxy.arm("prefill-9", "decode-0")
        key = proxy.arm("prefill-1", "decode-0")
        proxy.resume(1)
        routed = []

        def fake_transfer_pair(p_name, d_name, path, body, dl, deliver, req_key, gen):
            routed.append((p_name, d_name, req_key))
            return {
                "ext_id": req_key,
                "group_generation": gen,
                "prefill_name": p_name,
                "decode_name": d_name,
            }

        proxy._transfer_pair = fake_transfer_pair
        proxy.forward(COMPLETION, {}, deadline, lambda *_: None, probe=key)
        assert routed == [("prefill-1", "decode-0", key)]

        # /health requires all prefill and decode instances to return 200.
        proxy.drain(deadline)
        proxy.resume(1, serving=True)
        with urlopen(url + "/health", timeout=4) as resp:
            assert resp.status == 200
        d1.status = 503
        with pytest.raises(HTTPError) as caught:
            urlopen(url + "/health", timeout=4)
        assert caught.value.code == 503
        d1.status = 200
        p1.status = 503
        with pytest.raises(HTTPError) as caught:
            urlopen(url + "/health", timeout=4)
        assert caught.value.code == 503
    finally:
        assert proxy.close(deadline)


def test_verify_transfers_xpyd_and_fault_rejection():
    p_names = ("prefill-0", "prefill-1")
    d_names = ("decode-0", "decode-1")
    records = [
        dict(
            p_req_id="p0-1",
            d_prefix="d0-1",
            remote_engine_id="eng-p0",
            remote_block_ids=[[1]],
            prefill_name="prefill-0",
            decode_name="decode-0",
        ),
        dict(
            p_req_id="p1-1",
            d_prefix="d1-1",
            remote_engine_id="eng-p1",
            remote_block_ids=[[2]],
            prefill_name="prefill-1",
            decode_name="decode-1",
        ),
    ]
    receipts = {
        "prefill-0": {
            "engine_id": "eng-p0",
            "requests": {"p0-1": dict(finished_sending=True, offered_blocks=1)},
        },
        "prefill-1": {
            "engine_id": "eng-p1",
            "requests": {"p1-1": dict(finished_sending=True, offered_blocks=1)},
        },
        "decode-0": {
            "requests": {
                "d0-1-00000001": dict(
                    remote_request_id="p0-1",
                    consumed=True,
                    failed=False,
                    status="FINISHED_STOPPED",
                    external_tokens=4,
                )
            }
        },
        "decode-1": {
            "requests": {
                "d1-1-00000002": dict(
                    remote_request_id="p1-1",
                    consumed=True,
                    failed=False,
                    status="FINISHED_STOPPED",
                    external_tokens=4,
                )
            }
        },
    }
    _verify_transfers(
        [dict(r) for r in records], receipts, prefill_names=p_names, decode_names=d_names
    )

    # Missing instance names in multi-instance mode must fail closed.
    unnamed = [dict(r) for r in records]
    unnamed[0].pop("prefill_name")
    with pytest.raises(BoxError, match="unknown PD transfer instance"):
        _verify_transfers(unnamed, receipts, prefill_names=p_names, decode_names=d_names)

    # Cross-instance engine_id mismatch must fail closed.
    wrong_engine = [dict(r) for r in records]
    wrong_engine[0]["remote_engine_id"] = "eng-p1"
    with pytest.raises(BoxError, match="stale PD transfer"):
        _verify_transfers(wrong_engine, receipts, prefill_names=p_names, decode_names=d_names)

    # Unaccounted request on decode-1 must fail closed.
    extra_receipts = {
        **receipts,
        "decode-1": {
            "requests": {
                **receipts["decode-1"]["requests"],
                "d1-extra-00000003": dict(
                    remote_request_id="p1-extra",
                    consumed=True,
                    failed=False,
                    status="FINISHED_STOPPED",
                    external_tokens=4,
                ),
            }
        },
    }
    with pytest.raises(BoxError, match="unaccounted"):
        _verify_transfers(
            [dict(r) for r in records], extra_receipts, prefill_names=p_names, decode_names=d_names
        )


def test_disaggregated_pd_lab_xpyd_recapture_and_failure_isolation():
    from inferrsi.box.patch import CompoundPatchSpec, PatchSpec
    from inferrsi.box.protocol import Command, decode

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

    # 1. Start rejects mixed eager/graph across decode instances.
    mixed_d_lab = DisaggregatedPDLab(
        {
            "prefill": _make_fake_pd_side(
                "prefill", "eng-p", p_mods, p_hashes,
                engine_args={"enforce_eager": True}, graphs_enabled=False,
            )
        },
        {
            "decode-0": _make_fake_pd_side(
                "decode-0", "eng-d0", d_mods, d_hashes,
                engine_args=decode_args, graphs_enabled=True,
            ),
            "decode-1": _make_fake_pd_side(
                "decode-1", "eng-d1", d_mods, d_hashes,
                engine_args={"enforce_eager": True}, graphs_enabled=False,
            ),
        },
        "lease",
        timeout=5,
        cleanup_resources=lambda _: {
            "prefill": resources, "decode-0": resources, "decode-1": resources
        },
    )
    with pytest.raises(BoxError, match="PD preflight rejected"):
        mixed_d_lab.start(deadline)
    assert mixed_d_lab.isolated and mixed_d_lab.cleanup(deadline)

    # 2. Start rejects divergent loaded modules within the same role (2P1D).
    div_p_lab = DisaggregatedPDLab(
        {
            "prefill-0": _make_fake_pd_side("prefill-0", "eng-p0", p_mods, p_hashes),
            "prefill-1": _make_fake_pd_side(
                "prefill-1", "eng-p1", ("vllm_ascend.p",), {"vllm_ascend.p": "hp"}
            ),
        },
        {"decode": _make_fake_pd_side("decode", "eng-d", d_mods, d_hashes)},
        "lease",
        timeout=5,
        cleanup_resources=lambda _: {
            "prefill-0": resources, "prefill-1": resources, "decode": resources
        },
    )
    with pytest.raises(BoxError, match="PD preflight rejected"):
        div_p_lab.start(deadline)
    assert div_p_lab.isolated and div_p_lab.cleanup(deadline)

    # 3. 1P2D Decode ACLGraph forwards recapture to BOTH decode-0 and decode-1, not prefill.
    p = _make_fake_pd_side(
        "prefill", "eng-p", p_mods, p_hashes,
        engine_args={"enforce_eager": True}, graphs_enabled=False,
    )
    d0 = _make_fake_pd_side(
        "decode-0", "eng-d0", d_mods, d_hashes, engine_args=decode_args, graphs_enabled=True
    )
    d1 = _make_fake_pd_side(
        "decode-1", "eng-d1", d_mods, d_hashes, engine_args=decode_args, graphs_enabled=True
    )
    lab = DisaggregatedPDLab(
        {"prefill": p},
        {"decode-0": d0, "decode-1": d1},
        "lease",
        timeout=5,
        cleanup_resources=lambda _: {
            "prefill": resources, "decode-0": resources, "decode-1": resources
        },
    )
    try:
        lab.start(deadline)
        assert lab.graph_sides == frozenset({"decode-0", "decode-1"})
        assert lab._probe_pairs() == (("prefill", "decode-0"), ("prefill", "decode-1"))
        lab._parent_output = ("ok", [1])
        patch_payload = CompoundPatchSpec(
            "p-1p2d",
            (
                PatchSpec(
                    "p-1p2d",
                    "vllm_ascend.s",
                    lab._identity.instance_id,
                    lab._identity.generation,
                    "hs",
                    ("f",),
                    "def f(): return 2\n",
                ),
            ),
        ).payload()
        cmd = Command(
            "install", "op-1p2d-in", "tx-1p2d-in", deadline, lab._identity,
            {**patch_payload, "rebuild": ["recapture"], "sizes": [1], "release_old": True},
        )
        res = decode(lab.exchange(cmd.wire(), deadline, None))
        assert res["code"] == "ok" and res["phase"] == "committed"
        assert res["details"]["graphs"] == {
            "captured_sizes": [1],
            "eager_sizes": [2],
            "release_old": True,
        }
        assert not (set(p.state["committed"][-1].payload) & {"rebuild", "sizes", "release_old"})
        for d_side in (d0, d1):
            assert d_side.state["committed"][-1].payload["rebuild"] == ["recapture"]
            assert d_side.state["committed"][-1].payload["sizes"] == [1]
            assert d_side.state["committed"][-1].payload["release_old"] is True

        un_cmd = Command(
            "uninstall", "op-1p2d-un", "tx-1p2d-un", deadline, lab._identity,
            {"patch_id": "p-1p2d", "rebuild": ["recapture"], "sizes": [1]},
        )
        un_res = decode(lab.exchange(un_cmd.wire(), deadline, None))
        assert un_res["code"] == "ok"
        assert p.state["committed"][-1].payload == {"patch_id": "p-1p2d"}
        for d_side in (d0, d1):
            assert d_side.state["committed"][-1].payload == {
                "patch_id": "p-1p2d",
                "rebuild": ["recapture"],
                "sizes": [1],
            }
    finally:
        assert lab.cleanup(deadline)

    # 4. Commit failure on decode-1 isolates entire 1P2D group and verifies full cleanup.
    fp = _make_fake_pd_side(
        "prefill", "eng-p", p_mods, p_hashes,
        engine_args={"enforce_eager": True}, graphs_enabled=False,
    )
    fd0 = _make_fake_pd_side(
        "decode-0", "eng-d0", d_mods, d_hashes, engine_args=decode_args, graphs_enabled=True
    )
    fd1 = _make_fake_pd_side(
        "decode-1", "eng-d1", d_mods, d_hashes,
        engine_args=decode_args, graphs_enabled=True, commit_fail=True,
    )
    fault_lab = DisaggregatedPDLab(
        {"prefill": fp},
        {"decode-0": fd0, "decode-1": fd1},
        "lease",
        timeout=5,
        cleanup_resources=lambda _: {
            "prefill": resources, "decode-0": resources, "decode-1": resources
        },
    )
    try:
        fault_lab.start(deadline)
        fault_lab._parent_output = ("ok", [1])
        patch_payload = CompoundPatchSpec(
            "p-1p2d-fail",
            (
                PatchSpec(
                    "p-1p2d-fail",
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
            "install", "op-1p2d-fail", "tx-1p2d-fail", deadline, fault_lab._identity,
            {**patch_payload, "rebuild": ["recapture"]},
        )
        with pytest.raises(BoxError):
            fault_lab.exchange(cmd.wire(), deadline, None)
        assert fault_lab.isolated
        assert not fp.state["finalized"]
        assert not fd0.state["finalized"]
        assert not fd1.state["finalized"]
    finally:
        assert fault_lab.cleanup(deadline)
        assert fault_lab.cleanup_proof["domain_empty"]


def test_disaggregated_pd_lab_auto_bind_stacked_patches_and_instrumentation():
    from inferrsi.box.patch import CompoundPatchSpec, PatchSpec
    from inferrsi.box.protocol import Command, decode, encode, receipt, source_hash
    from inferrsi.box.repos.vllm_common.participants import _identity_next

    resources = dict(hbm_released=True, transport_closed=True)
    decode_args = {
        "enforce_eager": False,
        "compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
    }
    deadline = monotonic() + 10

    def make_auto_side(role_name, engine_id, available_hashes, *, engine_args=None, graphs=False):
        from inferrsi.box.protocol import Identity

        identity = Identity(f"inst-{role_name}", "lease", "worker-0", 0, f"act-{role_name}")
        state = {
            "available": dict(available_hashes),
            "bound": set(),
            "hashes": {},
            "stack": [],
            "first_bindings_history": {},
            "committed": [],
            "instrumentation": [],
        }
        side_box = {}

        class FakeAutoParticipants:
            def source(self, cmd):
                mod = cmd.payload["module"]
                if mod not in state["available"]:
                    doc = receipt(
                        cmd,
                        side_box["side"]._identity,
                        "restart_required",
                        phase="rejected",
                        details={"reason": f"module {mod!r} is not loaded in the worker"},
                    )
                    return encode(doc), side_box["side"]._identity
                digest = state["hashes"].get(mod, state["available"][mod])
                doc = receipt(
                    cmd,
                    side_box["side"]._identity,
                    "ok",
                    phase="observed",
                    details={
                        "registered": mod in state["bound"],
                        "source_hash": digest,
                        "bindings": {f"{mod}:f": {"code_hash": digest}},
                        "patch_stack": list(state["stack"]),
                        "participants": {
                            "workers/rank0": {
                                "rank": 0,
                                "pid": 200 if role_name == P else 201,
                                "activation_id": side_box["side"]._identity.activation_id,
                            }
                        },
                    },
                )
                return encode(doc), side_box["side"]._identity

            def prepare(self, cmd):
                return None, frozenset()

            def abort_prepare(self, cmd, rejected):
                pass

            def commit(self, cmd, _cache_enabled):
                state["committed"].append(cmd)
                next_id = _identity_next(cmd)
                pid_val = 200 if role_name == P else 201
                details = {
                    "reset_items": ["requests"],
                    "participants": {
                        "workers/rank0": {
                            "rank": 0,
                            "pid": pid_val,
                            "activation_id": next_id.activation_id,
                        }
                    },
                }
                if cmd.operation == "install":
                    patch_id = cmd.payload["patch_id"]
                    fb = []
                    rt = {}
                    for edit in cmd.payload["edits"]:
                        mod = edit["module"]
                        if mod not in state["bound"]:
                            state["bound"].add(mod)
                            fb.append(mod)
                        state["hashes"][mod] = source_hash(edit["source"])
                        rt[mod] = ["f"]
                    state["first_bindings_history"][patch_id] = list(fb)
                    state["stack"].append(patch_id)
                    details["first_bindings"] = sorted(fb)
                    details["runtime_targets"] = rt
                    if graphs:
                        sizes = cmd.payload.get("sizes") or [1, 2]
                        g = {
                            "captured_sizes": sorted(sizes),
                            "eager_sizes": [s for s in (1, 2) if s not in sizes],
                            **({"release_old": True} if cmd.payload.get("release_old") else {}),
                        }
                        details["graphs"] = g
                        details["participants"]["workers/rank0"]["graphs"] = g
                elif cmd.operation == "uninstall":
                    target_pid = cmd.payload["patch_id"]
                    keep = (
                        len(state["stack"]) - 1
                        if target_pid is None
                        else state["stack"].index(target_pid)
                    )
                    removed = list(reversed(state["stack"][keep:]))
                    state["stack"] = state["stack"][:keep]
                    for rpid in removed:
                        for mod in state["first_bindings_history"].pop(rpid, ()):
                            state["bound"].discard(mod)
                            state["hashes"].pop(mod, None)
                    for mod in state["bound"]:
                        state["hashes"][mod] = state["available"][mod]
                    details["removed_patch_ids"] = removed
                    if graphs:
                        sizes = cmd.payload.get("sizes") or [1, 2]
                        g = {
                            "captured_sizes": sorted(sizes),
                            "eager_sizes": [s for s in (1, 2) if s not in sizes],
                            **({"release_old": True} if cmd.payload.get("rebuild") else {}),
                        }
                        details["graphs"] = g
                        details["participants"]["workers/rank0"]["graphs"] = g
                details["patch_stack"] = list(state["stack"])
                details["source_hashes"] = {m: state["hashes"][m] for m in state["bound"]}
                details["bindings"] = {
                    m: {f"{m}:f": {"code_hash": state["hashes"][m]}} for m in state["bound"]
                }
                doc = receipt(cmd, next_id, "ok", phase="committed", details=details)
                return encode(doc), next_id

            def finalize(self, cmd):
                pass

        def collective_rpc(method, args, *, deadline, cancellation=None):
            assert method == "box_set_instrumentation_json"
            payload = json.loads(args[0])
            state["instrumentation"].append(payload["enabled"])
            return [
                {
                    "identity": payload["identity"],
                    "rank": 0,
                    "pid": 200 if role_name == P else 201,
                    "enabled": payload["enabled"],
                    "reset_items": ["requests"],
                }
            ]

        side = SimpleNamespace(
            config=SimpleNamespace(
                model="m",
                allowed_modules=None,
                allowed_targets=None,
                auto_bind_modules=True,
                engine_args=dict(engine_args or {"enforce_eager": True}),
                prefix_caching_enabled=False,
                reset_items=("requests",),
            ),
            _identity=identity,
            _process=SimpleNamespace(pid=200 if role_name == P else 201),
            _owner={"pid": 200 if role_name == P else 201},
            _uds_path=None,
            _participants=FakeAutoParticipants(),
            _collective_rpc=collective_rpc,
            managed_modules=None,
            engine_id=engine_id,
            startup={
                "workers": [
                    {
                        "rank": 0,
                        "pid": 200 if role_name == P else 201,
                        "device": "npu:0" if role_name == P else "npu:1",
                        "managed_modules": [],
                        "graphs_enabled": graphs,
                    }
                ]
            },
            start=lambda _deadline: identity,
            pause=lambda _deadline: {"engine_id": engine_id, "requests": {}, "clean": True},
            workers=lambda _deadline, *args: {},
            resume=lambda _deadline: None,
            healthy=lambda: True,
            cleanup=lambda _deadline: True,
            cleanup_proof={"domain_empty": True},
            state=state,
        )
        side_box["side"] = side
        return side

    p = make_auto_side(P, "eng-p", {"vllm_ascend.p": "hp", "vllm_ascend.s": "hs"})
    d = make_auto_side(
        D, "eng-d", {"vllm_ascend.d": "hd", "vllm_ascend.s": "hs"},
        engine_args=decode_args, graphs=True,
    )
    lab = DisaggregatedPDLab(
        p, d, "lease", timeout=5, cleanup_resources=lambda _: {P: resources, D: resources}
    )
    try:
        lab.start(deadline)
        assert lab._auto_bind_modules is True
        assert lab.loaded == {P: set(), D: set()}
        assert p.managed_modules == set() and d.managed_modules == set()
        lab._parent_output = ("ok", [1])

        def send(op, payload):
            op_id = f"op-{op}-{len(p.state['committed'])}-{len(d.state['committed'])}"
            cmd = Command(op, op_id, f"tx-{op_id}", deadline, lab._identity, payload)
            return decode(lab.exchange(cmd.wire(), deadline, None))

        def auto_patch(patch_id, module, src, base_hash):
            return CompoundPatchSpec(
                patch_id,
                (
                    PatchSpec(
                        patch_id,
                        module,
                        lab._identity.instance_id,
                        lab._identity.generation,
                        base_hash,
                        (),
                        src,
                    ),
                ),
            ).payload()

        # Forbidden kv_transfer module or unloaded module fails closed without isolating.
        for bad_mod in ("vllm_ascend.distributed.kv_transfer.mooncake", "vllm_ascend.missing"):
            bad_res = send(
                "install",
                {
                    **auto_patch("p-bad", bad_mod, "def f(): return 9\n", "hx"),
                    "rebuild": ["recapture"],
                },
            )
            assert bad_res["code"] == "restart_required" and bad_res["phase"] == "rejected"
            assert not lab.isolated

        # 1. Install p1 on shared module (first-bound on both P and D).
        p1_src = "def f(): return 2\n"
        r1 = send(
            "install",
            {
                **auto_patch("p1", "vllm_ascend.s", p1_src, "hs"),
                "rebuild": ["recapture"],
                "sizes": [1],
                "release_old": True,
            },
        )
        assert r1["code"] == "ok"
        assert r1["details"]["first_bindings"] == ["vllm_ascend.s"]
        assert r1["details"]["runtime_targets"] == {"vllm_ascend.s": ["f"]}
        assert lab.loaded == {P: {"vllm_ascend.s"}, D: {"vllm_ascend.s"}}
        assert p.managed_modules == {"vllm_ascend.s"} and d.managed_modules == {"vllm_ascend.s"}

        # 2. Stack p2 on decode-only module: P cleanly abstains keeping patch_stack=['p1']!
        p2_src = "def f(): return 3\n"
        p_commits_before = len(p.state["committed"])
        r2 = send(
            "install",
            {
                **auto_patch("p2", "vllm_ascend.d", p2_src, "hd"),
                "rebuild": ["recapture"],
                "sizes": [1],
                "release_old": True,
            },
        )
        assert r2["code"] == "ok"
        assert r2["details"]["patch_stack"] == ["p1", "p2"]
        assert r2["details"]["first_bindings"] == ["vllm_ascend.d"]
        assert r2["details"]["runtime_targets"] == {"vllm_ascend.d": ["f"]}
        assert len(p.state["committed"]) == p_commits_before
        assert lab.loaded == {P: {"vllm_ascend.s"}, D: {"vllm_ascend.s", "vllm_ascend.d"}}

        # 3. set_witness_instrumentation preserves proxy SERVING state across all ranks.
        lab.proxy.drain(deadline)
        lab.proxy.resume(lab._identity.generation, serving=True)
        switches = lab.set_witness_instrumentation(False, lab._identity, deadline=deadline)
        assert [(s["side"], s["rank"], s["enabled"]) for s in switches] == [
            (P, 0, False),
            (D, 0, False),
        ]
        assert lab.proxy.state == "SERVING"
        switches_on = lab.set_witness_instrumentation(True, lab._identity, deadline=deadline)
        assert all(s["enabled"] is True for s in switches_on)
        assert lab.proxy.state == "SERVING"

        # 4. Partial uninstall("p2") mutates ONLY decode and reverts vllm_ascend.d first-binding.
        p.state["available"]["vllm_ascend.s"] = source_hash(p1_src)
        d.state["available"]["vllm_ascend.s"] = source_hash(p1_src)
        u2 = send("uninstall", {"patch_id": "p2", "rebuild": ["recapture"], "sizes": [1]})
        assert u2["code"] == "ok"
        assert u2["details"]["removed_patch_ids"] == ["p2"]
        assert u2["details"]["patch_stack"] == ["p1"]
        assert len(p.state["committed"]) == p_commits_before
        assert lab.loaded == {P: {"vllm_ascend.s"}, D: {"vllm_ascend.s"}}
        assert d.managed_modules == {"vllm_ascend.s"}

        # 5. Uninstall("p1") clears both sides back to empty auto-bound state.
        u1 = send("uninstall", {"patch_id": "p1", "rebuild": ["recapture"], "sizes": [1]})
        assert u1["code"] == "ok"
        assert u1["details"]["removed_patch_ids"] == ["p1"]
        assert u1["details"]["patch_stack"] == []
        assert "structure_hashes" not in u1["details"]
        assert lab.loaded == {P: set(), D: set()}
        assert p.managed_modules == set() and d.managed_modules == set()
    finally:
        assert lab.cleanup(deadline)


def test_pd_lab_box_uninstall_sole_first_bound_preserves_empty_structure_hashes():
    from inferrsi.box.control import Box
    from inferrsi.box.patch import CompoundPatchSpec, PatchSpec
    from inferrsi.box.protocol import Identity, encode, receipt, source_hash
    from inferrsi.box.repos.vllm_common.participants import _identity_next

    resources = dict(hbm_released=True, transport_closed=True)
    decode_args = {
        "enforce_eager": False,
        "compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
    }
    base_src = "def f(): return 1\n"
    cand_src = "def f(): return 2\n"
    base_hash = source_hash(base_src)
    struct_hash = source_hash("struct:vllm_ascend.s")

    def make_side(
        role_name,
        engine_id,
        *,
        engine_args=None,
        graphs=False,
        uninstall_structure_mode="present",
    ):
        identity = Identity(f"inst-{role_name}", "lease", "worker-0", 0, f"act-{role_name}")
        state = {"bound": set(), "hashes": {}, "stack": [], "fb": {}}
        side_box = {}

        class FakeParticipants:
            def source(self, cmd):
                mod = cmd.payload["module"]
                if mod != "vllm_ascend.s":
                    doc = receipt(
                        cmd, side_box["side"]._identity, "restart_required",
                        phase="rejected", details={"reason": "unloaded"},
                    )
                    return encode(doc), side_box["side"]._identity
                digest = state["hashes"].get(mod, base_hash)
                doc = receipt(
                    cmd, side_box["side"]._identity, "ok", phase="observed",
                    details={
                        "registered": mod in state["bound"],
                        "source_hash": digest,
                        "structure_hash": struct_hash,
                        "bindings": {
                            "f": {
                                "binding_id": "b1",
                                "code_hash": digest,
                                "verified_aliases": 0,
                            }
                        },
                        "patch_stack": list(state["stack"]),
                        "participants": {
                            "workers/rank0": {
                                "rank": 0,
                                "pid": 300 if role_name == P else 301,
                                "activation_id": side_box["side"]._identity.activation_id,
                            }
                        },
                    },
                )
                return encode(doc), side_box["side"]._identity

            def prepare(self, cmd):
                return None, frozenset()

            def abort_prepare(self, cmd, rejected):
                pass

            def commit(self, cmd, _cache_enabled):
                next_id = _identity_next(cmd)
                details = {
                    "reset_items": ["requests"],
                    "participants": {
                        "workers/rank0": {
                            "rank": 0,
                            "pid": 300 if role_name == P else 301,
                            "activation_id": next_id.activation_id,
                        }
                    },
                }
                if cmd.operation == "install":
                    pid = cmd.payload["patch_id"]
                    edit = cmd.payload["edits"][0]
                    mod = edit["module"]
                    state["bound"].add(mod)
                    state["hashes"][mod] = source_hash(edit["source"])
                    state["fb"][pid] = [mod]
                    state["stack"].append(pid)
                    details["first_bindings"] = [mod]
                    details["runtime_targets"] = {mod: ["f"]}
                    if graphs:
                        g = {"captured_sizes": [1], "eager_sizes": [2], "release_old": True}
                        details["graphs"] = g
                        details["participants"]["workers/rank0"]["graphs"] = g
                elif cmd.operation == "uninstall":
                    pid = cmd.payload["patch_id"]
                    state["stack"].remove(pid)
                    for mod in state["fb"].pop(pid, ()):
                        state["bound"].discard(mod)
                        state["hashes"].pop(mod, None)
                    details["removed_patch_ids"] = [pid]
                    if graphs:
                        g = {"captured_sizes": [1], "eager_sizes": [2], "release_old": True}
                        details["graphs"] = g
                        details["participants"]["workers/rank0"]["graphs"] = g
                details["patch_stack"] = list(state["stack"])
                details["source_hashes"] = {m: state["hashes"][m] for m in state["bound"]}
                if cmd.operation == "uninstall" and uninstall_structure_mode == "omit":
                    pass
                elif cmd.operation == "uninstall" and uninstall_structure_mode == "none":
                    details["structure_hashes"] = None
                else:
                    details["structure_hashes"] = {m: struct_hash for m in state["bound"]}
                details["bindings"] = {
                    m: {
                        "f": {
                            "binding_id": "b1",
                            "code_hash": state["hashes"][m],
                            "verified_aliases": 0,
                        }
                    }
                    for m in state["bound"]
                }
                doc = receipt(cmd, next_id, "ok", phase="committed", details=details)
                return encode(doc), next_id

            def finalize(self, cmd):
                pass

        side = SimpleNamespace(
            config=SimpleNamespace(
                model="m",
                allowed_modules=None,
                allowed_targets=None,
                auto_bind_modules=True,
                engine_args=dict(engine_args or {"enforce_eager": True}),
                prefix_caching_enabled=False,
                reset_items=("requests",),
            ),
            _identity=identity,
            _process=SimpleNamespace(pid=300 if role_name == P else 301),
            _owner={"pid": 300 if role_name == P else 301},
            _uds_path=None,
            _participants=FakeParticipants(),
            managed_modules=None,
            engine_id=engine_id,
            startup={
                "workers": [
                    {
                        "rank": 0,
                        "pid": 300 if role_name == P else 301,
                        "device": "npu:0" if role_name == P else "npu:1",
                        "managed_modules": [],
                        "graphs_enabled": graphs,
                    }
                ]
            },
            start=lambda _deadline: identity,
            pause=lambda _deadline: {"engine_id": engine_id, "requests": {}, "clean": True},
            workers=lambda _deadline, *args: {},
            resume=lambda _deadline: None,
            healthy=lambda: True,
            cleanup=lambda _deadline: True,
            cleanup_proof={"domain_empty": True},
        )
        side_box["side"] = side
        return side

    def run_uninstall_case(p_mode, d_mode):
        lab = DisaggregatedPDLab(
            make_side(P, "eng-p", uninstall_structure_mode=p_mode),
            make_side(
                D, "eng-d", engine_args=decode_args, graphs=True, uninstall_structure_mode=d_mode
            ),
            "lease",
            timeout=5,
            cleanup_resources=lambda _: {P: resources, D: resources},
        )
        box = Box(lab, timeout=5)
        try:
            patch = CompoundPatchSpec(
                "p1",
                (
                    PatchSpec(
                        "p1",
                        "vllm_ascend.s",
                        box.identity.instance_id,
                        box.identity.generation,
                        base_hash,
                        (),
                        cand_src,
                    ),
                ),
            )
            installed = box.install(patch, rebuild=("recapture",), sizes=(1,), release_old=True)
            assert installed["code"] == "ok"
            assert installed["details"]["structure_hashes"] == {"vllm_ascend.s": struct_hash}
            return box, lab, box.uninstall("p1", rebuild=("recapture",), sizes=(1,))
        finally:
            assert box.close(), lab.cleanup_proof

    # 1. Both mutating sides emit explicit structure_hashes={} -> Box.uninstall succeeds.
    _box_ok, _lab_ok, undone = run_uninstall_case("present", "present")
    assert undone["code"] == "ok"
    assert undone["phase"] == "committed"
    assert undone["details"]["patch_stack"] == []
    assert undone["details"]["structure_hashes"] == {}

    # 2. All ranks of one mutating side omit structure_hashes -> MUST fail closed (in_doubt).
    box_one, lab_one, undone_one = run_uninstall_case("present", "omit")
    assert undone_one["code"] == "in_doubt"
    assert box_one.isolated and lab_one.isolated

    # 3. Both mutating sides omit structure_hashes -> PD must NOT synthesize {}, Box fails closed.
    box_none, _lab_none, undone_none = run_uninstall_case("omit", "omit")
    assert undone_none["code"] == "in_doubt"
    assert box_none.isolated

    # 4. One mutating side sends structure_hashes=None -> MUST fail closed.
    box_bad, lab_bad, undone_bad = run_uninstall_case("present", "none")
    assert undone_bad["code"] == "in_doubt"
    assert box_bad.isolated and lab_bad.isolated


def test_pd_lab_check_role_scoped_witness_satisfaction():
    from inferrsi.box.protocol import Command, Identity, decode, encode, receipt, source_hash

    deadline = monotonic() + 5
    resources = dict(hbm_released=True, transport_closed=True)
    mod = "vllm_ascend.s"
    target = f"{mod}:decode_kernel"
    digest = source_hash("def decode_kernel(): return 1\n")

    def run_check(side_specs):
        # side_specs: list of (name, role, engine_id, witness_sample)
        sides = {}
        side_roles = {}
        prefill_names, decode_names = [], []
        for idx, (name, role, engine_id, sample) in enumerate(side_specs):
            identity = Identity(f"inst-{name}", "lease", "worker-0", 1, f"act-{name}")
            side_roles[name] = role
            (prefill_names if role == P else decode_names).append(name)

            class FakeParticipants:
                def __init__(self, s_sample, s_idx):
                    self._sample = s_sample
                    self._idx = s_idx

                def arm(self, cmd, external_ids, *, allow_unobserved=False):
                    return None

                def finish(self, cmd, output, policy):
                    doc = receipt(
                        cmd,
                        cmd.expected,
                        "ok",
                        phase="observed",
                        details={
                            "output": output,
                            "source_hashes": {mod: digest},
                            "witnesses": (
                                {}
                                if self._sample is None
                                else {target: dict(self._sample)}
                            ),
                            "participants": {
                                "workers/rank0": {
                                    "rank": 0,
                                    "pid": 400 + self._idx,
                                    "witnesses": (
                                        {}
                                        if self._sample is None
                                        else {target: self._sample["calls"]}
                                    ),
                                }
                            },
                        },
                    )
                    return encode(doc), cmd.expected

            def make_workers_fn(eng_id):
                def _workers(_deadline, action="status", prefix=None):
                    if action == "finish":
                        return {
                            0: {
                                "kv_handoff_witness": [
                                    {
                                        "request_id": f"{prefix}-d",
                                        "remote_request_id": f"{prefix}-p",
                                        "remote_engine_id": "eng-p",
                                        "tp_rank": 0,
                                        "num_blocks": 2,
                                        "bytes_transferred": 4096,
                                        "failed": False,
                                    }
                                ]
                            }
                        }
                    return {}

                return _workers

            sides[name] = SimpleNamespace(
                config=SimpleNamespace(
                    model="m",
                    allowed_modules=(mod,),
                    allowed_targets=(target,),
                    auto_bind_modules=False,
                    engine_args={"enforce_eager": True},
                    default_sampling_params={},
                    prefix_caching_enabled=False,
                    reset_items=("requests",),
                ),
                _identity=identity,
                _process=SimpleNamespace(pid=400 + idx),
                _owner={"pid": 400 + idx},
                _uds_path=None,
                _participants=FakeParticipants(sample, idx),
                engine_id=engine_id,
                startup={"workers": [{"rank": 0, "pid": 400 + idx, "managed_modules": [mod]}]},
                pause=lambda _d, eid=engine_id: {"engine_id": eid, "requests": {}, "clean": True},
                workers=make_workers_fn(engine_id),
                resume=lambda _d: None,
                healthy=lambda: True,
                cleanup=lambda _d: None,
                cleanup_proof={"domain_empty": True},
            )

        lab = DisaggregatedPDLab(
            sides[prefill_names[0]]
            if len(prefill_names) == 1
            else {n: sides[n] for n in prefill_names},
            sides[decode_names[0]]
            if len(decode_names) == 1
            else {n: sides[n] for n in decode_names},
            "lease",
            timeout=5,
            cleanup_resources=lambda _: {n: resources for n in sides},
        )
        lab._identity = Identity("inst-pd", "lease", "pd", 1, "act-pd")
        lab.loaded = {n: {mod} for n in sides}
        lab._sources = {(n, mod): (digest, {}) for n in sides}
        lab.active = {"p1": tuple(sides)}
        lab.targets = {target}

        class FakeProxy:
            state = "DRAINED"
            epoch = "ep-1"
            _seq = 0
            records: list = []
            thread = SimpleNamespace(is_alive=lambda: True)

            def drain(self, _d):
                self.state = "DRAINED"
                return []

            def clear_records(self):
                self.records = []

            def resume(self, _g, *, serving=True):
                self.state = "SERVING" if serving else "DRAINED"

            def isolate(self):
                self.state = "ISOLATED"

            def arm(self, p_name, d_name):
                self._seq += 1
                self._pair = (p_name, d_name)
                return f"k{self._seq}"

            def forward(self, _route, _payload, _d, deliver, probe):
                p_name, d_name = self._pair
                deliver(
                    json.dumps(
                        {
                            "id": f"cmpl-{probe}-0",
                            "choices": [{"text": "ok", "token_ids": [1]}],
                        }
                    ).encode(),
                    False,
                )
                return {
                    "prefill_name": p_name,
                    "decode_name": d_name,
                    "p_req_id": f"cmpl-{probe}-0-p",
                    "d_req_id": f"cmpl-{probe}-0-d",
                    "d_prefix": f"cmpl-{probe}-0",
                    "remote_engine_id": "eng-p",
                    "remote_block_ids": [[0, 1]],
                }

        lab.proxy = FakeProxy()
        cmd = Command(
            "check",
            "op-chk",
            "tx-chk",
            deadline,
            lab._identity,
            {"workload": "generate", "input": {"prompt": "hi", "witness_policy": "all_ranks"}},
        )
        return decode(lab.exchange(cmd.wire(), deadline, None))

    def mk(calls, *, policy_satisfied):
        return {
            "code_hash": digest,
            "calls": calls,
            "hit": calls > 0,
            "policy_satisfied": policy_satisfied,
        }

    # 1. Decode-only kernel in a shared module: prefill cleanly unreached (0), decode all ranks hit.
    res_decode_only = run_check([
        (P, P, "eng-p", mk(0, policy_satisfied=False)),
        (D, D, "eng-d", mk(26, policy_satisfied=True)),
    ])
    assert res_decode_only["code"] == "ok" and res_decode_only["phase"] == "observed"
    assert res_decode_only["details"]["completed"] is True
    assert res_decode_only["details"]["witnesses"][target]["policy_satisfied"] is True
    assert res_decode_only["details"]["witnesses"][target]["calls"] == 26

    # 2. Prefill-only kernel in a shared module: prefill hits all ranks, decode unreached (0).
    res_prefill_only = run_check([
        (P, P, "eng-p", mk(4, policy_satisfied=True)),
        (D, D, "eng-d", mk(0, policy_satisfied=False)),
    ])
    assert res_prefill_only["code"] == "ok" and res_prefill_only["phase"] == "observed"
    assert res_prefill_only["details"]["witnesses"][target]["policy_satisfied"] is True

    # 3. Dead code (0 calls on both prefill and decode) MUST fail closed.
    res_dead = run_check([
        (P, P, "eng-p", mk(0, policy_satisfied=False)),
        (D, D, "eng-d", mk(0, policy_satisfied=False)),
    ])
    assert res_dead["code"] == "workload_error"
    assert res_dead["details"]["completed"] is False
    assert res_dead["details"]["witnesses"][target]["policy_satisfied"] is False

    # 4. Partial TP rank hit on prefill even when decode hit all ranks MUST fail closed.
    res_partial_tp = run_check([
        (P, P, "eng-p", mk(1, policy_satisfied=False)),
        (D, D, "eng-d", mk(26, policy_satisfied=True)),
    ])
    assert res_partial_tp["code"] == "workload_error"
    assert res_partial_tp["details"]["witnesses"][target]["policy_satisfied"] is False

    # 5. Partial instance hit in same role (1P2D: decode-0 hit, decode-1 0) MUST fail closed.
    res_partial_xpyd = run_check([
        ("prefill", P, "eng-p", mk(0, policy_satisfied=False)),
        ("decode-0", D, "eng-d0", mk(26, policy_satisfied=True)),
        ("decode-1", D, "eng-d1", mk(0, policy_satisfied=False)),
    ])
    assert res_partial_xpyd["code"] == "workload_error"
    assert res_partial_xpyd["details"]["witnesses"][target]["policy_satisfied"] is False

    # 6. Missing witness on one xPyD instance in a role MUST fail closed (policy_satisfied=False).
    res_missing_xpyd = run_check([
        ("prefill", P, "eng-p", mk(0, policy_satisfied=False)),
        ("decode-0", D, "eng-d0", mk(26, policy_satisfied=True)),
        ("decode-1", D, "eng-d1", None),
    ])
    assert res_missing_xpyd["code"] == "workload_error"
    assert res_missing_xpyd["details"]["witnesses"][target]["policy_satisfied"] is False


def test_pd_graph_capture_proved_batch_gated_targets_and_fail_closed():
    from inferrsi.box.protocol import Command, Identity, decode, encode, receipt, source_hash
    from inferrsi.box.repos.vllm_common.pd_lab import (
        _all_rank_graph_captured_sizes,
        _all_rank_graph_captured_targets,
    )

    deadline = monotonic() + 10
    mod = "vllm_ascend.ops.triton.qwen4_exp.hc"
    target = f"{mod}:_hc_combine_norm_fused4_kernel"
    digest = source_hash("def _hc_combine_norm_fused4_kernel():\n    pass\n")
    resources = {"hbm_released": True, "transport_closed": True}

    def decode_install_details(
        *,
        r0_rec: int = 2879,
        r1_rec: int = 2879,
        triton: bool = True,
        r0_launches: int = 2879,
        r1_launches: int = 2879,
        r0_cache: int = 5,
        r1_cache: int = 5,
    ):
        def make_rank(rank, rec, launches, cache):
            graphs = {
                "captured_sizes": [4, 16, 32],
                "eager_sizes": [],
                "recorded_capture_calls": {target: rec},
            }
            row = {"rank": rank, "pid": 200 + rank, "graphs": graphs}
            if triton:
                row["triton"] = {
                    target: {"triton_launches": 0, "compiled_cache_entries": cache}
                }
                graphs["triton"] = {
                    target: {"triton_launches": launches, "compiled_cache_entries": cache}
                }
            return row

        return {
            "participants": {
                "workers/rank0:0": make_rank(0, r0_rec, r0_launches, r0_cache),
                "workers/rank0:1": make_rank(1, r1_rec, r1_launches, r1_cache),
            }
        }

    assert target in _all_rank_graph_captured_targets(decode_install_details())
    assert target not in _all_rank_graph_captured_targets(decode_install_details(r1_rec=0))
    assert target not in _all_rank_graph_captured_targets(decode_install_details(r1_launches=0))
    assert target not in _all_rank_graph_captured_targets(decode_install_details(r1_cache=0))
    assert target in _all_rank_graph_captured_targets(decode_install_details(triton=False))

    def run_check(side_specs):
        sides = {}
        prefill_names = []
        decode_names = []
        for s_name, role, engine_id, spec in side_specs:
            if role == P:
                prefill_names.append(s_name)
            else:
                decode_names.append(s_name)
            is_graph = role == D

            def make_finish(sample, replay_buckets, rank_caches, is_triton, rank_witness_counts):
                def finish(cmd, output, _policy):
                    participants = {}
                    for rank in (0, 1):
                        row = {"rank": rank, "pid": (100 if not is_graph else 200) + rank}
                        if rank_witness_counts is not None:
                            count = rank_witness_counts[rank]
                            row["witnesses"] = {} if count is None else {target: count}
                        if replay_buckets is not None:
                            row["replay_buckets"] = dict(replay_buckets)
                        if is_triton:
                            row["triton_witnesses"] = {
                                target: {
                                    "triton_launches": 0,
                                    "compiled_cache_entries": rank_caches[rank],
                                }
                            }
                        participants[f"workers/rank0:{rank}"] = row
                    return (
                        encode(
                            receipt(
                                cmd,
                                cmd.expected,
                                "ok",
                                phase="observed",
                                details={
                                    "output": output,
                                    "source_hashes": {mod: digest},
                                    "witnesses": {target: sample},
                                    "participants": participants,
                                },
                            )
                        ),
                        cmd.expected,
                    )

                return finish

            def make_workers_fn(eid):
                def workers_fn(_d, action=None, prefix=None):
                    if action == "finish":
                        return {
                            0: {
                                "kv_handoff_witness": [
                                    {
                                        "request_id": f"{prefix}-d",
                                        "remote_request_id": f"{prefix}-p",
                                        "remote_engine_id": "eng-p",
                                        "failed": False,
                                        "tp_rank": 0,
                                        "bytes_transferred": 1024,
                                        "num_blocks": 2,
                                    }
                                ]
                            }
                        }
                    return {}

                return workers_fn

            cfg_engine_args = (
                {
                    "enforce_eager": False,
                    "compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
                }
                if is_graph
                else {"enforce_eager": True}
            )
            sides[s_name] = SimpleNamespace(
                config=SimpleNamespace(
                    model="m",
                    allowed_modules=(mod,),
                    allowed_targets=(target,),
                    auto_bind_modules=True,
                    default_sampling_params={"temperature": 0},
                    prefix_caching_enabled=(role == P),
                    reset_items=("requests",),
                    engine_args=cfg_engine_args,
                ),
                engine_id=engine_id,
                _identity=Identity(f"inst-{s_name}", "lease", s_name, 1, f"act-{s_name}"),
                _uds_path=None,
                _participants=SimpleNamespace(
                    arm=lambda *_a, **_k: None,
                    finish=make_finish(
                        spec["sample"],
                        spec.get("replay_buckets"),
                        spec.get("rank_caches", (5, 5)),
                        spec.get("is_triton", False),
                        spec.get("rank_witness_counts", (0, 0)),
                    ),
                ),
                pause=lambda _d, eid=engine_id: {"engine_id": eid, "requests": {}, "clean": True},
                workers=make_workers_fn(engine_id),
                resume=lambda _d: None,
                healthy=lambda: True,
                cleanup=lambda _d: None,
                cleanup_proof={"domain_empty": True},
            )

        lab = DisaggregatedPDLab(
            sides[prefill_names[0]]
            if len(prefill_names) == 1
            else {n: sides[n] for n in prefill_names},
            sides[decode_names[0]]
            if len(decode_names) == 1
            else {n: sides[n] for n in decode_names},
            "lease",
            timeout=5,
            cleanup_resources=lambda _: {n: resources for n in sides},
        )
        lab._identity = Identity("inst-pd", "lease", "pd", 1, "act-pd")
        lab.loaded = {n: {mod} for n in sides}
        lab._sources = {(n, mod): (digest, {}) for n in sides}
        lab.active = {"p1": tuple(sides)}
        lab.targets = {target}
        lab._graph_captured_targets = {
            s_name: spec.get("captured", frozenset())
            for s_name, role, _, spec in side_specs
            if role == D
        }
        lab._graph_captured_sizes = {
            s_name: spec.get(
                "captured_sizes",
                _all_rank_graph_captured_sizes(decode_install_details()),
            )
            for s_name, role, _, spec in side_specs
            if role == D
        }

        class FakeProxy:
            state = "DRAINED"
            epoch = "ep-1"
            _seq = 0
            records: list = []
            thread = SimpleNamespace(is_alive=lambda: True)

            def drain(self, _d):
                self.state = "DRAINED"
                return []

            def resume(self, _g, *, serving=True):
                self.state = "SERVING" if serving else "DRAINED"

            def isolate(self):
                self.state = "ISOLATED"

            def arm(self, p_name, d_name):
                self._seq += 1
                self._pair = (p_name, d_name)
                return f"k{self._seq}"

            def forward(self, _route, _payload, _d, deliver, probe):
                p_name, d_name = self._pair
                deliver(
                    json.dumps(
                        {
                            "id": f"cmpl-{probe}-0",
                            "choices": [{"text": "ok", "token_ids": [1]}],
                        }
                    ).encode(),
                    False,
                )
                return {
                    "prefill_name": p_name,
                    "decode_name": d_name,
                    "p_req_id": f"cmpl-{probe}-0-p",
                    "d_req_id": f"cmpl-{probe}-0-d",
                    "d_prefix": f"cmpl-{probe}-0",
                    "remote_engine_id": "eng-p",
                    "remote_block_ids": [[0, 1]],
                }

        lab.proxy = FakeProxy()
        cmd = Command(
            "check",
            "op-chk",
            "tx-chk",
            deadline,
            lab._identity,
            {"workload": "generate", "input": {"prompt": "hi", "witness_policy": "all_ranks"}},
        )
        return decode(lab.exchange(cmd.wire(), deadline, None))

    def mk_sample(calls=0, *, policy_satisfied=False, triton=True, cache=10):
        row = {
            "code_hash": digest,
            "calls": calls,
            "hit": calls > 0,
            "policy_satisfied": policy_satisfied,
            "witness_uneven": False,
        }
        if triton:
            row["triton_launches"] = 0
            row["compiled_cache_entries"] = cache
        return row

    res_ok = run_check([
        (
            P,
            P,
            "eng-p",
            {
                "sample": mk_sample(0, triton=True, cache=0),
                "is_triton": True,
                "rank_caches": (0, 0),
            },
        ),
        (
            D,
            D,
            "eng-d",
            {
                "sample": mk_sample(0, triton=True, cache=10),
                "is_triton": True,
                "rank_caches": (5, 5),
                "replay_buckets": {"4": 5},
                "captured": _all_rank_graph_captured_targets(decode_install_details()),
            },
        ),
    ])
    assert res_ok["code"] == "ok" and res_ok["phase"] == "observed"
    assert res_ok["details"]["completed"] is True
    w_ok = res_ok["details"]["witnesses"][target]
    assert w_ok["hit"] is False and w_ok["calls"] == 0
    assert w_ok["policy_satisfied"] is True
    assert w_ok["graph_capture_proved"] is True

    res_dead = run_check([
        (
            P,
            P,
            "eng-p",
            {
                "sample": mk_sample(0, triton=True, cache=0),
                "is_triton": True,
                "rank_caches": (0, 0),
            },
        ),
        (
            D,
            D,
            "eng-d",
            {
                "sample": mk_sample(0, triton=True, cache=10),
                "is_triton": True,
                "rank_caches": (5, 5),
                "replay_buckets": {"4": 5},
                "captured": frozenset(),
            },
        ),
    ])
    assert res_dead["code"] == "workload_error"
    assert res_dead["details"]["witnesses"][target]["policy_satisfied"] is False

    res_no_replay = run_check([
        (
            P,
            P,
            "eng-p",
            {"sample": mk_sample(0, triton=False), "is_triton": False},
        ),
        (
            D,
            D,
            "eng-d",
            {
                "sample": mk_sample(0, triton=False),
                "is_triton": False,
                "replay_buckets": {},
                "captured": frozenset({target}),
            },
        ),
    ])
    assert res_no_replay["code"] == "workload_error"

    res_zero_rank_cache = run_check([
        (
            P,
            P,
            "eng-p",
            {
                "sample": mk_sample(0, triton=True, cache=0),
                "is_triton": True,
                "rank_caches": (0, 0),
            },
        ),
        (
            D,
            D,
            "eng-d",
            {
                "sample": mk_sample(0, triton=True, cache=5),
                "is_triton": True,
                "rank_caches": (5, 0),
                "replay_buckets": {"4": 5},
                "captured": frozenset({target}),
            },
        ),
    ])
    assert res_zero_rank_cache["code"] == "workload_error"

    res_prefill_skew = run_check([
        (
            P,
            P,
            "eng-p",
            {
                "sample": mk_sample(1, policy_satisfied=False, triton=False),
                "is_triton": False,
            },
        ),
        (
            D,
            D,
            "eng-d",
            {
                "sample": mk_sample(0, triton=False),
                "is_triton": False,
                "replay_buckets": {"4": 5},
                "captured": frozenset({target}),
            },
        ),
    ])
    assert res_prefill_skew["code"] == "workload_error"

    res_partial_xpyd = run_check([
        ("prefill", P, "eng-p", {"sample": mk_sample(0, triton=False)}),
        (
            "decode-0",
            D,
            "eng-d0",
            {
                "sample": mk_sample(0, triton=False),
                "replay_buckets": {"4": 5},
                "captured": frozenset({target}),
            },
        ),
        (
            "decode-1",
            D,
            "eng-d1",
            {
                "sample": mk_sample(0, triton=False),
                "replay_buckets": {"4": 5},
                "captured": frozenset(),
            },
        ),
    ])
    assert res_partial_xpyd["code"] == "workload_error"

    res_uncaptured_bucket = run_check([
        (
            P,
            P,
            "eng-p",
            {"sample": mk_sample(0, triton=False), "is_triton": False},
        ),
        (
            D,
            D,
            "eng-d",
            {
                "sample": mk_sample(0, triton=False),
                "is_triton": False,
                "replay_buckets": {"9999": 3},
                "captured": frozenset({target}),
            },
        ),
    ])
    assert res_uncaptured_bucket["code"] == "workload_error"

    for bad_counts in ((0, 1), (0, None), (0, False)):
        res_bad_rank_witness = run_check([
            (
                P,
                P,
                "eng-p",
                {"sample": mk_sample(0, triton=False), "is_triton": False},
            ),
            (
                D,
                D,
                "eng-d",
                {
                    "sample": mk_sample(0, triton=False),
                    "is_triton": False,
                    "replay_buckets": {"4": 5},
                    "captured": frozenset({target}),
                    "rank_witness_counts": bad_counts,
                },
            ),
        ])
        assert res_bad_rank_witness["code"] == "workload_error"


def test_pd_lab_prepare_refusal_preserves_worker_diagnostics_and_codes():
    from inferrsi.box.patch import CompoundPatchSpec, PatchSpec
    from inferrsi.box.protocol import Command, decode, encode, receipt, source_hash

    src_v0 = "def f():\n    return 0\n"
    src_v1 = "def f():\n    return 1\n"
    h0 = source_hash(src_v0)
    decode_args = {
        "enforce_eager": False,
        "compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
    }
    resources = dict(hbm_released=True, transport_closed=True)

    def run_refusal(prefill_refusal, decode_refusal):
        p_side = _make_fake_pd_side(
            P,
            "eng-p",
            ["vllm_ascend.p", "vllm_ascend.s"],
            {"vllm_ascend.p": h0, "vllm_ascend.s": h0},
            engine_args={"enforce_eager": True},
            graphs_enabled=False,
        )
        d_side = _make_fake_pd_side(
            D,
            "eng-d",
            ["vllm_ascend.d", "vllm_ascend.s"],
            {"vllm_ascend.d": h0, "vllm_ascend.s": h0},
            engine_args=decode_args,
            graphs_enabled=True,
        )

        def patch_prepare(side, refusal_factory):
            def _prepare(cmd):
                side.state["prepared"].append(cmd)
                if refusal_factory is None:
                    return None, frozenset()
                raw = (
                    refusal_factory(cmd, side._identity)
                    if callable(refusal_factory)
                    else refusal_factory
                )
                return raw, frozenset({"workers/rank0"})

            side._participants.prepare = _prepare

        patch_prepare(p_side, prefill_refusal)
        patch_prepare(d_side, decode_refusal)

        lab = DisaggregatedPDLab(
            p_side,
            d_side,
            "lease",
            timeout=5,
            cleanup_resources=lambda _: {P: resources, D: resources},
        )
        deadline = monotonic() + 30.0
        ident = lab.start(deadline)
        lab._parent_output = ("ok", [1])
        try:
            patch_payload = CompoundPatchSpec(
                "p-refuse",
                (
                    PatchSpec(
                        "p-refuse",
                        "vllm_ascend.s",
                        ident.instance_id,
                        ident.generation,
                        h0,
                        ("f",),
                        src_v1,
                    ),
                ),
            ).payload()
            cmd = Command(
                "install",
                "op-refuse",
                "tx-refuse",
                deadline,
                ident,
                {**patch_payload, "rebuild": ["recapture"]},
            )
            res = decode(lab.exchange(cmd.wire(), deadline, None))
            assert len(p_side.state["aborted"]) == 1
            assert len(d_side.state["aborted"]) == 1
            assert not lab.isolated
            return res
        finally:
            assert lab.cleanup(deadline)

    def mk_refusal(code, reason, *, phase="rejected", participants=None):
        def _build(cmd, identity):
            details = {}
            if reason is not None:
                details["reason"] = reason
            if participants is not None:
                details["participants"] = participants
            return encode(receipt(cmd, identity, code, phase=phase, details=details))

        return _build

    parts = {
        "workers/rank0": {
            "rank": 0,
            "pid": 100,
            "code": "restart_required",
            "phase": "rejected",
        }
    }
    jit_reason = "existing JIT signature is fixed; add a renamed kernel"
    res_single = run_refusal(
        None,
        mk_refusal("restart_required", jit_reason, participants=parts),
    )
    assert res_single["code"] == "restart_required"
    assert res_single["phase"] == "rejected"
    assert res_single["details"]["aborted"] is True
    assert res_single["details"]["reason"] == jit_reason
    assert res_single["details"]["refusals"][D] == {
        "code": "restart_required",
        "reason": jit_reason,
        "participants": parts,
    }
    assert P not in res_single["details"]["refusals"]

    res_specific = run_refusal(
        None,
        mk_refusal("binding_mismatch", "target hash drifted"),
    )
    assert res_specific["code"] == "binding_mismatch"
    assert res_specific["details"]["reason"] == "target hash drifted"

    res_both_same = run_refusal(
        mk_refusal("no_change", "candidate matches live code"),
        mk_refusal("no_change", "candidate matches live code"),
    )
    assert res_both_same["code"] == "no_change"
    assert res_both_same["details"]["reason"] == "candidate matches live code"
    assert set(res_both_same["details"]["refusals"]) == {P, D}

    res_mixed = run_refusal(
        mk_refusal("binding_mismatch", "prefill hash drift"),
        mk_refusal("restart_required", "decode signature changed"),
    )
    assert res_mixed["code"] == "restart_required"
    expected_mixed = "prefill: prefill hash drift; decode: decode signature changed"
    assert res_mixed["details"]["reason"] == expected_mixed
    assert res_mixed["details"]["refusals"][P]["code"] == "binding_mismatch"
    assert res_mixed["details"]["refusals"][D]["code"] == "restart_required"

    res_forged_ok = run_refusal(
        None,
        mk_refusal("ok", "forged ok", phase="committed"),
    )
    assert res_forged_ok["code"] == "restart_required"
    assert "refusals" not in res_forged_ok["details"]
    assert "reason" not in res_forged_ok["details"]

    res_opaque = run_refusal(None, b"refused")
    assert res_opaque["code"] == "restart_required"
    assert res_opaque["details"]["aborted"] is True
    assert "refusals" not in res_opaque["details"]

    for bad_code in ([], {}, 42, None):
        malformed = json.dumps(
            {"schema_version": 1, "phase": "rejected", "code": bad_code}
        ).encode("utf-8")
        res_bad = run_refusal(None, malformed)
        assert res_bad["code"] == "restart_required"
        assert res_bad["details"]["aborted"] is True
        assert "refusals" not in res_bad["details"]

    for order in (
        (("workers/rank0", "no_change"), ("workers/rank1", "binding_mismatch")),
        (("workers/rank0", "binding_mismatch"), ("workers/rank1", "no_change")),
    ):
        def _side_rejection(cmd, identity, _order=order):
            from dataclasses import asdict

            from inferrsi.box.repos.vllm_common.participants import Participants

            frames = {}
            for rank, (label, code) in enumerate(_order):
                reply = receipt(
                    cmd,
                    identity,
                    code,
                    phase="rejected",
                    details={"reason": f"worker-{rank}-{code}"},
                )
                frames[label] = {
                    "rank": rank,
                    "pid": 200 + rank,
                    "role": "worker",
                    "device": f"npu:{rank}",
                    "operation_id": cmd.operation_id,
                    "transaction_id": cmd.transaction_id,
                    "identity": asdict(identity),
                    "result": {"rejection": encode(reply)},
                    "error": None,
                    "phase": "prepare",
                }
            stub = object.__new__(Participants)
            return stub._rejection(cmd, "prepare", frames, field="rejection")

        res_order = run_refusal(
            mk_refusal("no_change", "prefill unchanged"),
            _side_rejection,
        )
        assert res_order["code"] == "restart_required"
        assert res_order["details"]["refusals"][P]["code"] == "no_change"
        assert res_order["details"]["refusals"][D]["code"] == "restart_required"
        assert res_order["details"]["refusals"][D]["participants"]["workers/rank0"]["code"] == (
            order[0][1]
        )
        assert res_order["details"]["refusals"][D]["participants"]["workers/rank1"]["code"] == (
            order[1][1]
        )

    huge_reason = "x" * 20000
    huge_parts = {
        f"workers/rank{i}": {
            "rank": i,
            "pid": 300 + i,
            "role": "worker",
            "device": f"npu:{i}",
            "code": "restart_required",
            "phase": "rejected",
            "extra_blob": "y" * 5000,
        }
        for i in range(40)
    }
    res_bounded = run_refusal(
        mk_refusal("restart_required", huge_reason, participants=huge_parts),
        mk_refusal("restart_required", huge_reason, participants=huge_parts),
    )
    assert res_bounded["code"] == "restart_required"
    assert len(res_bounded["details"]["reason"]) <= 256
    bounded_d_parts = res_bounded["details"]["refusals"][D]["participants"]
    assert len(bounded_d_parts) == 32
    assert "extra_blob" not in bounded_d_parts["workers/rank0"]
