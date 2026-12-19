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
