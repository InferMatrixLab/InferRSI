"""Offline CPU tests for the opt-in Mooncake pull drain & receipt runtime shim."""

from __future__ import annotations

import json
import os
import queue
import stat
import sys
import threading
import types
from types import SimpleNamespace

import pytest

from inferrsi.box.repos.vllm_ascend import pd_mooncake_shim as shim


def _fake_receiver():
    return SimpleNamespace(
        request_queue=queue.Queue(),
        finished_requests=queue.Queue(),
        invalid_block_ids=set(),
        invalid_block_ids_lock=threading.Lock(),
        is_alive=lambda: True,
    )


def test_pull_read_tracker_arm_finish_and_isolation():
    tracker = shim.PullReadTracker(rank=1)
    receiver = _fake_receiver()
    assert tracker.snapshot(receiver, "status", None) == {
        "dp_rank": 0,
        "pp_rank": 0,
        "tp_rank": 1,
        "unfinished_tasks": 0,
        "pending_reads": 0,
        "finished_requests": 0,
        "invalid_block_ids": 0,
    }
    tracker.snapshot(receiver, "arm", "cmpl-box-1")
    tracker.enqueue(["cmpl-box-1-abc", "unrelated-req"])
    assert tracker.snapshot(receiver, "status", None)["pending_reads"] == 2
    tracker.record_read(["cmpl-box-1-abc"], 65536)
    tracker.record_read(["unrelated-req"], 4096)

    req_match = SimpleNamespace(
        remote_engine_id="eng-prefill",
        remote_request_id="cmpl-box-1-p",
        remote_block_ids=[[1, 2]],
    )
    req_other = SimpleNamespace(
        remote_engine_id="eng-prefill",
        remote_request_id="unrelated-p",
        remote_block_ids=[[3]],
    )
    finished_q: queue.Queue = queue.Queue()
    tracker.finish("cmpl-box-1-abc", req_match, False, finished_q)
    tracker.finish("unrelated-req", req_other, False, finished_q)

    finished = tracker.snapshot(receiver, "finish", "cmpl-box-1")
    assert finished["pending_reads"] == 0
    assert finished["kv_handoff_witness"] == [
        {
            "request_id": "cmpl-box-1-abc",
            "remote_engine_id": "eng-prefill",
            "remote_request_id": "cmpl-box-1-p",
            "num_blocks": 2,
            "bytes_transferred": 65536,
            "failed": False,
            "dp_rank": 0,
            "pp_rank": 0,
            "tp_rank": 1,
        }
    ]
    assert "kv_handoff_witness" not in tracker.snapshot(receiver, "status", None)
    with pytest.raises(ValueError, match="Invalid Mooncake handoff probe transition"):
        tracker.snapshot(receiver, "finish", "cmpl-box-1")


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory permissions required")
def test_pull_receipts_atomic_json_and_reset_counters(tmp_path):
    p_dir = tmp_path / "p"
    d_dir = tmp_path / "d"
    p_dir.mkdir(mode=0o700)
    d_dir.mkdir(mode=0o700)

    producer_receipts = shim.PullReceipts(str(p_dir), dp_rank=0, dp_size=1)
    consumer_receipts = shim.PullReceipts(str(d_dir), dp_rank=0, dp_size=1)

    pool = SimpleNamespace(num_gpu_blocks=10, get_num_free_blocks=lambda: 9)
    manager = SimpleNamespace(block_pool=pool, get_block_ids=lambda _k: ())

    p_sched = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_producer=True, kv_role="kv_producer"),
        engine_id="eng-p",
        _reqs_need_send={},
        _reqs_need_recv={},
        _reqs_in_batch={},
        _reqs_recv_info={},
        _sending_thread=SimpleNamespace(
            is_alive=lambda: True,
            state_lock=threading.Lock(),
            delayed_free_requests={},
            renewed_requests={},
            finished_requests=queue.Queue(),
            lease_expired=False,
        ),
        _recving_thread=None,
        _heartbeat_thread=None,
    )
    producer_receipts.record("p-1", offered_blocks=3)
    producer_receipts.record("p-1", finished_sending=True)
    assert producer_receipts.publish(p_sched, manager) is True
    p_doc = json.loads((p_dir / "pull.json").read_text(encoding="utf-8"))
    assert p_doc["version"] == 1
    assert p_doc["sequence"] == 1
    assert p_doc["role"] == "kv_producer"
    assert p_doc["engine_id"] == "eng-p"
    assert p_doc["clean"] is True
    assert p_doc["requests"]["p-1"] == {"offered_blocks": 3, "finished_sending": True}

    d_sched = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_producer=False, kv_role="kv_consumer"),
        engine_id="eng-d",
        _reqs_need_send={},
        _reqs_need_recv={"d-busy": True},
        _reqs_in_batch={},
        _reqs_recv_info={},
        _sending_thread=None,
        _recving_thread=SimpleNamespace(
            is_alive=lambda: True,
            request_queue=queue.Queue(),
            notification_failed=False,
        ),
        _heartbeat_thread=SimpleNamespace(
            is_alive=lambda: True,
            state_lock=threading.Lock(),
            requests={},
            sending=False,
        ),
    )
    consumer_receipts.record("d-1", remote_request_id="p-1", external_tokens=2048, failed=False)
    consumer_receipts.record("d-1", consumed=True, status="FINISHED_STOPPED")
    assert consumer_receipts.publish(d_sched, manager) is False
    d_doc = json.loads((d_dir / "pull.json").read_text(encoding="utf-8"))
    assert d_doc["sequence"] == 1
    assert d_doc["clean"] is False
    assert d_doc["requests"]["d-1"] == {
        "remote_request_id": "p-1",
        "external_tokens": 2048,
        "consumed": True,
        "failed": False,
        "status": "FINISHED_STOPPED",
    }

    d_sched._reqs_need_recv.clear()
    assert consumer_receipts.publish(d_sched, manager) is True
    d_doc2 = json.loads((d_dir / "pull.json").read_text(encoding="utf-8"))
    assert d_doc2["sequence"] == 2
    assert d_doc2["clean"] is True


def test_shim_patches_legacy_connector_and_is_noop_when_native_exists(tmp_path):
    r_dir = tmp_path / "receipts"
    r_dir.mkdir(mode=0o700)
    receiver = _fake_receiver()
    receiver.tracker = shim.PullReadTracker(rank=0)

    class FakeConnector:
        def __init__(self, vllm_config, role, kv_cache_config=None):
            self.vllm_config = vllm_config
            self._kv_cache_manager = SimpleNamespace(
                block_pool=SimpleNamespace(num_gpu_blocks=4, get_num_free_blocks=lambda: 3),
                get_block_ids=lambda _k: (),
            )
            self.connector_scheduler = None
            self.connector_worker = SimpleNamespace(
                engine_id="eng-fake",
                _recving_thread=receiver,
            )

    conn_mod = types.ModuleType("fake_connector")
    conn_mod.MooncakePullConnector = FakeConnector
    assert shim.patch_connector_module(conn_mod) is True
    assert callable(getattr(FakeConnector, "get_kv_transfer_quiescence", None))
    assert callable(getattr(FakeConnector, "reset_cache", None))

    inst = FakeConnector(SimpleNamespace(), "worker")
    assert inst.get_kv_transfer_quiescence()["tp_rank"] == 0
    assert inst.reset_cache() is None

    class NativeConnector:
        def get_kv_transfer_quiescence(self, action="status", prefix=None):
            return {"native": True}

    native_mod = types.ModuleType("native_connector")
    native_mod.MooncakePullConnector = NativeConnector
    assert shim.patch_connector_module(native_mod) is False
    assert NativeConnector().get_kv_transfer_quiescence() == {"native": True}


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory permissions required")
def test_write_bootstrap_dir_permissions_and_env_gate(tmp_path, monkeypatch):
    bootstrap = shim.write_bootstrap_dir(tmp_path)
    assert bootstrap == tmp_path / "bootstrap"
    assert stat.S_IMODE(bootstrap.stat().st_mode) == 0o700
    site = bootstrap / "sitecustomize.py"
    assert site.is_file()
    text = site.read_text(encoding="utf-8")
    assert shim.SHIM_ENV in text
    assert "install_shim()" in text

    monkeypatch.delenv(shim.SHIM_ENV, raising=False)
    before = list(sys.meta_path)
    assert shim.install_shim() is False
    assert sys.meta_path == before

    if os.name == "posix":
        monkeypatch.setenv(shim.SHIM_ENV, "1")
        try:
            assert shim.install_shim() is True
            assert any(isinstance(h, shim._MooncakeImportHook) for h in sys.meta_path)
        finally:
            sys.meta_path[:] = [
                h for h in sys.meta_path if not isinstance(h, shim._MooncakeImportHook)
            ]


def test_native_connector_prevents_patching_other_modules_in_both_import_orders(
    tmp_path, monkeypatch
):
    conn_name = "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector"
    hb_name = "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.heartbeat"

    class NativeConnector:
        def get_kv_transfer_quiescence(self, action="status", prefix=None):
            return {"native": True}

    class Heartbeat:
        def __init__(self):
            self.requests = {}

    orig_hb_init = Heartbeat.__init__
    conn_mod = types.ModuleType(conn_name)
    conn_mod.MooncakePullConnector = NativeConnector
    hb_mod = types.ModuleType(hb_name)
    hb_mod.MooncakeHeartbeatThread = Heartbeat

    monkeypatch.setenv(shim.SHIM_ENV, "1")
    monkeypatch.setitem(sys.modules, conn_name, conn_mod)
    monkeypatch.setitem(sys.modules, hb_name, hb_mod)
    try:
        assert shim.install_shim() is False
        assert Heartbeat.__init__ is orig_hb_init
        assert not getattr(Heartbeat, shim._SHIM_TAG, False)
        assert shim.patch_heartbeat_module(hb_mod) is False
        assert Heartbeat.__init__ is orig_hb_init
    finally:
        sys.meta_path[:] = [
            h for h in sys.meta_path if not isinstance(h, shim._MooncakeImportHook)
        ]

    pkg_root = tmp_path / "native_pkg"
    mc_dir = pkg_root / "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake"
    mc_dir.mkdir(parents=True)
    for rel in (
        "vllm_ascend",
        "vllm_ascend/distributed",
        "vllm_ascend/distributed/kv_transfer",
        "vllm_ascend/distributed/kv_transfer/kv_p2p",
        "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake",
    ):
        (pkg_root / rel / "__init__.py").write_text("", encoding="utf-8")
    (mc_dir / "heartbeat.py").write_text(
        "class MooncakeHeartbeatThread:\n"
        "    def __init__(self):\n"
        "        self.requests = {}\n",
        encoding="utf-8",
    )
    (mc_dir / "connector.py").write_text(
        "class MooncakePullConnector:\n"
        "    def get_kv_transfer_quiescence(self, action='status', prefix=None):\n"
        "        return {'native': True}\n",
        encoding="utf-8",
    )

    saved_modules = {
        name: sys.modules.pop(name)
        for name in list(sys.modules)
        if name == "vllm_ascend" or name.startswith("vllm_ascend.")
    }
    monkeypatch.syspath_prepend(str(pkg_root))
    try:
        assert shim.install_shim() is False
        assert not any(isinstance(h, shim._MooncakeImportHook) for h in sys.meta_path)
        import importlib

        loaded_hb = importlib.import_module(hb_name)
        orig_loaded_init = loaded_hb.MooncakeHeartbeatThread.__init__
        assert shim.patch_heartbeat_module(loaded_hb) is False
        assert loaded_hb.MooncakeHeartbeatThread.__init__ is orig_loaded_init
        assert not getattr(loaded_hb.MooncakeHeartbeatThread, shim._SHIM_TAG, False)
        loaded_conn = importlib.import_module(conn_name)
        assert shim.patch_connector_module(loaded_conn) is False
        assert not getattr(loaded_conn.MooncakePullConnector, shim._SHIM_TAG, False)

        for name in list(sys.modules):
            if name == "vllm_ascend" or name.startswith("vllm_ascend."):
                sys.modules.pop(name, None)
        sys.meta_path.insert(0, shim._MooncakeImportHook())
        hooked_hb = importlib.import_module(hb_name)
        assert not getattr(hooked_hb.MooncakeHeartbeatThread, shim._SHIM_TAG, False)
        hooked_conn = importlib.import_module(conn_name)
        assert not getattr(hooked_conn.MooncakePullConnector, shim._SHIM_TAG, False)
    finally:
        for name in list(sys.modules):
            if name == "vllm_ascend" or name.startswith("vllm_ascend."):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)
        sys.meta_path[:] = [
            h for h in sys.meta_path if not isinstance(h, shim._MooncakeImportHook)
        ]


def test_patch_heartbeat_handles_staticmethod_classmethod_and_multi_peer_tracking(tmp_path):
    closed_calls: list[tuple[object, object]] = []

    class StaticHeartbeat:
        def __init__(self, interval: float = 5.0):
            self.interval = interval
            self.requests: dict[str, tuple[str, int, str]] = {}
            self.state_lock = threading.Lock()

        def is_alive(self) -> bool:
            return True

        @staticmethod
        def _connect_peer(context, endpoint, poller):
            if endpoint[1] == 0:
                return None
            return (context, endpoint, poller)

        @staticmethod
        def _close_peer(peer, poller):
            closed_calls.append((peer, poller))

    mod_static = types.ModuleType("fake_hb_static")
    mod_static.MooncakeHeartbeatThread = StaticHeartbeat
    assert shim.patch_heartbeat_module(mod_static) is True

    hb = StaticHeartbeat()
    assert hb.sending is False
    assert hb._connect_peer("ctx", ("127.0.0.1", 0), "poller") is None
    assert hb.sending is False

    peer1 = hb._connect_peer("ctx", ("127.0.0.1", 1001), "poller")
    peer2 = hb._connect_peer("ctx", ("127.0.0.1", 1002), "poller")
    assert peer1 == ("ctx", ("127.0.0.1", 1001), "poller")
    assert peer2 == ("ctx", ("127.0.0.1", 1002), "poller")
    assert hb.sending is True

    hb._close_peer(peer1, "poller")
    assert hb.sending is True
    hb._close_peer(peer1, "poller")
    hb._close_peer(("ctx", ("127.0.0.1", 9999), "poller"), "poller")
    assert hb.sending is True
    hb._close_peer(peer2, "poller")
    assert hb.sending is False
    assert closed_calls == [
        (peer1, "poller"),
        (peer1, "poller"),
        (("ctx", ("127.0.0.1", 9999), "poller"), "poller"),
        (peer2, "poller"),
    ]

    hb.requests["req-timeout"] = ("127.0.0.1", 1001, "remote-1")
    peer_timeout = hb._connect_peer("ctx", ("127.0.0.1", 1001), "poller")
    assert hb.sending is True
    hb._close_peer(peer_timeout, "poller")
    assert hb.sending is False
    if os.name == "posix":
        r_dir = tmp_path / "hb-drain"
        r_dir.mkdir(mode=0o700)
        receipts = shim.PullReceipts(str(r_dir), dp_rank=0, dp_size=1)
        pool = SimpleNamespace(num_gpu_blocks=4, get_num_free_blocks=lambda: 3)
        manager = SimpleNamespace(block_pool=pool, get_block_ids=lambda _k: ())
        d_sched = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(is_kv_producer=False, kv_role="kv_consumer"),
            engine_id="eng-d",
            _reqs_need_send={},
            _reqs_need_recv={},
            _reqs_in_batch={},
            _reqs_recv_info={},
            _sending_thread=None,
            _recving_thread=SimpleNamespace(
                is_alive=lambda: True,
                request_queue=queue.Queue(),
                notification_failed=False,
            ),
            _heartbeat_thread=hb,
        )
        assert receipts.publish(d_sched, manager) is False
        busy_doc = json.loads((r_dir / "pull.json").read_text(encoding="utf-8"))
        assert busy_doc["pending"]["renewals"] == 1
        hb.requests.pop("req-timeout")
        assert receipts.publish(d_sched, manager) is True
        clean_doc = json.loads((r_dir / "pull.json").read_text(encoding="utf-8"))
        assert clean_doc["pending"]["renewals"] == 0
        assert clean_doc["clean"] is True
    else:
        hb.requests.pop("req-timeout")
    assert hb.sending is False
    assert len(hb.requests) + int(hb.sending) == 0

    class ClassMethodHeartbeat:
        def __init__(self):
            self.requests = {}
            self.state_lock = threading.Lock()

        @classmethod
        def _connect_peer(cls, context, endpoint, poller):
            return (cls.__name__, context, endpoint, poller)

        @classmethod
        def _close_peer(cls, peer, poller):
            return (cls.__name__, peer, poller)

    mod_cls = types.ModuleType("fake_hb_cls")
    mod_cls.MooncakeHeartbeatThread = ClassMethodHeartbeat
    assert shim.patch_heartbeat_module(mod_cls) is True
    hb_cls = ClassMethodHeartbeat()
    peer_c = hb_cls._connect_peer("ctx", ("127.0.0.1", 1003), "poller")
    assert peer_c == ("ClassMethodHeartbeat", "ctx", ("127.0.0.1", 1003), "poller")
    assert hb_cls.sending is True
    assert hb_cls._close_peer(peer_c, "poller") == ("ClassMethodHeartbeat", peer_c, "poller")
    assert hb_cls.sending is False

    class InstanceMethodHeartbeat:
        def __init__(self):
            self.requests = {}
            self.state_lock = threading.Lock()

        def _connect_peer(self, context, endpoint, poller):
            return (self, context, endpoint, poller)

        def _close_peer(self, peer, poller):
            return (self, peer, poller)

    mod_inst = types.ModuleType("fake_hb_inst")
    mod_inst.MooncakeHeartbeatThread = InstanceMethodHeartbeat
    assert shim.patch_heartbeat_module(mod_inst) is True
    hb_inst = InstanceMethodHeartbeat()
    peer_i = hb_inst._connect_peer("ctx", ("127.0.0.1", 1004), "poller")
    assert peer_i == (hb_inst, "ctx", ("127.0.0.1", 1004), "poller")
    assert hb_inst.sending is True
    hb_inst._close_peer(peer_i, "poller")
    assert hb_inst.sending is False


def test_patch_pull_scheduler_log_lease_finish_distinguishes_normal_done_from_expiry():
    logged: list[tuple[str, float | None]] = []

    class FakeSendingThread:
        def __init__(self):
            self.state_lock = threading.Lock()

        def _retrieve_expired_requests_locked(self):
            return []

        def _log_lease_finish(self, request_id: str, expired_by: float | None = None) -> None:
            logged.append((request_id, expired_by))

    class FakeScheduler:
        def __init__(self, vllm_config):
            self.kv_transfer_config = SimpleNamespace(get_from_extra_config=lambda _k, d=None: d)

        def update_state_after_alloc(self, request, blocks, num_external_tokens):
            pass

        def request_finished(self, request, block_ids):
            return False, None

        def update_connector_output(self, connector_output):
            pass

    mod = types.ModuleType("fake_pull_sched")
    mod.MooncakePullConnectorScheduler = FakeScheduler
    mod.MooncakeSchedulerSendingThread = FakeSendingThread
    assert shim.patch_pull_scheduler_module(mod) is True

    sender = FakeSendingThread()
    assert sender.lease_expired is False
    sender._log_lease_finish("req-normal-1")
    sender._log_lease_finish("req-normal-2", None)
    sender._log_lease_finish("req-normal-3", expired_by=None)
    assert sender.lease_expired is False

    sender._log_lease_finish("req-expired-zero", 0.0)
    assert sender.lease_expired is True

    sender2 = FakeSendingThread()
    sender2._log_lease_finish("req-expired-kw", expired_by=1.25)
    assert sender2.lease_expired is True
    assert logged == [
        ("req-normal-1", None),
        ("req-normal-2", None),
        ("req-normal-3", None),
        ("req-expired-zero", 0.0),
        ("req-expired-kw", 1.25),
    ]

    class UnknownSignatureSendingThread:
        def __init__(self):
            self.state_lock = threading.Lock()

        def _retrieve_expired_requests_locked(self):
            return []

        def _log_lease_finish(self, request_id: str, reason: str = "unknown") -> None:
            pass

    class FakeScheduler2:
        def __init__(self, vllm_config):
            self.kv_transfer_config = SimpleNamespace(get_from_extra_config=lambda _k, d=None: d)

        def update_state_after_alloc(self, request, blocks, num_external_tokens):
            pass

        def request_finished(self, request, block_ids):
            return False, None

        def update_connector_output(self, connector_output):
            pass

    mod2 = types.ModuleType("fake_pull_sched_unknown_sig")
    mod2.MooncakePullConnectorScheduler = FakeScheduler2
    mod2.MooncakeSchedulerSendingThread = UnknownSignatureSendingThread
    assert shim.patch_pull_scheduler_module(mod2) is True
    unknown_sender = UnknownSignatureSendingThread()
    unknown_sender._log_lease_finish("req-unknown")
    assert unknown_sender.lease_expired is True
