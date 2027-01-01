"""Opt-in runtime Mooncake pull drain and READ receipt shim for Box-managed PD servers."""

from __future__ import annotations

import ast
import contextlib
import importlib.abc
import inspect
import json
import os
import stat
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

SHIM_ENV = "INFERRSI_BOX_PD_PULL_SHIM"
_SHIM_TAG = "_inferrsi_box_pd_mooncake_shimmed"
_CONNECTOR_MODULE = "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector"
_TARGET_MODULES = frozenset(
    {
        _CONNECTOR_MODULE,
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.heartbeat",
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_scheduler",
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker",
    }
)
_READ_LOCAL = threading.local()


def _source_defines_native_quiescence(path: Path) -> bool:
    try:
        if not path.is_file():
            return False
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, UnicodeDecodeError, SyntaxError):
        return False
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "MooncakePullConnector":
            for item in node.body:
                if (
                    isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and item.name == "get_kv_transfer_quiescence"
                ):
                    return True
    return False


_CONNECTOR_RELPATH = Path("vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/connector.py")


def _find_connector_source(module: Any = None) -> Path | None:
    mod_file = getattr(module, "__file__", None) if module is not None else None
    if isinstance(mod_file, str) and mod_file:
        sibling = Path(mod_file).resolve().with_name("connector.py")
        if sibling.is_file():
            return sibling
    pkg = sys.modules.get("vllm_ascend")
    for base in getattr(pkg, "__path__", ()) or ():
        candidate = Path(base) / "distributed/kv_transfer/kv_p2p/mooncake/connector.py"
        if candidate.is_file():
            return candidate
    for entry in list(sys.path):
        try:
            candidate = Path(entry or ".") / _CONNECTOR_RELPATH
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def _has_native_connector_quiescence(module: Any = None) -> bool:
    for candidate in (module, sys.modules.get(_CONNECTOR_MODULE)):
        if candidate is None:
            continue
        conn_cls = getattr(candidate, "MooncakePullConnector", None)
        if conn_cls is None:
            continue
        if getattr(conn_cls, _SHIM_TAG, False):
            return False
        return callable(getattr(conn_cls, "get_kv_transfer_quiescence", None))
    connector_path = _find_connector_source(module)
    if connector_path is not None:
        return _source_defines_native_quiescence(connector_path)
    return False


class PullReadTracker:
    """Count submitted requests through completion, even after queue.task_done()."""

    def __init__(self, rank: int, dp_rank: int = 0, pp_rank: int = 0) -> None:
        if (
            type(rank) is not int
            or rank < 0
            or type(dp_rank) is not int
            or dp_rank < 0
            or type(pp_rank) is not int
            or pp_rank < 0
        ):
            raise ValueError("PullReadTracker ranks must be non-negative integers")
        self.rank = rank
        self.dp_rank = dp_rank
        self.pp_rank = pp_rank
        self.lock = threading.Lock()
        self.pending: set[str] = set()
        self.armed: str | None = None
        self.reads: dict[str, int] = {}
        self.completed: list[dict[str, Any]] = []
        self.failed = False

    def enqueue(self, ids) -> None:
        with self.lock:
            if self.pending.intersection(ids):
                self.failed = True
            self.pending.update(ids)

    def record_read(self, request_ids: list[str], size: int) -> None:
        if self.armed is None:
            return
        with self.lock:
            if len(request_ids) != 1 or self.armed is None:
                self.failed = True
                return
            key = request_ids[0]
            if key.startswith(self.armed):
                self.reads[key] = self.reads.get(key, 0) + size

    def finish(self, key, request, failed, finished_queue) -> None:
        with self.lock:
            if key not in self.pending or failed:
                self.failed = True
            if self.armed is not None and key.startswith(self.armed):
                self.completed.append(
                    dict(
                        request_id=key,
                        remote_engine_id=request.remote_engine_id,
                        remote_request_id=request.remote_request_id,
                        num_blocks=sum(map(len, request.remote_block_ids)),
                        bytes_transferred=self.reads.pop(key, 0),
                        failed=failed,
                        dp_rank=self.dp_rank,
                        pp_rank=self.pp_rank,
                        tp_rank=self.rank,
                    )
                )
            finished_queue.put((key, failed))
            self.pending.discard(key)

    def snapshot(self, receiver, action: str, prefix: str | None) -> dict[str, Any]:
        with self.lock, receiver.invalid_block_ids_lock:
            counts = dict(
                unfinished_tasks=receiver.request_queue.unfinished_tasks,
                pending_reads=len(self.pending),
                finished_requests=receiver.finished_requests.qsize(),
                invalid_block_ids=len(receiver.invalid_block_ids),
            )
            if self.failed or not receiver.is_alive():
                raise RuntimeError("Mooncake pull receiver failed")
            result: dict[str, Any] = {
                "dp_rank": self.dp_rank,
                "pp_rank": self.pp_rank,
                "tp_rank": self.rank,
                **counts,
            }
            if action == "status":
                return result
            if any(counts.values()) or not prefix:
                raise RuntimeError("Mooncake pull receiver has not settled")
            if action == "arm" and self.armed is None:
                self.armed = prefix
            elif action == "finish" and prefix == self.armed:
                result["kv_handoff_witness"], self.completed = self.completed, []
                self.armed = None
                self.reads.clear()
            else:
                raise ValueError("Invalid Mooncake handoff probe transition")
            return result


class PullReceipts:
    """Scheduler-owned request ledger published only on an explicit cache barrier."""

    def __init__(self, directory: str, dp_rank: int = 0, dp_size: int = 1) -> None:
        if (
            type(dp_rank) is not int
            or type(dp_size) is not int
            or dp_size < 1
            or not 0 <= dp_rank < dp_size
        ):
            raise ValueError("PullReceipts requires 0 <= dp_rank < dp_size")
        self.directory = Path(directory)
        info = self.directory.lstat()
        if (
            not self.directory.is_absolute()
            or not stat.S_ISDIR(info.st_mode)
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o077
        ):
            raise ValueError(
                "pull_receipt_dir must be an absolute private directory owned by the scheduler user"
            )
        self.dp_rank = dp_rank
        self.dp_size = dp_size
        self.sequence = 0
        self._lock = threading.Lock()
        self._requests: dict[str, dict[str, Any]] = {}
        self.failure: str | None = None

    def record(self, request_id: str, **fields) -> None:
        with self._lock:
            if self.failure is not None:
                return
            if len(request_id) > 256 or (
                request_id not in self._requests and len(self._requests) >= 16384
            ):
                self.failure = "overflow"
                return
            row = self._requests.setdefault(request_id, {})
            if row.keys() & fields.keys():
                self.failure = "duplicate"
                return
            row.update(fields)

    def received(self, request_id: str) -> bool:
        with self._lock:
            row = self._requests.get(request_id, {})
            return row.get("external_tokens", 0) > 0 and row.get("failed") is False

    def snapshot(self, scheduler, manager) -> dict[str, Any]:
        with self._lock:
            requests = {key: row.copy() for key, row in self._requests.items()}
            failure = self.failure
            sequence = self.sequence
        pending = {
            "send": len(scheduler._reqs_need_send),
            "recv": len(scheduler._reqs_need_recv),
            "batch": len(scheduler._reqs_in_batch),
            "recv_info": len(scheduler._reqs_recv_info),
        }
        sender = scheduler._sending_thread
        receiver = scheduler._recving_thread
        heartbeat = scheduler._heartbeat_thread
        if scheduler.kv_transfer_config.is_kv_producer:
            if sender is None or not sender.is_alive():
                failure = "sender_unavailable"
            else:
                with sender.state_lock:
                    pending.update(
                        delayed=len(sender.delayed_free_requests),
                        renewed=len(sender.renewed_requests),
                        finished=sender.finished_requests.qsize(),
                    )
                    if getattr(sender, "lease_expired", False):
                        failure = "expired"
        else:
            if (
                receiver is None
                or heartbeat is None
                or not receiver.is_alive()
                or not heartbeat.is_alive()
            ):
                failure = "receiver_unavailable"
            else:
                pending["done"] = receiver.request_queue.unfinished_tasks
                if getattr(receiver, "notification_failed", False):
                    failure = "notification_failed"
                with heartbeat.state_lock:
                    pending["renewals"] = len(heartbeat.requests) + int(
                        getattr(heartbeat, "sending", False)
                    )
        if manager is None:
            failure = "cache_manager_unbound"
        else:
            pool = manager.block_pool
            used = pool.num_gpu_blocks - pool.get_num_free_blocks()
            if used < 1:
                failure = "invalid_block_pool"
            pending["owned_blocks"] = max(0, used - 1)
            pending["owners"] = sum(any(manager.get_block_ids(key)) for key in requests)
        return dict(
            version=1,
            sequence=sequence,
            engine_id=str(scheduler.engine_id),
            role=scheduler.kv_transfer_config.kv_role,
            dp_rank=self.dp_rank,
            dp_size=self.dp_size,
            failure=failure,
            pending=pending,
            requests=requests,
            clean=failure is None and not any(pending.values()),
        )

    def _atomic_write(self, filename: str, payload: str) -> None:
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                dir=self.directory,
                prefix=f".{filename}.",
                delete=False,
            ) as out:
                tmp_path = out.name
                out.write(payload)
            os.replace(tmp_path, self.directory / filename)
            tmp_path = None
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_path)

    def publish(self, scheduler, manager) -> bool:
        with self._lock:
            self.sequence += 1
        status = self.snapshot(scheduler, manager)
        payload = json.dumps(status)
        self._atomic_write(f"pull-dp{self.dp_rank}.json", payload)
        if self.dp_size == 1:
            self._atomic_write("pull.json", payload)
        return status["clean"]


def _invoke_class_hook(
    raw_attr: Any, cls: type, instance: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Any:
    if isinstance(raw_attr, staticmethod):
        return raw_attr.__func__(*args, **kwargs)
    if isinstance(raw_attr, classmethod):
        return raw_attr.__func__(cls, *args, **kwargs)
    return raw_attr(instance, *args, **kwargs)


def patch_heartbeat_module(module: Any) -> bool:
    if _has_native_connector_quiescence(module):
        return False
    cls = getattr(module, "MooncakeHeartbeatThread", None)
    if cls is None or getattr(cls, _SHIM_TAG, False):
        return False
    orig_init = cls.__init__
    try:
        raw_connect = inspect.getattr_static(cls, "_connect_peer")
    except AttributeError:
        raw_connect = getattr(cls, "_connect_peer", None)
    try:
        raw_close = inspect.getattr_static(cls, "_close_peer")
    except AttributeError:
        raw_close = getattr(cls, "_close_peer", None)
    orig_connect = getattr(cls, "_connect_peer", None)
    orig_close = getattr(cls, "_close_peer", None)

    def patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if not hasattr(self, "sending"):
            self.sending = False
        if not hasattr(self, "_open_peer_ids"):
            self._open_peer_ids = set()

    cls.__init__ = patched_init
    if (
        callable(orig_connect)
        and callable(orig_close)
        and raw_connect is not None
        and raw_close is not None
    ):

        def patched_connect(self, *args, **kwargs):
            peer = _invoke_class_hook(raw_connect, type(self), self, args, kwargs)
            if peer is not None:
                with self.state_lock:
                    peer_ids = getattr(self, "_open_peer_ids", None)
                    if peer_ids is None:
                        peer_ids = set()
                        self._open_peer_ids = peer_ids
                    peer_ids.add(id(peer))
                    self.sending = True
            return peer

        def patched_close(self, *args, **kwargs):
            peer = kwargs.get("peer", args[0] if args else None)
            try:
                return _invoke_class_hook(raw_close, type(self), self, args, kwargs)
            finally:
                with self.state_lock:
                    peer_ids = getattr(self, "_open_peer_ids", None)
                    if peer_ids is not None:
                        if peer is not None:
                            peer_ids.discard(id(peer))
                        self.sending = bool(peer_ids)
                    else:
                        self.sending = False

        cls._connect_peer = patched_connect
        cls._close_peer = patched_close
    setattr(cls, _SHIM_TAG, True)
    return True


def patch_pull_scheduler_module(module: Any) -> bool:
    if _has_native_connector_quiescence(module):
        return False
    sched_cls = getattr(module, "MooncakePullConnectorScheduler", None)
    send_cls = getattr(module, "MooncakeSchedulerSendingThread", None)
    recv_cls = getattr(module, "MooncakeSchedulerRecvingThread", None)
    if sched_cls is None or getattr(sched_cls, _SHIM_TAG, False):
        return False
    if hasattr(sched_cls, "receipts"):
        return False

    if send_cls is not None and not getattr(send_cls, _SHIM_TAG, False):
        orig_send_init = send_cls.__init__
        orig_retrieve = getattr(send_cls, "_retrieve_expired_requests_locked", None)
        orig_log_expire = getattr(send_cls, "_log_lease_finish", None)

        def send_init(self, *args, **kwargs):
            orig_send_init(self, *args, **kwargs)
            if not hasattr(self, "lease_expired"):
                self.lease_expired = False

        send_cls.__init__ = send_init
        if callable(orig_retrieve):

            def retrieve_expired(self, *args, **kwargs):
                expired = orig_retrieve(self, *args, **kwargs)
                if expired:
                    self.lease_expired = True
                return expired

            send_cls._retrieve_expired_requests_locked = retrieve_expired
        if callable(orig_log_expire):
            try:
                log_expire_sig = inspect.signature(orig_log_expire)
            except (TypeError, ValueError):
                log_expire_sig = None
            has_expired_by = (
                log_expire_sig is not None and "expired_by" in log_expire_sig.parameters
            )

            def log_lease_finish(self, *args, **kwargs):
                expired = True
                if has_expired_by and log_expire_sig is not None:
                    try:
                        bound = log_expire_sig.bind(self, *args, **kwargs)
                        bound.apply_defaults()
                        expired = bound.arguments.get("expired_by") is not None
                    except TypeError:
                        expired = True
                if expired:
                    with self.state_lock:
                        self.lease_expired = True
                return orig_log_expire(self, *args, **kwargs)

            send_cls._log_lease_finish = log_lease_finish
        setattr(send_cls, _SHIM_TAG, True)

    if recv_cls is not None and not getattr(recv_cls, _SHIM_TAG, False):
        orig_recv_init = recv_cls.__init__
        orig_send_done = getattr(recv_cls, "_send_done_recving", None)

        def recv_init(self, *args, **kwargs):
            orig_recv_init(self, *args, **kwargs)
            if not hasattr(self, "notification_failed"):
                self.notification_failed = False

        recv_cls.__init__ = recv_init
        if callable(orig_send_done):

            def send_done_recving(self, *args, **kwargs):
                try:
                    return orig_send_done(self, *args, **kwargs)
                except Exception:
                    self.notification_failed = True
                    raise

            recv_cls._send_done_recving = send_done_recving
        setattr(recv_cls, _SHIM_TAG, True)

    orig_init = sched_cls.__init__
    orig_alloc = sched_cls.update_state_after_alloc
    orig_finished = sched_cls.request_finished
    orig_output = sched_cls.update_connector_output
    sched_cls.receipts = None

    def sched_init(self, vllm_config, *args, **kwargs):
        orig_init(self, vllm_config, *args, **kwargs)
        self.receipts = None
        directory = self.kv_transfer_config.get_from_extra_config("pull_receipt_dir", None)
        if directory is not None:
            parallel = vllm_config.parallel_config
            self.receipts = PullReceipts(
                directory,
                dp_rank=parallel.data_parallel_index,
                dp_size=parallel.data_parallel_size,
            )

    def sched_alloc(self, request, blocks, num_external_tokens):
        had_recv = request.request_id in self._reqs_recv_info
        orig_alloc(self, request, blocks, num_external_tokens)
        if (
            self.receipts is not None
            and not had_recv
            and request.request_id in self._reqs_recv_info
        ):
            self.receipts.record(request.request_id, external_tokens=num_external_tokens)

    def sched_finished(self, request, block_ids):
        params = request.kv_transfer_params
        is_virtual_consumer = (
            params is not None
            and params.get("do_virtual", False)
            and self.kv_transfer_config.is_kv_consumer
        )
        if (
            self.receipts is not None
            and self.kv_transfer_config.is_kv_consumer
            and not is_virtual_consumer
        ):
            status_name = getattr(request.status, "name", str(request.status))
            normal = status_name in ("FINISHED_STOPPED", "FINISHED_LENGTH_CAPPED")
            consumed = bool(
                normal
                and not request.num_preemptions
                and request.output_token_ids
                and self.receipts.received(request.request_id)
            )
            self.receipts.record(request.request_id, consumed=consumed, status=status_name)
        delay_free_blocks, metadata = orig_finished(self, request, block_ids)
        if (
            self.receipts is not None
            and delay_free_blocks
            and isinstance(metadata, dict)
            and isinstance(metadata.get("remote_block_ids"), (list, tuple))
        ):
            offered_blocks = sum(len(group) for group in metadata["remote_block_ids"])
            self.receipts.record(request.request_id, offered_blocks=offered_blocks)
        return delay_free_blocks, metadata

    def sched_output(self, connector_output):
        receipts = self.receipts
        if receipts is None:
            return orig_output(self, connector_output)
        recving_remotes = {
            req_id: self._reqs_recv_info.get(req_id)
            for req_id in (connector_output.finished_recving or ())
        }
        prior_finished = set(connector_output.finished_sending or ())
        orig_output(self, connector_output)
        failed_recving = connector_output.failed_recving or ()
        for req_id, remote in recving_remotes.items():
            if remote is not None:
                receipts.record(
                    req_id,
                    remote_request_id=remote[2],
                    failed=req_id in failed_recving,
                )
        for req_id in set(connector_output.finished_sending or ()) - prior_finished:
            receipts.record(req_id, finished_sending=True)

    sched_cls.__init__ = sched_init
    sched_cls.update_state_after_alloc = sched_alloc
    sched_cls.request_finished = sched_finished
    sched_cls.update_connector_output = sched_output
    setattr(sched_cls, _SHIM_TAG, True)
    return True


def patch_pull_worker_module(module: Any) -> bool:
    if _has_native_connector_quiescence(module):
        return False
    recv_cls = getattr(module, "MooncakePullRecvingThread", None)
    if recv_cls is None or getattr(recv_cls, _SHIM_TAG, False):
        return False
    if hasattr(recv_cls, "tracker"):
        return False

    orig_init = recv_cls.__init__
    orig_add = recv_cls.add_requests
    orig_finish = recv_cls._finish_request
    orig_exec_bucket = getattr(recv_cls, "_execute_tp_transfer_bucket", None)
    orig_batch_read = getattr(module, "batch_transfer_sync_read", None)
    recv_cls.tracker = None

    def recv_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.tracker = None
        transfer = self.vllm_config.kv_transfer_config
        if (
            transfer is not None
            and transfer.get_from_extra_config("pull_receipt_dir", None) is not None
        ):
            if self.pull_transfer_mode != "request":
                raise ValueError("Mooncake handoff probes require request mode")
            parallel = getattr(self.vllm_config, "parallel_config", None)
            serving_dp_rank = getattr(parallel, "data_parallel_index", self.dp_rank)
            if type(serving_dp_rank) is not int:
                serving_dp_rank = self.dp_rank
            self.tracker = PullReadTracker(
                self.tp_rank, dp_rank=serving_dp_rank, pp_rank=self.pp_rank
            )

    def recv_add(self, remote_engine_id, requests):
        if requests and self.tracker is not None:
            self.tracker.enqueue(requests)
        return orig_add(self, remote_engine_id, requests)

    def recv_finish(self, request_id, request, failed):
        if self.tracker is None:
            return orig_finish(self, request_id, request, failed)
        if failed:
            self._mark_request_failed(request)
        self.tracker.finish(request_id, request, failed, self.finished_requests)

    recv_cls.__init__ = recv_init
    recv_cls.add_requests = recv_add
    recv_cls._finish_request = recv_finish

    if callable(orig_exec_bucket) and callable(orig_batch_read):

        def wrapped_batch_read(engine, session_id, src_addrs, dst_addrs, lengths):
            ret = orig_batch_read(engine, session_id, src_addrs, dst_addrs, lengths)
            if ret >= 0:
                acc = getattr(_READ_LOCAL, "bytes_read", None)
                if acc is not None:
                    acc[0] += int(lengths.sum())
            return ret

        def recv_exec_bucket(self, *args, **kwargs):
            tracker = self.tracker
            if tracker is None or tracker.armed is None:
                return orig_exec_bucket(self, *args, **kwargs)
            transfer_entries_by_spec = (
                kwargs["transfer_entries_by_spec"]
                if "transfer_entries_by_spec" in kwargs
                else args[-1]
            )
            request_ids = sorted(
                {
                    req_id
                    for by_layer in transfer_entries_by_spec.values()
                    for entries in by_layer.values()
                    for req_id, _, _ in entries
                }
            )
            acc = [0]
            prev = getattr(_READ_LOCAL, "bytes_read", None)
            _READ_LOCAL.bytes_read = acc
            try:
                result = orig_exec_bucket(self, *args, **kwargs)
            finally:
                _READ_LOCAL.bytes_read = prev
            if acc[0] > 0:
                tracker.record_read(request_ids, acc[0])
            return result

        module.batch_transfer_sync_read = wrapped_batch_read
        recv_cls._execute_tp_transfer_bucket = recv_exec_bucket

    setattr(recv_cls, _SHIM_TAG, True)
    return True


def patch_connector_module(module: Any) -> bool:
    if _has_native_connector_quiescence(module):
        return False
    conn_cls = getattr(module, "MooncakePullConnector", None)
    if conn_cls is None or getattr(conn_cls, _SHIM_TAG, False):
        return False
    if callable(getattr(conn_cls, "get_kv_transfer_quiescence", None)):
        return False

    orig_reset = getattr(conn_cls, "reset_cache", None)

    def reset_cache(self) -> bool | None:
        scheduler = getattr(self, "connector_scheduler", None)
        receipts = getattr(scheduler, "receipts", None)
        if receipts is None:
            return orig_reset(self) if callable(orig_reset) else None
        return receipts.publish(scheduler, getattr(self, "_kv_cache_manager", None))

    def get_kv_transfer_quiescence(
        self, action: str = "status", prefix: str | None = None
    ) -> dict[str, Any]:
        scheduler = getattr(self, "connector_scheduler", None)
        receipts = getattr(scheduler, "receipts", None)
        if receipts is not None:
            if action != "status":
                raise ValueError("Scheduler diagnostics are read-only")
            return receipts.snapshot(scheduler, getattr(self, "_kv_cache_manager", None))
        worker = getattr(self, "connector_worker", None)
        receiver = getattr(worker, "_recving_thread", None)
        tracker = getattr(receiver, "tracker", None)
        if receiver is not None and tracker is not None:
            return tracker.snapshot(receiver, action, prefix)
        raise RuntimeError("Mooncake pull diagnostics are unavailable on this role")

    conn_cls.reset_cache = reset_cache
    conn_cls.get_kv_transfer_quiescence = get_kv_transfer_quiescence
    setattr(conn_cls, _SHIM_TAG, True)
    return True


_PATCHERS = {
    "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.heartbeat": patch_heartbeat_module,
    "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_scheduler": (
        patch_pull_scheduler_module
    ),
    "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker": patch_pull_worker_module,
    "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector": patch_connector_module,
}


def patch_loaded_module(name: str, module: Any) -> bool:
    patcher = _PATCHERS.get(name)
    return patcher(module) if patcher is not None else False


class _WrappingLoader(importlib.abc.Loader):
    def __init__(self, inner: Any, fullname: str) -> None:
        self._inner = inner
        self._fullname = fullname

    def create_module(self, spec):
        create = getattr(self._inner, "create_module", None)
        return create(spec) if callable(create) else None

    def exec_module(self, module):
        self._inner.exec_module(module)
        patch_loaded_module(self._fullname, module)


class _MooncakeImportHook(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._in_progress: set[str] = set()

    def find_spec(self, fullname, path, target=None):
        if fullname not in _TARGET_MODULES or fullname in self._in_progress:
            return None
        self._in_progress.add(fullname)
        try:
            for finder in sys.meta_path:
                if finder is self:
                    continue
                find_spec = getattr(finder, "find_spec", None)
                if not callable(find_spec):
                    continue
                spec = find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _WrappingLoader(spec.loader, fullname)
                    return spec
            return None
        finally:
            self._in_progress.discard(fullname)


def install_shim() -> bool:
    """Install the opt-in Mooncake pull receipt shim when activated by Box."""
    if os.environ.get(SHIM_ENV) != "1":
        return False
    if _has_native_connector_quiescence():
        return False
    for name in sorted(_TARGET_MODULES):
        loaded = sys.modules.get(name)
        if loaded is not None:
            patch_loaded_module(name, loaded)
    if not any(isinstance(finder, _MooncakeImportHook) for finder in sys.meta_path):
        sys.meta_path.insert(0, _MooncakeImportHook())
    return True


def write_bootstrap_dir(parent_dir: Path) -> Path:
    """Create a private 0700 bootstrap directory with sitecustomize.py for child processes."""
    bootstrap = parent_dir / "bootstrap"
    bootstrap.mkdir(mode=0o700, exist_ok=True)
    os.chmod(bootstrap, 0o700)
    script = bootstrap / "sitecustomize.py"
    script.write_text(
        "import os, sys\n"
        "_here = os.path.dirname(os.path.abspath(__file__))\n"
        "def _chain():\n"
        "    for _entry in list(sys.path):\n"
        "        try:\n"
        "            if os.path.abspath(_entry or '.') == _here:\n"
        "                continue\n"
        "        except OSError:\n"
        "            continue\n"
        "        _cand = os.path.join(_entry or '.', 'sitecustomize.py')\n"
        "        if os.path.isfile(_cand):\n"
        "            with open(_cand, 'rb') as _f:\n"
        "                _ns = {'__file__': _cand, '__name__': 'sitecustomize'}\n"
        "                exec(compile(_f.read(), _cand, 'exec'), _ns)\n"
        "            break\n"
        "_chain()\n"
        "if os.environ.get('INFERRSI_BOX_PD_PULL_SHIM') == '1':\n"
        "    try:\n"
        "        from inferrsi.box.repos.vllm_ascend.pd_mooncake_shim import install_shim\n"
        "        install_shim()\n"
        "    except Exception:\n"
        "        pass\n",
        encoding="utf-8",
    )
    os.chmod(script, 0o600)
    return bootstrap
