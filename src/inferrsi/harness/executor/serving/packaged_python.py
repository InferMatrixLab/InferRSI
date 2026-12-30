"""Run packaged evaluators with verified, session-local Box source preparation.

The interpreter owns no device, does not run submissions and never replaces a
task's measurement process. Only the prepared source crosses that boundary.
"""

from __future__ import annotations

import hashlib
import json
import os
import runpy
import socket
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from inferrsi.box import python_worker
from inferrsi.box.protocol import MAX_SOURCE_BYTES, source_hash

from ...records.artifact_primitives import digest, file_lock, sha256
from ...records.atomic_json import durable_write_json
from ...records.evidence import bounded_record_bytes
from ...records.service_io import safe_path
from .box_resident import _MAX_RPC_BYTES, _pid_is_alive, _reap_child_nonblocking, _rpc

_OWNER = "owner.json"
_WITNESS = "box-source-witness.json"
_WORKER_FIELDS = {"worker_pid", "instance_id", "binding", "modules", "worker_reused"}
_BOOT = (
    "import sys; sys.path.insert(0, sys.argv[1]); "
    "from inferrsi.harness.executor.serving.packaged_python import _serve; _serve()"
)


def _module_receipt(module, reply):
    """Commit the complete RPC response without archiving another copy of the source."""
    return {
        "name": module["name"], "parent_sha256": source_hash(module["before"]),
        "candidate_sha256": source_hash(module["after"]), "response_sha256": digest(reply),
        **{k: v for k, v in reply["result"].items() if k != "effective"},
    }


def _context(root, directory, receipt):
    return {
        "session": root.name, "attempt": directory.relative_to(root).as_posix(),
        **{k: receipt[k] for k in ("attempt_id", "candidate_sha256", "policy")},
        "worker_reused": receipt.get("worker_reused"),
    }


def _witness(context, modules, pid, instance, binding):
    return {
        "schema_version": 1, "worker_acquired": True,
        "context_sha256": digest(context), "worker_pid": pid,
        "instance_id": instance, "binding": binding, "modules_sha256": digest(modules),
        "responses_sha256": digest([m["response_sha256"] for m in modules]),
    }


def _bypass_witness(root, directory, receipt):
    return {
        "schema_version": 1, "worker_acquired": False, "reason": receipt["reason"],
        "context_sha256": digest(_context(root, directory, receipt)),
    }


def _bypass(root, directory, receipt, reason):
    # Only an explicit pre-acquisition decision can produce a worker-free cold path.
    receipt["reason"] = reason
    durable_write_json(directory / _WITNESS, _bypass_witness(root, directory, receipt),
                       exclusive=True)


def _verify_worker(root, directory, receipt):
    path = directory.relative_to(root) / _WITNESS
    raw, _ = bounded_record_bytes(root, path.as_posix(), 4096)
    if not raw:
        raise ValueError("Missing source worker witness")
    record = json.loads(raw)
    if not isinstance(record, dict) or type(record.get("worker_acquired")) is not bool:
        raise ValueError("Invalid source worker witness")
    if not record["worker_acquired"]:
        staged = directory / "box-prepared"
        if (receipt["mode"] != "cold" or _WORKER_FIELDS.intersection(receipt)
                or not receipt.get("reason") or staged.exists() or staged.is_symlink()):
            raise ValueError("Unexpected source worker witness for a bypass")
        expected = _bypass_witness(root, directory, receipt)
    else:
        modules = receipt.get("modules")
        if not modules or not _WORKER_FIELDS.issubset(receipt):
            raise ValueError("Missing source worker witness or module records")
        last = next((m for m in reversed(modules) if m["mode"] != "hot_patch"), modules[-1])
        if last["mode"] != receipt["mode"] or last.get("reason") != receipt.get("reason"):
            raise ValueError("Source preparation differs from the worker witness")
        expected = _witness(_context(root, directory, receipt), modules, receipt["worker_pid"],
                            receipt["instance_id"], receipt["binding"])
    if record != expected:
        raise ValueError("Source preparation differs from the worker witness")
    return {_WITNESS: hashlib.sha256(raw).hexdigest()}


def _serve():
    owner = json.load(sys.stdin)
    root = Path(owner["root"])
    if owner["pid"] != os.getpid() or digest(str(root / ".python-box")) != owner["session"]:
        raise RuntimeError("Unexpected worker process")
    endpoint = Path(owner["socket"])
    worker = python_worker.Interpreter(owner["nonce"])
    modules = []
    context = None
    with file_lock(endpoint.parent / "worker.lock"), socket.socket(socket.AF_UNIX) as listener:
        try:
            listener.bind(str(endpoint))
            os.chmod(endpoint, 0o600)
            listener.listen(1)
            listener.settimeout(owner["idle_seconds"])
            while True:
                try:
                    stream, _ = listener.accept()
                except TimeoutError:
                    return
                with stream, stream.makefile("rb") as reader:
                    stream.settimeout(30)
                    raw = reader.readline(_MAX_RPC_BYTES + 2)
                    if not raw.endswith(b"\n") or len(raw) > _MAX_RPC_BYTES:
                        continue
                    request = json.loads(raw)
                    if (request.get("nonce") != owner["nonce"]
                            or request.get("binding") != owner["binding"]):
                        continue
                    action = request["action"]
                    reply = {"instance": worker.instance_id, "binding": owner["binding"],
                             "pid": owner["pid"], "action": action}
                    if action == "prepare":
                        if not modules:
                            context = request["context"]
                        if request["context"] != context or request["index"] != len(modules):
                            raise RuntimeError("Out-of-order source preparation")
                        reply["result"] = worker.prepare(request["before"], request["after"])
                        modules.append(_module_receipt(request, reply))
                        if request["last"] or reply["result"]["mode"] == "cold":
                            # Persist from this process before releasing the final reply.
                            directory = safe_path(root, context["attempt"])
                            if directory.name != "attempt-" + context["attempt_id"]:
                                raise RuntimeError("Unexpected source preparation attempt")
                            durable_write_json(
                                directory / _WITNESS, _witness(
                                    context, modules, os.getpid(), worker.instance_id,
                                    owner["binding"],
                                ), exclusive=True,
                            )
                            modules.clear()
                    elif action == "retire":
                        worker.close()
                        reply["closed"] = True
                    elif action != "probe":
                        continue
                    stream.sendall((json.dumps(reply) + "\n").encode())
                    if action == "retire":
                        return
        finally:
            worker.close()
            endpoint.unlink(missing_ok=True)


def _private(path):
    if (path.is_symlink() or not path.is_dir() or path.stat().st_uid != os.getuid()
            or stat.S_IMODE(path.stat().st_mode) != 0o700):
        raise RuntimeError("Box directory ownership or mode mismatch")


@contextmanager
def _lease(root):
    control = root / ".python-box"
    control.mkdir(mode=0o700, exist_ok=True)
    _private(control)
    if any((control / n).is_symlink() for n in ("lease", _OWNER)):
        raise RuntimeError("Linked Box lease or owner record")
    with file_lock(control / "lease"):
        yield control


def _owner(control):
    path = control / _OWNER
    if not path.exists():
        return None
    if not path.is_file() or path.is_symlink() or path.stat().st_nlink != 1:
        raise RuntimeError("Invalid source worker record")
    owner = json.loads(path.read_bytes())
    channel = Path(owner["socket"])
    if (owner["session"] != digest(str(control.resolve())) or not channel.is_absolute()
            or channel.name != "rpc" or not channel.parent.name.startswith("irsi-")
            or type(owner["pid"]) is not int or owner["pid"] <= 0):
        raise RuntimeError("Source worker session mismatch")
    _private(channel.parent)
    return owner


def _call(owner, action, **kwargs):
    response = _rpc(owner["socket"], {"action": action, "binding": owner["binding"],
                                      "nonce": owner["nonce"], **kwargs}, timeout=90)
    if (response.get("pid") != owner["pid"] or response.get("action") != action
            or response.get("binding") != owner["binding"] or not response.get("instance")
            or owner.get("instance", response["instance"]) != response["instance"]):
        raise RuntimeError("Unbound source worker response")
    return response


def _alive(pid):
    _reap_child_nonblocking(pid)
    return _pid_is_alive(pid)


def _retire(control):
    owner = _owner(control)
    if owner is None:
        return True
    channel = Path(owner["socket"])
    if _alive(owner["pid"]) and channel.is_socket():
        if _call(owner, "retire").get("closed") is not True:
            return False
    deadline = time.monotonic() + 10
    while _alive(owner["pid"]):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.025)
    lock = channel.parent / "worker.lock"
    if lock.is_symlink() or channel.is_symlink():
        return False
    with file_lock(lock):
        if channel.exists():
            if not channel.is_socket():
                return False
            channel.unlink()
    lock.unlink()
    channel.parent.rmdir()
    (control / _OWNER).unlink()
    return True


def retire(root: Path) -> bool:
    """Expire only this session's supervisor, without signalling a stale or unrelated PID."""
    control = root / ".python-box"
    if not control.exists():
        return not control.is_symlink()
    try:
        with _lease(root) as control:
            return _retire(control)
    except (OSError, RuntimeError, KeyError, ValueError, TypeError):
        return False


def _acquire(control, binding, timeout):
    owner = _owner(control)
    if owner is not None:
        if _alive(owner["pid"]):
            if owner["binding"] != binding or not owner.get("instance"):
                raise RuntimeError("Foreign or unsettled source worker")
            _call(owner, "probe")
            return owner, True
        if not _retire(control):
            raise RuntimeError("Previous interpreter cleanup unverified")
    runtime = Path(__file__).resolve().parents[4]
    channel = Path(tempfile.mkdtemp(prefix="irsi-")).resolve() / "rpc"
    try:
        process = subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", _BOOT, str(runtime)],
            cwd=channel.parent, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, start_new_session=True,
        )
    except OSError:
        channel.parent.rmdir()
        raise
    owner = {"pid": process.pid, "socket": str(channel), "binding": binding,
             "session": digest(str(control.resolve())), "nonce": uuid4().hex,
             "idle_seconds": max(300, timeout + 300)}
    try:
        with process.stdin:
            durable_write_json(control / _OWNER, owner, exclusive=True)
            startup = {**owner, "root": str(control.parent.resolve())}
            process.stdin.write(json.dumps(startup).encode())
        deadline = time.monotonic() + 20
        while process.poll() is None and time.monotonic() < deadline:
            if channel.is_socket():
                try:
                    owner["instance"] = _call(owner, "probe")["instance"]
                    durable_write_json(control / _OWNER, owner)
                    return owner, False
                except ConnectionRefusedError:
                    pass
            time.sleep(0.025)
        raise RuntimeError("Source worker did not start")
    except BaseException:
        if process.poll() is None:
            process.terminate()
        process.wait(timeout=10)
        if not _retire(control):
            raise RuntimeError("Failed startup cleanup unverified") from None
        raise


def _modules(frozen, candidate, plan):
    adapter = plan["round_execution"]["adapter"]
    if adapter == "python_worker":
        before = (frozen / "baseline.py").read_bytes()
        after = candidate.read_bytes()
        return ([] if before == after else
                [{"name": "candidate.py", "before": before.decode(), "after": after.decode()}])
    if adapter != "python_sources":
        raise RuntimeError("Unexpected packaged Box adapter")
    path = frozen / "box_sources.py"
    if sha256(path) != plan["frozen_files"][path.name]:
        raise RuntimeError("Frozen source preparation protocol mismatch")
    api = runpy.run_path(str(path))
    return api["modules"](candidate, plan["evaluation_settings"])


def _prepare(root, control, candidate, plan, evidence):
    try:
        modules = _modules(root / "frozen", candidate, plan)
    except (ValueError, OSError, subprocess.SubprocessError, SyntaxError, RecursionError):
        # Only the original task has authority to classify a bad submission.
        _bypass(root, candidate.parent, evidence, "source_preparation_unavailable")
        return None
    if not modules:
        _bypass(root, candidate.parent, evidence, "unchanged_baseline")
        return None
    if any(len(m[k].encode()) > MAX_SOURCE_BYTES for m in modules for k in ("before", "after")):
        _bypass(root, candidate.parent, evidence, "restart_required_source_size")
        return None
    binding = digest({
        "session": str(root.resolve()), "python": sys.executable,
        "adapter": plan["round_execution"], "protocol": plan["frozen_files"],
        "settings": plan["evaluation_settings"], "supervisor": sha256(Path(__file__)),
        "worker": sha256(Path(python_worker.__file__)),
    })
    owner, reused = _acquire(control, binding, plan["evaluation_timeout_seconds"])
    evidence.update(worker_pid=owner["pid"], instance_id=owner["instance"],
                    worker_reused=reused, binding=binding, modules=[])
    modes = set()
    context = _context(root, candidate.parent, evidence)
    for index, module in enumerate(modules):
        before, after = module["before"], module["after"]
        reply = _call(owner, "prepare", name=module["name"], before=before, after=after,
                      index=index, last=index == len(modules) - 1, context=context)
        result = reply["result"]
        if result["reset_verified"] is not True:
            raise RuntimeError("Source worker reset unverified")
        effective = result.get("effective")
        evidence["modules"].append(_module_receipt(module, reply))
        modes.add(result["mode"])
        if result["mode"] == "cold":
            evidence["reason"] = result["reason"]
            return None
        if result["mode"] not in ("hot_patch", "warm_restart") or effective != after:
            raise RuntimeError("Box effective source mismatch")
        if result["mode"] == "warm_restart":
            evidence["reason"] = result["reason"]
    evidence["mode"] = "warm_restart" if "warm_restart" in modes else "hot_patch"
    # Python modules use the verified effective text directly. Patch-based
    # tasks require the exact sealed cumulative diff that produced those bytes.
    return effective.encode() if evidence["adapter"] == "python_worker" else candidate.read_bytes()


def verify_preparation(root, directory, receipt, plan):
    """Require a staged copy and a verified binding change for a host hot-path result."""
    mode = receipt["mode"]
    if (receipt.get("scope") != "host_source_preparation"
            or receipt.get("device_hot_update") is not False
            or mode not in {"hot_patch", "warm_restart", "cold"}):
        raise ValueError("Invalid host preparation scope")
    if mode == "cold":
        if not receipt.get("reason"):
            raise ValueError("Missing cold preparation reason")
        return _verify_worker(root, directory, receipt)
    staged = directory / "box-prepared/candidate.py"
    modules = receipt.get("modules") or []
    if (not modules or not receipt.get("binding") or not receipt.get("instance_id")
            or type(receipt.get("worker_pid")) is not int or receipt["worker_pid"] <= 0
            or staged.parent.is_symlink() or staged.is_symlink()
            or sha256(staged) != receipt["candidate_sha256"]):
        raise ValueError("Unverified prepared candidate")
    if plan["round_execution"]["adapter"] == "python_worker":
        if (len(modules) != 1 or modules[0]["name"] != "candidate.py"
                or modules[0]["parent_sha256"] != plan["frozen_files"]["baseline.py"]
                or modules[0]["candidate_sha256"] != receipt["candidate_sha256"]):
            raise ValueError("Worker preparation does not bind the frozen submission")
    else:
        from .._ordinary import validate_frozen_files
        from .._task_protocol import run_task_protocol

        frozen = root / "frozen"
        validate_frozen_files(frozen, plan["frozen_files"])
        replay = run_task_protocol(
            frozen, plan["frozen_files"]["box_sources.py"], "assess",
            protocol_name="box_sources.py", launch_directory=directory, directory=directory,
            settings=plan["evaluation_settings"],
            execution={"candidate_sha256": receipt["candidate_sha256"]},
        )
        keys = ("name", "parent_sha256", "candidate_sha256")
        if replay["modules"] != [{key: module[key] for key in keys} for module in modules]:
            raise ValueError("Prepared modules do not match the frozen submission")
    warm = False
    for module in modules:
        if (module.get("reset_verified") is not True or not module.get("activation_id")
                or module.get("parent_sha256") == module.get("candidate_sha256")):
            raise ValueError("Missing source worker activation or reset")
        if module.get("mode") == "warm_restart" and module.get("reason"):
            warm = True
            continue
        bindings = module.get("bindings")
        if (module.get("mode") != "hot_patch" or not module.get("patch_id") or not bindings
                or any(not b["binding_id"] or b["active_code"] == b["baseline_code"]
                       for b in bindings.values())):
            raise ValueError("Missing source worker binding evidence")
    if warm != (mode == "warm_restart"):
        raise ValueError("Inconsistent source worker restart")
    return {"box-prepared/candidate.py": receipt["candidate_sha256"],
            **_verify_worker(root, directory, receipt)}


def _measure(entry, arguments, execute_trial):
    original, search_path = sys.argv, sys.path[:]
    try:
        sys.path.insert(0, str(entry.parent))
        sys.argv = [str(entry), *arguments]
        runpy.run_path(str(entry), run_name="__main__",
                       init_globals={"execute_trial": execute_trial})
    finally:
        sys.argv = original
        sys.path[:] = search_path


def run_entry(entry: Path, arguments: list[str], launch_directory: Path, execute_trial,
              plan: dict, pending: dict) -> None:
    root, directory = entry.parent.parent, launch_directory.parent
    candidate = directory / "candidate.py"
    policy = plan["round_execution"]
    if (policy["box"] not in ("on", "auto") or candidate.is_symlink()
            or arguments.count(str(candidate)) != 1):
        raise RuntimeError("Invalid Box candidate or launch contract")
    fingerprint = sha256(candidate)
    if pending.get("candidate_sha256", fingerprint) != fingerprint:
        raise RuntimeError("Attempt candidate changed")
    receipt = directory / "box-execution.json"
    evidence = {"version": 1, "adapter": policy["adapter"], "mode": "cold", "policy": policy,
                "candidate_sha256": fingerprint, "started_at": time.time(),
                "attempt_id": pending.get("attempt_id") or directory.name.removeprefix("attempt-"),
                "scope": "host_source_preparation", "device_hot_update": False,
                "cleanup_verified": False}
    if os.name != "posix" or not hasattr(socket, "AF_UNIX"):
        _bypass(root, directory, evidence, "unsupported_source_worker_platform")
        _verify_worker(root, directory, evidence)
        evidence["cleanup_verified"] = True
        evidence["finished_at"] = time.time()
        durable_write_json(receipt, evidence, exclusive=True)
        if policy["box"] == "on":
            raise RuntimeError("Packaged Box needs a private Unix socket and a session lease")
        return _measure(entry, arguments, execute_trial)
    with _lease(root) as control:
        try:
            prepared = _prepare(root, control, candidate, plan, evidence)
            _verify_worker(root, directory, evidence)
            args = list(arguments)
            if prepared is not None:
                staged = directory / "box-prepared" / "candidate.py"
                staged.parent.mkdir(mode=0o700)
                with staged.open("xb") as output:
                    output.write(prepared)
                if sha256(staged) != fingerprint:
                    raise RuntimeError("Prepared submission differs from sealed candidate")
                args[args.index(str(candidate))] = str(staged)
            if sha256(candidate) != fingerprint:
                raise RuntimeError("Candidate changed during source preparation")
            evidence["cleanup_verified"] = True
        finally:
            evidence["finished_at"] = time.time()
            durable_write_json(receipt, evidence, exclusive=True)
        _measure(entry, args, execute_trial)
