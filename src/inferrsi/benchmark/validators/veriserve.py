import argparse
import hashlib
import json
import math
import os
import platform
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .. import artifacts

SCHEMA = "inferrsi-veriserve-descriptor-receipt-v1"
PAIR_SCHEMA = "inferrsi-veriserve-descriptor-pair-v1"
SOURCE = {
    "repository": "https://github.com/hao-ai-lab/veriserve",
    "revision": "8345c9c9da1e45b4988599e488c8566130a2fc19",
    "readset": [
        "verification/pd-disagg/trace/check_descriptor.py",
        "verification/pd-disagg/trace/check_ddesc.py",
        "verification/pd-disagg/trace/observe.py",
        "verification/pd-disagg/trace/kargs_check.py",
    ],
}
OBSERVER_ROOT = Path(__file__).with_name("veriserve_observer")
OBSERVER_FILES = (*tuple(Path(name).name for name in SOURCE["readset"]), "__init__.py")
ADAPTER_FILES = ("veriserve.py", "veriserve_worker.py")
MAX_INPUT_BYTES = 16 * 1024 * 1024
MAX_OUTPUT_BYTES = 1024 * 1024
MAX_ERROR_CHARS = 512
SUPPORTED_VERDICTS = ("CLOSED", "REJECT_OBSERVED", "INCONCLUSIVE_MISSING_CAPTURE")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def observer_identity():
    return {
        "files": {
            name: artifacts.sha256(OBSERVER_ROOT / name) for name in OBSERVER_FILES
        },
        "adapter_files": {
            name: artifacts.sha256(Path(__file__).with_name(name)) for name in ADAPTER_FILES
        },
        "python": {
            "implementation": platform.python_implementation(),
            "version": platform.python_version(),
        },
    }


def _input_identity(path):
    with Path(path).open("rb") as stream:
        data = stream.read(MAX_INPUT_BYTES + 1)
    if len(data) > MAX_INPUT_BYTES:
        raise ValueError("trace exceeds the observer input limit")
    return {"sha256": _sha(data), "bytes": len(data)}


def _property_result(verdict):
    if verdict == "CLOSED":
        return "PASS"
    if verdict == "REJECT_OBSERVED":
        return "FAIL"
    return "INCONCLUSIVE"


def _expected(expected, expected_code):
    if expected is None:
        return None
    if expected not in SUPPORTED_VERDICTS:
        raise ValueError("unsupported expected descriptor verdict")
    if not isinstance(expected_code, str):
        raise ValueError("expected error code must be a string")
    return {"descriptor_verdict": expected, "error_code": expected_code}


def _receipt(identity, input_identity, scope, expected, observation, valid, execution):
    actual = observation["descriptor_verdict"]
    evidence_closed = bool(valid and actual == "CLOSED" and observation["closed"] is True)
    result = {
        "schema": SCHEMA,
        "source": SOURCE,
        "observer": identity,
        "input": input_identity,
        "scope": scope,
        "expected": expected,
        "observation": observation,
        "property_result": _property_result(actual),
        "evidence": {"closed": evidence_closed},
        "receipt_valid": valid,
        "execution": execution,
    }
    if expected is not None:
        result["calibration_match"] = bool(
            valid
            and actual == expected["descriptor_verdict"]
            and observation["error_code"] == expected["error_code"]
        )
    return result


def _failure(identity, input_identity, scope, expected, code, reason, status):
    observation = {
        "descriptor_verdict": "INCONCLUSIVE_MISSING_CAPTURE",
        "error_code": code,
        "error": reason[:MAX_ERROR_CHARS],
        "first_error_seq": None,
        "closed": False,
        "partial_verdict": None,
        "capture_version": 1,
        "require_engine": scope["require_engine"],
    }
    return _receipt(
        identity,
        input_identity,
        scope,
        expected,
        observation,
        False,
        {"status": status, "returncode": None},
    )


def _observation(raw, require_engine):
    if not isinstance(raw, dict):
        raise ValueError("observer result is not an object")
    verdict = raw.get("descriptor_verdict")
    if not isinstance(verdict, str) or not verdict:
        raise ValueError("observer result has no descriptor verdict")
    if type(raw.get("closed")) is not bool:
        raise ValueError("observer result has no boolean closed field")
    if raw.get("capture_version") != 1 or raw.get("require_engine") is not require_engine:
        raise ValueError("observer result scope mismatch")
    error_code = raw.get("error_code")
    error = raw.get("error")
    if not isinstance(error_code, str) or not isinstance(error, str):
        raise ValueError("observer result has invalid error fields")
    sequence = raw.get("first_error_seq")
    if sequence is not None and type(sequence) is not int:
        raise ValueError("observer result has an invalid error sequence")
    partial = raw.get("partial_verdict")
    if partial is not None and not isinstance(partial, str):
        raise ValueError("observer result has an invalid partial verdict")
    return {
        "descriptor_verdict": verdict,
        "error_code": error_code,
        "error": error[:MAX_ERROR_CHARS],
        "first_error_seq": sequence,
        "closed": raw["closed"],
        "partial_verdict": partial,
        "capture_version": 1,
        "require_engine": require_engine,
    }


def _worker_command(trace, require_engine):
    package_root = Path(__file__).resolve().parents[3]
    bootstrap = (
        "import runpy,sys;"
        f"sys.path.insert(0,{str(package_root)!r});"
        "runpy.run_module('inferrsi.benchmark.validators.veriserve_worker',run_name='__main__')"
    )
    command = [
        sys.executable,
        "-I",
        "-S",
        "-c",
        bootstrap,
        "--input",
        str(trace),
    ]
    if require_engine:
        command.append("--require-engine")
    return command


class _WindowsJob:
    def __init__(self):
        import ctypes
        from ctypes import wintypes

        class BasicLimits(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IOCounters(ctypes.Structure):
            _fields_ = [
                (name, ctypes.c_uint64)
                for name in (
                    "ReadOperationCount",
                    "WriteOperationCount",
                    "OtherOperationCount",
                    "ReadTransferCount",
                    "WriteTransferCount",
                    "OtherTransferCount",
                )
            ]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BasicLimits),
                ("IoInfo", IOCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        class Accounting(ctypes.Structure):
            _fields_ = [
                ("TotalUserTime", ctypes.c_int64),
                ("TotalKernelTime", ctypes.c_int64),
                ("ThisPeriodTotalUserTime", ctypes.c_int64),
                ("ThisPeriodTotalKernelTime", ctypes.c_int64),
                ("TotalPageFaultCount", wintypes.DWORD),
                ("TotalProcesses", wintypes.DWORD),
                ("ActiveProcesses", wintypes.DWORD),
                ("TotalTerminatedProcesses", wintypes.DWORD),
            ]

        self.ctypes = ctypes
        self._accounting = Accounting
        self.emptied = None
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self.kernel.CreateJobObjectW.restype = wintypes.HANDLE
        self.kernel.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        self.kernel.SetInformationJobObject.restype = wintypes.BOOL
        self.kernel.QueryInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.c_void_p,
        ]
        self.kernel.QueryInformationJobObject.restype = wintypes.BOOL
        self.kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        self.kernel.TerminateJobObject.restype = wintypes.BOOL
        self.kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self.kernel.AssignProcessToJobObject.restype = wintypes.BOOL
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel.CloseHandle.restype = wintypes.BOOL
        self.handle = self.kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = 0x2000
        if not self.kernel.SetInformationJobObject(
            self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)
        ):
            failure = ctypes.WinError(ctypes.get_last_error())
            self.close()
            raise failure

    def attach(self, process):
        process_handle = getattr(process, "_handle", None)
        if process_handle is None:
            raise OSError("Windows subprocess handle unavailable for Job Object supervision")
        if not self.kernel.AssignProcessToJobObject(self.handle, int(process_handle)):
            raise self.ctypes.WinError(self.ctypes.get_last_error())

    def _active_processes(self):
        info = self._accounting()
        if not self.kernel.QueryInformationJobObject(
            self.handle, 1, self.ctypes.byref(info), self.ctypes.sizeof(info), None
        ):
            return None
        return info.ActiveProcesses

    def close(self):
        if not self.handle:
            return
        deadline = time.monotonic() + 10
        emptied = None
        while True:
            active = self._active_processes()
            if active is None:
                emptied = None
                break
            if active == 0:
                emptied = True
                break
            if time.monotonic() >= deadline:
                emptied = False
                break
            if not self.kernel.TerminateJobObject(self.handle, 0):
                emptied = None
                break
            time.sleep(0.05)
        self.emptied = emptied
        self.kernel.CloseHandle(self.handle)
        self.handle = None


def _group_empty(group):
    deadline = time.monotonic() + 10
    while True:
        try:
            os.killpg(group, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            pass
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


def _execute_worker(command, environment, timeout_seconds):
    options = {"start_new_session": True} if os.name != "nt" else {
        "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP
    }
    job = _WindowsJob() if os.name == "nt" else None
    attached = job is None
    domain_empty = None
    try:
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                env=environment,
                cwd=Path(__file__).resolve().parent,
                **options,
            )
            try:
                if job is not None:
                    job.attach(process)
                    attached = True
                deadline = time.monotonic() + timeout_seconds
                error_code = None
                while True:
                    stdout_bytes = os.fstat(stdout.fileno()).st_size
                    stderr_bytes = os.fstat(stderr.fileno()).st_size
                    if max(stdout_bytes, stderr_bytes) > MAX_OUTPUT_BYTES:
                        error_code = "OBSERVER_OUTPUT_LIMIT"
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        error_code = "OBSERVER_TIMEOUT"
                        break
                    try:
                        process.wait(timeout=min(0.05, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if os.name != "nt":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    if not attached:
                        try:
                            subprocess.run(
                                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                                stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                check=False,
                            )
                        except OSError:
                            pass
                    if process.poll() is None:
                        process.kill()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
            returncode = process.poll()
            if os.name != "nt":
                domain_empty = _group_empty(process.pid)
            else:
                job.close()
                domain_empty = job.emptied if attached else False
            stdout_bytes = os.fstat(stdout.fileno()).st_size
            stderr_bytes = os.fstat(stderr.fileno()).st_size
            if error_code is None and max(stdout_bytes, stderr_bytes) > MAX_OUTPUT_BYTES:
                error_code = "OBSERVER_OUTPUT_LIMIT"
            stdout.seek(0)
            raw_output = stdout.read(MAX_OUTPUT_BYTES + 1)
    finally:
        if job is not None:
            job.close()
            domain_empty = job.emptied if attached else False
    if domain_empty is not True and error_code is None:
        error_code = "OBSERVER_CLEANUP"
    return {
        "status": "completed" if returncode == 0 and error_code is None else "failed",
        "returncode": returncode,
        "stdout_bytes": stdout_bytes,
        "stderr_bytes": stderr_bytes,
        "output": raw_output,
        "error_code": error_code,
        "domain_empty": domain_empty,
    }


def observe(trace, *, require_engine=False, expected=None, expected_code="", timeout_seconds=30):
    if type(require_engine) is not bool:
        raise ValueError("require_engine must be a boolean")
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("timeout_seconds must be a finite positive number")
    trace = Path(trace).resolve()
    expected = _expected(expected, expected_code)
    identity = observer_identity()
    scope = {"property": "descriptor_consistency", "require_engine": require_engine}
    try:
        input_before = _input_identity(trace)
    except (OSError, ValueError):
        return _failure(
            identity,
            {"sha256": None, "bytes": None},
            scope,
            expected,
            "INPUT_UNREADABLE",
            "input could not be read within the observer input limit",
            "failed",
        )
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONNOUSERSITE"] = "1"
    try:
        execution = _execute_worker(
            _worker_command(trace, require_engine), environment, timeout_seconds
        )
        if execution["error_code"] == "OBSERVER_TIMEOUT":
            return _failure(
                identity,
                input_before,
                scope,
                expected,
                "OBSERVER_TIMEOUT",
                "observer exceeded its execution deadline",
                "timeout",
            )
        if execution["error_code"] == "OBSERVER_OUTPUT_LIMIT":
            return _failure(
                identity,
                input_before,
                scope,
                expected,
                "OBSERVER_OUTPUT_LIMIT",
                "observer exceeded its output limit",
                "failed",
            )
        if execution["error_code"] is not None:
            return _failure(
                identity,
                input_before,
                scope,
                expected,
                execution["error_code"],
                "observer process domain cleanup was not confirmed",
                "failed",
            )
        if execution["returncode"] != 0:
            return _failure(
                identity,
                input_before,
                scope,
                expected,
                "OBSERVER_FAILED",
                f"observer worker exited with status {execution['returncode']}",
                "failed",
            )
        raw = json.loads(execution["output"].decode("utf-8"))
        observation = _observation(raw, require_engine)
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        launch_failure = isinstance(exc, OSError)
        return _failure(
            identity,
            input_before,
            scope,
            expected,
            "OBSERVER_EXECUTION_FAILED" if launch_failure else "OBSERVER_INVALID_RESULT",
            type(exc).__name__ if launch_failure else f"{type(exc).__name__}: {exc}",
            "failed",
        )
    try:
        input_after = _input_identity(trace)
    except (OSError, ValueError):
        input_after = None
    if input_after != input_before or observer_identity() != identity:
        return _failure(
            identity,
            input_before,
            scope,
            expected,
            "OBSERVER_IDENTITY_CHANGED",
            "input or observer identity changed during observation",
            "failed",
        )
    return _receipt(
        identity,
        input_before,
        scope,
        expected,
        observation,
        True,
        {
            "status": "completed",
            "returncode": execution["returncode"],
            "stdout_bytes": execution["stdout_bytes"],
            "stderr_bytes": execution["stderr_bytes"],
            "domain_empty": execution["domain_empty"],
        },
    )


def validate_receipt(receipt, trace, *, timeout_seconds=30):
    if not isinstance(receipt, dict) or receipt.get("schema") != SCHEMA:
        return {"valid": False, "reason": "unsupported or missing descriptor receipt"}
    expected = receipt.get("expected")
    if expected is not None and (
        not isinstance(expected, dict)
        or not isinstance(expected.get("descriptor_verdict"), str)
        or not isinstance(expected.get("error_code"), str)
    ):
        return {"valid": False, "reason": "receipt has an invalid expectation"}
    try:
        fresh = observe(
            trace,
            require_engine=receipt.get("scope", {}).get("require_engine")
            if isinstance(receipt.get("scope"), dict)
            else False,
            expected=expected["descriptor_verdict"] if expected is not None else None,
            expected_code=expected["error_code"] if expected is not None else "",
            timeout_seconds=timeout_seconds,
        )
    except (OSError, ValueError, TypeError) as exc:
        return {
            "valid": False,
            "reason": f"invalid receipt scope: {type(exc).__name__}",
            "property_result": "INCONCLUSIVE",
        }
    if not fresh["receipt_valid"] or receipt.get("receipt_valid") is not True:
        valid, reason = False, "observation did not produce a valid receipt"
    else:
        compared = (
            "schema",
            "source",
            "observer",
            "input",
            "scope",
            "expected",
            "observation",
            "property_result",
            "evidence",
            "calibration_match",
        )
        mismatch = next((key for key in compared if receipt.get(key) != fresh.get(key)), None)
        valid, reason = mismatch is None, (
            "receipt matches a fresh independent observation"
            if mismatch is None
            else f"receipt mismatch: {mismatch}"
        )
    return {
        "valid": valid,
        "reason": reason,
        "property_result": fresh["property_result"],
        "observation": fresh["observation"],
        "observer": fresh["observer"],
        "input": fresh["input"],
        "scope": fresh["scope"],
        "expected": fresh["expected"],
    }


def _load_receipt(path):
    path = Path(path)
    with path.open("rb") as stream:
        data = stream.read(MAX_OUTPUT_BYTES + 1)
    if len(data) > MAX_OUTPUT_BYTES:
        raise ValueError("receipt exceeds the input limit")
    return json.loads(data.decode("utf-8"))


def validate_pair(
    baseline,
    candidate,
    baseline_receipt,
    candidate_receipt,
    *,
    timeout_seconds=30,
):
    sides = {}
    for label, trace, receipt_path in (
        ("baseline", baseline, baseline_receipt),
        ("candidate", candidate, candidate_receipt),
    ):
        try:
            receipt = _load_receipt(receipt_path)
        except (OSError, UnicodeError, ValueError) as exc:
            sides[label] = {
                "valid": False,
                "reason": f"receipt is unreadable: {type(exc).__name__}",
                "property_result": "INCONCLUSIVE",
            }
            continue
        sides[label] = validate_receipt(receipt, trace, timeout_seconds=timeout_seconds)
    scope_values = [side.get("scope", {}).get("require_engine") for side in sides.values()]
    scope_matched = all(type(value) is bool for value in scope_values) and len(
        set(scope_values)
    ) == 1
    expected_values = [side.get("expected") for side in sides.values()]
    expected_matched = expected_values[0] == expected_values[1]
    valid = all(side["valid"] for side in sides.values()) and scope_matched and expected_matched
    return {
        "schema": PAIR_SCHEMA,
        "status": "completed" if valid else "failed",
        "receipts_valid": valid,
        "scope_matched": scope_matched,
        "expected_matched": expected_matched,
        "require_engine": scope_values[0] if scope_matched else None,
        "expected": expected_values[0] if expected_matched else None,
        "reason": (
            "require_engine differs between baseline and candidate"
            if not scope_matched
            else "expected verdict or error code differs between baseline and candidate"
            if not expected_matched
            else None
        ),
        "property_results": {
            label: side.get("property_result", "INCONCLUSIVE") for label, side in sides.items()
        },
        "sides": sides,
        "campaign_verdict": "owned by the existing external benchmark evaluator",
    }


def _write_output(path, value, protected):
    destination = Path(path).resolve()
    if destination in {Path(path).resolve() for path in protected}:
        raise ValueError("output cannot overwrite an input")
    destination.parent.mkdir(parents=True, exist_ok=True)
    artifacts.atomic_write_json(destination, value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    observe_parser = subparsers.add_parser("observe")
    observe_parser.add_argument("--trace", required=True)
    observe_parser.add_argument("--output", required=True)
    observe_parser.add_argument("--require-engine", action="store_true")
    observe_parser.add_argument("--expected", choices=SUPPORTED_VERDICTS)
    observe_parser.add_argument("--expected-code", default="")
    observe_parser.add_argument("--timeout-seconds", type=float, default=30)
    pair_parser = subparsers.add_parser("validate-pair")
    for label in ("baseline", "candidate"):
        pair_parser.add_argument(f"--{label}", required=True)
        pair_parser.add_argument(f"--{label}-receipt", required=True)
    pair_parser.add_argument("--output", required=True)
    pair_parser.add_argument("--timeout-seconds", type=float, default=30)
    args = parser.parse_args(argv)
    if args.action == "observe":
        receipt = observe(
            args.trace,
            require_engine=args.require_engine,
            expected=args.expected,
            expected_code=args.expected_code,
            timeout_seconds=args.timeout_seconds,
        )
        _write_output(args.output, receipt, (args.trace,))
        return 0 if receipt["receipt_valid"] else 2
    pair = validate_pair(
        args.baseline,
        args.candidate,
        args.baseline_receipt,
        args.candidate_receipt,
        timeout_seconds=args.timeout_seconds,
    )
    _write_output(
        args.output,
        pair,
        (args.baseline, args.candidate, args.baseline_receipt, args.candidate_receipt),
    )
    return 0 if pair["receipts_valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
