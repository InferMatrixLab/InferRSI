"""Bind one frozen candidate to the existing CPU CLI and its committed records."""

import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import inferrsi
from inferrsi.apps.handoff.bridge import bind_execution
from inferrsi.apps.storage.archive import read_assessment, read_prepared, read_result
from inferrsi.apps.storage.result import assessment_result, execution_result
from inferrsi.benchmark import cpu_smoke
from inferrsi.contracts.json_v1 import decode, encode
from inferrsi.harness.api import PublicError
from inferrsi.harness.executor import request_digest
from inferrsi.harness.records import RunStoreReader, allocate_attempt

NAMESPACE = "cpu"


class Unconfirmed(RuntimeError):
    pass


def save(path, value):
    with path.open("xb") as file:
        file.write(encode(value))
        file.flush()
        os.fsync(file.fileno())


def invoke(root, operation, deadline):
    output = f"{operation}-{uuid4().hex}"
    command = [
        sys.executable, "-E", "-s", "-m", "inferrsi", "evaluate", operation,
        "--workspace", str(root), "--output-id", output,
        "--request", "@" + str(root / f"{operation}.json"),
        "--storage-config", str(root / "storage.json"),
    ]
    if operation != "assess":
        command.extend(["--runtime-config", str(root / "runtime.json")])
    if operation == "execute":
        command.append("--capture-evidence")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(operation)
    # Use the same trusted installation (or test checkout) regardless of caller cwd.
    process = subprocess.run(command, cwd=Path(inferrsi.__file__).resolve().parent.parent,
                             capture_output=True, timeout=remaining)
    if process.returncode == 2:
        raise Unconfirmed(f"{operation} exit 2: request rejected, check arguments, config and refs")
    if process.returncode in (4, 5, 6):
        raise Unconfirmed(f"{operation} exit {process.returncode}, see {root}")
    result = read_result(root, output).result
    if (result["operation"] != operation or result["exit_code"] != process.returncode
            or process.stdout.rstrip(b"\r\n") != encode(result)):
        raise ValueError("CLI receipt disagrees with publication")
    return result


def storage(root):
    return {
        "schema_version": 1, "archive_namespace": "apps", "harness_namespace": NAMESPACE,
        "mounts": [
            {"kind": "directory", "namespace": "apps", "prefix": "archives/local",
             "root": str(root / "archive")},
            {"kind": "harness_sqlite", "namespace": NAMESPACE, "prefix": f"stores/{NAMESPACE}",
             "root": str(root / "store")},
        ],
    }


def prepare(root, identity, answer, deadline):
    for name in ("archive", "controller", "modules"):
        (root / name).mkdir()
    code = root / "modules/fixture_worker.py"
    code.write_bytes(cpu_smoke.worker_source())
    (root / "controller/answer.txt").write_bytes(answer)
    domain = "windows-job" if os.name == "nt" else "posix-process-group"
    save(root / "protocol.json", cpu_smoke.protocol(code.read_bytes(), control_domain=domain))
    save(root / "storage.json", storage(root))
    save(root / "runtime.json", {
        "schema_version": 1,
        "benchmark": {"protocol": str(root / "protocol.json"), "worker_role": "worker-code",
                      "resources": {"worker-code": str(code), "baseline-code": str(code)}},
        "target": {"target_id": "fixture-cpu", "config_revision": "1",
                   "work_root": str(root / "work"), "module_root": str(root / "modules"),
                   "controller_root": str(root / "controller")},
    })
    save(root / "prepare.json", {"schema_version": 1, "request": cpu_smoke.default_request()})
    prepared = invoke(root, "prepare", deadline)["prepared_ref"]
    due = datetime.now(timezone.utc) + timedelta(seconds=deadline - time.monotonic())
    attempt = allocate_attempt(
        run_id="cpu-smoke", owner="example", deadline_utc=due.strftime("%Y-%m-%dT%H:%M:%SZ"),
        target_request={"config_revision": "1", "executor_kind": "local_cpu",
                        "target_id": "fixture-cpu"},
        resources={"cpu_count": 1, "memory_bytes": None,
                   "required_capabilities": ["local-process-tree"]},
        budget={"declared_by": "example", "dimensions": [], "policy_ref": None,
                "required_enforcement": [], "scope_id": "cpu-smoke"},
    )
    return {
        "schema_version": 1, "prepared_ref": prepared, "attempt": attempt,
        "output_root": "evaluation/" + attempt["attempt_id"],
        "proposal": {
            "candidate": {"candidate_id": sha256(encode(identity)).hexdigest(),
                          "kind": "text", "input_role": "candidate",
                          "context_refs": [], "parent_id": None, "parent_digest": None},
            "inputs": [{"expected_sha256": sha256(answer).hexdigest(),
                        "materialized_path": "inputs/candidate.txt", "role": "candidate",
                        "snapshot_format": "file-v1", "source": "answer.txt",
                        "source_namespace": "controller", "source_ref": None}],
            "generation_record_ref": None,
        },
    }


def references(root):
    """Best-effort pointers for investigation, never evidence for a score or recovery."""
    refs = {}
    try:
        saved = decode((root / "binding.json").read_bytes())
        refs.update(attempt_id=saved["attempt_id"], prepared_ref=saved["prepared_ref"],
                    namespace=saved["namespace"], request_digest=saved["request_digest"])
        record = RunStoreReader(root / "store", NAMESPACE).read(saved["attempt_id"])
        refs["record_ref"] = record["record_ref"]
        published = decode((root.parent / "receipt.json").read_bytes())
        if isinstance(published, dict) and all(published.get(k) == v for k, v in refs.items()):
            refs["assessment_ref"] = published["assessment_ref"]
    except (OSError, PublicError, LookupError, ValueError, TypeError):
        pass
    return refs


def committed(root, binding):
    reader = RunStoreReader(root / "store", NAMESPACE)
    record = reader.read(binding["attempt_id"])
    if record["phase"] != "finished" or record["side_effect_unknown"] is not False:
        raise Unconfirmed(binding["attempt_id"])
    if (record["attempt_id"] != binding["attempt_id"]
            or record["request_digest"] != binding["request_digest"]
            or encode(record["prepared_ref"]) != encode(binding["prepared_ref"])):
        raise ValueError("original execution does not match the saved request")
    return record


def receipt(binding, executed, assessed):
    record = executed["execution"]
    assessment = assessed["assessment"]
    claim, = [c for c in assessment["claims"]
              if c["claim_id"] == "C" and c["validation_scope"] == "p1"]
    if (assessed["primary_scope"] != "p1" or assessed["primary_claim_id"] != "C"
            or executed["record_ref"] != assessed["record_ref"]
            or assessed["prepared_ref"] != binding["prepared_ref"]
            or assessed["attempt_id"] != binding["attempt_id"]):
        raise ValueError("wrong assessment")
    complete = executed["exit_code"] == 0
    candidate, = [i for i in record["bound_inputs"] if i["role"] == "candidate"]
    if (candidate["expected_sha256"] != binding["candidate_sha256"]
            or candidate["actual_sha256"] not in (None, binding["candidate_sha256"])
            or (complete and candidate["identity_status"] != "matched")):
        raise ValueError("wrong candidate bytes")
    return {
        "status": "completed" if complete else "failed",
        "output": {
            **binding, "record_ref": executed["record_ref"],
            "execute_exit": executed["exit_code"], "execute_outcome": executed["outcome"],
            "process_outcome": record["process_outcome"],
            "primary_scope": "p1", "primary_claim_id": "C", "claims": {"C": claim},
            "eligibility": assessment["eligibility"], "assessment_ref": assessed["assessment_ref"],
            "assess_exit": assessed["exit_code"], "assess_outcome": assessed["outcome"],
        },
    }


def _binding(root, identity, digest, request):
    proposal = request["proposal"]
    if (proposal["candidate"]["candidate_id"] != sha256(encode(identity)).hexdigest()
            or proposal["inputs"][0]["expected_sha256"] != digest):
        raise ValueError("changed candidate or context")
    prepared = read_prepared(storage(root), request["prepared_ref"])
    return {
        "schema_version": 1, **identity, "candidate_sha256": digest, "namespace": NAMESPACE,
        "prepared_ref": request["prepared_ref"], "attempt_id": request["attempt"]["attempt_id"],
        "request_digest": request_digest(bind_execution(request, prepared)),
        "request_sha256": sha256(encode(request)).hexdigest(),
    }


def original(root, identity, digest):
    """Rebuild the binding before reading or asking for another publication."""
    request = decode((root / "execute.json").read_bytes())
    binding = _binding(root, identity, digest, request)
    if ((root / "binding.json").read_bytes() != encode(binding)
            or (root / "storage.json").read_bytes() != encode(storage(root))):
        raise ValueError("changed identity, bytes, store or request")
    return binding, committed(root, binding)


def evaluate(root, identity, answer, *, timeout, resume, published=None):
    deadline = time.monotonic() + timeout
    digest = sha256(answer).hexdigest()
    try:
        if resume:
            if published is not None:
                return verify(root, identity, digest, published)
            binding, record = original(root, identity, digest)
        else:
            root.mkdir()
            request = prepare(root, identity, answer, deadline)
            binding = _binding(root, identity, digest, request)
            save(root / "execute.json", request)
            save(root / "binding.json", binding)
        executed = invoke(root, "execute", deadline)
        if not resume:
            record = committed(root, binding)
        ref = record["record_ref"]
        if (executed["record_ref"] != ref
                or executed["execution"]["request_digest"] != binding["request_digest"]):
            raise ValueError("wrong execution receipt")
        selection = {"schema_version": 1, "record_ref": ref,
                     "primary_scope": "p1", "primary_claim_id": "C"}
        if not (root / "assess.json").exists():
            save(root / "assess.json", selection)
        elif (root / "assess.json").read_bytes() != encode(selection):
            raise ValueError("changed assessment request")
        result = receipt(binding, executed, invoke(root, "assess", deadline))
        verify(root, identity, digest, result["output"])
        return result
    except (PublicError, OSError, LookupError, TypeError, ValueError,
            subprocess.TimeoutExpired, Unconfirmed) as exc:
        raise Unconfirmed(f"inspect original request in {root}: {exc}") from exc


def verify(root, identity, digest, out):
    """Read only. No CO-RSI imports, CLI dispatch, store creation or score."""
    binding, record = original(root, identity, digest)
    if (not isinstance(out, dict) or type(out.get("schema_version")) is not int
            or out["schema_version"] != 1 or "assessment_ref" not in out):
        raise ValueError("expected a complete v1 receipt")
    if (encode({key: out.get(key) for key in binding}) != encode(binding)
            or encode(out.get("record_ref")) != encode(record["record_ref"])):
        raise ValueError("receipt does not belong to this attempt")
    try:
        assessment = read_assessment(storage(root), out["assessment_ref"])
    except (PublicError, LookupError, TypeError) as exc:
        raise ValueError("unavailable assessment reference") from exc
    if assessment["candidate"]["candidate_id"] != sha256(encode(identity)).hexdigest():
        raise ValueError("wrong assessment candidate")
    expected = receipt(
        binding, execution_result(record=record),
        assessment_result(primary=("C", "p1"), assessment=assessment,
                          assessment_ref=out["assessment_ref"]),
    )
    if encode(out) != encode(expected["output"]):
        raise ValueError("receipt disagrees with the committed execution or assessment")
    return expected


def score(out):
    claim = out["claims"]["C"]
    verdict = claim["verdict"]
    if (type(out["execute_exit"]) is not int or type(out["assess_exit"]) is not int
            or out["execute_exit"] != 0 or out["execute_outcome"] != "success"
            or out["process_outcome"] != "exited"
            or (out["primary_scope"], out["primary_claim_id"]) != ("p1", "C")
            or (claim["validation_scope"], claim["claim_id"]) != ("p1", "C")
            or (verdict, out["assess_exit"], out["assess_outcome"])
            not in (("PASS", 0, "success"), ("FAIL", 8, "fail"))):
        raise ValueError("no conclusive correctness decision")
    return int(verdict == "PASS")
