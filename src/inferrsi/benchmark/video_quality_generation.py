"""One supervised generator context per source, with per-output screening."""

import os
import sys
import time
from pathlib import Path

from .artifacts import sha256, write_json
from .validators import vbench, vbench_device

MODE = "per_side"
CONTRACT = {"schema_version": 1, "lifecycle": "per_side"}


def _object(path):
    value = vbench.read(path)
    if not isinstance(value, dict):
        raise ValueError("Invalid shared-generation JSON object")
    return value


def inspect(plan, directory, binding, ids):
    """Inspect the real batch receipt and request results without executing code."""
    receipt = _object(directory / "steps/generation/execution.json")
    if (
        receipt.get("status") != "completed"
        or receipt.get("returncode") != 0
        or receipt.get("cleanup_verified") is not True
    ):
        raise ValueError("Incomplete shared generation or unconfirmed cleanup")
    session = _object(directory / "generation-session.json")
    result = _object(directory / "steps/generation/result.json")
    expected_ids = [r["id"] for r in plan["requests"]]
    if (
        not isinstance(ids, list)
        or not ids
        or ids != expected_ids[: len(ids)]
        or result.get("request_ids") != ids
        or result.get("identity") != binding
        or result.get("state") != "completed"
        or result.get("session_sha256") != sha256(directory / "generation-session.json")
        or session.get("schema_version") != 1
        or type(session.get("baseline")) is not bool
        or not vbench.finite(session.get("deadline_utc"))
        or session.get("identity") != binding
        or session.get("request_ids") != expected_ids
    ):
        raise ValueError("Shared generation identity or request coverage differs")
    inputs = session.get("request_files", {})
    if not isinstance(inputs, dict) or set(inputs) != {
        "generate-" + r["id"] + ".json" for r in plan["requests"]
    }:
        raise ValueError("Missing frozen shared-generation inputs")
    for name, expected in inputs.items():
        if sha256(directory / name) != expected:
            raise ValueError("Shared generation input changed")
    required = set()
    for request in plan["requests"][: len(ids)]:
        name = "generate-" + request["id"]
        required.update((name + ".json", "steps/" + name + "/result.json"))
        payload = _object(directory / (name + ".json"))
        if payload != {
            **request,
            "generation": plan["generation"],
            "identity": binding,
            "output": payload.get("output"),
        }:
            raise ValueError("Shared generation request differs from frozen target")
        output_result = _object(directory / "steps" / name / "result.json")
        vbench_device.validate_generation(plan, output_result)
        if output_result.get("identity") != binding:
            raise ValueError("Shared generation output identity differs")
        if (directory / request["media"]).is_file():
            required.add(request["media"])
    files = result.get("files", {})
    if not isinstance(files, dict) or set(files) != required:
        raise ValueError("Missing shared generation output evidence")
    for name, expected in files.items():
        path = directory / name
        if (
            path.is_symlink()
            or not path.resolve().is_relative_to(directory.resolve())
            or sha256(path) != expected
        ):
            raise ValueError("Shared generation output changed")
    return ids


def execute(
    plan,
    protocol,
    source,
    reference,
    directory,
    binding,
    *,
    launch,
    deadline,
    python=None,
    baseline=False,
):
    """Retain one actual Harness receipt for the complete generator lifetime."""
    from .video_quality import run_stage

    if (directory / "steps/generation/execution.json").is_file():
        ids = _object(directory / "steps/generation/result.json")["request_ids"]
        return inspect(plan, directory, binding, ids)
    directory.mkdir(parents=True, exist_ok=True)
    identity_path = directory / "identity.json"
    if identity_path.exists() and _object(identity_path) != binding:
        raise ValueError("Cannot reuse another quality execution identity")
    write_json(identity_path, binding)
    inputs = {}
    for request in plan["requests"]:
        path = directory / ("generate-" + request["id"] + ".json")
        payload = {
            **request,
            "generation": plan["generation"],
            "identity": binding,
            "output": str((directory / request["media"]).resolve()),
        }
        if path.exists() and _object(path) != payload:
            raise ValueError("Frozen generation request changed")
        write_json(path, payload)
        (directory / request["media"]).parent.mkdir(parents=True, exist_ok=True)
        inputs[path.name] = sha256(path)
    session_path = directory / "generation-session.json"
    session = {
        "schema_version": 1,
        "protocol": str(protocol.resolve()),
        "run": str(directory.resolve()),
        "reference": str(reference.resolve()),
        "baseline": baseline,
        "identity": binding,
        "request_files": inputs,
        "request_ids": [r["id"] for r in plan["requests"]],
    }
    if session_path.exists():
        previous = _object(session_path)
        if {k: v for k, v in previous.items() if k != "deadline_utc"} != session:
            raise ValueError("Frozen generation session changed")
    else:
        write_json(
            session_path,
            {**session, "deadline_utc": time.time() + max(0, deadline - time.monotonic())},
        )
    run_stage(
        source,
        binding,
        directory,
        "generation",
        [
            python or sys.executable,
            str(protocol / "adapter/generate.py"),
            "--candidate",
            str(source),
            "--session",
            str(session_path),
            "--result",
            "{result}",
        ],
        protocol=protocol,
        launch=launch,
        deadline=deadline,
        environment={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    ids = _object(directory / "steps/generation/result.json")["request_ids"]
    return inspect(plan, directory, binding, ids)


def run(session_path, source, factory, *, launch):
    """Worker recipe. Apps supplies the model context and Harness executor port."""
    from .video_quality import source_identity
    from .video_quality_gates import _screen

    session = _object(session_path)
    protocol, directory, reference = (Path(session[k]) for k in ("protocol", "run", "reference"))
    plan = _object(protocol / "quality.json")
    binding = session["identity"]
    if (
        session.get("schema_version") != 1
        or type(session.get("baseline")) is not bool
        or not vbench.finite(session.get("deadline_utc"))
        or plan.get("generation_mode") != MODE
        or binding["protocol_sha256"] != vbench.digest(plan)
        or source_identity(source) != binding["source_sha256"]
        or _object(protocol / "adapter/generation-session.json") != CONTRACT
        or session["request_ids"] != [r["id"] for r in plan["requests"]]
    ):
        raise ValueError("Invalid shared generation session")
    deadline = time.monotonic() + max(0, session["deadline_utc"] - time.time())
    if budget := plan.get("validation_budget"):
        # Nested screen workers finish and drain before their generator is stopped.
        deadline -= budget["cleanup_seconds"] / 3
    if time.monotonic() >= deadline:
        raise ValueError("Shared generation deadline exhausted")
    generated, files = [], {}
    # One context owns model initialization and teardown. No per-request process
    # receipt is manufactured: each result is bound to this batch's real receipt.
    with factory(source) as generate:
        for request in plan["requests"]:
            if time.monotonic() >= deadline:
                raise ValueError("Shared generation deadline exhausted")
            name = "generate-" + request["id"]
            path = directory / (name + ".json")
            if sha256(path) != session["request_files"][path.name]:
                raise ValueError("Frozen generation request changed")
            payload = _object(path)
            result = generate(payload)
            if not isinstance(result, dict) or result.get("identity") != binding:
                raise ValueError("Generator must return its frozen output identity")
            vbench_device.validate_generation(plan, result)
            relative = "steps/" + name + "/result.json"
            (directory / relative).parent.mkdir(parents=True, exist_ok=True)
            write_json(directory / relative, result)
            for output in (path.name, relative, request["media"]):
                if (directory / output).is_file():
                    files[output] = sha256(directory / output)
            generated.append(request["id"])
            if plan.get("quality_mode") == "gates":
                checked = _screen(
                    plan,
                    protocol,
                    source,
                    reference,
                    directory,
                    binding,
                    request,
                    launch=launch,
                    deadline=deadline,
                    baseline=session["baseline"],
                )
                if checked["verdict"] == "FAIL":
                    break
    if source_identity(source) != binding["source_sha256"]:
        raise ValueError("Generation source changed during execution")
    return {
        "state": "completed",
        "identity": binding,
        "request_ids": generated,
        "session_sha256": sha256(session_path),
        "files": files,
    }
