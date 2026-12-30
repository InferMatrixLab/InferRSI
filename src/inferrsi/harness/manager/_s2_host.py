import time
from pathlib import Path

from ..evaluator import _device_probes as probes
from ..evaluator._native_probe import inspect_build
from ..evaluator._s2_device import replay_paths
from ..evaluator._tensor_entry import CoverageGap
from ..executor import candidates
from ..executor.artifact_sandbox import read_regular
from ..executor.protocol_child import loads_strict
from ..records import service_io
from . import _l1_device, _l1_manifest, _static_round


def _check_sources(root, logical, files, deadline):
    for name in files:
        probes._check_time(deadline)
        source = root if logical else service_io.safe_path(root, name)
        if not source.is_file():
            raise probes.SnapshotChanged("missing_source")
        if name.endswith(".py"):
            compile(read_regular(source, 8 * 1024 * 1024), name, "exec", dont_inherit=True)


def _prepare(root, plan, pending, manifest, checks, deadline):
    directory = service_io.safe_path(root, pending["path"])
    roots = (service_io.safe_path(root, plan["baseline_path"]),
             service_io.safe_path(directory, plan["candidate_name"]))
    pc = pending["pre_check"]
    identities = (pc["baseline_id"], pc["snapshot_id"])
    logical = _static_round.target_entry_name(plan) if roots[1].is_file() else None

    def metadata(name):
        path = service_io.safe_path(root, f"{_l1_manifest._DIRECTORY}/assets/{name}")
        return loads_strict(read_regular(path, service_io.JSON_SIZE_LIMIT))

    try:
        host_only = "host_files" in checks and not checks["base_probes"]
        _check_sources(roots[1], logical, checks.get("host_files", ()), deadline)
        if host_only:
            passed = {"stage": "S2", "host": "passed", "status": "completed"}
            scope = checks["s2_policy"]["checks"].values()
            if manifest is None or all(value == "not_applicable" for value in scope):
                return passed
            _l1_manifest.load(root, plan)
            if "adapter" not in manifest["assets"]:
                return passed
        adapter = metadata("adapter")
        if not host_only and (not isinstance(adapter, dict) or adapter.get("schema_version") != 1
                or adapter.get("model") != "qwen2"
                or type(adapter.get("graph_required")) is not bool):
            raise CoverageGap("unsupported_adapter")
        native = adapter.get("cxx17_syntax_entry")
        if host_only and native not in checks["host_files"]:
            return passed
        if native is not None or logical and Path(logical).suffix in (".cc", ".cpp", ".cxx"):
            if not isinstance(native, str) or not native or (logical and native != logical):
                raise CoverageGap("missing_cxx17_syntax_entry")
            if not host_only:
                _l1_manifest.load(root, plan)
            snapshots = [probes._snapshot_source(source, {native}, identity)
                         for source, identity in zip(roots, identities, strict=True)]
            error = inspect_build(native, [source for _, source in snapshots], deadline)
            if host_only:
                return error or passed
            if error or logical or not adapter.get("entries"):
                return error or {"status": "inconclusive",
                                 "coverage_gaps": ["native_runtime_replay_unavailable"]}
        if "host_files" in checks and "layer_slice_2l" not in manifest["assets"]:
            raise CoverageGap("missing_layer_slice_2l")
        replay_paths(adapter, manifest, checks, roots, logical)
        return None
    except SyntaxError:
        return {"stage": "S2", "host": "failed", "status": "failed"}
    except TimeoutError:
        return {"status": "timeout"}
    except probes.SnapshotChanged:
        return {"status": "input_changed"}
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        _l1_manifest.load(root, plan)
        if not all(candidates.identity(source) == identity
                   for source, identity in zip(roots, identities, strict=True)):
            return {"status": "input_changed"}
        reason = str(error) if isinstance(error, CoverageGap) else "invalid_adapter"
        return {"status": "inconclusive", "coverage_gaps": [reason],
                "isolation_unverified": reason == "single_file_entry_mismatch"}


def prepare(root, plan, pending, manifest, checks, deadline):
    started = time.perf_counter()
    try:
        evidence = _prepare(root, plan, pending, manifest, checks, deadline)
    except (OSError, ValueError):
        evidence = {"status": "input_changed"}
    attempt_id = pending["attempt_id"]
    if evidence is None:
        directory = service_io.safe_path(root, pending["path"])
        if _static_round.cancellation_at(directory, attempt_id) is not None:
            evidence = {"status": "cancelled"}
        elif time.time() >= deadline:
            evidence = {"status": "timeout"}
        else:
            return None, time.perf_counter() - started
    work = _l1_device._workspace(root, attempt_id)
    work.mkdir(mode=0o700, parents=True)
    evidence.update(device_executed=False, queue_seconds=0.0,
                    preparation_seconds=time.perf_counter() - started)
    record = {"attempt_id": attempt_id, "snapshot_id": pending["pre_check"]["snapshot_id"],
              "finished_at": time.time(), "evidence": evidence}
    _l1_device._publish(work, record)
    return _l1_device.receipt(record, cleanup_verified=True), evidence["preparation_seconds"]
