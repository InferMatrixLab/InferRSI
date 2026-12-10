"""Freeze service protocol settings and the declared candidate Git files."""

import io
import math
import os
import re
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from ...evaluator.reference_guard import validate_reference_guard
from ...records import service_io
from ...records.atomic_json import atomic_write_json
from ..candidates import members, private_git_environment, retain, stage_frozen_inputs

_BOX_ZYGOTE_KEYS = frozenset({
    "enabled",
    "physical_devices",
    "enable_forksafe_npu",
    "base_modules",
    "excluded_prefixes",
    "hbm_tolerance_mb",
    "hbm_timeout_seconds",
    "startup_timeout_seconds",
    "drain_seconds",
    "spawn_timeout_seconds",
    "idle_timeout_seconds",
    "executable_module_map",
    "python_executable",
})
DEFAULT_ZYGOTE_IDLE_TIMEOUT_SECONDS = 600.0


def _zygote_finite_float(value: object, label: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{label} must be finite")
    if allow_zero:
        if fval < 0.0:
            raise ValueError(f"{label} must be non-negative")
    elif fval <= 0.0:
        raise ValueError(f"{label} must be positive")
    return fval


def parse_box_zygote_settings(settings: dict | None) -> dict:
    """Parse ``evaluation_settings["box_zygote"]`` with default ``enabled=True``.

    Pure-stdlib parser kept in ``_plan.py`` so ``validate_service_settings`` never
    imports ``box_search`` or ``inferrsi.box``. When ``"box_zygote"`` is omitted,
    returns ``enabled=True`` and ``explicit=False`` so Ascend hosts with an
    available ``npu-smi`` HBM probe automatically activate Zygote while non-Ascend
    hosts safely fall back to cold launch. When explicitly provided with
    ``enabled=True`` (or ``enabled`` omitted), ``explicit=True`` enforces
    fail-closed behavior if the Ascend HBM probe is unavailable. Setting
    ``{"enabled": False}`` opts out unconditionally.
    """
    defaults = {
        "enabled": True,
        "explicit": False,
        "physical_devices": None,
        "enable_forksafe_npu": True,
        "base_modules": None,
        "excluded_prefixes": None,
        "hbm_tolerance_mb": 128.0,
        "hbm_timeout_seconds": 10.0,
        "startup_timeout_seconds": 120.0,
        "drain_seconds": None,
        "spawn_timeout_seconds": 30.0,
        "idle_timeout_seconds": DEFAULT_ZYGOTE_IDLE_TIMEOUT_SECONDS,
        "executable_module_map": None,
        "python_executable": None,
    }
    if not isinstance(settings, dict) or "box_zygote" not in settings:
        return defaults
    raw = settings["box_zygote"]
    if not isinstance(raw, dict):
        raise ValueError("box_zygote must be a JSON object")
    unknown = sorted(set(raw) - _BOX_ZYGOTE_KEYS)
    if unknown:
        raise ValueError(f"box_zygote contains unknown keys: {', '.join(unknown)}")

    enabled = raw.get("enabled", True)
    if type(enabled) is not bool:
        raise ValueError("box_zygote.enabled must be a bool")

    enable_forksafe_npu = raw.get("enable_forksafe_npu", True)
    if type(enable_forksafe_npu) is not bool:
        raise ValueError("box_zygote.enable_forksafe_npu must be a bool")

    physical_devices = None
    if "physical_devices" in raw and raw["physical_devices"] is not None:
        raw_devs = raw["physical_devices"]
        if not isinstance(raw_devs, (list, tuple)) or not raw_devs:
            raise ValueError("box_zygote.physical_devices must be a non-empty list of ints")
        devs: list[int] = []
        for item in raw_devs:
            if type(item) is not int or item < 0:
                raise ValueError(
                    "box_zygote.physical_devices must contain non-negative ints"
                )
            if item not in devs:
                devs.append(item)
        physical_devices = tuple(devs)

    def _parse_dotted_list(key: str) -> tuple[str, ...] | None:
        if key not in raw or raw[key] is None:
            return None
        items = raw[key]
        if not isinstance(items, (list, tuple)):
            raise ValueError(f"box_zygote.{key} must be a list of dotted module names")
        parsed_items: list[str] = []
        for item in items:
            if (
                not isinstance(item, str)
                or not item
                or not all(part.isidentifier() for part in item.split("."))
            ):
                raise ValueError(
                    f"box_zygote.{key} entries must be valid dotted module identifiers"
                )
            parsed_items.append(item)
        return tuple(parsed_items)

    base_modules = _parse_dotted_list("base_modules")
    excluded_prefixes = _parse_dotted_list("excluded_prefixes")

    hbm_tolerance_mb = _zygote_finite_float(
        raw.get("hbm_tolerance_mb", 128.0),
        "box_zygote.hbm_tolerance_mb",
        allow_zero=True,
    )
    hbm_timeout_seconds = _zygote_finite_float(
        raw.get("hbm_timeout_seconds", 10.0),
        "box_zygote.hbm_timeout_seconds",
    )
    startup_timeout_seconds = _zygote_finite_float(
        raw.get("startup_timeout_seconds", 120.0),
        "box_zygote.startup_timeout_seconds",
    )
    spawn_timeout_seconds = _zygote_finite_float(
        raw.get("spawn_timeout_seconds", 30.0),
        "box_zygote.spawn_timeout_seconds",
    )
    raw_idle = raw.get("idle_timeout_seconds", DEFAULT_ZYGOTE_IDLE_TIMEOUT_SECONDS)
    idle_timeout_seconds = (
        DEFAULT_ZYGOTE_IDLE_TIMEOUT_SECONDS
        if raw_idle is None
        else _zygote_finite_float(raw_idle, "box_zygote.idle_timeout_seconds")
    )
    raw_drain = raw.get("drain_seconds")
    drain_seconds = (
        None
        if raw_drain is None
        else _zygote_finite_float(raw_drain, "box_zygote.drain_seconds")
    )

    executable_module_map = None
    if "executable_module_map" in raw and raw["executable_module_map"] is not None:
        raw_map = raw["executable_module_map"]
        if (
            not isinstance(raw_map, dict)
            or any(
                not isinstance(k, str) or not k.strip()
                or not isinstance(v, str) or not v.strip()
                for k, v in raw_map.items()
            )
        ):
            raise ValueError(
                "box_zygote.executable_module_map must map non-empty executables to modules"
            )
        executable_module_map = dict(raw_map)

    python_executable = None
    if "python_executable" in raw and raw["python_executable"] is not None:
        if not isinstance(raw["python_executable"], str) or not raw["python_executable"].strip():
            raise ValueError("box_zygote.python_executable must be a non-empty string")
        python_executable = raw["python_executable"]

    return {
        "enabled": enabled,
        "explicit": True,
        "physical_devices": physical_devices,
        "enable_forksafe_npu": enable_forksafe_npu,
        "base_modules": base_modules,
        "excluded_prefixes": excluded_prefixes,
        "hbm_tolerance_mb": hbm_tolerance_mb,
        "hbm_timeout_seconds": hbm_timeout_seconds,
        "startup_timeout_seconds": startup_timeout_seconds,
        "drain_seconds": drain_seconds,
        "spawn_timeout_seconds": spawn_timeout_seconds,
        "idle_timeout_seconds": idle_timeout_seconds,
        "executable_module_map": executable_module_map,
        "python_executable": python_executable,
    }


def validate_service_conditions(conditions):
    if not isinstance(conditions, dict):
        raise ValueError("Explicit test conditions required")
    if not isinstance(conditions.get("id"), str) or not conditions["id"].strip():
        raise ValueError("Conditions require a nonempty string ID")
    for key in ("id", "workload", "model", "precision", "topology", "runtime", "timing_scope"):
        if not conditions.get(key):
            raise ValueError(f"conditions.{key} is required")
    if not isinstance(conditions.get("effective_config"), dict):
        raise ValueError("conditions.effective_config must be an object")
    service_io.no_fingerprints(conditions)


def validate_service_settings(
    settings, *, new_campaign=False, staged=False, require_reference_guard=False,
):
    service_io.no_fingerprints(settings)
    if "reference_guard" in settings:
        validate_reference_guard(settings["reference_guard"], allow_disabled_without_intake=True)
    elif require_reference_guard:
        raise ValueError("Sequential managed evaluation requires reference_guard in the config")
    for name in ("conditions", "commands", "sampling", "quality", "stagnation"):
        if not isinstance(settings.get(name), dict):
            raise ValueError(f"{name} must be an explicit object")
    if type(settings.get("schema_version")) is not int or settings["schema_version"] != 1:
        raise ValueError("Service evaluation schema_version must be 1")
    if not isinstance(settings.get("protocol_id"), str) or not settings["protocol_id"].strip():
        raise ValueError("Explicit protocol_id required")
    validate_service_conditions(settings.get("conditions"))
    commands = settings.get("commands", {})
    stages = ("precheck", "service", "ready", "warmup", "measure", "quality", "stop")
    if "profiler" in settings:
        from ...profiler.plan import ProfilerPlan

        ProfilerPlan.parse(settings["profiler"], settings)
        stages += ("profile_workload",)
    if "profile" in commands:
        stages += ("profile",)
    for name in stages:
        command = commands.get(name)
        if (
            not isinstance(command, list)
            or not command
            or any(not isinstance(arg, str) or not arg for arg in command)
        ):
            raise ValueError(f"commands.{name} must be explicit argv")
        if not any("{protocol}" in arg for arg in command):
            raise ValueError(f"commands.{name} must use a retained protocol script")
        if name != "service" and not any("{result}" in arg for arg in command):
            raise ValueError(f"commands.{name} must write the supplied result")
    sampling = settings.get("sampling", {})
    if not service_io.positive_number(sampling.get("stage_timeout_seconds")):
        raise ValueError("Positive stage timeout required")
    if "profile_timeout_seconds" in sampling and not service_io.positive_number(
        sampling["profile_timeout_seconds"]
    ):
        raise ValueError("Positive profiling timeout required")
    for role in ("baseline", "candidate", "final"):
        config = sampling.get(role, {})
        if not isinstance(config, dict):
            raise ValueError("Sampling policies must be objects")
        if type(config.get("repetitions")) is not int or config["repetitions"] < 1:
            raise ValueError(f"Positive {role} repetitions required")
        if type(config.get("warmups")) is not int or config["warmups"] < 0:
            raise ValueError(f"Nonnegative {role} warmups required")
        if config["warmups"] == 0 and not config.get("warmup_reason"):
            raise ValueError("Explain why no warmup is necessary")
    scenarios = settings.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("Declare scenarios")
    ids = []
    for item in scenarios:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise ValueError("Scenario must declare a string ID")
        if (
            not item.get("id")
            or not item.get("workload")
            or (type(item.get("requests")) is not int or item["requests"] < 1)
            or type(item.get("required_successes")) is not int
            or not (0 < item["required_successes"] <= item["requests"])
        ):
            raise ValueError("Declare scenario workload, request and success counts")
        ids.append(item["id"])
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate scenario")
    objectives = settings.get("objectives")
    if not isinstance(objectives, list) or not objectives:
        raise ValueError("Declare objectives")
    names = []
    for obj in objectives:
        if not isinstance(obj, dict) or not isinstance(obj.get("domain"), dict):
            raise ValueError("Objective and domain must be objects")
        for key in ("id", "key", "unit"):
            if not isinstance(obj.get(key), str) or not obj[key].strip():
                raise ValueError(f"Objective {key} required")
        names.append(obj["id"])
        if obj.get("scenario") not in ids or obj.get("direction") not in ("minimize", "maximize"):
            raise ValueError("Invalid objective scenario or direction")
        if (
            obj.get("aggregate") not in ("median", "mean")
            or obj.get("threshold_type") not in ("relative_percent", "absolute", "percentage_point")
            or type(obj.get("gain")) is not bool
        ):
            raise ValueError("Declare aggregation, threshold type and gain participation")
        domain = obj.get("domain", {})
        if (
            not service_io.finite_number(domain.get("min"))
            or not service_io.finite_number(domain.get("max"))
            or (domain["min"] > domain["max"])
        ):
            raise ValueError("Finite ordered objective domain required")
        if obj["threshold_type"] == "percentage_point" and obj["unit"] != "%":
            raise ValueError("Percentage-point objectives use percent values and unit %")
        if obj["threshold_type"] == "relative_percent" and domain["min"] < 0:
            raise ValueError("Use absolute thresholds for negative-valued metrics")
        if "final_min_improvement_pct" in obj:
            minimum = obj["final_min_improvement_pct"]
            if not service_io.finite_number(minimum) or minimum < 0:
                raise ValueError(
                    f"Nonnegative finite final_min_improvement_pct required: {obj['id']}"
                )
        limits = ["gain_threshold", "parent_regression_limit"]
        if (new_campaign or not (staged or "staged_evaluation" in settings)
                or "cumulative_regression_limit" in obj):
            limits.append("cumulative_regression_limit")
        for key in limits:
            if not service_io.finite_number(obj.get(key)) or obj[key] < 0:
                raise ValueError(f"Nonnegative finite {key} required")
    ranking = settings.get("ranking")
    if len(set(names)) != len(names) or not any(obj["gain"] for obj in objectives):
        raise ValueError("Unique objectives and at least one gain objective required")
    if (
        not isinstance(ranking, list)
        or not ranking
        or any(not isinstance(name, str) for name in ranking)
        or len(set(ranking)) != len(ranking)
        or any(name not in names for name in ranking)
    ):
        raise ValueError("Declare an ordered, unique ranking of known objectives")
    quality = settings.get("quality", {})
    if (
        quality.get("mode") not in ("absolute", "baseline_comparison")
        or quality.get("direction") not in ("minimize", "maximize")
        or not all(
            isinstance(quality.get(key), str) and quality[key].strip()
            for key in ("key", "dataset", "scorer")
        )
    ):
        raise ValueError("Declare quality mode, direction, dataset, scorer and key")
    if new_campaign or "unit" in quality:
        from inferrsi.harness.evaluator import validate_quality_unit

        validate_quality_unit(quality.get("unit"))
    gate = "threshold" if quality["mode"] == "absolute" else "tolerance"
    if type(quality.get("samples")) is not int or quality["samples"] < 1:
        raise ValueError("Declare the required quality sample count")
    if not service_io.finite_number(quality.get(gate)) or (
        gate == "tolerance" and quality[gate] < 0
    ):
        raise ValueError("Explicit quality gate required")
    reminder = settings.get("stagnation", {})
    if reminder != {"disabled": True} and (
        type(reminder.get("rounds")) is not int
        or reminder["rounds"] < 1
        or reminder.get("action") not in ("advisory", "pause")
    ):
        raise ValueError("Explicit stagnation threshold/action or disabled required")
    screen = settings.get("screening")
    if screen is not None:
        if not isinstance(screen, dict) or (
            not isinstance(screen.get("command"), list)
            or not screen["command"]
            or any(not isinstance(arg, str) or not arg for arg in screen["command"])
            or not service_io.positive_number(screen.get("estimated_gain"))
        ):
            raise ValueError("Screening command and positive estimated_gain required")
        if not any("{result}" in arg for arg in screen["command"]) or not any(
            "{protocol}" in arg for arg in screen["command"]
        ):
            raise ValueError("Screening must use retained protocol and result")
    if "box_zygote" in settings:
        parse_box_zygote_settings(settings)


def is_private_service_snapshot(root, source):
    return source.is_relative_to(root) and source.name == "source-git"


def service_revision(source, includes):
    """Use an existing commit, never a file fingerprint, for retained project inputs."""

    def git(*args):
        return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != source.resolve():
        raise ValueError("Use the Git checkout root as the service-reuse project")
    commit = git("rev-parse", "HEAD")
    if not re.fullmatch(r"[a-f0-9]{40,64}", commit):
        raise ValueError("Candidate requires an existing Git commit")
    selected = members(source, includes)
    tracked = set(git("ls-files", "-z").split("\0"))
    # Deleted tracked files are absent from members but still belong to the inputs.
    if any(name not in tracked for name in selected) or git(
        "status", "--porcelain", "--untracked-files=no", "--", *(includes or ["."])
    ):
        raise ValueError("Commit declared candidate inputs before service-reuse evaluation")
    return commit


_TREE_INCLUDE_BATCH_BYTES = 8 * 1024
_BLOB_BATCH_BYTES = 8 * 1024 * 1024


def _tree_include_batches(includes):
    batch = []
    size = 0
    for name in includes or ["."]:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Candidate includes must be relative paths inside the project")
        path = relative.as_posix()
        # Git interprets colon-prefixed pathspecs. Let it resolve those individually.
        magic = path.startswith(":")
        cost = len(os.fsencode(path)) + 3  # Separators and possible argument quotes.
        if batch and (magic or size + cost > _TREE_INCLUDE_BATCH_BYTES):
            yield batch
            batch, size = [], 0
        if magic:
            yield [path]
        else:
            batch.append(path)
            size += cost
    if batch:
        yield batch


def _tree_entries_by_include(listing, includes):
    records = []
    for entry in listing.rstrip(b"\0").split(b"\0") if listing else ():
        metadata, path = entry.split(b"\t", 1)
        records.append((os.fsdecode(path), metadata))
    if len(includes) == 1:
        yield records
        return

    # Git lists the union in tree order. Restore in declared include order so
    # an existing path retains the same first file on case-insensitive volumes.
    groups = {name: [] for name in includes}
    root_group = groups.get(".")
    for record in records:
        path, _ = record
        if root_group is not None:
            root_group.append(record)
        while path:
            group = groups.get(path)
            if group is not None:
                group.append(record)
            path = path.rpartition("/")[0]
    yield from groups.values()


def _blob_batches(entries):
    batch = []
    size = 0
    for path, (mode, oid, length) in entries.items():
        if batch and (size + length > _BLOB_BATCH_BYTES or len(batch) >= 1024):
            yield batch
            batch, size = [], 0
        batch.append((path, mode, oid, length))
        size += length
    if batch:
        yield batch


def _restore_large_blob(git, destination, name, mode, oid, length):
    """Let Git write the raw blob to disk before publishing the checked file."""
    target = service_io.safe_path(destination, name)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as staging:
        pending = Path(staging) / "blob"
        with pending.open("wb") as output:
            git("cat-file", "blob", oid.decode("ascii"), stdout=output)
        if pending.stat().st_size != length:
            raise ValueError("Unexpected Git blob size while restoring the recorded revision")
        pending.chmod(mode)
        # Publish only if no earlier Git path resolved to this filesystem name.
        if os.name == "nt":
            pending.rename(target)  # Windows rename fails if the destination exists.
        else:
            os.link(pending, target)


def retain_service_revision(source, destination, includes, commit, *, deadline=None,
                            private_snapshot=False):
    if not isinstance(commit, str) or not re.fullmatch(r"[a-f0-9]{40,64}", commit):
        raise ValueError("Candidate requires an existing Git commit")

    options = {"env": private_git_environment()} if private_snapshot else {}

    def git(*args, input_bytes=b"", stdout=subprocess.PIPE):
        timeout = None if deadline is None else deadline - time.monotonic()
        if timeout is not None and timeout <= 0:
            raise TimeoutError("Profiling timeout while restoring the recorded revision")
        try:
            return subprocess.run(
                ["git", "--no-replace-objects", "-C", str(source), *args],
                input=input_bytes, stdout=stdout, check=True, timeout=timeout, **options,
            ).stdout
        except subprocess.TimeoutExpired as error:
            raise TimeoutError("Profiling timeout while restoring the recorded revision") from error

    entries = {}
    for batch in _tree_include_batches(includes):
        listing = git("ls-tree", "-rlz", "--full-tree", commit, "--", *batch)
        for matches in _tree_entries_by_include(listing, batch):
            if not matches:
                raise ValueError("Declared candidate files are missing from the retained commit")
            for path, metadata in matches:
                mode, kind, oid, length = metadata.split()
                if kind != b"blob" or mode not in (b"100644", b"100755"):
                    raise ValueError("Candidate tree contains symbolic or special files")
                entries[path] = int(mode, 8) & 0o555, oid, int(length)
    destination.mkdir()
    for batch in _blob_batches(entries):
        # The batcher gives each oversized blob its own batch.
        if batch[0][3] > _BLOB_BATCH_BYTES:
            _restore_large_blob(git, destination, *batch[0])
            continue
        # Query object IDs so filenames and archive export attributes do not affect the bytes.
        query = b"".join(oid + b"\n" for _, _, oid, _ in batch)
        blobs = io.BytesIO(git("cat-file", "--batch", input_bytes=query))
        for name, mode, oid, length in batch:
            if blobs.readline().split() != [oid, b"blob", str(length).encode()]:
                raise ValueError("Unexpected Git blob header while restoring the recorded revision")
            content = blobs.read(length)
            if blobs.read(1) != b"\n":
                raise ValueError("Incomplete Git blob while restoring the recorded revision")
            target = service_io.safe_path(destination, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as output:
                output.write(content)
            target.chmod(mode)


def validate_retained_service_protocol(root, plan, protocol_path):
    if service_io.read(root / "frozen/evaluation.json") != plan["evaluation_settings"]:
        raise ValueError("Retained protocol and plan disagree")
    members(service_io.safe_path(root, protocol_path))


def prepare_service(root, args, *, require_reference_guard=False, review_targets=None):
    from inferrsi import __version__

    settings = service_io.read(args.evaluation_config)
    validate_service_settings(
        settings, new_campaign=True, require_reference_guard=require_reference_guard,
    )
    source, protocol = args.repo.resolve(), args.protocol.resolve()
    if args.repo.is_symlink() or args.protocol.is_symlink():
        raise ValueError("Project and protocol roots cannot be symbolic")
    if root.exists() or root.is_relative_to(source) or root.is_relative_to(protocol):
        raise ValueError("Use a new campaign directory outside project/protocol")
    from ._stage_plan import stages

    transitions = stages(settings, protocol, args.rounds)
    if any("reference_guard" in row["settings"]
           and row["settings"]["reference_guard"] != settings.get("reference_guard")
           for row in transitions):
        raise ValueError("A stage cannot change the frozen reference guard")
    commit = service_revision(source, args.include)
    members(protocol)
    if not args.instructions.is_file() or args.instructions.is_symlink():
        raise ValueError("Regular task instructions required")
    with stage_frozen_inputs(root) as frozen:
        frozen.mkdir()
        retain_service_revision(source, frozen / "baseline", args.include, commit)
        if service_revision(source, args.include) != commit:
            raise ValueError("Candidate revision changed while retaining inputs")
        retain(protocol, frozen / "protocol", fingerprint=False)
        reviewed = ({"target_review": review_targets(
            settings["conditions"], commit, settings, frozen / "protocol",
        )} if review_targets is not None else {})
        (frozen / "TASK.md").write_bytes(args.instructions.read_bytes())
        atomic_write_json(frozen / "evaluation.json", settings)
        for path in frozen.rglob("*"):
            if path.is_file():
                path.chmod(path.stat().st_mode & ~0o222)
    return {
        "runtime_version": __version__,
        **reviewed,
        "evaluation_settings": settings,
        **({"profiler": settings["profiler"]} if "profiler" in settings else {}),
        **({"stage_transitions": transitions, "stage_refresh_final_baseline": True}
           if transitions else {}),
        "baseline_revision": commit,
        "baseline_path": "frozen/baseline",
        "candidate_name": "candidate",
        "candidate_kind": "directory",
        "candidate_includes": args.include,
        "working_candidate": str(source),
        "task_source": "project",
        "task": "project:" + source.name,
        "selection": {"ranking": settings["ranking"]},
    }
