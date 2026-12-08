"""Huawei Ascend NPU discovery and reservation checks, parameterized by campaign hardware."""

import os
import re
import subprocess

# Driver-present health states from `npu-smi info` (excludes `UNKNOWN`, which
# indicates an absent or unstarted device and must not satisfy device selection).
_NPU_HEALTH_VALUES = frozenset({"ok", "warning", "alarm", "critical", "general"})
_ALL_NPU_HEALTH_VALUES = _NPU_HEALTH_VALUES | frozenset({"unknown"})
# Exclusive parallel-round reservation accepts OK only (rejects WARNING and fault states).
_HEALTHY_STATES = frozenset({"ok"})
_IGNORED_NPU_NAMES = frozenset({"na", "n/a"})
_BUS_ID_RE = re.compile(r"^(?:[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F]|NA|-)$")


def _framed_cells(line: str) -> list[str] | None:
    """Split one row of a pipe-framed table into stripped cells."""
    stripped = line.strip()
    if not stripped.startswith("|") or not stripped.endswith("|"):
        return None
    return [cell.strip() for cell in stripped[1:-1].split("|")]


def _is_npu_process_header(cells: list[str]) -> bool:
    return len(cells) >= 2 and any(
        "process" in cell.casefold() or "pid" in cell.casefold() for cell in cells
    )


def _names_model(name: str, device_model: str) -> bool:
    """Match whole normalized SKU names so ``910`` never matches ``910B1`` or ``910_9391``."""
    from . import _normalized_model

    requested = _normalized_model(device_model)
    reported = _normalized_model(name)
    if not requested or not re.search(r"[a-z0-9]", requested):
        return False
    return requested == reported


def _parse_npu_smi_entries(stdout: str) -> tuple[list[dict], bool]:
    """Shared top-table parser for ``npu-smi info`` device and child chip rows."""
    device_header_has_chip = False
    chip_header_has_phy_id = False
    chip_header_single_col = False
    raw_entries: list[dict] = []
    current: dict | None = None

    for line in stdout.splitlines():
        cells = _framed_cells(line)
        if cells is None:
            continue
        if _is_npu_process_header(cells):
            break
        if len(cells) != 3:
            current = None
            continue

        col0_tokens = [token.casefold() for token in cells[0].split()]
        col1_lower = cells[1].casefold()
        if col0_tokens and col0_tokens[0] == "npu" and "health" in col1_lower:
            device_header_has_chip = len(col0_tokens) >= 3 and col0_tokens[1] == "chip"
            current = None
            continue
        if col0_tokens and col0_tokens[0] == "chip" and "bus-id" in col1_lower:
            chip_header_has_phy_id = any(
                token.replace("-", "").replace("_", "") == "phyid" for token in col0_tokens[1:]
            )
            chip_header_single_col = len(col0_tokens) == 1
            current = None
            continue

        head = cells[0].split()
        col1 = " ".join(cells[1].split())
        col1_lower = col1.casefold()

        if len(head) >= 2 and head[0].isdigit() and col1_lower in _ALL_NPU_HEALTH_VALUES:
            if device_header_has_chip and len(head) >= 3 and head[1].isdigit():
                npu_id = head[0]
                row_chip_id: str | None = head[1]
                name = " ".join(head[2:])
            else:
                npu_id = head[0]
                row_chip_id = None
                name = " ".join(head[1:])
            if not name or name.casefold() in _IGNORED_NPU_NAMES:
                current = None
                continue
            current = {
                "npu_id": npu_id,
                "name": name,
                "health": col1.upper(),
                "row_chip_id": row_chip_id,
                "chips": [],
            }
            raw_entries.append(current)
            continue

        if current is not None and head and _BUS_ID_RE.match(col1):
            if len(head) == 1 and head[0].isdigit():
                current["chips"].append((head[0], None))
            elif (
                len(head) == 2
                and head[0].isdigit()
                and (head[1].isdigit() or head[1].upper() == "NA")
            ):
                if (
                    chip_header_single_col
                    and not chip_header_has_phy_id
                    and head[0] == current["npu_id"]
                    and head[1].isdigit()
                ):
                    current["chips"].append((head[1], None))
                else:
                    second = head[1] if head[1].isdigit() else None
                    current["chips"].append((head[0], second))

    return raw_entries, chip_header_has_phy_id


def _npu_smi_records(stdout: str) -> list[dict]:
    """Read one record per NPU row of the framed `npu-smi info` device table.

    Each device summary row has 3 pipe-framed cells: ``<id> <name...> | <health> | ...``.
    This handles Ascend A3 SKUs without ASCII letters (for example ``910_9391``),
    multi-token model names (for example ``910 ProB``), and numeric-only names
    (``910``), while skipping chip detail rows (PCI Bus-Id or ``NA`` in column 2)
    and stopping before the trailing process table.
    """
    raw_entries, _chip_header_has_phy_id = _parse_npu_smi_entries(stdout)
    return [
        {"id": entry["npu_id"], "name": entry["name"]}
        for entry in raw_entries
        if entry["health"].casefold() in _NPU_HEALTH_VALUES
    ]


def _parse_npu_smi_devices(stdout: str) -> list[dict]:
    """Parse per-device qualification records from ``npu-smi info``, retaining health and chip IDs.

    Supports single-chip SKUs (``910B1``, ``910B4-1``), multi-token names
    (``910 ProB``), numeric-only SKUs (``910``), and dual-chip Atlas A3 SKUs (``910_9391``)
    across ``Chip Phy-ID``, ``Chip Device``, ``Chip``, and ``NPU Chip Name`` table layouts.
    """
    raw_entries, chip_header_has_phy_id = _parse_npu_smi_entries(stdout)

    expanded: list[tuple[str, str, str | None, str, str]] = []
    for entry in raw_entries:
        if entry["chips"]:
            for chip_id, second_id in entry["chips"]:
                expanded.append(
                    (entry["npu_id"], chip_id, second_id, entry["name"], entry["health"])
                )
        else:
            expanded.append(
                (
                    entry["npu_id"],
                    entry["row_chip_id"] or "0",
                    None,
                    entry["name"],
                    entry["health"],
                )
            )

    npu_counts: dict[str, int] = {}
    for npu_id, _chip_id, _second_id, _name, _health in expanded:
        npu_counts[npu_id] = npu_counts.get(npu_id, 0) + 1
    has_multi_chip = any(count > 1 for count in npu_counts.values())

    second_ids = [second_id for _npu, _chip, second_id, _name, _health in expanded]
    distinct_second_ids = (
        bool(expanded)
        and all(item is not None for item in second_ids)
        and len(set(second_ids)) == len(expanded)
    )

    if has_multi_chip and not (chip_header_has_phy_id and distinct_second_ids):
        raise ValueError(
            "Multi-chip npu-smi output lacks unambiguous physical device IDs (Phy-ID); "
            "refusing row-index fallback"
        )

    source_keys = [(npu_id, chip_id) for npu_id, chip_id, _second, _name, _health in expanded]
    if len(set(source_keys)) != len(expanded):
        raise ValueError(
            "Conflicting duplicate (NPU, Chip) source keys in npu-smi output; "
            "device identity mapping must be one-to-one"
        )

    records: list[dict] = []
    seen_ids: set[str] = set()
    for npu_id, chip_id, second_id, name, health in expanded:
        if chip_header_has_phy_id and second_id is not None:
            device_id = second_id
        else:
            device_id = npu_id
        if device_id in seen_ids:
            raise ValueError(
                "Duplicate Ascend physical device IDs in npu-smi output; "
                "device identity mapping must be one-to-one"
            )
        seen_ids.add(device_id)
        records.append(
            {
                "id": device_id,
                "name": name,
                "health": health,
                "npu_id": npu_id,
                "chip_id": chip_id,
            }
        )
    return records


def _parse_npu_smi_processes(stdout: str) -> tuple[list[dict], bool]:
    """Parse active compute process rows and whether a process table header was seen."""
    pid_col: int | None = None
    processes: list[dict] = []

    for line in stdout.splitlines():
        cells = _framed_cells(line)
        if cells is None:
            continue
        if len(cells) >= 3:
            header_pid = next(
                (
                    idx
                    for idx, cell in enumerate(cells)
                    if "process id" in cell.casefold() or cell.casefold() == "pid"
                ),
                None,
            )
            if header_pid is not None:
                pid_col = header_pid
                continue
        if pid_col is None or len(cells) <= pid_col:
            continue

        pid = cells[pid_col].strip()
        if not pid.isdigit() or int(pid) <= 0:
            continue

        npu_id: str | None = None
        chip_id: str | None = None
        if pid_col == 1:
            location = cells[0].split()
            if len(location) == 1 and location[0].isdigit():
                npu_id = location[0]
            elif len(location) == 2 and location[0].isdigit():
                npu_id = location[0]
                if location[1].isdigit():
                    chip_id = location[1]
                elif location[1].upper() != "NA":
                    continue
            else:
                continue
        elif pid_col == 2:
            if not cells[0].isdigit():
                continue
            npu_id = cells[0]
            if cells[1].isdigit():
                chip_id = cells[1]
            elif cells[1].upper() != "NA":
                continue
        else:
            continue

        process_name = cells[pid_col + 1] if len(cells) > pid_col + 1 else ""
        memory_mb = cells[pid_col + 2] if len(cells) > pid_col + 2 else ""
        processes.append(
            {
                "npu_id": npu_id,
                "chip_id": chip_id,
                "pid": pid,
                "process_name": process_name,
                "memory_mb": memory_mb,
            }
        )
    return processes, pid_col is not None


def _npu_smi_active_processes(stdout: str) -> list[dict]:
    """Parse active compute process rows from the trailing ``Process id`` table."""
    processes, _found_table = _parse_npu_smi_processes(stdout)
    return processes


def _has_active_process(
    selected: list[dict], all_devices: list[dict], processes: list[dict]
) -> bool:
    if not processes:
        return False
    chips_per_npu: dict[str, int] = {}
    for device in all_devices:
        npu_id = device["npu_id"]
        chips_per_npu[npu_id] = chips_per_npu.get(npu_id, 0) + 1

    for device in selected:
        npu_id = device["npu_id"]
        chip_id = device["chip_id"]
        multi_chip = chips_per_npu.get(npu_id, 1) > 1
        for proc in processes:
            if proc["npu_id"] != npu_id:
                continue
            if proc["chip_id"] is None or proc["chip_id"] == chip_id:
                return True
            if not multi_chip and proc["chip_id"] == "0" and chip_id == npu_id:
                return True
    return False


def inspect_devices(*, command, device_ids=(), device_model=None, **kwargs):
    from . import parsed_tool_facts

    return parsed_tool_facts(
        command(["npu-smi", "info"]),
        device_ids=device_ids,
        device_model=device_model,
        tokens="npu-smi",
        records=_npu_smi_records,
    )


def qualify_devices(*, count: int, device_model: str):
    from . import _normalized_model

    if (
        isinstance(count, bool)
        or not isinstance(count, int)
        or count < 1
        or not isinstance(device_model, str)
        or not device_model.strip()
    ):
        raise ValueError("A positive device count and device model are required")
    requested_model = _normalized_model(device_model)
    if not requested_model or not re.search(r"[a-z0-9]", requested_model):
        raise ValueError(f"Requested device model has no comparable token: {device_model!r}")
    ids = [
        item.strip()
        for item in os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
        if item.strip()
    ]
    if len(ids) != count or len(set(ids)) != count:
        raise ValueError(
            f"Set ASCEND_RT_VISIBLE_DEVICES to exactly {count} caller-reserved "
            f"{device_model} device IDs"
        )
    result = subprocess.run(
        ["npu-smi", "info"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    devices = _parse_npu_smi_devices(result.stdout)
    by_id = {device["id"]: device for device in devices}
    if len(by_id) != len(devices):
        raise ValueError("Duplicate Ascend device IDs in npu-smi output")
    selected = [by_id[dev_id] for dev_id in ids if dev_id in by_id]
    if len(selected) != count:
        missing = [dev_id for dev_id in ids if dev_id not in by_id]
        raise ValueError(
            f"Requested Ascend device IDs absent from npu-smi output: {', '.join(missing)}"
        )
    unhealthy = [
        device for device in selected if device["health"].casefold() not in _HEALTHY_STATES
    ]
    if unhealthy:
        details = ", ".join(f"{device['id']}={device['health']}" for device in unhealthy)
        raise ValueError(f"Allocated Ascend NPU is not healthy ({details}); require OK")
    if any(not _names_model(device["name"], device_model) for device in selected):
        raise ValueError(
            f"The {count} requested physical devices must all be {device_model}; "
            "inspect npu-smi mapping"
        )
    processes, found_process_table = _parse_npu_smi_processes(result.stdout)
    if not found_process_table:
        raise ValueError(
            "npu-smi output is missing the process table; cannot verify NPU exclusivity"
        )
    if _has_active_process(selected, devices, processes):
        raise ValueError(
            "An allocated NPU already has a compute process; do not overlap campaign trials"
        )
    return selected
