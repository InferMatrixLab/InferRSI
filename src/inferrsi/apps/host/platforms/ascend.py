"""Huawei Ascend NPU discovery and reservation checks, parameterized by campaign hardware."""

import os
import posixpath
import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

# Driver-present health states from `npu-smi info` (excludes `UNKNOWN`, which
# indicates an absent or unstarted device and must not satisfy device selection).
_NPU_HEALTH_VALUES = frozenset({"ok", "warning", "alarm", "critical", "general"})
_ALL_NPU_HEALTH_VALUES = _NPU_HEALTH_VALUES | frozenset({"unknown"})
# Exclusive parallel-round reservation accepts OK only (rejects WARNING and fault states).
_HEALTHY_STATES = frozenset({"ok"})
_IGNORED_NPU_NAMES = frozenset({"na", "n/a"})
_PCIE_BUS_ID_RE = re.compile(r"^[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F]$")
_BUS_ID_RE = re.compile(r"^(?:[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F]|NA|-)$")
_DRIVER_VERSION_RE = re.compile(r"\bnpu-smi\b.*\bVersion\s*:\s*([^\s|]+)", re.IGNORECASE)
_MEM_RATIO_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
_BOARD_FIRMWARE_VERSION_RE = re.compile(
    r"^\s*(?:NPU\s+)?Firmware\s+Version\s*:\s*(.+?)\s*$", re.IGNORECASE
)
_UPGRADE_FIRMWARE_VERSION_RE = re.compile(
    r"^\s*(?:(?:NPU\s+)?Firmware\s+)?Version\s*:\s*(.+?)\s*$", re.IGNORECASE
)
_MISSING_VERSION_VALUES = frozenset({"na", "n/a", "none", "unknown", "-"})
_TOPO_DEVICE_RE = re.compile(r"^NPU(0|[1-9][0-9]*)$")
_TOPO_LINK_VALUES = frozenset(
    {"X", "HCCS", "HCCS_SW", "PIX", "PXB", "PHB", "SYS", "SIO", "NODE", "NA"}
)
_HIGH_SPEED_TOPO_LINKS = frozenset({"HCCS", "HCCS_SW", "SIO"})
_TOPO_CPU_AFFINITY_RE = re.compile(
    r"^(?:[0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*|NA|N/A|-)$", re.IGNORECASE
)
_TOPO_LEGEND_HEADER_RE = re.compile(r"^legend\s*:?$", re.IGNORECASE)
_TOPO_LEGEND_ITEM_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_/-]*\s*=\s*\S")
_CANONICAL_DEVICE_ID_RE = re.compile(r"(?:0|[1-9][0-9]*)", re.ASCII)
_MANDATORY_SHARED_CONTROL_NODES = (
    "davinci_manager",
    "devmm_svm",
    "hisi_hdc",
)
_DEFAULT_ASCEND_RUNTIME_PATHS = (
    "/usr/local/Ascend/driver",
    "/usr/local/Ascend/ascend-toolkit/latest",
    "/usr/local/dcmi",
)
_BROAD_RUNTIME_ROOTS = frozenset({"/", "/usr", "/etc", "/dev"})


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


def _parse_memory_total_mb(cell: str) -> int | None:
    totals = [int(match.group(2)) for match in _MEM_RATIO_RE.finditer(cell)]
    for total in reversed(totals):
        if total > 0:
            return total
    return None


def _parse_npu_smi_driver_version(stdout: str) -> str | None:
    if not isinstance(stdout, str):
        return None
    for line in stdout.splitlines():
        cells = _framed_cells(line)
        if cells is None:
            continue
        if _is_npu_process_header(cells):
            break
        if len(cells) == 3:
            col0_tokens = [token.casefold() for token in cells[0].split()]
            if col0_tokens and col0_tokens[0] == "npu" and "health" in cells[1].casefold():
                break
        if len(cells) != 1:
            continue
        match = _DRIVER_VERSION_RE.search(cells[0])
        if match is None:
            continue
        version = match.group(1).strip()
        if not version or version.casefold() in _MISSING_VERSION_VALUES:
            return None
        return version
    return None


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
            bus_id = col1 if _PCIE_BUS_ID_RE.match(col1) else None
            memory_total_mb = _parse_memory_total_mb(cells[2])
            if len(head) == 1 and head[0].isdigit():
                current["chips"].append((head[0], None, bus_id, memory_total_mb))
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
                    current["chips"].append((head[1], None, bus_id, memory_total_mb))
                else:
                    second = head[1] if head[1].isdigit() else None
                    current["chips"].append((head[0], second, bus_id, memory_total_mb))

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


def _expand_npu_smi_devices(raw_entries: list[dict], chip_header_has_phy_id: bool) -> list[dict]:
    expanded: list[tuple[str, str, str | None, str, str, str | None, int | None]] = []
    for entry in raw_entries:
        if entry["chips"]:
            for chip_id, second_id, bus_id, memory_total_mb in entry["chips"]:
                expanded.append(
                    (
                        entry["npu_id"],
                        chip_id,
                        second_id,
                        entry["name"],
                        entry["health"],
                        bus_id,
                        memory_total_mb,
                    )
                )
        else:
            expanded.append(
                (
                    entry["npu_id"],
                    entry["row_chip_id"] or "0",
                    None,
                    entry["name"],
                    entry["health"],
                    None,
                    None,
                )
            )

    npu_counts: dict[str, int] = {}
    for npu_id, *_rest in expanded:
        npu_counts[npu_id] = npu_counts.get(npu_id, 0) + 1
    has_multi_chip = any(count > 1 for count in npu_counts.values())

    second_ids = [item[2] for item in expanded]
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

    source_keys = [(item[0], item[1]) for item in expanded]
    if len(set(source_keys)) != len(expanded):
        raise ValueError(
            "Conflicting duplicate (NPU, Chip) source keys in npu-smi output; "
            "device identity mapping must be one-to-one"
        )

    records: list[dict] = []
    seen_ids: set[str] = set()
    for npu_id, chip_id, second_id, name, health, bus_id, memory_total_mb in expanded:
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
                "bus_id": bus_id,
                "memory_total_mb": memory_total_mb,
            }
        )
    return records


def _parse_npu_smi_devices(stdout: str) -> list[dict]:
    """Parse per-device qualification records from ``npu-smi info``, retaining health and chip IDs.

    Supports single-chip SKUs (``910B1``, ``910B4-1``), multi-token names
    (``910 ProB``), numeric-only SKUs (``910``), and dual-chip Atlas A3 SKUs (``910_9391``)
    across ``Chip Phy-ID``, ``Chip Device``, ``Chip``, and ``NPU Chip Name`` table layouts.
    """
    raw_entries, chip_header_has_phy_id = _parse_npu_smi_entries(stdout)
    return _expand_npu_smi_devices(raw_entries, chip_header_has_phy_id)


def _parse_npu_smi_phy_devices(stdout: str, *, driver_version: str | None) -> list[dict]:
    raw_entries, chip_header_has_phy_id = _parse_npu_smi_entries(stdout)
    present = [
        entry for entry in raw_entries if entry["health"].casefold() in _NPU_HEALTH_VALUES
    ]
    if not present:
        return []
    try:
        expanded = _expand_npu_smi_devices(present, chip_header_has_phy_id)
    except ValueError:
        return []
    return [
        {
            "id": item["id"],
            "phy_id": item["id"],
            "npu_id": item["npu_id"],
            "chip_id": item["chip_id"],
            "name": item["name"],
            "model": item["name"],
            "health": item["health"],
            "driver_version": driver_version,
            "bus_id": item["bus_id"],
            "memory_total_mb": item["memory_total_mb"],
        }
        for item in expanded
    ]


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


def _topo_unobserved(reason: str) -> dict:
    return {"status": "unobserved", "reason": reason}


def _parse_topo_device_id(token: str) -> str | None:
    match = _TOPO_DEVICE_RE.match(token)
    return match.group(1) if match is not None else None


def _is_topo_legend_line(stripped: str) -> bool:
    return bool(
        _TOPO_LEGEND_HEADER_RE.match(stripped) or _TOPO_LEGEND_ITEM_RE.match(stripped)
    )


def _parse_npu_smi_topo(stdout: str, *, discovered_ids: Sequence[str]) -> dict:
    """Parse read-only ``npu-smi info -t topo`` output mapped one-to-one to discovered IDs."""
    discovered_list = list(discovered_ids)
    if not discovered_list:
        return _topo_unobserved("No discovered Ascend devices to map topology against")
    if any(not isinstance(item, str) or not item for item in discovered_list) or (
        len(set(discovered_list)) != len(discovered_list)
    ):
        return _topo_unobserved("Discovered Ascend device IDs are not uniquely mappable")
    discovered_set = set(discovered_list)

    if not isinstance(stdout, str) or not stdout.strip():
        return _topo_unobserved("Empty npu-smi info -t topo output")

    lines = stdout.splitlines()
    header_idx: int | None = None
    for idx, line in enumerate(lines):
        if line.strip():
            header_idx = idx
            break
    if header_idx is None:
        return _topo_unobserved("Empty npu-smi info -t topo output")

    header_tokens = lines[header_idx].split()
    has_cpu_affinity = False
    if (
        len(header_tokens) >= 3
        and header_tokens[-2].casefold() == "cpu"
        and header_tokens[-1].casefold() == "affinity"
    ):
        has_cpu_affinity = True
        header_tokens = header_tokens[:-2]

    if not header_tokens:
        return _topo_unobserved("Missing device columns in npu-smi topology header")

    col_ids: list[str] = []
    for token in header_tokens:
        dev_id = _parse_topo_device_id(token)
        if dev_id is None:
            return _topo_unobserved(f"Unrecognized npu-smi topology header token: {token}")
        col_ids.append(dev_id)

    if len(set(col_ids)) != len(col_ids):
        return _topo_unobserved("Duplicate device IDs in npu-smi topology header")

    unknown_cols = [dev_id for dev_id in col_ids if dev_id not in discovered_set]
    if unknown_cols:
        return _topo_unobserved(
            f"Topology header references undiscovered Ascend device IDs: {', '.join(unknown_cols)}"
        )
    missing_cols = [dev_id for dev_id in discovered_list if dev_id not in col_ids]
    if missing_cols:
        return _topo_unobserved(
            f"Topology header omits discovered Ascend device IDs: {', '.join(missing_cols)}"
        )

    expected_cols = len(col_ids)
    row_ids: list[str] = []
    matrix: dict[str, dict[str, str]] = {}
    saw_blank_after_rows = False

    for raw_line in lines[header_idx + 1 :]:
        stripped = raw_line.strip()
        if not stripped:
            if row_ids:
                saw_blank_after_rows = True
            continue
        if _is_topo_legend_line(stripped):
            break
        if saw_blank_after_rows:
            return _topo_unobserved("Unexpected trailing content after npu-smi topology matrix")

        tokens = stripped.split()
        row_id = _parse_topo_device_id(tokens[0])
        if row_id is None:
            return _topo_unobserved(f"Unrecognized npu-smi topology row label: {tokens[0]}")
        if row_id not in discovered_set:
            return _topo_unobserved(
                f"Topology row references undiscovered Ascend device ID: {row_id}"
            )
        if row_id in matrix:
            return _topo_unobserved(
                f"Duplicate device row in npu-smi topology matrix: NPU{row_id}"
            )

        values = tokens[1:]
        if has_cpu_affinity and len(values) == expected_cols + 1:
            if not _TOPO_CPU_AFFINITY_RE.match(values[-1]):
                return _topo_unobserved(
                    f"Malformed CPU affinity value in npu-smi topology row NPU{row_id}"
                )
            links = values[:expected_cols]
        elif len(values) == expected_cols:
            links = values
        else:
            return _topo_unobserved(
                f"Non-square row width in npu-smi topology matrix for NPU{row_id}"
            )

        if any(link not in _TOPO_LINK_VALUES for link in links):
            return _topo_unobserved(
                f"Unrecognized link token in npu-smi topology row NPU{row_id}"
            )

        row_ids.append(row_id)
        matrix[row_id] = dict(zip(col_ids, links))

    if not row_ids:
        return _topo_unobserved("No matrix rows found in npu-smi topology output")
    if row_ids != col_ids:
        return _topo_unobserved("Mismatched row and column headers in npu-smi topology matrix")

    for src_id in col_ids:
        if matrix[src_id][src_id] != "X":
            return _topo_unobserved(
                f"Invalid diagonal self-link in npu-smi topology matrix for NPU{src_id}"
            )
        for dst_id in col_ids:
            if src_id == dst_id:
                continue
            link = matrix[src_id][dst_id]
            if link == "X":
                return _topo_unobserved(
                    f"Unexpected self-link between distinct devices NPU{src_id} and NPU{dst_id}"
                )
            if link != matrix[dst_id][src_id]:
                return _topo_unobserved(
                    f"Asymmetric npu-smi topology link between NPU{src_id} and NPU{dst_id}"
                )

    return {
        "status": "observed",
        "devices": col_ids,
        "matrix": matrix,
    }


def _validate_link_tiers(link_tiers: Sequence[str]) -> frozenset[str]:
    if isinstance(link_tiers, (str, bytes, bytearray)) or not isinstance(link_tiers, Sequence):
        raise ValueError(
            "link_tiers must be a non-empty sequence of high-speed Ascend topology links"
        )
    tier_list = list(link_tiers)
    if not tier_list:
        raise ValueError(
            "link_tiers must be a non-empty sequence of high-speed Ascend topology links"
        )
    allowed: set[str] = set()
    for tier in tier_list:
        if type(tier) is not str:
            raise ValueError(f"link_tiers entries must be strings, got {type(tier).__name__}")
        if tier not in _HIGH_SPEED_TOPO_LINKS:
            raise ValueError(
                f"Unsupported or non-high-speed Ascend topology link tier: {tier!r}"
            )
        if tier in allowed:
            raise ValueError(f"Duplicate link tier in link_tiers: {tier!r}")
        allowed.add(tier)
    return frozenset(allowed)


def derive_topology_device_groups(
    topology_parsed: Mapping[str, object],
    *,
    device_ids: Sequence[str],
    link_tiers: Sequence[str] = ("HCCS", "SIO"),
) -> list[list[str]]:
    """Derive deterministic clique device groups from observed ``npu-smi info -t topo`` data."""
    allowed_links = _validate_link_tiers(link_tiers)

    if isinstance(device_ids, (str, bytes, bytearray)) or not isinstance(device_ids, Sequence):
        raise ValueError("device_ids must be a non-empty sequence of distinct non-empty strings")
    requested_ids = list(device_ids)
    if not requested_ids:
        raise ValueError("device_ids must be a non-empty sequence of distinct non-empty strings")
    seen_requested: set[str] = set()
    for dev_id in requested_ids:
        if type(dev_id) is not str or not dev_id.strip():
            raise ValueError("device_ids entries must be non-empty strings")
        if dev_id in seen_requested:
            raise ValueError(f"Duplicate device ID in device_ids: {dev_id!r}")
        seen_requested.add(dev_id)

    if not isinstance(topology_parsed, Mapping):
        raise ValueError("topology_parsed must be a mapping with observed Ascend topology")
    status = topology_parsed.get("status")
    if status != "observed":
        reason = topology_parsed.get("reason")
        detail = f": {reason}" if isinstance(reason, str) and reason.strip() else ""
        raise ValueError(f"Ascend topology is not observed (status={status!r}){detail}")

    observed_devices = topology_parsed.get("devices")
    if not isinstance(observed_devices, list) or not observed_devices:
        raise ValueError("Observed Ascend topology must include a non-empty 'devices' list")
    observed_set: set[str] = set()
    for dev_id in observed_devices:
        if type(dev_id) is not str or not dev_id.strip():
            raise ValueError("Observed Ascend topology 'devices' entries must be non-empty strings")
        if dev_id in observed_set:
            raise ValueError(f"Duplicate device ID in observed Ascend topology: {dev_id!r}")
        observed_set.add(dev_id)

    matrix = topology_parsed.get("matrix")
    if not isinstance(matrix, Mapping) or len(matrix) != len(observed_set):
        raise ValueError("Observed Ascend topology 'matrix' must be a square mapping over devices")
    for src_id in observed_devices:
        if src_id not in matrix:
            raise ValueError(f"Observed Ascend topology matrix is missing row for NPU{src_id}")
        row = matrix[src_id]
        if not isinstance(row, Mapping) or len(row) != len(observed_set):
            raise ValueError(
                f"Observed Ascend topology matrix row for NPU{src_id} must match observed devices"
            )
        for dst_id in observed_devices:
            if dst_id not in row:
                raise ValueError(
                    f"Observed Ascend topology matrix row NPU{src_id} "
                    f"is missing column NPU{dst_id}"
                )
            link = row[dst_id]
            if type(link) is not str or link not in _TOPO_LINK_VALUES:
                raise ValueError(
                    f"Invalid Ascend topology link token at ({src_id!r}, {dst_id!r}): {link!r}"
                )
            if src_id == dst_id and link != "X":
                raise ValueError(
                    f"Invalid diagonal self-link in Ascend topology matrix "
                    f"for NPU{src_id}: {link!r}"
                )
            if src_id != dst_id and link == "X":
                raise ValueError(
                    f"Unexpected self-link between distinct devices NPU{src_id} and NPU{dst_id}"
                )

    for idx, src_id in enumerate(observed_devices):
        for dst_id in observed_devices[idx + 1 :]:
            if matrix[src_id][dst_id] != matrix[dst_id][src_id]:
                raise ValueError(
                    f"Asymmetric Ascend topology link between NPU{src_id} and NPU{dst_id}"
                )

    missing = [dev_id for dev_id in requested_ids if dev_id not in observed_set]
    if missing:
        raise ValueError(
            f"Requested Ascend device IDs absent from observed topology: {', '.join(missing)}"
        )

    order = {dev_id: idx for idx, dev_id in enumerate(requested_ids)}
    visited: set[str] = set()
    groups: list[list[str]] = []

    for seed in requested_ids:
        if seed in visited:
            continue
        component: list[str] = []
        stack: list[str] = [seed]
        visited.add(seed)
        while stack:
            current = stack.pop()
            component.append(current)
            row = matrix[current]
            for neighbor in requested_ids:
                if neighbor in visited or neighbor == current:
                    continue
                if row[neighbor] in allowed_links:
                    visited.add(neighbor)
                    stack.append(neighbor)

        component.sort(key=order.__getitem__)
        for idx, src_id in enumerate(component):
            for dst_id in component[idx + 1 :]:
                link = matrix[src_id][dst_id]
                if link not in allowed_links:
                    raise ValueError(
                        f"Non-clique Ascend topology component {component}: "
                        f"NPU{src_id} and NPU{dst_id} have link {link!r}, "
                        f"not in {sorted(allowed_links)}"
                    )
        groups.append(component)

    return groups


def _project_phy_topology(
    topology_parsed: dict,
    phy_devices: list[dict],
    *,
    topo_stdout: str = "",
) -> dict | None:
    if not phy_devices:
        return None
    by_npu: dict[str, list[dict]] = {}
    for item in phy_devices:
        by_npu.setdefault(item["npu_id"], []).append(item)
    for chips in by_npu.values():
        chips.sort(key=lambda item: (int(item["chip_id"]), int(item["phy_id"])))

    if topology_parsed.get("status") == "observed":
        pkg_ids = topology_parsed["devices"]
        if set(by_npu) != set(pkg_ids):
            return None
        if any(len(chips) not in (1, 2) for chips in by_npu.values()):
            return None
        if any(len({chip["chip_id"] for chip in chips}) != len(chips) for chips in by_npu.values()):
            return None

        ordered = [chip for npu_id in pkg_ids for chip in by_npu[npu_id]]
        phy_ids = [chip["phy_id"] for chip in ordered]
        pkg_matrix = topology_parsed["matrix"]
        matrix: dict[str, dict[str, str]] = {}
        for src in ordered:
            src_phy = src["phy_id"]
            src_npu = src["npu_id"]
            row: dict[str, str] = {}
            for dst in ordered:
                dst_phy = dst["phy_id"]
                dst_npu = dst["npu_id"]
                if src_phy == dst_phy:
                    row[dst_phy] = "X"
                elif src_npu == dst_npu:
                    row[dst_phy] = "SIO"
                else:
                    row[dst_phy] = pkg_matrix[src_npu][dst_npu]
            matrix[src_phy] = row

        if any(len(chips) == 2 for chips in by_npu.values()):
            return {
                "status": "observed",
                "projection": "package_to_phy",
                "source": "projected_intra_package",
                "intra_package_link": "SIO",
                "devices": phy_ids,
                "matrix": matrix,
            }
        return {
            "status": "observed",
            "projection": "identity" if phy_ids == pkg_ids else "package_to_phy",
            "source": "native_npu_topo",
            "devices": phy_ids,
            "matrix": matrix,
        }

    if topo_stdout and len(phy_devices) != len(by_npu):
        native = _parse_npu_smi_topo(
            topo_stdout,
            discovered_ids=[item["phy_id"] for item in phy_devices],
        )
        if native.get("status") == "observed":
            return {
                "status": "observed",
                "projection": "native",
                "source": "native_phy_topo",
                "devices": native["devices"],
                "matrix": native["matrix"],
            }
    return None


def _qualify_phy_selection(
    device: dict,
    phy_devices: list[dict],
    *,
    device_ids: Sequence[str],
    device_model: str | None,
) -> None:
    from . import _normalized_model

    reported = {item["phy_id"] for item in phy_devices}
    missing = [item for item in device_ids if item not in reported]
    if missing:
        device["status"] = "tool_available"
        device["selection_verified"] = False
        device["reason"] = f"Requested device IDs absent from npu-smi output: {', '.join(missing)}"
        return
    selected = [item for item in phy_devices if not device_ids or item["phy_id"] in device_ids]
    requested_model = _normalized_model(device_model or "")
    if device_model and not requested_model:
        device["status"] = "device_model_mismatch"
        device["selection_verified"] = False
        device["reason"] = "Requested device model has no comparable token"
    elif requested_model and any(
        requested_model not in _normalized_model(item["model"]) for item in selected
    ):
        device["status"] = "device_model_mismatch"
        device["selection_verified"] = False
        device["reason"] = (
            f"Requested device model absent from the selected npu-smi records: {device_model}"
        )
    else:
        device["status"] = "available"
        device["selection_verified"] = True
        device.pop("reason", None)


def _parse_firmware_version_output(
    stdout: str, *, allow_bare_version: bool
) -> tuple[str | None, bool]:
    if not isinstance(stdout, str) or not stdout.strip():
        return None, False
    pattern = _UPGRADE_FIRMWARE_VERSION_RE if allow_bare_version else _BOARD_FIRMWARE_VERSION_RE
    versions: set[str] = set()
    saw_missing = False
    for line in stdout.splitlines():
        match = pattern.match(line)
        if match is None:
            continue
        value = match.group(1).strip()
        if (
            not value
            or any(ch.isspace() for ch in value)
            or value.casefold() in _MISSING_VERSION_VALUES
        ):
            saw_missing = True
            continue
        versions.add(value)
    if len(versions) > 1 or (versions and saw_missing):
        return None, True
    if len(versions) == 1:
        return next(iter(versions)), False
    return None, False


def _selected_npu_packages(device: dict, device_ids: Sequence[str]) -> list[str]:
    phy_devices = device.get("phy_devices")
    if not isinstance(phy_devices, list) or not phy_devices:
        return []
    by_phy = {item["phy_id"]: item["npu_id"] for item in phy_devices}
    if device_ids:
        if any(dev_id not in by_phy for dev_id in device_ids):
            return []
        raw_npus = [by_phy[dev_id] for dev_id in device_ids]
    else:
        raw_npus = [item["npu_id"] for item in phy_devices]
    return list(dict.fromkeys(raw_npus))


def _probe_package_firmware_version(npu_id: str, command) -> str | None:
    board = command(["npu-smi", "info", "-t", "board", "-i", npu_id])
    if board.get("returncode") == 0:
        version, conflict = _parse_firmware_version_output(
            board.get("stdout", ""), allow_bare_version=False
        )
        if conflict:
            return None
        if version is not None:
            return version
    upgrade = command(["npu-smi", "upgrade", "-b", "firmware", "-i", npu_id])
    if upgrade.get("returncode") == 0:
        version, conflict = _parse_firmware_version_output(
            upgrade.get("stdout", ""), allow_bare_version=True
        )
        if not conflict:
            return version
    return None


def probe_firmware_version(
    device: dict, *, device_ids: Sequence[str] = (), command
) -> str | None:
    npu_ids = _selected_npu_packages(device, device_ids)
    if not npu_ids:
        return None
    versions: set[str] = set()
    for npu_id in npu_ids:
        version = _probe_package_firmware_version(npu_id, command)
        if version is None:
            return None
        versions.add(version)
        if len(versions) > 1:
            return None
    return next(iter(versions)) if len(versions) == 1 else None


def inspect_devices(*, command, device_ids=(), device_model=None, **kwargs):
    from . import parsed_tool_facts

    probe = command(["npu-smi", "info"])
    device = parsed_tool_facts(
        probe,
        device_ids=device_ids,
        device_model=device_model,
        tokens="npu-smi",
        records=_npu_smi_records,
    )
    if probe.get("returncode") != 0:
        return device

    stdout = probe.get("stdout", "")
    device["driver_version"] = _parse_npu_smi_driver_version(stdout)
    phy_devices = _parse_npu_smi_phy_devices(stdout, driver_version=device["driver_version"])
    device["phy_devices"] = phy_devices
    if phy_devices:
        _qualify_phy_selection(
            device, phy_devices, device_ids=device_ids, device_model=device_model
        )

    topo_probe = command(["npu-smi", "info", "-t", "topo"])
    device["topology"] = topo_probe
    if topo_probe.get("returncode") == 0:
        discovered_ids = [item["id"] for item in device.get("devices", [])]
        topo_stdout = topo_probe.get("stdout", "")
        device["topology_parsed"] = _parse_npu_smi_topo(
            topo_stdout,
            discovered_ids=discovered_ids,
        )
        device["phy_topology_parsed"] = _project_phy_topology(
            device["topology_parsed"],
            phy_devices,
            topo_stdout=topo_stdout,
        )
    else:
        device["topology_parsed"] = _topo_unobserved(
            "npu-smi info -t topo command unavailable or failed"
        )
        device["phy_topology_parsed"] = None
    return device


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


def _validate_canonical_device_id(value: object) -> str:
    if type(value) is not str or _CANONICAL_DEVICE_ID_RE.fullmatch(value) is None:
        raise ValueError(
            f"Ascend physical device ID must be a canonical non-negative integer string, "
            f"got {value!r}"
        )
    return value


def _validate_canonical_device_ids(device_ids: object) -> list[str]:
    if isinstance(device_ids, (str, bytes, bytearray)) or not isinstance(device_ids, Sequence):
        raise ValueError(
            "Ascend device_ids must be a non-empty sequence of canonical physical device IDs"
        )
    canonical_ids: list[str] = []
    seen: set[str] = set()
    for item in device_ids:
        dev_id = _validate_canonical_device_id(item)
        if dev_id in seen:
            raise ValueError(f"Duplicate Ascend physical device ID: {dev_id!r}")
        seen.add(dev_id)
        canonical_ids.append(dev_id)
    if not canonical_ids:
        raise ValueError(
            "Ascend device_ids must be a non-empty sequence of canonical physical device IDs"
        )
    return canonical_ids


def _validate_normalized_absolute_path(value: object, *, label: str) -> str:
    if (
        type(value) is not str
        or not value
        or "\x00" in value
        or not posixpath.isabs(value)
        or value == "/"
        or value.startswith("//")
        or posixpath.normpath(value) != value
    ):
        raise ValueError(f"Ascend confinement {label} requires normalized absolute path: {value!r}")
    return value


def _normalize_dev_root(dev_root: object) -> str:
    raw = os.fspath(dev_root) if isinstance(dev_root, os.PathLike) else dev_root
    return _validate_normalized_absolute_path(raw, label="dev_root")


def _resolve_path(path: str) -> str:
    try:
        return str(Path(path).resolve(strict=False))
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"Unresolvable Ascend confinement path {path!r}: {exc}") from exc


def _is_same_or_under(path: str, root: str) -> bool:
    if root == "/":
        return path.startswith("/")
    return path == root or path.startswith(root + "/")


def _is_strictly_under(path: str, root: str) -> bool:
    if root == "/":
        return path != "/" and path.startswith("/")
    return path.startswith(root + "/")


def _has_davinci_node_leak(path: str, *, roots: Sequence[str]) -> bool:
    if posixpath.basename(path).casefold().startswith("davinci"):
        return True
    for root in roots:
        if _is_strictly_under(path, root):
            rel = path[len(root) + 1 :]
            if any(part.casefold().startswith("davinci") for part in rel.split("/") if part):
                return True
    return False


def _validate_runtime_paths(
    runtime_paths: object,
    *,
    norm_dev_root: str,
    resolved_dev_root: str,
    resolved_system_dev: str,
    allow_pathlike: bool = False,
) -> list[str]:
    if isinstance(runtime_paths, (str, bytes, bytearray)) or not isinstance(
        runtime_paths, Sequence
    ):
        raise ValueError("Ascend confinement runtime_paths must be a sequence of absolute paths")

    broad_roots = set(_BROAD_RUNTIME_ROOTS)
    for root in _BROAD_RUNTIME_ROOTS:
        broad_roots.add(_resolve_path(root))
    forbidden_dev_roots = ("/dev", resolved_system_dev, norm_dev_root, resolved_dev_root)

    normalized: list[str] = []
    seen: set[str] = set()
    for entry in runtime_paths:
        raw = os.fspath(entry) if allow_pathlike and isinstance(entry, os.PathLike) else entry
        path = _validate_normalized_absolute_path(raw, label="runtime_paths")
        if path in seen:
            raise ValueError(f"Duplicate path in Ascend confinement runtime_paths: {path!r}")
        seen.add(path)

        if path in _BROAD_RUNTIME_ROOTS:
            raise ValueError(
                f"Ascend confinement runtime_paths must not mount broad root: {path!r}"
            )
        for dev_root_candidate in ("/dev", norm_dev_root):
            if _is_same_or_under(path, dev_root_candidate):
                raise ValueError(
                    f"Ascend confinement runtime_paths must not expose device tree path: {path!r}"
                )
            if _is_strictly_under(dev_root_candidate, path):
                raise ValueError(
                    f"Ascend confinement runtime_paths must not enclose device root "
                    f"{dev_root_candidate!r}: {path!r}"
                )

        resolved = _resolve_path(path)
        if resolved in broad_roots:
            raise ValueError(
                f"Ascend confinement runtime_paths entry {path!r} resolves to forbidden broad "
                f"root {resolved!r}"
            )
        for dev_root_candidate in forbidden_dev_roots:
            if _is_same_or_under(resolved, dev_root_candidate):
                raise ValueError(
                    f"Ascend confinement runtime_paths entry {path!r} resolves under device tree "
                    f"{resolved!r}"
                )
            if _is_strictly_under(dev_root_candidate, resolved):
                raise ValueError(
                    f"Ascend confinement runtime_paths entry {path!r} resolves to an ancestor of "
                    f"device root {dev_root_candidate!r}: {resolved!r}"
                )

        normalized.append(path)
    return normalized


def build_confinement_view(
    device_ids: Sequence[str],
    *,
    runtime_paths: Sequence[str | os.PathLike[str]] | None = None,
    dev_root: str | os.PathLike[str] = "/dev",
) -> dict[str, object]:
    """Build an Ascend physical confinement view matching ``round-plan.json`` fields."""
    canonical_ids = _validate_canonical_device_ids(device_ids)
    norm_dev_root = _normalize_dev_root(dev_root)
    resolved_dev_root = _resolve_path(norm_dev_root)
    resolved_system_dev = _resolve_path("/dev")
    raw_runtime = _DEFAULT_ASCEND_RUNTIME_PATHS if runtime_paths is None else runtime_paths
    normalized_runtime = _validate_runtime_paths(
        raw_runtime,
        norm_dev_root=norm_dev_root,
        resolved_dev_root=resolved_dev_root,
        resolved_system_dev=resolved_system_dev,
        allow_pathlike=True,
    )
    view: dict[str, object] = {
        "device_paths": {
            dev_id: [f"{norm_dev_root}/davinci{dev_id}"] for dev_id in canonical_ids
        },
        "shared_device_paths": [
            f"{norm_dev_root}/{node}" for node in _MANDATORY_SHARED_CONTROL_NODES
        ],
        "runtime_paths": normalized_runtime,
    }
    validate_confinement_plan(view, device_ids=canonical_ids, dev_root=norm_dev_root)
    return view


def validate_confinement_plan(
    plan: Mapping[str, object],
    *,
    device_ids: Sequence[str] | None = None,
    dev_root: str | os.PathLike[str] = "/dev",
) -> None:
    """Validate Ascend physical confinement fields before lease admission or plan freezing."""
    if not isinstance(plan, Mapping):
        raise ValueError("Ascend confinement plan must be a mapping")

    norm_dev_root = _normalize_dev_root(dev_root)
    resolved_dev_root = _resolve_path(norm_dev_root)
    resolved_system_dev = _resolve_path("/dev")

    if device_ids is None:
        canonical_ids = _validate_canonical_device_ids(plan.get("device_ids"))
    else:
        canonical_ids = _validate_canonical_device_ids(device_ids)
        if "device_ids" in plan:
            plan_ids = _validate_canonical_device_ids(plan["device_ids"])
            if set(plan_ids) != set(canonical_ids):
                raise ValueError(
                    "Ascend confinement plan device_ids conflict with explicit device_ids"
                )
    expected_id_set = set(canonical_ids)

    raw_device_paths = plan.get("device_paths")
    if not isinstance(raw_device_paths, Mapping):
        raise ValueError("Ascend confinement device_paths must map each device ID to its node")

    for raw_key in raw_device_paths:
        dev_key = _validate_canonical_device_id(raw_key)
        if dev_key not in expected_id_set:
            raise ValueError(
                f"Ascend confinement device_paths contains unknown device ID: {dev_key!r}"
            )
    missing_device_ids = [dev_id for dev_id in canonical_ids if dev_id not in raw_device_paths]
    if missing_device_ids:
        raise ValueError(
            f"Ascend confinement device_paths missing device IDs: {', '.join(missing_device_ids)}"
        )

    for dev_id in canonical_ids:
        raw_nodes = raw_device_paths[dev_id]
        if isinstance(raw_nodes, (str, bytes, bytearray)) or not isinstance(raw_nodes, Sequence):
            raise ValueError(
                f"Ascend confinement device_paths[{dev_id!r}] must be a sequence containing only "
                f"its davinci node"
            )
        expected_node = f"{norm_dev_root}/davinci{dev_id}"
        resolved_expected = f"{resolved_dev_root}/davinci{dev_id}"
        seen_nodes: set[str] = set()
        for raw_node in raw_nodes:
            node = _validate_normalized_absolute_path(raw_node, label=f"device_paths[{dev_id!r}]")
            if node in seen_nodes:
                raise ValueError(
                    f"Duplicate path in Ascend confinement device_paths[{dev_id!r}]: {node!r}"
                )
            seen_nodes.add(node)
            if node != expected_node:
                raise ValueError(
                    f"Ascend confinement device_paths[{dev_id!r}] must contain only "
                    f"{expected_node!r}, got {node!r}"
                )
            if os.path.islink(node):
                raise ValueError(
                    f"Ascend confinement device_paths[{dev_id!r}] must not be a symlink: {node!r}"
                )
            resolved_node = _resolve_path(node)
            if resolved_node != resolved_expected:
                raise ValueError(
                    f"Ascend confinement device_paths[{dev_id!r}] resolves to unexpected target "
                    f"{resolved_node!r}"
                )
        if len(seen_nodes) != 1:
            raise ValueError(
                f"Ascend confinement device_paths[{dev_id!r}] must map strictly to "
                f"{expected_node!r}"
            )

    raw_shared = plan.get("shared_device_paths")
    if isinstance(raw_shared, (str, bytes, bytearray)) or not isinstance(raw_shared, Sequence):
        raise ValueError(
            "Ascend confinement shared_device_paths must be a sequence of control device nodes"
        )

    expected_manager = f"{norm_dev_root}/davinci_manager"
    resolved_manager = f"{resolved_dev_root}/davinci_manager"
    davinci_check_roots = ("/dev", resolved_system_dev, norm_dev_root, resolved_dev_root)
    seen_shared: set[str] = set()

    for raw_node in raw_shared:
        node = _validate_normalized_absolute_path(raw_node, label="shared_device_paths")
        if node in seen_shared:
            raise ValueError(
                f"Duplicate path in Ascend confinement shared_device_paths: {node!r}"
            )
        seen_shared.add(node)

        is_declared_manager = node == expected_manager
        if not is_declared_manager and _has_davinci_node_leak(node, roots=davinci_check_roots):
            raise ValueError(
                f"Ascend confinement shared_device_paths must not expose davinci device node: "
                f"{node!r}"
            )

        resolved_node = _resolve_path(node)
        is_valid_manager = is_declared_manager and resolved_node == resolved_manager
        if not is_valid_manager and _has_davinci_node_leak(
            resolved_node, roots=davinci_check_roots
        ):
            raise ValueError(
                f"Ascend confinement shared_device_paths entry {node!r} resolves to davinci "
                f"device node {resolved_node!r}"
            )

        if os.path.islink(node):
            raise ValueError(
                f"Ascend confinement shared_device_paths must not contain symlink: {node!r}"
            )
        if not _is_strictly_under(node, norm_dev_root) or not _is_strictly_under(
            resolved_node, resolved_dev_root
        ):
            raise ValueError(
                f"Ascend confinement shared_device_paths entry {node!r} must stay under "
                f"{norm_dev_root!r}"
            )

    mandatory_controls = tuple(
        f"{norm_dev_root}/{name}" for name in _MANDATORY_SHARED_CONTROL_NODES
    )
    missing_controls = [node for node in mandatory_controls if node not in seen_shared]
    if missing_controls:
        raise ValueError(
            f"Ascend confinement shared_device_paths missing mandatory control nodes: "
            f"{', '.join(missing_controls)}"
        )

    if "runtime_paths" in plan:
        _validate_runtime_paths(
            plan["runtime_paths"],
            norm_dev_root=norm_dev_root,
            resolved_dev_root=resolved_dev_root,
            resolved_system_dev=resolved_system_dev,
            allow_pathlike=False,
        )
