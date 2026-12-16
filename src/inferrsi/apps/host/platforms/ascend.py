"""Huawei Ascend NPU discovery and reservation checks, parameterized by campaign hardware."""

import os
import re
import subprocess
from collections.abc import Mapping, Sequence

# Driver-present health states from `npu-smi info` (excludes `UNKNOWN`, which
# indicates an absent or unstarted device and must not satisfy device selection).
_NPU_HEALTH_VALUES = frozenset({"ok", "warning", "alarm", "critical", "general"})
_ALL_NPU_HEALTH_VALUES = _NPU_HEALTH_VALUES | frozenset({"unknown"})
# Exclusive parallel-round reservation accepts OK only (rejects WARNING and fault states).
_HEALTHY_STATES = frozenset({"ok"})
_IGNORED_NPU_NAMES = frozenset({"na", "n/a"})
_BUS_ID_RE = re.compile(r"^(?:[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F]|NA|-)$")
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

    topo_probe = command(["npu-smi", "info", "-t", "topo"])
    device["topology"] = topo_probe
    if topo_probe.get("returncode") == 0:
        discovered_ids = [item["id"] for item in device.get("devices", [])]
        device["topology_parsed"] = _parse_npu_smi_topo(
            topo_probe.get("stdout", ""),
            discovered_ids=discovered_ids,
        )
    else:
        device["topology_parsed"] = _topo_unobserved(
            "npu-smi info -t topo command unavailable or failed"
        )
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
