"""CPU guard for reviewed SearchSpace coverage and the equalization backfill."""

import json
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import pytest

from inferrsi.knowledge.atomic._skill_owners import _candidate, discover
from inferrsi.knowledge.atomic.searchspace_index import (
    HEADING,
    StaleSearchspaceIndex,
    cells,
    load_searchspace_index,
)
from inferrsi.knowledge.atomic.searchspace_index import (
    INDEX as SEARCHSPACE_INDEX,
)
from tools.knowledge import build_skill_coverage as coverage
from tools.knowledge.build_skill_coverage import render_coordinate_index

PROJECT = Path(__file__).resolve().parents[2]
LIBRARY = PROJECT / coverage.LIBRARY
LEDGER = Path(__file__).with_name("searchspace_coverage_reviewed.json")

EQUALIZATION_SKILLS = (
    "ep-alltoall-dispatch-combine",
    "pd-disaggregated-kv-transfer",
    "nvme-filesystem-io-tuning",
    "nccl-collective-transport",
    "kv-offload-storage-tiers",
    "linux-memory-allocator-tuning",
    "pcie-iommu-hardware-topology",
    "linux-host-system-profiling",
    "linux-scheduler-irq-dvfs-tuning",
    "rdma-roce-ib-fabric-tuning",
    "cuda-cudagraph-pool-lifecycle",
    "cuda-kernel-system-profiling",
    "gpudirect-storage-cufile",
    "cuda-vmm-pluggable-allocator",
    "ucx-transport-tuning",
    "distributed-fs-3fs",
    "cuda-green-contexts-mps-mig",
    "nvme-of-spdk-storage-tuning",
    "cuda-uvm-hmm-cxl-memory",
    "linux-tcp-container-network-tuning",
)


def _snapshot(root):
    index = load_searchspace_index(root)
    return {
        name: {
            "state": entry.state,
            "coordinates": [list(pair) for pair in sorted(entry.coordinates)],
        }
        for name, entry in index._entries.items()
    }


def _cell_providers(snapshot):
    cells = defaultdict(list)
    for name, entry in snapshot.items():
        if entry["state"] != "covered":
            continue
        for layer, stage in entry["coordinates"]:
            cells[(layer, stage)].append(name)
    return {cell: sorted(names) for cell, names in cells.items()}


def _guard_errors(reviewed, current, *, dead=(), allowed_unknown=()):
    """Compare canonical IDs, states and coordinate pairs against a reviewed ledger."""
    errors = []
    if dead:
        errors.append(f"unresolved matrix links: {len(dead)}")
    for name in sorted(set(reviewed) | set(current)):
        if name not in reviewed:
            errors.append(f"new skill outside reviewed ledger: {name}")
        if name not in current:
            errors.append(f"reviewed skill missing from projection: {name}")
            continue
        expected, actual = reviewed.get(name), current[name]
        if actual["state"] == "unknown" and name not in allowed_unknown:
            errors.append(f"unknown SearchSpace state: {name}")
        if expected is not None:
            if expected["state"] != actual["state"]:
                errors.append(f"state changed for {name}: {expected['state']} -> {actual['state']}")
            if expected["coordinates"] != actual["coordinates"]:
                errors.append(f"coordinates changed for {name}")
    before, after = _cell_providers(reviewed), _cell_providers(current)
    for cell in sorted(set(before) - set(after)):
        errors.append(f"lost layer-stage cell: {cell[0]} × {cell[1]}")
    return errors


def _matrix_candidate_errors(matrix, registered):
    """Numbered layer rows may not name a candidate absent from the registry."""
    errors, layer = [], None
    for line in Path(matrix).read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            match = HEADING.match(line.rstrip())
            layer = match.group(1) if match else None
            continue
        if not layer or not line.lstrip().startswith("|"):
            continue
        parts = cells(line)
        if not parts or parts[0] == "Lifecycle step" or len(parts) < 3:
            continue
        if all(set(part) <= set("-: ") for part in parts):
            continue
        cell = parts[2]
        for token in re.findall(r"`([^`]+)`", cell):
            name = token.split("(")[0].strip()
            if name and " " not in name and name not in registered:
                errors.append(f"matrix names unregistered skill: {name}")
        prefix = f"../{coverage.LIBRARY.as_posix()}/"
        links = re.findall(r"\[([^\]]+)\]\(([^)]*/skill_library/[^)]*SKILL\.md)\)", cell)
        for _label, target in links:
            if not target.startswith(prefix):
                continue
            relative = target[len(prefix):].removesuffix("/SKILL.md")
            if not any(
                relative == info["path"] or relative.startswith(info["path"] + "/")
                for info in registered.values()
            ):
                errors.append(f"matrix links unregistered skill: {relative}")
    return errors


def test_project_matches_reviewed_searchspace_coverage():
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    assert ledger["schema_version"] == 1
    current = _snapshot(PROJECT)
    rows, _, _, dead, _ = coverage.collect(PROJECT)
    registry = json.loads((LIBRARY / "skill-index.json").read_text(encoding="utf-8"))["skills"]
    assert len(rows) == len(discover(LIBRARY).entries)
    assert _guard_errors(ledger["skills"], current, dead=dead) == []
    assert _matrix_candidate_errors(PROJECT / coverage.SEARCHSPACE, registry) == []
    assert not [name for name, entry in current.items() if entry["state"] == "unknown"]
    for name in EQUALIZATION_SKILLS:
        assert current[name]["state"] == "covered", name


def test_guard_rejects_a_matrix_row_naming_an_unregistered_skill(tmp_path):
    matrix = tmp_path / "searchspace-matrix.md"
    matrix.write_text(
        "## 1 · Graphics Card / Accelerator\n"
        "| Lifecycle step | What it covers | Candidate Skills | Cases | Evidence | Maturity |\n"
        "|---|---|---|---|---|---|\n"
        "| **Configure** | synthetic | `ghost-skill` | — | — | — |\n",
        encoding="utf-8",
    )
    registry = {"known-skill": {"path": "systems/platforms/host/known-skill", "backend": "common"}}
    assert _matrix_candidate_errors(matrix, registry) == [
        "matrix names unregistered skill: ghost-skill",
    ]


def test_reviewed_registry_contains_the_20_equalization_candidates():
    owners = discover(LIBRARY)
    registry = json.loads((LIBRARY / "skill-index.json").read_text(encoding="utf-8"))["skills"]
    assert registry == owners.entries
    for name in EQUALIZATION_SKILLS:
        entry = registry[name]
        relative = Path(entry["path"])
        assert (LIBRARY / relative / "SKILL.md").is_file(), name
        assert _candidate(relative, owners.metadata[name]) == entry["backend"]
        tracked = subprocess.run(
            ["git", "-C", str(PROJECT), "cat-file", "-e",
             f"HEAD:{coverage.LIBRARY.as_posix()}/{entry['path']}/SKILL.md"],
            check=False, capture_output=True,
        )
        assert tracked.returncode == 0, f"{name} is absent from the pinned revision"


def test_guard_rejects_new_unmapped_skill_and_lost_coordinates():
    reviewed = {
        "existing": {"state": "covered", "coordinates": [["SSD", "Configure"]]},
    }
    new = dict(reviewed, unmapped={"state": "unknown", "coordinates": []})
    errors = _guard_errors(reviewed, new)
    assert "new skill outside reviewed ledger: unmapped" in errors
    assert "unknown SearchSpace state: unmapped" in errors

    lost = {"existing": {"state": "covered", "coordinates": []}}
    errors = _guard_errors(reviewed, lost)
    assert "coordinates changed for existing" in errors
    assert "lost layer-stage cell: SSD × Configure" in errors


def test_guard_accepts_a_reviewed_not_applicable_exception():
    reviewed = {
        "existing": {"state": "covered", "coordinates": [["SSD", "Configure"]]},
        "declared-na": {"state": "not-applicable", "coordinates": []},
    }
    assert _guard_errors(reviewed, reviewed) == []
    unknown = dict(reviewed)
    unknown["declared-na"] = {"state": "unknown", "coordinates": []}
    errors = _guard_errors(reviewed, unknown)
    assert "unknown SearchSpace state: declared-na" in errors
    assert "state changed for declared-na: not-applicable -> unknown" in errors


def test_guard_rejects_stale_generated_inputs(tmp_path):
    root = tmp_path / "checkout"
    (root / coverage.SEARCHSPACE).parent.mkdir(parents=True)
    shutil.copyfile(PROJECT / coverage.SEARCHSPACE, root / coverage.SEARCHSPACE)
    registry = json.loads((PROJECT / coverage.INDEX).read_text(encoding="utf-8"))
    name = "ascend-graph-mode"
    registry["skills"] = {name: registry["skills"][name]}
    (root / coverage.INDEX).parent.mkdir(parents=True, exist_ok=True)
    (root / coverage.INDEX).write_text(json.dumps(registry), encoding="utf-8")
    relative = registry["skills"][name]["path"]
    (root / coverage.LIBRARY / relative).mkdir(parents=True)
    shutil.copyfile(PROJECT / coverage.LIBRARY / relative / "SKILL.md",
                    root / coverage.LIBRARY / relative / "SKILL.md")
    (root / SEARCHSPACE_INDEX).write_text(
        render_coordinate_index(root), encoding="utf-8", newline="\n",
    )
    matrix = root / coverage.SEARCHSPACE
    matrix.write_bytes(matrix.read_bytes() + b"\n")
    with pytest.raises(StaleSearchspaceIndex):
        _snapshot(root)
