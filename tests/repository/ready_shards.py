"""Opt-in Ready partitioning and independent verification of finished pytest node IDs."""

import json
import os
import sys
from bisect import bisect_right
from collections import Counter
from pathlib import Path

import pytest

SHARDS = tuple("abcdefgh")
# Inclusive starts of groups b-h, weighted by historical JUnit module times.
# These are lexical boundaries, so new files need no registration or timing data.
BOUNDARIES = (
    "tests/apps/test_indexer_evolution_workflow.py",
    "tests/apps/test_project_service_reuse.py",
    "tests/apps/test_staged_evaluation.py",
    "tests/benchmark/test_qwen4_pd_decode_benchmark.py",
    "tests/harness/test_box_resident_supervisor.py",
    "tests/harness/test_profile_delivery.py",
    "tests/knowledge/test_compare_find_layouts.py",
)
ANCHOR = (
    "tests/repository/test_architecture_anchors.py"
    "::test_architecture_anchors_resolve_to_existing_sources_and_checks"
)


def shard_for(nodeid):
    path = nodeid.partition("::")[0]
    return SHARDS[bisect_right(BOUNDARIES, path)]


def pytest_addoption(parser):
    parser.addoption("--ready-shard", choices=SHARDS, required=True)


def pytest_configure(config):
    if not os.environ.get("RUNNER_TEMP"):
        raise pytest.UsageError("--ready-shard requires RUNNER_TEMP for the execution report")
    config.pluginmanager.register(Partition(config.getoption("ready_shard")))


class Partition:
    def __init__(self, shard):
        self.shard = shard
        self.finished = []

    def pytest_ignore_collect(self, collection_path, config):
        # Avoid importing other groups' test modules on every xdist worker.
        # Leave directories, conftests and unfamiliar paths to pytest.
        if (
            collection_path.match("test_*.py")
            and collection_path.is_relative_to(config.rootpath)
            and collection_path.is_file()
        ):
            path = collection_path.relative_to(config.rootpath).as_posix()
            if shard_for(path) != self.shard:
                return True
        return None

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config, items):
        selected, excluded = [], []
        for item in items:
            (selected if shard_for(item.nodeid) == self.shard else excluded).append(item)
        config.hook.pytest_deselected(items=excluded)
        items[:] = selected

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item, call):
        # pytest 7.4 permits older pluggy. Match only the exact ripgrep skip reason,
        # whether raised by a setup marker or by the test itself.
        outcome = yield
        report = outcome.get_result()
        if (report.skipped and call.excinfo is not None
                and isinstance(call.excinfo.value, pytest.skip.Exception)
                and str(call.excinfo.value) == "requires ripgrep"):
            report.outcome = "failed"
            report.longrepr = f"{item.nodeid} requires ripgrep on shard {self.shard}"

    def pytest_runtest_logreport(self, report):
        # One teardown per item, including skips and xfails. Subtests share the parent.
        if report.when == "teardown":
            self.finished.append(report.nodeid)

    def pytest_sessionfinish(self, session, exitstatus):
        # Only the xdist controller sees the reports from every worker.
        if exitstatus or hasattr(session.config, "workerinput"):
            return
        path = Path(os.environ["RUNNER_TEMP"]) / "pytest-nodes.json"
        path.write_text(json.dumps(self.finished), encoding="utf-8")


def verify(directory, python, expected):
    """Compare the shard reports to a fresh, unsharded collection on this interpreter."""
    counts = Counter(expected)
    if not counts or any(n != 1 for n in counts.values()):
        raise ValueError("Empty or duplicate reference collection")
    for shard in SHARDS:
        folder = directory / f"ready-pytest-{python}-parallel-{shard}"
        actual = json.loads((folder / "pytest-nodes.json").read_text(encoding="utf-8"))
        if not isinstance(actual, list) or not actual:
            raise ValueError(f"Missing or empty test list for {shard}")
        wanted = Counter(node for node in counts if shard_for(node) == shard)
        observed = Counter(actual)
        if observed != wanted:
            missing = sum((wanted - observed).values())
            extra = sum((observed - wanted).values())
            raise ValueError(f"{shard}: {missing} missing, {extra} unexpected or repeated items")
        print(f"{shard}: {len(actual)} finished")
    print(f"Verified {len(counts)} parallel items exactly once on Python {python}")


class Reference:
    def pytest_collection_finish(self, session):
        self.nodes = [item.nodeid for item in session.items]


if __name__ == "__main__":
    reference = Reference()
    status = pytest.main(
        ["--collect-only", "--assert=plain", "-qq", "-m", "not serial", "--deselect", ANCHOR],
        plugins=[reference],
    )
    if status:
        raise SystemExit(status)
    verify(Path(sys.argv[1]), f"{sys.version_info.major}.{sys.version_info.minor}", reference.nodes)
