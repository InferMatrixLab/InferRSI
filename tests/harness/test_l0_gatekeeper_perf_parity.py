"""Parity, disk-cache, incremental graph, C++ lexer, and managed worker tests for L0 Gatekeeper."""

from __future__ import annotations

import errno
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import pytest

from inferrsi.harness.evaluator import _static_check as static_check
from inferrsi.harness.evaluator._act_base import l0_gatekeeper as gate
from inferrsi.harness.evaluator._act_base import l0_snapshot as snap
from inferrsi.harness.evaluator._act_base import l0_streams as streams
from inferrsi.harness.executor.candidates import identity, private_git_environment
from inferrsi.harness.manager import _static_round
from tests.fixtures import service_reuse
from tests.fixtures.service_reuse import begin, call

campaign = service_reuse.campaign

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="Gatekeeper tests require git")


def _clear_mem_caches() -> None:
    gate._TREE_SNAPSHOT_CACHE.clear()
    gate._BLOB_REFS_CACHE.clear()


def _pydeps_files(cache_dir: Path) -> list[Path]:
    return sorted(p for p in cache_dir.iterdir() if p.name.startswith("pydeps-v1-"))


def _baseline_pack_dirs(cache_dir: Path) -> list[Path]:
    return sorted(p for p in cache_dir.iterdir() if p.name.startswith("baseline-v1-"))


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args],
        env=private_git_environment(),
    ).decode("utf-8").strip()


def _init_git_repo(repo: Path, files: dict[str, str], message: str = "init") -> str:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "--quiet", str(repo)], check=True, capture_output=True)
    return _commit_files(repo, files, message=message)


def _commit_files(
    repo: Path, files: dict[str, str | None], message: str = "update",
) -> str:
    for rel, content in files.items():
        target = repo / rel
        if content is None:
            if target.exists():
                target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    subprocess.run(
        [
            "git", "-C", str(repo),
            "-c", "user.name=Fixture",
            "-c", "user.email=fixture@example.invalid",
            "-c", "commit.gpgsign=false",
            "commit", "-qm", message,
        ],
        env=private_git_environment(),
        check=True,
        capture_output=True,
    )
    return _git(repo, "rev-parse", "HEAD")


def _normalize_handoff(doc: dict) -> dict:
    cleaned = dict(doc)
    cleaned.pop("completed_at", None)
    cleaned.pop("deadline", None)
    return cleaned


def test_second_fresh_managed_worker_hits_persisted_l0_cache_with_identical_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "session"
    root.mkdir()
    (root / "plan.json").write_text("{}", encoding="utf-8")
    (root / "state.json").write_text("{}", encoding="utf-8")

    base = root / "frozen" / "baseline"
    base_files = {
        "utils/helpers.py": "def scale(x):\n    return x * 2\n",
        "models/layer.py": (
            "from utils.helpers import scale\n\ndef run(x):\n    return scale(x)\n"
        ),
        "scheduler/router.py": (
            "from models.layer import run\n\ndef dispatch(x):\n    return run(x)\n"
        ),
    }
    for rel, text in base_files.items():
        p = base / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    base_id = identity(base)
    cache_path = _static_round.private_static_cache_path(root)

    def make_attempt(round_num: int, attempt_id: str, helper_body: str) -> tuple[Path, Path, str]:
        attempt = root / "rounds" / f"round-0{round_num}" / f"attempt-{attempt_id}"
        cand = attempt / "candidate"
        for rel, text in base_files.items():
            p = cand / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(helper_body if rel == "utils/helpers.py" else text, encoding="utf-8")
        return attempt, cand, identity(cand)

    att1, cand1, cid1 = make_attempt(1, "a1", "def scale(x):\n    return x * 3\n")
    att2, cand2, cid2 = make_attempt(2, "a2", "def scale(x):\n    return x * 4\n")

    opts1 = {
        "mode": "l1", "single_file_name": "candidate.py",
        "workload_id": "wl-1", "attempt_id": "a1",
    }
    opts2 = {
        "mode": "l1", "single_file_name": "candidate.py",
        "workload_id": "wl-1", "attempt_id": "a2",
    }
    ver = static_check.rules_version()

    h1 = _static_round.scan_handoff(
        (base, cand1, base_id, cid1, ver),
        time.time() + 30.0,
        att1 / "static-cancellation.json",
        options=opts1,
    )
    assert h1 is not None and h1["raw_status"] == "PASS"
    assert len(_baseline_pack_dirs(cache_path)) == 1
    pydeps_r1 = _pydeps_files(cache_path)
    assert len(pydeps_r1) == 1
    pydeps_ino_r1 = pydeps_r1[0].stat().st_ino
    pack_ino_r1 = next(
        (_baseline_pack_dirs(cache_path)[0] / "repo" / "objects" / "pack").glob("*.pack")
    ).stat().st_ino

    h2 = _static_round.scan_handoff(
        (base, cand2, base_id, cid2, ver),
        time.time() + 30.0,
        att2 / "static-cancellation.json",
        options=opts2,
    )
    assert h2 is not None and h2["raw_status"] == "PASS"
    pydeps_r2 = _pydeps_files(cache_path)
    assert len(pydeps_r2) == 1 and pydeps_r2[0].stat().st_ino == pydeps_ino_r1
    pack_ino_r2 = next(
        (_baseline_pack_dirs(cache_path)[0] / "repo" / "objects" / "pack").glob("*.pack")
    ).stat().st_ino
    assert pack_ino_r2 == pack_ino_r1

    assert "R2_scheduler" in h2["route"]["matched_buckets"]
    assert "R3_model_graph" in h2["route"]["matched_buckets"]
    assert h2["route"]["escalated_by_reverse_dep"]

    _clear_mem_caches()
    ref1 = static_check.inspect_snapshot(
        base, cand1, base_id, cid1,
        repo=tmp_path / "ref_repo_1", handoff=True,
        attempt_id="a1", workload_id="wl-1", version=ver, deadline=999.0, cache_dir=None,
    )
    ref2 = static_check.inspect_snapshot(
        base, cand2, base_id, cid2,
        repo=tmp_path / "ref_repo_2", handoff=True,
        attempt_id="a2", workload_id="wl-1", version=ver, deadline=999.0, cache_dir=None,
    )
    assert _normalize_handoff(h1) == _normalize_handoff(ref1)
    assert _normalize_handoff(h2) == _normalize_handoff(ref2)

    _clear_mem_caches()
    hit_repo = tmp_path / "verify_disk_hit_repo"
    parsed_paths: list[str] = []
    real_py_refs = gate._python_refs

    def spy_py_refs(rel_path, content):
        parsed_paths.append(rel_path)
        return real_py_refs(rel_path, content)

    with monkeypatch.context() as patch:
        patch.setattr(gate, "_python_refs", spy_py_refs)
        warm_handoff = static_check.inspect_snapshot(
            base, cand2, base_id, cid2,
            repo=hit_repo, handoff=True,
            attempt_id="a2", workload_id="wl-1", version=ver, deadline=999.0, cache_dir=cache_path,
        )
    assert parsed_paths == ["utils/helpers.py"]
    assert _normalize_handoff(warm_handoff) == _normalize_handoff(ref2)


@pytest.mark.parametrize("level_args", [
    ["--candidate-static-check"],
    ["--candidate-pre-check", "l1"],
], ids=["l0", "l1"])
def test_managed_service_rounds_coexist_pack_and_pydeps_caches(
    campaign, level_args: list[str],
) -> None:
    repo, root = campaign["repo"], campaign["root"]
    (repo / "models").mkdir(exist_ok=True)
    source = repo / "models" / "layer.py"
    source.write_text(
        "CONFIG = {'version':'baseline','a':100,'b':100,'quality':1}\n", encoding="utf-8",
    )
    (repo / "engine.py").write_text("from models.layer import CONFIG\n", encoding="utf-8")
    for git_args in (
        ("add", "engine.py", "models/layer.py"),
        (
            "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
            "-c", "commit.gpgsign=false", "commit", "-qm", "Add classified model file",
        ),
    ):
        subprocess.run(["git", "-C", str(repo), *git_args], check=True, capture_output=True)
    campaign["start"] += ["--include", "models/layer.py", *level_args]
    begin(campaign)
    cache_path = _static_round.private_static_cache_path(root)
    arguments = ("--candidate", repo, "--hypothesis", "Verify Slice 1 and 2 cache coexistence")

    source.write_text("CONFIG = {'version':'r1','a':85,'b':85,'quality':1}\n", encoding="utf-8")
    r1 = call(campaign, "round", *arguments)
    assert r1["latest_observation"]["assessment"]["verdict"] == "PASS"
    assert len(_baseline_pack_dirs(cache_path)) == 1
    assert len(_pydeps_files(cache_path)) == 1
    pydeps_ino = _pydeps_files(cache_path)[0].stat().st_ino

    source.write_text("CONFIG = {'version':'r2','a':75,'b':75,'quality':1}\n", encoding="utf-8")
    r2 = call(campaign, "round", *arguments)
    assert r2["latest_observation"]["assessment"]["verdict"] == "PASS"
    assert len(_baseline_pack_dirs(cache_path)) == 1
    assert len(_pydeps_files(cache_path)) == 1
    assert _pydeps_files(cache_path)[0].stat().st_ino == pydeps_ino


@pytest.mark.parametrize(
    "fault",
    [
        "corrupt_json",
        "truncated_json",
        "wrong_version",
        "bool_version",
        "wrong_tool_digest",
        "wrong_tree_oid",
        "invalid_blob_oid",
        "bad_entry_shape",
    ],
)
def test_corrupt_pydeps_disk_cache_self_heals_with_identical_route(
    tmp_path: Path, fault: str,
) -> None:
    repo = tmp_path / "repo"
    base_sha = _init_git_repo(repo, {
        "utils/a.py": "def fn():\n    return 1\n",
        "models/b.py": "from utils.a import fn\n\ndef g():\n    return fn()\n",
    }, message="base")
    cand_sha = _commit_files(repo, {"utils/a.py": "def fn():\n    return 2\n"}, message="cand")
    cache = tmp_path / "cache"

    _clear_mem_caches()
    expected = gate.run_gatekeeper(repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha)
    _clear_mem_caches()
    first = gate.run_gatekeeper(
        repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=cache,
    )
    assert asdict(first) == asdict(expected)

    cache_file = _pydeps_files(cache)[0]
    original_doc = json.loads(cache_file.read_bytes())
    pinned_fd = os.open(cache_file, os.O_RDONLY) if os.name == "posix" else None
    ino_before = cache_file.stat().st_ino

    try:
        if fault == "corrupt_json":
            cache_file.write_text("{not json", encoding="utf-8")
        elif fault == "truncated_json":
            raw = cache_file.read_bytes()
            cache_file.write_bytes(raw[: len(raw) // 2])
        elif fault == "wrong_version":
            cache_file.write_text(
                json.dumps({**original_doc, "version": 999}), encoding="utf-8",
            )
        elif fault == "bool_version":
            cache_file.write_text(
                json.dumps({**original_doc, "version": True}), encoding="utf-8",
            )
        elif fault == "wrong_tool_digest":
            cache_file.write_text(
                json.dumps({**original_doc, "tool_digest": "0" * 64}), encoding="utf-8",
            )
        elif fault == "wrong_tree_oid":
            cache_file.write_text(
                json.dumps({**original_doc, "tree_oid": "f" * 40}), encoding="utf-8",
            )
        elif fault == "invalid_blob_oid":
            bad_entries = dict(original_doc["entries"])
            first_key = next(iter(bad_entries))
            bad_entries[first_key] = ["not-a-hex-oid", []]
            cache_file.write_text(
                json.dumps({**original_doc, "entries": bad_entries}), encoding="utf-8",
            )
        elif fault == "bad_entry_shape":
            cache_file.write_text(
                json.dumps({**original_doc, "entries": {"utils/a.py": ["a" * 40, [123]]}}),
                encoding="utf-8",
            )

        _clear_mem_caches()
        healed = gate.run_gatekeeper(
            repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=cache,
        )
        assert asdict(healed) == asdict(expected)
        assert healed.coverage_errors == []
        assert healed.gate_sha256 == expected.gate_sha256
        assert healed.verification_id == expected.verification_id
        rebuilt_file = _pydeps_files(cache)[0]
        assert json.loads(rebuilt_file.read_bytes()) == original_doc
        if pinned_fd is not None:
            assert rebuilt_file.stat().st_ino != ino_before
        assert not [p for p in cache.iterdir() if p.name.startswith(".pydeps-")]
    finally:
        if pinned_fd is not None:
            os.close(pinned_fd)


def test_pydeps_disk_cache_symlink_readonly_unsearchable_dir_and_exdev_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    base_sha = _init_git_repo(repo, {
        "utils/a.py": "def fn():\n    return 1\n",
        "scheduler/s.py": "from utils.a import fn\n\ndef run():\n    return fn()\n",
    }, message="base")
    cand_sha = _commit_files(repo, {"utils/a.py": "def fn():\n    return 2\n"}, message="cand")

    _clear_mem_caches()
    expected = asdict(
        gate.run_gatekeeper(repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha)
    )

    file_cache = tmp_path / "regular_file_cache"
    file_cache.write_text("not a dir", encoding="utf-8")
    _clear_mem_caches()
    assert asdict(
        gate.run_gatekeeper(
            repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=file_cache,
        )
    ) == expected

    real_dir = tmp_path / "real_target"
    _clear_mem_caches()
    gate.run_gatekeeper(
        repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=real_dir,
    )
    assert len(_pydeps_files(real_dir)) == 1
    sentinel = real_dir / "keep.txt"
    sentinel.write_text("untouched", encoding="utf-8")
    sym_dir = tmp_path / "sym_cache_dir"
    sym_dir.symlink_to(real_dir, target_is_directory=True)
    parsed_on_sym: list[str] = []
    real_py_refs = gate._python_refs

    def spy_py_refs(rel_path, content):
        parsed_on_sym.append(rel_path)
        return real_py_refs(rel_path, content)

    with monkeypatch.context() as patch:
        patch.setattr(gate, "_python_refs", spy_py_refs)
        _clear_mem_caches()
        assert asdict(
            gate.run_gatekeeper(
                repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=sym_dir,
            )
        ) == expected
    assert "scheduler/s.py" in parsed_on_sym
    assert sentinel.read_text(encoding="utf-8") == "untouched"

    sym_file_cache = tmp_path / "sym_file_cache"
    _clear_mem_caches()
    gate.run_gatekeeper(
        repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=sym_file_cache,
    )
    target_json = _pydeps_files(sym_file_cache)[0]
    target_json.unlink()
    outside = tmp_path / "outside.json"
    outside.write_text("KEEP_OUTSIDE", encoding="utf-8")
    target_json.symlink_to(outside)
    _clear_mem_caches()
    assert asdict(
        gate.run_gatekeeper(
            repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=sym_file_cache,
        )
    ) == expected
    assert target_json.is_symlink()
    assert outside.read_text(encoding="utf-8") == "KEEP_OUTSIDE"

    dir_at_target = tmp_path / "dir_at_target_cache"
    _clear_mem_caches()
    gate.run_gatekeeper(
        repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=dir_at_target,
    )
    target_name = _pydeps_files(dir_at_target)[0]
    target_name.unlink()
    target_name.mkdir()
    _clear_mem_caches()
    assert asdict(
        gate.run_gatekeeper(
            repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=dir_at_target,
        )
    ) == expected
    assert not [p for p in dir_at_target.iterdir() if p.name.startswith(".pydeps-")]

    exdev_cache = tmp_path / "exdev_cache"
    real_replace = os.replace

    def fail_replace(src, dst):
        if Path(src).name.startswith(".pydeps-"):
            raise OSError(errno.EXDEV, "Simulated cross-device replace")
        return real_replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_replace)
        _clear_mem_caches()
        assert asdict(
            gate.run_gatekeeper(
                repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=exdev_cache,
            )
        ) == expected
    assert not list(exdev_cache.iterdir())

    if os.name == "posix" and hasattr(os, "geteuid") and os.geteuid() != 0:
        for mode_label, mode in (("ro_555", 0o555), ("unsearchable_000", 0o000)):
            locked = tmp_path / f"locked_{mode_label}"
            locked.mkdir()
            locked.chmod(mode)
            try:
                _clear_mem_caches()
                report = gate.run_gatekeeper(
                    repo, base_sha, None, {}, 12, True,
                    candidate_ref=cand_sha, cache_dir=locked,
                )
                assert asdict(report) == expected
                assert report.coverage_errors == []
                assert report.status == "PASS"
            finally:
                locked.chmod(0o700)

    b_snap = tmp_path / "m_base"
    c_snap = tmp_path / "m_cand"
    (b_snap / "models").mkdir(parents=True)
    (c_snap / "models").mkdir(parents=True)
    (b_snap / "models" / "layer.py").write_text("X = 1\n", encoding="utf-8")
    (c_snap / "models" / "layer.py").write_text("X = 2\n", encoding="utf-8")
    b_id, c_id = identity(b_snap), identity(c_snap)
    for bad_label, bad_cache in (("file", file_cache), ("symlink", sym_dir)):
        verdict = static_check.inspect_snapshot(
            b_snap, c_snap, b_id, c_id,
            repo=tmp_path / f"m_repo_{bad_label}", cache_dir=bad_cache,
        )
        assert verdict["status"] == "clear"
        assert verdict["coverage_gaps"] == 0


def test_unparseable_python_none_persists_faithfully_to_dependency_parse_errors(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "unparseable_repo"
    base_sha = _init_git_repo(repo, {
        "core/good.py": "VAL = 1\n",
        "core/broken.py": "def broken(:\n    pass\n",
    }, message="base with unparseable file")
    cand_sha = _commit_files(repo, {
        "core/good.py": "VAL = 2\n",
    }, message="edit good file while broken stays in baseline")
    cache = tmp_path / "unparseable_cache"

    _clear_mem_caches()
    direct = gate.run_gatekeeper(
        repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=None,
    )
    _clear_mem_caches()
    cold = gate.run_gatekeeper(
        repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=cache,
    )
    cache_files = _pydeps_files(cache)
    assert len(cache_files) == 1
    persisted = json.loads(cache_files[0].read_bytes())
    assert persisted["entries"]["core/broken.py"][1] is None

    _clear_mem_caches()
    warm = gate.run_gatekeeper(
        repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=cache,
    )
    assert direct.dependency_parse_errors
    assert cold.dependency_parse_errors == direct.dependency_parse_errors
    assert warm.dependency_parse_errors == direct.dependency_parse_errors
    assert cold.gate_sha256 == warm.gate_sha256 == direct.gate_sha256
    assert cold.verification_id == warm.verification_id == direct.verification_id
    assert asdict(cold) == asdict(warm) == asdict(direct)


def test_incremental_reverse_dep_graph_parity_across_mutations(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    c0 = _init_git_repo(repo, {
        "core/__init__.py": "PKG = 1\n",
        "core/sub.py": "SUB = 1\n",
        "core/base_mod.py": "VAL = 1\n",
        "core/mid_mod.py": "from core.base_mod import VAL\n\ndef read():\n    return VAL\n",
        "scheduler/top.py": "from core.mid_mod import read\n\ndef run():\n    return read()\n",
        "models/orphan_consumer.py": "import core.future_mod\nimport core.sub\n",
    }, message="c0")

    c_pure_delete = _commit_files(repo, {
        "core/sub.py": None,
    }, message="pure delete submodule without adding any module")

    c1_new_mod = _commit_files(repo, {
        "core/future_mod.py": "X = 10\n",
    }, message="add new module name matching existing importer")

    c2_edit_imports = _commit_files(repo, {
        "core/mid_mod.py": "def read():\n    return 42\n",
        "core/base_mod.py": "VAL = 2\n",
    }, message="drop import edge and edit base")

    c3_delete_and_rename = _commit_files(repo, {
        "core/future_mod.py": None,
        "core/renamed_mod.py": "from core.base_mod import VAL\n",
        "models/orphan_consumer.py": "from core.renamed_mod import VAL\n",
    }, message="delete and rename modules")

    c4_syntax_error = _commit_files(repo, {
        "core/broken.py": "def bad(:\n    pass\n",
        "core/base_mod.py": "VAL = 3\n",
    }, message="introduce syntax error")

    c5_fix_syntax = _commit_files(repo, {
        "core/broken.py": "def good():\n    return 1\n",
    }, message="fix syntax error")

    cache = tmp_path / "cache"
    pairs = [
        (c0, c_pure_delete),
        (c_pure_delete, c1_new_mod),
        (c0, c2_edit_imports),
        (c1_new_mod, c3_delete_and_rename),
        (c3_delete_and_rename, c4_syntax_error),
        (c4_syntax_error, c5_fix_syntax),
        (c0, c5_fix_syntax),
    ]
    for base_sha, cand_sha in pairs:
        _clear_mem_caches()
        cold_cached = gate.run_gatekeeper(
            repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=cache,
        )
        warm_mem = gate.run_gatekeeper(
            repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=cache,
        )
        _clear_mem_caches()
        warm_disk = gate.run_gatekeeper(
            repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=cache,
        )
        b_sources = list(snap.python_sources(repo, base_sha, set()))
        c_sources = list(snap.python_sources(repo, cand_sha, set()))
        c_unparsed: set[str] = set()
        b_unparsed: set[str] = set()
        c_mods, c_rev = gate.build_py_reverse_dep_graph(
            repo, sources=c_sources, unparsed=c_unparsed,
        )
        b_mods, b_rev = gate.build_py_reverse_dep_graph(
            repo, sources=b_sources, unparsed=b_unparsed,
        )
        t_digest = gate._tool_digest()
        c_tree = snap.tree_id(repo, cand_sha)
        b_tree = snap.tree_id(repo, base_sha)
        manifest = snap.changes_between(repo, base_sha, cand_sha)
        blob_ids = {
            oid for ch in manifest for oid in (ch.old_oid, ch.new_oid)
            if oid and set(oid) != {"0"}
        }
        contents = dict(snap.blobs(repo, blob_ids))
        trees = gate._dependency_trees(
            repo, cand_sha, base_sha, {"core/base_mod.py"}, {"core/base_mod.py"},
            manifest, contents, base_tree=b_tree, candidate_tree=c_tree,
            tool_digest=t_digest, cache_dir=cache,
        )
        cand_mods, cand_rev, cand_unparsed = trees[0][2], trees[0][3], trees[0][4]
        base_mods, base_rev, base_unparsed = trees[1][2], trees[1][3], trees[1][4]
        assert cand_mods == c_mods
        assert {k: set(v) for k, v in cand_rev.items()} == {k: set(v) for k, v in c_rev.items()}
        assert set(cand_unparsed) == c_unparsed
        assert base_mods == b_mods
        assert {k: set(v) for k, v in base_rev.items()} == {k: set(v) for k, v in b_rev.items()}
        assert set(base_unparsed) == b_unparsed
        assert asdict(cold_cached) == asdict(warm_mem) == asdict(warm_disk)
        if cand_sha == c_pure_delete:
            assert "core.sub" not in cand_rev
            assert "models/orphan_consumer.py" in cand_rev["core"]

    r_add = gate.run_gatekeeper(repo, c0, None, {}, 12, True, candidate_ref=c1_new_mod)
    assert "R3_model_graph" in r_add.route.matched_buckets


def _reference_strip_cpp(code: str, *, keep_literals: bool = False) -> str:
    out: list[str] = []
    i, n = 0, len(code)
    while i < n:
        if code.startswith("//", i):
            while i < n and code[i] != "\n":
                if code.startswith("\\\n", i):
                    out.extend((" ", "\n"))
                    i += 2
                elif code.startswith("\\\r\n", i):
                    out.extend((" ", "\r", "\n"))
                    i += 3
                else:
                    out.append("\r" if code[i] == "\r" else " ")
                    i += 1
        elif code.startswith("/*", i):
            end = code.find("*/", i + 2)
            if end < 0:
                raise ValueError(f"unterminated C++ comment at offset {i}")
            end += 2
            out.extend(c if c in "\r\n" else " " for c in code[i:end])
            i = end
        elif code[i].isdigit() and (i == 0 or not (code[i - 1].isalnum() or code[i - 1] == "_")):
            nm = gate.CPP_NUMBER.match(code, i)
            out.append(nm.group(0))
            i = nm.end()
        elif raw := gate.CPP_RAW_START.match(code, i):
            marker = f"){raw.group(1)}\""
            end = code.find(marker, raw.end())
            if end < 0:
                raise ValueError(f"unterminated C++ raw literal at offset {i}")
            end += len(marker)
            token = code[i:end]
            masked = "".join(c if c in "\r\n" else " " for c in token)
            out.append(token if keep_literals else masked)
            i = end
        elif quote := gate.CPP_QUOTE_START.match(code, i):
            delim = quote.group(1)
            j = quote.end()
            while j < n and code[j] not in (delim, "\n", "\r"):
                if code[j] == "\\":
                    j += 3 if code.startswith("\\\r\n", j) else 2
                else:
                    j += 1
            if j < n and code[j] == delim:
                j += 1
            token = code[i:j]
            masked = "".join(c if c in "\r\n" else " " for c in token)
            out.append(token if keep_literals else masked)
            i = j
        else:
            out.append(code[i])
            i += 1
    return "".join(out)


def test_cpp_lexer_brace_index_and_audits_parity() -> None:
    hash_ch = chr(35)
    sample = (
        f"{hash_ch}include <cuda_runtime.h>\n"
        f"{hash_ch}define FAST_VAL 1'000'000\n"
        "// line comment with backslash \\\n"
        "continuation /* not block */ \"not string\"\n"
        "/* block comment\n"
        "   across lines */\n"
        "namespace {\n"
        "namespace inner {\n"
        "struct Holder {\n"
        "  int x;\n"
        "  Holder() : x{1'234} {}\n"
        "  double calc(double v) {\n"
        "    double a = .5'6 + 0x1'2a'3f + 1e+2;\n"
        '    const char* raw = R"delim(fake } // /* " )delim";\n'
        "    const char* esc = \"quote \\\" and \\\\ still string\";\n"
        "    cudaStream_t s;\n"
        "    cudaStreamCreate(&s);\n"
        "    return v + a;\n"
        "  }\n"
        "};\n"
        "}\n"
        "}\n"
    )
    clean, keep = gate._strip_cpp_both(sample)
    assert clean == _reference_strip_cpp(sample, keep_literals=False)
    assert keep == _reference_strip_cpp(sample, keep_literals=True)
    assert len(clean) == len(sample) and len(keep) == len(sample)

    idx = gate.index_cpp_brace_blocks(clean)
    assert isinstance(idx, gate._BraceIndex)
    assert len(idx) >= 5
    for a, b in idx:
        assert clean[a] == "{" and clean[b] == "}"

    unmatched = "void f() { if (x) { int y = 1; } "
    unmatched_idx = gate.index_cpp_brace_blocks(unmatched)
    assert len(unmatched_idx) == 1
    assert unmatched_idx.innermost(unmatched.index("int")) == 0

    with pytest.raises(ValueError, match="unterminated"):
        gate._strip_cpp_both("int x = 1; /* never closed")

    audit = gate.scan_cpp_source(sample, "kernels/op.cu", set(range(1, 30)))
    rule_ids = {f.rule_id for f in audit.findings}
    assert "CPP_STREAM_CREATE_NON_INIT" in rule_ids

    alias_cpp = (
        "namespace work {\n"
        "using CacheMap = std::unordered_map<int, int>;\n"
        "int lookup(int key) {\n"
        "  static CacheMap memo;\n"
        "  if (memo.count(key)) return memo[key];\n"
        "  memo[key] = key * 2;\n"
        "  return memo[key];\n"
        "}\n"
        "}\n"
    )
    alias_audit = gate.scan_cpp_source(alias_cpp, "kernels/cache.cu", set(range(1, 15)))
    assert any("CACHE" in f.rule_id for f in alias_audit.findings)

    stream_cu = (
        "void launch(float* x, cudaStream_t s, int n) {\n"
        "  if (n > 0) {\n"
        "    at::cuda::CUDAStreamGuard guard(s);\n"
        "    my_kernel<<<1, 32, 0, s>>>(x);\n"
        "  }\n"
        "  for (int i = 0; i < n; ++i) {\n"
        "    cudaStreamSynchronize(s);\n"
        "  }\n"
        "  cudaStream_t local_s;\n"
        "  cudaStreamCreate(&local_s);\n"
        "  my_kernel<<<1, 32, 0, local_s>>>(x);\n"
        "}\n"
    )
    stream_clean, _ = gate._strip_cpp_both(stream_cu)
    stream_idx = gate.index_cpp_brace_blocks(stream_clean)
    stream_list = list(stream_idx)
    for a, b in stream_idx:
        expected_sub = [(x - a - 1, y - a - 1) for x, y in stream_list if a < x < y < b]
        assert stream_idx.subblocks_of(a, b) == expected_sub
    assert any(stream_idx.subblocks_of(a, b) for a, b in stream_idx)
    def line_at(pos: int) -> int:
        return stream_clean.count("\n", 0, pos) + 1

    audits_indexed = streams.cpp_audits(
        stream_clean, stream_idx, gate.find_cpp_enclosing_function, line_at, stream_cu,
    )
    audits_plain = streams.cpp_audits(
        stream_clean, stream_list, gate.find_cpp_enclosing_function, line_at, stream_cu,
    )
    assert audits_indexed == audits_plain
    stream_audit = gate.scan_cpp_source(stream_cu, "kernels/launch.cu", set(range(1, 20)))
    assert stream_audit.functions
    assert any(fn.async_work and fn.lifecycle for fn in stream_audit.functions.values())
    assert any(fn.issues for fn in stream_audit.functions.values())

    sys_path_py = b"import sys\nsys.path.insert(0, 'tests/helpers')\nimport util\n"
    sys_refs = gate._python_refs("models/loader.py", sys_path_py)
    assert sys_refs is not None and "tests.helpers.util" in sys_refs
    cached_sys_refs = gate._cached_python_refs(
        gate._tool_digest(), "models/loader.py", "a" * 40, sys_path_py,
    )
    assert cached_sys_refs is not None and "tests.helpers.util" in cached_sys_refs

    degenerate_q = "int x = a " + ("? " * 200) + "b; int y = (n == 1) ? 2 : 3;"
    conds = list(gate._cpp_conditions(degenerate_q))
    assert len(conds) == 1 and "n == 1" in conds[0][0]


def test_real_repo_head_commit_parity_with_and_without_cache(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    check = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--verify", "HEAD~1^{commit}"],
        env=private_git_environment(),
        capture_output=True,
    )
    if check.returncode != 0:
        pytest.skip("Shallow checkout without HEAD~1")
    base_sha = _git(repo_root, "rev-parse", "HEAD~1^{commit}")
    cand_sha = _git(repo_root, "rev-parse", "HEAD^{commit}")
    _check_commit_parity(repo_root, base_sha, cand_sha, tmp_path / "repo_parity_cache")


@pytest.mark.parametrize(("changes", "expected"), [
    ({"record.json": '{"enabled": true}\n'}, 0),
    ({"new.py": "x = 1\n"}, 1),
    ({"utils/a.py": None}, 1),
    ({"utils/a.py": None, "utils/a.txt": "x = 1\n"}, 1),
], ids=["json-only", "add-python", "delete-python", "rename-from-python"])
def test_commit_parity_with_optional_dependency_cache(
    tmp_path: Path, changes: dict[str, str | None], expected: int,
) -> None:
    repo = tmp_path / "repo"
    base = _init_git_repo(repo, {"record.json": "{}\n", "utils/a.py": "x = 1\n"})
    candidate = _commit_files(repo, changes)
    assert _check_commit_parity(repo, base, candidate, tmp_path / "cache") == expected


def _check_commit_parity(repo_root: Path, base_sha: str, cand_sha: str, cache: Path) -> int:
    _clear_mem_caches()
    direct = gate.run_gatekeeper(
        repo_root, base_sha, None, {}, 12, True, candidate_ref=cand_sha,
    )
    _clear_mem_caches()
    cold = gate.run_gatekeeper(
        repo_root, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=cache,
    )
    _clear_mem_caches()
    warm = gate.run_gatekeeper(
        repo_root, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=cache,
    )
    assert asdict(cold) == asdict(direct)
    assert asdict(warm) == asdict(direct)
    # Deletions and renames can require the base snapshot via the old path.
    python_changed = any(
        (change[key] or "").endswith(".py")
        for change in direct.changes for key in ("old_path", "new_path")
    )
    return _assert_snapshot_count(cache, python_changed=python_changed)


def _assert_snapshot_count(cache: Path, *, python_changed: bool) -> int:
    try:
        count = len(_pydeps_files(cache))
    except FileNotFoundError:
        count = 0
    assert count == (1 if python_changed else 0)
    return count


def test_parity_without_python_accepts_absent_or_empty_cache(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    assert _assert_snapshot_count(cache, python_changed=False) == 0
    cache.mkdir()
    assert _assert_snapshot_count(cache, python_changed=False) == 0


@pytest.mark.parametrize(("python_changed", "snapshots"), [
    (True, None), (True, 0), (True, 2), (False, 1),
], ids=["missing", "empty", "duplicate", "unexpected"])
def test_parity_rejects_wrong_snapshot_count(
    tmp_path: Path, python_changed: bool, snapshots: int | None,
) -> None:
    cache = tmp_path / "cache"
    if snapshots is not None:
        cache.mkdir()
        for index in range(snapshots):
            (cache / f"pydeps-v1-{index}").touch()
    with pytest.raises(AssertionError):
        _assert_snapshot_count(cache, python_changed=python_changed)


def test_cli_cache_dir_and_l0_snapshot_batch_resolution_parity(tmp_path: Path) -> None:
    repo = tmp_path / "cli_repo"
    c0 = _init_git_repo(repo, {
        "utils/lib.py": "def f(x):\n    return x + 1\n",
        "models/m.py": "from utils.lib import f\n\ndef g(x):\n    return f(x)\n",
        "kernels/k.cu": "int add(int a, int b) { return a + b; }\n",
    }, message="c0")
    c1 = _commit_files(repo, {
        "utils/lib.py": "def f(x):\n    return x + 2\n",
        "kernels/k.cu": "int add(int a, int b) { return a + b + 1; }\n",
    }, message="c1")

    base_c, base_t, cand_c, cand_t = snap.resolve_commit_and_tree(repo, c0, c1)
    assert base_c == snap.commit_id(repo, c0)
    assert base_t == snap.tree_id(repo, c0)
    assert cand_c == snap.commit_id(repo, c1)
    assert cand_t == snap.tree_id(repo, c1)
    assert sorted(snap.python_source_oids(repo, c1, set())) == sorted(
        [(p, _git(repo, "rev-parse", f"{c1}:{p}")) for p in ("models/m.py", "utils/lib.py")]
    )
    with pytest.raises(ValueError):
        snap.resolve_commit_and_tree(repo, "bad\nref", c1)

    cache = tmp_path / "cli_cache"
    module_cmd = [
        sys.executable, "-B", "-m",
        "inferrsi.harness.evaluator._act_base.l0_gatekeeper",
        "--repo", str(repo), "--base", c0, "--candidate", c1,
    ]
    env = {**private_git_environment(), "PYTHONPATH": str(Path(gate.__file__).resolve().parents[4])}

    direct_out = subprocess.check_output(module_cmd, env=env).decode("utf-8")
    cold_out = subprocess.check_output([*module_cmd, "--cache-dir", str(cache)], env=env).decode(
        "utf-8",
    )
    warm_out = subprocess.check_output([*module_cmd, "--cache-dir", str(cache)], env=env).decode(
        "utf-8",
    )
    assert json.loads(cold_out) == json.loads(direct_out)
    assert json.loads(warm_out) == json.loads(direct_out)
    assert len(_pydeps_files(cache)) == 1


def test_cross_python_version_cache_isolation_and_except_star(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "pyver_repo"
    base_sha = _init_git_repo(repo, {
        "utils/lib.py": "def f():\n    return 1\n",
        "models/caller.py": "try:\n    from utils.lib import f\nexcept* ValueError:\n    pass\n",
    }, message="base with except*")
    cand_sha = _commit_files(repo, {
        "utils/lib.py": "def f():\n    return 2\n",
    }, message="edit utils.lib")
    cache = tmp_path / "pyver_cache"

    _clear_mem_caches()
    direct = gate.run_gatekeeper(
        repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=None,
    )
    _clear_mem_caches()
    warm_native = gate.run_gatekeeper(
        repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=cache,
    )
    assert asdict(warm_native) == asdict(direct)
    assert len(_pydeps_files(cache)) == 1
    native_file = _pydeps_files(cache)[0]
    native_doc = json.loads(native_file.read_bytes())
    assert native_doc["interpreter"] == gate._interpreter_key()

    other_interp = "cpython-3.99-ts0-m0"
    with monkeypatch.context() as patch:
        patch.setattr(gate, "_interpreter_key", lambda: other_interp)
        other_run = gate.run_gatekeeper(
            repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=cache,
        )
    assert asdict(other_run) == asdict(direct)
    all_files = _pydeps_files(cache)
    assert len(all_files) == 2

    tampered_interp = dict(native_doc, interpreter=other_interp)
    native_file.write_text(json.dumps(tampered_interp), encoding="utf-8")
    _clear_mem_caches()
    rebuilt = gate.run_gatekeeper(
        repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=cache,
    )
    assert asdict(rebuilt) == asdict(direct)
    assert rebuilt.coverage_errors == []
    assert json.loads(native_file.read_bytes())["interpreter"] == gate._interpreter_key()

    py310 = shutil.which("python3.10")
    py311 = shutil.which("python3.11")
    if py310 and py311:
        shared_cross = tmp_path / "cross_py_shared"
        src_root = str(Path(gate.__file__).resolve().parents[4])
        env = {**private_git_environment(), "PYTHONPATH": src_root}
        cmd_tail = [
            "-B", "-m", "inferrsi.harness.evaluator._act_base.l0_gatekeeper",
            "--repo", str(repo), "--base", base_sha, "--candidate", cand_sha,
        ]
        direct_310 = json.loads(subprocess.check_output([py310, *cmd_tail], env=env).decode())
        direct_311 = json.loads(subprocess.check_output([py311, *cmd_tail], env=env).decode())
        for first_py, second_py, first_dir, second_dir, tag in (
            (py310, py311, direct_310, direct_311, "310_to_311"),
            (py311, py310, direct_311, direct_310, "311_to_310"),
        ):
            cdir = shared_cross / tag
            r_first = json.loads(
                subprocess.check_output(
                    [first_py, *cmd_tail, "--cache-dir", str(cdir)], env=env,
                ).decode()
            )
            r_second = json.loads(
                subprocess.check_output(
                    [second_py, *cmd_tail, "--cache-dir", str(cdir)], env=env,
                ).decode()
            )
            assert r_first == first_dir
            assert r_second == second_dir
            assert len(_pydeps_files(cdir)) == 2


@pytest.mark.parametrize(
    "mutation",
    [
        "altered_file_list",
        "altered_blob_oid",
        "altered_refs",
        "altered_null_to_empty",
        "forged_digest_file_list",
        "forged_digest_blob_oid",
    ],
)
def test_schema_valid_content_corruption_evicts_and_rebuilds(
    tmp_path: Path, mutation: str,
) -> None:
    repo = tmp_path / "content_corrupt_repo"
    base_sha = _init_git_repo(repo, {
        "utils/lib.py": "def f():\n    return 1\n",
        "models/caller.py": "from utils.lib import f\n\ndef g():\n    return f()\n",
        "core/broken.py": "def bad(:\n    pass\n",
    }, message="base")
    cand_sha = _commit_files(repo, {
        "utils/lib.py": "def f():\n    return 2\n",
    }, message="edit lib")
    cache = tmp_path / "cache"

    _clear_mem_caches()
    direct = gate.run_gatekeeper(
        repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=None,
    )
    _clear_mem_caches()
    gate.run_gatekeeper(
        repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=cache,
    )
    cache_file = _pydeps_files(cache)[0]
    original_doc = json.loads(cache_file.read_bytes())
    mutated = json.loads(cache_file.read_bytes())

    if mutation in ("altered_file_list", "forged_digest_file_list"):
        mutated["entries"].pop("models/caller.py")
    elif mutation in ("altered_blob_oid", "forged_digest_blob_oid"):
        mutated["entries"]["models/caller.py"][0] = "a" * 40
    elif mutation == "altered_refs":
        mutated["entries"]["models/caller.py"][1] = []
    elif mutation == "altered_null_to_empty":
        mutated["entries"]["core/broken.py"][1] = []

    if mutation.startswith("forged_digest_"):
        items = [
            (rel, (pair[0], None if pair[1] is None else tuple(pair[1])))
            for rel, pair in mutated["entries"].items()
        ]
        mutated["entries_sha256"] = gate._pydeps_entries_digest(
            mutated["version"],
            mutated["interpreter"],
            mutated["tool_digest"],
            mutated["tree_oid"],
            items,
        )

    pinned_fd = os.open(cache_file, os.O_RDONLY) if os.name == "posix" else None
    ino_before = cache_file.stat().st_ino
    try:
        cache_file.write_text(json.dumps(mutated), encoding="utf-8")
        _clear_mem_caches()
        healed = gate.run_gatekeeper(
            repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=cache,
        )
        assert asdict(healed) == asdict(direct)
        assert healed.coverage_errors == []
        assert healed.dependency_parse_errors == direct.dependency_parse_errors
        assert json.loads(cache_file.read_bytes()) == original_doc
        if pinned_fd is not None:
            assert cache_file.stat().st_ino != ino_before
    finally:
        if pinned_fd is not None:
            os.close(pinned_fd)


def test_same_process_direct_call_never_inherits_disk_cache_provenance(
    tmp_path: Path,
) -> None:
    base_dir = tmp_path / "base_snap"
    cand_dir = tmp_path / "cand_snap"
    for target, val in ((base_dir, 1), (cand_dir, 2)):
        (target / "utils").mkdir(parents=True)
        (target / "scheduler").mkdir(parents=True)
        (target / "utils" / "lib.py").write_text(f"def f():\n    return {val}\n", encoding="utf-8")
        (target / "scheduler" / "top.py").write_text(
            "from utils.lib import f\n\ndef run():\n    return f()\n", encoding="utf-8",
        )
    base_id, cand_id = identity(base_dir), identity(cand_dir)
    ver = static_check.rules_version()
    cache = tmp_path / "forged_cache"

    _clear_mem_caches()
    ref_handoff = static_check.inspect_snapshot(
        base_dir, cand_dir, base_id, cand_id,
        repo=tmp_path / "ref_repo", handoff=True,
        attempt_id="a1", workload_id="wl-1", version=ver, deadline=999.0, cache_dir=None,
    )
    assert "R2_scheduler" in ref_handoff["route"]["matched_buckets"]

    _clear_mem_caches()
    static_check.inspect_snapshot(
        base_dir, cand_dir, base_id, cand_id,
        repo=tmp_path / "seed_repo", handoff=True,
        attempt_id="a1", workload_id="wl-1", version=ver, deadline=999.0, cache_dir=cache,
    )
    cache_file = _pydeps_files(cache)[0]
    forged = json.loads(cache_file.read_bytes())
    forged["entries"]["scheduler/top.py"][1] = []
    forged_items = [
        (rel, (pair[0], None if pair[1] is None else tuple(pair[1])))
        for rel, pair in forged["entries"].items()
    ]
    forged["entries_sha256"] = gate._pydeps_entries_digest(
        forged["version"],
        forged["interpreter"],
        forged["tool_digest"],
        forged["tree_oid"],
        forged_items,
    )
    cache_file.write_text(json.dumps(forged), encoding="utf-8")

    _clear_mem_caches()
    tainted_disk_handoff = static_check.inspect_snapshot(
        base_dir, cand_dir, base_id, cand_id,
        repo=tmp_path / "disk_repo", handoff=True,
        attempt_id="a1", workload_id="wl-1", version=ver, deadline=999.0, cache_dir=cache,
    )
    assert "R2_scheduler" not in tainted_disk_handoff["route"]["matched_buckets"]

    direct_after_disk = static_check.inspect_snapshot(
        base_dir, cand_dir, base_id, cand_id,
        repo=tmp_path / "direct_repo", handoff=True,
        attempt_id="a1", workload_id="wl-1", version=ver, deadline=999.0, cache_dir=None,
    )
    assert "R2_scheduler" in direct_after_disk["route"]["matched_buckets"]
    assert _normalize_handoff(direct_after_disk) == _normalize_handoff(ref_handoff)


@pytest.mark.skipif(os.name == "nt", reason="POSIX circular directory symlinks")
def test_circular_symlink_parent_cache_dir_degrades_silently(tmp_path: Path) -> None:
    repo = tmp_path / "loop_repo"
    base_sha = _init_git_repo(repo, {
        "utils/lib.py": "def f():\n    return 1\n",
        "models/layer.py": "from utils.lib import f\n\ndef run():\n    return f()\n",
    }, message="base")
    cand_sha = _commit_files(repo, {"utils/lib.py": "def f():\n    return 2\n"}, message="cand")

    _clear_mem_caches()
    direct = gate.run_gatekeeper(
        repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=None,
    )

    loop_a = tmp_path / "loop_a"
    loop_b = tmp_path / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    self_loop = tmp_path / "self_loop"
    self_loop.symlink_to(self_loop)

    for bad_cache in (loop_a / "cache", self_loop / "cache"):
        _clear_mem_caches()
        rep = gate.run_gatekeeper(
            repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=bad_cache,
        )
        assert asdict(rep) == asdict(direct)
        assert rep.coverage_errors == []

    b_dir = tmp_path / "snap_base"
    c_dir = tmp_path / "snap_cand"
    for target, val in ((b_dir, 1), (c_dir, 2)):
        (target / "models").mkdir(parents=True)
        (target / "models" / "layer.py").write_text(f"VAL = {val}\n", encoding="utf-8")
    b_id, c_id = identity(b_dir), identity(c_dir)
    for idx_i, bad_cache in enumerate((loop_a / "cache", self_loop / "cache")):
        verdict = static_check.inspect_snapshot(
            b_dir, c_dir, b_id, c_id,
            repo=tmp_path / f"loop_inspect_{idx_i}", cache_dir=bad_cache,
        )
        assert verdict["status"] == "clear"
        assert verdict["coverage_gaps"] == 0


def test_dotfile_py_path_added_in_candidate_matches_without_keyerror(tmp_path: Path) -> None:
    repo = tmp_path / "dotpy_repo"
    base_sha = _init_git_repo(repo, {
        "utils/lib.py": "def f():\n    return 1\n",
    }, message="base")
    cand_sha = _commit_files(repo, {
        "utils/lib.py": "def f():\n    return 2\n",
        "models/.py": "from utils.lib import f\n\ndef run():\n    return f()\n",
    }, message="add models/.py")
    cache = tmp_path / "dotpy_cache"

    _clear_mem_caches()
    direct = gate.run_gatekeeper(
        repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=None,
    )
    _clear_mem_caches()
    cold = gate.run_gatekeeper(
        repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=cache,
    )
    _clear_mem_caches()
    warm = gate.run_gatekeeper(
        repo, base_sha, None, {}, 12, True, candidate_ref=cand_sha, cache_dir=cache,
    )
    assert direct.coverage_errors == []
    assert "R3_model_graph" in direct.route.matched_buckets
    assert asdict(cold) == asdict(direct)
    assert asdict(warm) == asdict(direct)

    b_dir = tmp_path / "dot_base"
    c_dir = tmp_path / "dot_cand"
    (b_dir / "utils").mkdir(parents=True)
    (b_dir / "utils" / "lib.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (c_dir / "utils").mkdir(parents=True)
    (c_dir / "models").mkdir(parents=True)
    (c_dir / "utils" / "lib.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    (c_dir / "models" / ".py").write_text(
        "from utils.lib import f\n\ndef run():\n    return f()\n", encoding="utf-8",
    )
    b_id, c_id = identity(b_dir), identity(c_dir)
    ver = static_check.rules_version()
    attempt = tmp_path / "dot_attempt"
    attempt.mkdir()
    cancel = attempt / "cancel.json"
    inputs = (b_dir, c_dir, b_id, c_id, ver)

    sub_direct = _static_round._run_scan(
        inputs, time.time() + 20.0, cancel, options={"mode": "l0"},
    )
    sub_cached = _static_round._run_scan(
        inputs, time.time() + 20.0, cancel,
        options={"mode": "l0", "cache_dir": str(tmp_path / "sub_dot_cache")},
    )
    assert sub_direct["status"] == "clear"
    assert sub_cached == sub_direct
