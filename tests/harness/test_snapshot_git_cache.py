"""Conformance, tamper, self-healing, confinement, and campaign tests for snapshot Git caching."""

from __future__ import annotations

import errno
import json
import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from inferrsi.harness.evaluator import _s0_precision
from inferrsi.harness.evaluator import _static_check as static_check
from inferrsi.harness.executor import _snapshot_git, candidates, confinement
from inferrsi.harness.executor._snapshot_git import SnapshotChanged, import_snapshots
from inferrsi.harness.executor.candidates import describe, identity, private_git_environment
from inferrsi.harness.manager import _static_round
from tests.fixtures import service_reuse
from tests.fixtures.service_reuse import begin, call

campaign = service_reuse.campaign

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="Snapshot tests require git")

PINNED_XPLAT_BASE_OID = "848f352b502a07e8266affe3d949e4d99c3f478d"
PINNED_XPLAT_CAND_OID = "869af6eed84db90aec1e22227b72416985d28717"
PINNED_POSIX_BASE_OID = "fc6ef60d86299a50e6d049d8646d628df8a5262f"
PINNED_POSIX_CAND_OID = "d3b618b6e37e2275b0f85bc4bd01ffa446ba3726"
PINNED_FILE_BASE_OID = "0dd6867bfd9f1542cbe066b90a209ddc02190ad4"
PINNED_FILE_CAND_OID = "e5bf29a6dfb811787b049feb3a22e5b804a4ce72"


def _git_out(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args],
        env=private_git_environment(),
    ).decode("utf-8").strip()


def _git_fsck(repo: Path) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "fsck", "--full"],
        env=private_git_environment(),
        check=True,
        capture_output=True,
    )


def _cache_entries(cache_dir: Path) -> list[Path]:
    return sorted(p for p in cache_dir.iterdir() if p.name.startswith("baseline-v1-"))


def _make_xplat_dirs(root: Path) -> tuple[Path, Path]:
    base = root / "base_dir"
    (base / "pkg").mkdir(parents=True)
    (base / "pkg" / "core.py").write_text("ALPHA = 1\nBETA = 2\n", encoding="utf-8")
    (base / "pkg" / "legacy.py").write_text("OLD = True\n", encoding="utf-8")

    cand = root / "cand_dir"
    (cand / "pkg").mkdir(parents=True)
    (cand / "pkg" / "core.py").write_text("ALPHA = 1\nBETA = 3\n", encoding="utf-8")
    (cand / "pkg" / "extra.py").write_text("GAMMA = 4\n", encoding="utf-8")
    return base, cand


def test_pinned_directory_and_single_file_oid_parity_cold_and_warm(tmp_path: Path) -> None:
    base, cand = _make_xplat_dirs(tmp_path)
    base_id, cand_id = identity(base), identity(cand)
    cache = tmp_path / "cache"

    for label, cache_arg in (("direct", None), ("cold", cache), ("warm", cache)):
        repo = tmp_path / f"repo_{label}"
        returned = import_snapshots(
            repo,
            (("baseline", base, base_id), ("candidate", cand, cand_id)),
            cache_dir=cache_arg,
        )
        assert returned == PINNED_XPLAT_CAND_OID
        assert _git_out(repo, "rev-parse", "refs/heads/baseline") == PINNED_XPLAT_BASE_OID
        assert _git_out(repo, "rev-parse", "refs/heads/candidate") == PINNED_XPLAT_CAND_OID
        assert _git_out(repo, "rev-parse", "refs/heads/candidate^") == PINNED_XPLAT_BASE_OID
        _git_fsck(repo)

    entries = _cache_entries(cache)
    assert len(entries) == 1
    pack_names = [p.name for p in (entries[0] / "repo" / "objects" / "pack").iterdir()]
    assert pack_names and all(name.endswith((".pack", ".idx")) for name in pack_names)

    b_file = tmp_path / "b.py"
    c_file = tmp_path / "c.py"
    b_file.write_text("X = 10\n", encoding="utf-8")
    c_file.write_text("X = 20\n", encoding="utf-8")
    b_fid = describe(b_file, single_name="sub/entry.py")[0]
    c_fid = describe(c_file, single_name="sub/entry.py")[0]

    for label, cache_arg in (("f_direct", None), ("f_cold", cache), ("f_warm", cache)):
        repo = tmp_path / f"repo_{label}"
        returned = import_snapshots(
            repo,
            (("baseline", b_file, b_fid), ("candidate", c_file, c_fid)),
            single_file_name="sub/entry.py",
            cache_dir=cache_arg,
        )
        assert returned == PINNED_FILE_CAND_OID
        assert _git_out(repo, "rev-parse", "refs/heads/baseline") == PINNED_FILE_BASE_OID
        assert _git_out(repo, "rev-parse", "refs/heads/candidate") == PINNED_FILE_CAND_OID
        assert _git_out(repo, "rev-parse", "refs/heads/candidate^") == PINNED_FILE_BASE_OID
        _git_fsck(repo)

    alt_fid = describe(b_file, single_name="other/entry.py")[0]
    alt_cid = describe(c_file, single_name="other/entry.py")[0]
    repo_alt = tmp_path / "repo_alt_name"
    import_snapshots(
        repo_alt,
        (("baseline", b_file, alt_fid), ("candidate", c_file, alt_cid)),
        single_file_name="other/entry.py",
        cache_dir=cache,
    )
    assert "other/entry.py" in _git_out(repo_alt, "ls-tree", "-r", "--name-only", "candidate")
    assert len(_cache_entries(cache)) == 3


@pytest.mark.skipif(os.name == "nt", reason="POSIX execute permission bits")
def test_posix_mode_transitions_and_pinned_oids(tmp_path: Path) -> None:
    base = tmp_path / "b_posix"
    (base / "pkg").mkdir(parents=True)
    (base / "pkg" / "core.py").write_text("ALPHA = 1\nBETA = 2\n", encoding="utf-8")
    (base / "run.sh").write_text("echo baseline\n", encoding="utf-8")
    os.chmod(base / "run.sh", 0o644)

    cand_exec = tmp_path / "c_exec"
    (cand_exec / "pkg").mkdir(parents=True)
    (cand_exec / "pkg" / "core.py").write_text("ALPHA = 1\nBETA = 3\n", encoding="utf-8")
    (cand_exec / "pkg" / "extra.py").write_text("GAMMA = 4\n", encoding="utf-8")
    (cand_exec / "run.sh").write_text("echo baseline\n", encoding="utf-8")
    os.chmod(cand_exec / "run.sh", 0o755)

    cand_priv = tmp_path / "c_priv"
    (cand_priv / "pkg").mkdir(parents=True)
    (cand_priv / "pkg" / "core.py").write_text("ALPHA = 1\nBETA = 2\n", encoding="utf-8")
    (cand_priv / "run.sh").write_text("echo baseline\n", encoding="utf-8")
    os.chmod(cand_priv / "run.sh", 0o600)

    cache = tmp_path / "cache"
    for label, cache_arg in (("cold", cache), ("warm", cache)):
        repo = tmp_path / f"exec_{label}"
        returned = import_snapshots(
            repo,
            (("baseline", base, identity(base)), ("candidate", cand_exec, identity(cand_exec))),
            cache_dir=cache_arg,
        )
        assert returned == PINNED_POSIX_CAND_OID
        assert _git_out(repo, "rev-parse", "refs/heads/baseline") == PINNED_POSIX_BASE_OID
        assert _git_out(repo, "rev-parse", "refs/heads/candidate^") == PINNED_POSIX_BASE_OID
        assert "100644 blob" in _git_out(repo, "ls-tree", "refs/heads/baseline", "run.sh")
        assert "100755 blob" in _git_out(repo, "ls-tree", "refs/heads/candidate", "run.sh")
        _git_fsck(repo)

    r_direct = tmp_path / "priv_direct"
    r_warm = tmp_path / "priv_warm"
    oid_direct = import_snapshots(
        r_direct,
        (("baseline", base, identity(base)), ("candidate", cand_priv, identity(cand_priv))),
    )
    oid_warm = import_snapshots(
        r_warm,
        (("baseline", base, identity(base)), ("candidate", cand_priv, identity(cand_priv))),
        cache_dir=cache,
    )
    assert oid_warm == oid_direct
    assert "100644 blob" in _git_out(r_warm, "ls-tree", "refs/heads/candidate", "run.sh")
    _git_fsck(r_warm)

    sf_base = tmp_path / "sf_base.sh"
    sf_cand = tmp_path / "sf_cand.sh"
    sf_base.write_text("echo mode_drift\n", encoding="utf-8")
    sf_cand.write_text("echo candidate\n", encoding="utf-8")
    os.chmod(sf_base, 0o644)
    os.chmod(sf_cand, 0o644)
    sf_base_id = describe(sf_base)[0]
    sf_cand_id = describe(sf_cand)[0]
    sf_cache = tmp_path / "sf_cache"

    import_snapshots(
        tmp_path / "sf_cold",
        (("baseline", sf_base, sf_base_id), ("candidate", sf_cand, sf_cand_id)),
        cache_dir=sf_cache,
    )
    sf_entry_before = _cache_entries(sf_cache)[0]
    pinned_sf_fd = os.open(sf_entry_before / "meta.json", os.O_RDONLY)
    try:
        sf_meta_ino_before = os.fstat(pinned_sf_fd).st_ino
        os.chmod(sf_base, 0o755)
        assert describe(sf_base)[0] == sf_base_id
        sf_direct_oid = import_snapshots(
            tmp_path / "sf_direct_755",
            (("baseline", sf_base, sf_base_id), ("candidate", sf_cand, sf_cand_id)),
        )
        sf_rebuilt_repo = tmp_path / "sf_rebuilt_755"
        sf_rebuilt_oid = import_snapshots(
            sf_rebuilt_repo,
            (("baseline", sf_base, sf_base_id), ("candidate", sf_cand, sf_cand_id)),
            cache_dir=sf_cache,
        )
        assert sf_rebuilt_oid == sf_direct_oid
        assert (sf_rebuilt_repo / "objects" / "info" / "alternates").is_file()
        assert "100755 blob" in _git_out(
            sf_rebuilt_repo, "ls-tree", "refs/heads/baseline", "candidate.py",
        )
        sf_entry_after = _cache_entries(sf_cache)[0]
        assert (sf_entry_after / "meta.json").stat().st_ino != sf_meta_ino_before
        _git_fsck(sf_rebuilt_repo)
        _git_fsck(sf_entry_after / "repo")
    finally:
        os.close(pinned_sf_fd)


def test_arity_custom_roles_and_same_role_overwrite_parity(tmp_path: Path) -> None:
    s1, s2 = _make_xplat_dirs(tmp_path)
    s3 = tmp_path / "s3"
    (s3 / "pkg").mkdir(parents=True)
    (s3 / "pkg" / "core.py").write_text("ALPHA = 9\n", encoding="utf-8")
    id1, id2, id3 = identity(s1), identity(s2), identity(s3)
    cache = tmp_path / "cache"

    cases = [
        ("one_snap", (("baseline", s1, id1),)),
        ("three_snap", (("baseline", s1, id1), ("stage/mid", s2, id2), ("candidate", s3, id3))),
        ("custom_role", (("arm_origin", s1, id1), ("arm_next", s2, id2))),
        ("overwrite_role0", (("baseline", s1, id1), ("baseline", s2, id2))),
    ]
    for name, snaps in cases:
        direct_repo = tmp_path / f"{name}_direct"
        cached_repo = tmp_path / f"{name}_cached"
        direct_oid = import_snapshots(direct_repo, snaps)
        cached_oid = import_snapshots(cached_repo, snaps, cache_dir=cache)
        assert cached_oid == direct_oid
        assert _git_out(cached_repo, "for-each-ref") == _git_out(direct_repo, "for-each-ref")
        _git_fsck(cached_repo)


@pytest.mark.parametrize("stage", ["cold_base", "warm_base", "cold_cand", "warm_cand"])
def test_tampered_snapshot_raises_and_leaves_empty_refs(tmp_path: Path, stage: str) -> None:
    base, cand = _make_xplat_dirs(tmp_path)
    base_id, cand_id = identity(base), identity(cand)
    cache = tmp_path / "cache"

    if stage.startswith("warm"):
        seed_repo = tmp_path / "seed"
        import_snapshots(
            seed_repo,
            (("baseline", base, base_id), ("candidate", cand, cand_id)),
            cache_dir=cache,
        )

    if stage.endswith("base"):
        (base / "pkg" / "core.py").write_text("ALPHA = 999\n", encoding="utf-8")
    else:
        (cand / "pkg" / "core.py").write_text("ALPHA = 888\n", encoding="utf-8")

    repo = tmp_path / f"tamper_{stage}"
    with pytest.raises(SnapshotChanged):
        import_snapshots(
            repo,
            (("baseline", base, base_id), ("candidate", cand, cand_id)),
            cache_dir=cache,
        )
    assert _git_out(repo, "for-each-ref") == ""
    assert not (repo / "objects" / "info" / "alternates").exists()

    inspect_repo = tmp_path / f"inspect_{stage}"
    verdict = static_check.inspect_snapshot(
        base, cand, base_id, cand_id, repo=inspect_repo, cache_dir=cache,
    )
    assert verdict == {"status": "input_changed"}
    assert _git_out(inspect_repo, "for-each-ref") == ""
    assert not (inspect_repo / "objects" / "info" / "alternates").exists()

    handoff_repo = tmp_path / f"handoff_{stage}"
    handoff_verdict = static_check.inspect_snapshot(
        base, cand, base_id, cand_id, repo=handoff_repo, handoff=True, cache_dir=cache,
    )
    assert handoff_verdict == {"status": "input_changed"}
    assert _git_out(handoff_repo, "for-each-ref") == ""
    assert not (handoff_repo / "objects" / "info" / "alternates").exists()


@pytest.mark.parametrize(
    "corruption",
    [
        "corrupt_meta_json",
        "pack_bit_flip",
        "idx_truncation",
        "foreign_valid_pack",
        "extra_file_in_pack_dir",
        "extra_pack_pair_in_pack_dir",
        "rogue_loose_object",
        "unexpected_objects_info_entry",
        "stray_file_at_entry_dir",
    ],
)
def test_corrupt_cache_entries_self_heal_and_rebuild(tmp_path: Path, corruption: str) -> None:
    base, cand = _make_xplat_dirs(tmp_path)
    base_id, cand_id = identity(base), identity(cand)
    cache = tmp_path / "cache"

    import_snapshots(
        tmp_path / "seed",
        (("baseline", base, base_id), ("candidate", cand, cand_id)),
        cache_dir=cache,
    )
    entry = _cache_entries(cache)[0]
    pack_dir = entry / "repo" / "objects" / "pack"
    meta_ino_before = (entry / "meta.json").stat().st_ino
    pinned_fd = os.open(entry / "meta.json", os.O_RDONLY) if os.name == "posix" else None

    try:
        if corruption == "corrupt_meta_json":
            (entry / "meta.json").write_text("{not-valid-json", encoding="utf-8")
        elif corruption == "pack_bit_flip":
            pack_file = next(pack_dir.glob("*.pack"))
            pack_file.chmod(0o644)
            raw = bytearray(pack_file.read_bytes())
            raw[16] ^= 0xFF
            pack_file.write_bytes(bytes(raw))
        elif corruption == "idx_truncation":
            idx_file = next(pack_dir.glob("*.idx"))
            idx_file.chmod(0o644)
            idx_file.write_bytes(idx_file.read_bytes()[:12])
        elif corruption in ("foreign_valid_pack", "extra_pack_pair_in_pack_dir"):
            other = tmp_path / "other_src"
            other.mkdir()
            (other / "x.py").write_text("Z = 42\n", encoding="utf-8")
            other_cache = tmp_path / "other_cache"
            import_snapshots(
                tmp_path / "other_repo",
                (("baseline", other, identity(other)),),
                cache_dir=other_cache,
            )
            other_pack_dir = _cache_entries(other_cache)[0] / "repo" / "objects" / "pack"
            if corruption == "foreign_valid_pack":
                for old_file in pack_dir.iterdir():
                    old_file.chmod(0o644)
                    old_file.unlink()
            for foreign in other_pack_dir.iterdir():
                shutil.copyfile(foreign, pack_dir / foreign.name)
        elif corruption == "extra_file_in_pack_dir":
            (pack_dir / "unexpected.rev").write_bytes(b"unexpected")
        elif corruption == "rogue_loose_object":
            loose = entry / "repo" / "objects" / "aa"
            loose.mkdir()
            (loose / ("0" * 38)).write_bytes(b"rogue")
        elif corruption == "unexpected_objects_info_entry":
            (entry / "repo" / "objects" / "info" / "packs").write_text(
                "P pack\n", encoding="utf-8",
            )
        elif corruption == "stray_file_at_entry_dir":
            _snapshot_git._rmtree_best_effort(entry)
            entry.write_text("not a directory", encoding="utf-8")

        healed_repo = tmp_path / "healed"
        returned = import_snapshots(
            healed_repo,
            (("baseline", base, base_id), ("candidate", cand, cand_id)),
            cache_dir=cache,
        )
        assert returned == PINNED_XPLAT_CAND_OID
        assert _git_out(healed_repo, "rev-parse", "refs/heads/baseline") == PINNED_XPLAT_BASE_OID
        assert (healed_repo / "objects" / "info" / "alternates").is_file()
        _git_fsck(healed_repo)
        rebuilt = _cache_entries(cache)
        assert len(rebuilt) == 1 and rebuilt[0].is_dir()
        _git_fsck(rebuilt[0] / "repo")
        assert not list((rebuilt[0] / "repo" / "objects" / "info").iterdir())
        rebuilt_packs = [p.name for p in (rebuilt[0] / "repo" / "objects" / "pack").iterdir()]
        assert len(rebuilt_packs) == 2
        assert all(name.endswith((".pack", ".idx")) for name in rebuilt_packs)
        if pinned_fd is not None:
            assert (rebuilt[0] / "meta.json").stat().st_ino != meta_ino_before
        assert not [
            p for p in cache.iterdir() if p.name.startswith((".snap-tmp-", ".snap-stale-"))
        ]
    finally:
        if pinned_fd is not None:
            os.close(pinned_fd)


@pytest.mark.parametrize("bad_role", ["bad..role", "bad.lock", "bad role", "/leading", ""])
def test_invalid_role_name_does_not_evict_valid_baseline_cache(
    tmp_path: Path, bad_role: str,
) -> None:
    base, cand = _make_xplat_dirs(tmp_path)
    base_id, cand_id = identity(base), identity(cand)
    cache = tmp_path / "cache"

    import_snapshots(
        tmp_path / "seed",
        (("baseline", base, base_id), ("candidate", cand, cand_id)),
        cache_dir=cache,
    )
    entry = _cache_entries(cache)[0]
    meta_before = (entry / "meta.json").stat().st_ino
    pack_before = next((entry / "repo" / "objects" / "pack").glob("*.pack")).stat().st_ino

    with pytest.raises(subprocess.CalledProcessError):
        import_snapshots(
            tmp_path / "bad_repo",
            (("baseline", base, base_id), (bad_role, cand, cand_id)),
            cache_dir=cache,
        )

    assert _cache_entries(cache) == [entry]
    assert (entry / "meta.json").stat().st_ino == meta_before
    assert next((entry / "repo" / "objects" / "pack").glob("*.pack")).stat().st_ino == pack_before


def test_symlink_readonly_unsearchable_regular_file_and_exdev_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    base, cand = _make_xplat_dirs(tmp_path)
    base_id, cand_id = identity(base), identity(cand)
    snaps = (("baseline", base, base_id), ("candidate", cand, cand_id))

    file_cache = tmp_path / "file_as_cache"
    file_cache.write_text("regular file", encoding="utf-8")
    repo_file_cache = tmp_path / "repo_file_cache"
    assert import_snapshots(repo_file_cache, snaps, cache_dir=file_cache) == PINNED_XPLAT_CAND_OID
    assert not (repo_file_cache / "objects" / "info" / "alternates").exists()
    _git_fsck(repo_file_cache)

    real_target = tmp_path / "real_target"
    real_target.mkdir()
    sentinel = real_target / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    sym_cache = tmp_path / "sym_cache"
    sym_cache.symlink_to(real_target, target_is_directory=True)
    repo_sym_root = tmp_path / "repo_sym_root"
    assert import_snapshots(repo_sym_root, snaps, cache_dir=sym_cache) == PINNED_XPLAT_CAND_OID
    assert not (repo_sym_root / "objects" / "info" / "alternates").exists()
    assert sentinel.read_text(encoding="utf-8") == "keep"

    for component in ("entry", "meta", "pack"):
        cdir = tmp_path / f"sym_{component}"
        import_snapshots(tmp_path / f"seed_{component}", snaps, cache_dir=cdir)
        entry = _cache_entries(cdir)[0]
        if component == "entry":
            moved = tmp_path / "moved_entry"
            entry.rename(moved)
            entry.symlink_to(moved, target_is_directory=True)
        elif component == "meta":
            meta = entry / "meta.json"
            moved = tmp_path / "moved_meta.json"
            meta.rename(moved)
            meta.symlink_to(moved)
        else:
            pack = next((entry / "repo" / "objects" / "pack").glob("*.pack"))
            moved = tmp_path / "moved.pack"
            pack.chmod(0o644)
            pack.rename(moved)
            pack.symlink_to(moved)
        out_repo = tmp_path / f"repo_sym_{component}"
        assert import_snapshots(out_repo, snaps, cache_dir=cdir) == PINNED_XPLAT_CAND_OID
        assert not (out_repo / "objects" / "info" / "alternates").exists()
        _git_fsck(out_repo)

    exdev_cache = tmp_path / "exdev_cache"
    real_rename = Path.rename

    def fail_cache_publish(self: Path, target: Path) -> Path:
        if self.name.startswith(".snap-tmp-"):
            raise OSError(errno.EXDEV, "Simulated cross-device rename")
        return real_rename(self, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", fail_cache_publish)
        repo_exdev = tmp_path / "repo_exdev"
        assert import_snapshots(repo_exdev, snaps, cache_dir=exdev_cache) == PINNED_XPLAT_CAND_OID
        assert not (repo_exdev / "objects" / "info" / "alternates").exists()
        _git_fsck(repo_exdev)
    assert not list(exdev_cache.iterdir())

    if os.name == "posix" and hasattr(os, "geteuid") and os.geteuid() != 0:
        for mode_name, mode in (("ro_555", 0o555), ("unsearchable_000", 0o000)):
            locked_cache = tmp_path / f"cache_{mode_name}"
            locked_cache.mkdir()
            locked_cache.chmod(mode)
            try:
                out_repo = tmp_path / f"repo_{mode_name}"
                returned = import_snapshots(out_repo, snaps, cache_dir=locked_cache)
                assert returned == PINNED_XPLAT_CAND_OID
                assert not (out_repo / "objects" / "info" / "alternates").exists()
                _git_fsck(out_repo)
            finally:
                locked_cache.chmod(0o700)


@pytest.mark.parametrize("level_args", [
    ["--candidate-static-check"],
    ["--candidate-pre-check", "l1"],
], ids=["l0", "l1"])
def test_managed_screening_round_populates_reuses_and_survives_broken_cache(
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
    arguments = ("--candidate", repo, "--hypothesis", "Validate session static cache")

    source.write_text("CONFIG = {'version':'r1','a':90,'b':90,'quality':1}\n", encoding="utf-8")
    first = call(campaign, "round", *arguments)
    assert first["latest_observation"]["assessment"]["verdict"] == "PASS"
    entries_r1 = _cache_entries(cache_path)
    assert len(entries_r1) == 1
    pack_r1 = next((entries_r1[0] / "repo" / "objects" / "pack").glob("*.pack"))
    inode_r1 = pack_r1.stat().st_ino

    source.write_text("CONFIG = {'version':'r2','a':80,'b':80,'quality':1}\n", encoding="utf-8")
    second = call(campaign, "round", *arguments)
    assert second["latest_observation"]["assessment"]["verdict"] == "PASS"
    entries_r2 = _cache_entries(cache_path)
    assert len(entries_r2) == 1
    pack_r2 = next((entries_r2[0] / "repo" / "objects" / "pack").glob("*.pack"))
    assert pack_r2.stat().st_ino == inode_r1

    (entries_r2[0] / "meta.json").write_text("{broken", encoding="utf-8")
    source.write_text("CONFIG = {'version':'r3','a':70,'b':70,'quality':1}\n", encoding="utf-8")
    healed = call(campaign, "round", *arguments)
    assert healed["latest_observation"]["assessment"]["verdict"] == "PASS"
    assert len(_cache_entries(cache_path)) == 1

    _snapshot_git._rmtree_best_effort(cache_path)
    cache_path.write_text("blocking regular file", encoding="utf-8")
    source.write_text("CONFIG = {'version':'r4','a':60,'b':60,'quality':1}\n", encoding="utf-8")
    fourth = call(campaign, "round", *arguments)
    assert fourth["latest_observation"]["assessment"]["verdict"] == "PASS"
    cache_path.unlink()

    if os.name == "posix" and hasattr(os, "geteuid") and os.geteuid() != 0:
        cache_path.mkdir(mode=0o000)
        try:
            source.write_text(
                "CONFIG = {'version':'r5','a':50,'b':50,'quality':1}\n", encoding="utf-8",
            )
            fifth = call(campaign, "round", *arguments)
            assert fifth["latest_observation"]["assessment"]["verdict"] == "PASS"
        finally:
            cache_path.chmod(0o700)


def test_three_arg_monkeypatched_scan_hook_and_scan_options_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = {"candidate_static_check": {"level": "l0"}, "candidate_kind": "directory"}
    pending = {"attempt_id": "a1"}
    opts = _static_round.scan_options(plan, pending, root=tmp_path)
    assert opts["cache_dir"] == str(_static_round.private_static_cache_path(tmp_path))

    base, cand = _make_xplat_dirs(tmp_path)
    inputs = (base, cand, identity(base), identity(cand), static_check.rules_version())
    attempt = tmp_path / "attempt"
    attempt.mkdir()
    cancel = attempt / "cancel.json"
    sub_cache = tmp_path / "sub_cache"

    ok_res = _static_round._run_scan(
        inputs, time.time() + 15.0, cancel, options={"cache_dir": str(sub_cache)},
    )
    assert ok_res["status"] == "clear"
    assert len(_cache_entries(sub_cache)) == 1

    bad_l0 = _static_round._run_scan(
        inputs, time.time() + 15.0, cancel, options={"cache_dir": ""},
    )
    assert bad_l0["status"] == "waiting"

    bad_l1 = _static_round._run_scan(
        inputs,
        time.time() + 15.0,
        cancel,
        options={"mode": "l1", "attempt_id": "a1", "workload_id": "w1", "cache_dir": 123},
    )
    assert bad_l1["raw_status"] == "INCOMPLETE"
    assert bad_l1["coverage_errors"] == ["scan_failed"]

    seen: list[tuple] = []

    def three_arg_scan(scan_inputs, deadline, cancellation):
        seen.append((scan_inputs, deadline, cancellation))
        return {"status": "clear", "feedback": static_check.FEEDBACK["clear"]}

    monkeypatch.setattr(_static_round, "scan", three_arg_scan)
    out = _static_round.scan_l0(
        ("b", "c", "bid", "cid", "ver"),
        123.0,
        cancel,
        options={"mode": "l0", "single_file_name": "candidate.py"},
    )
    assert out["status"] == "clear"
    assert len(seen) == 1 and seen[0][2] == cancel


def test_private_static_cache_excluded_from_all_confinement_namespace_plans(tmp_path: Path) -> None:
    root = tmp_path / "session"
    round_dir = root / "rounds" / "round-01"
    candidate = round_dir / "candidates" / "t1"
    build_dir = candidate / "build-output"
    joint = round_dir / "joint"
    joint_build = joint / "build-output"
    trial_dir = round_dir / "runs" / "t1" / "trial-01"
    incumbent = root / "frozen" / "baseline"
    cache_path = _static_round.private_static_cache_path(root)

    for directory in (build_dir, joint_build, trial_dir, incumbent, cache_path):
        directory.mkdir(parents=True, exist_ok=True)

    resolved_cache = cache_path.resolve()
    resolved_private = cache_path.parent.resolve()

    caller_sets = [
        ((candidate, build_dir), ()),
        ((joint, joint_build), ()),
        ((trial_dir,), (candidate,)),
        ((trial_dir,), (incumbent,)),
    ]
    for writable, readable in caller_sets:
        plan = confinement.namespace_plan(writable, readable)
        rw_roots = tuple(Path(m["source"]).resolve() for m in plan["mounts"] if m["mode"] == "rw")
        ro_roots = tuple(Path(m["source"]).resolve() for m in plan["mounts"] if m["mode"] == "ro")
        assert not confinement._within(resolved_cache, rw_roots)
        assert not confinement._within(resolved_cache, ro_roots)
        for mounted in (*rw_roots, *ro_roots):
            for secret in (resolved_cache, resolved_private):
                assert mounted != secret
                assert mounted not in secret.parents
                assert secret not in mounted.parents


@pytest.mark.parametrize(
    "dir_label",
    [
        "space dir",
        " leading_space",
        chr(35) + "leading_hash",
        "mid" + chr(35) + "hash",
        'quote"dir',
        r"back\slash",
        "colon:dir",
        "unicode_目录_αβ",
        "line\nbreak",
        "semi;amp&pct%",
        "RELATIVE_CWD",
    ],
)
def test_hostile_alternates_cache_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dir_label: str,
) -> None:
    if os.name == "nt" and any(ch in dir_label for ch in '"\\:\n'):
        pytest.skip("Character disallowed in Windows path component")

    base, cand = _make_xplat_dirs(tmp_path)
    base_id, cand_id = identity(base), identity(cand)

    if dir_label == "RELATIVE_CWD":
        work = tmp_path / "cwd_box"
        work.mkdir()
        other_cwd = tmp_path / "other_cwd"
        other_cwd.mkdir()
        monkeypatch.chdir(work)
        cold_cache_arg = Path("rel_static_cache")
        warm_cache_arg = Path("..") / "cwd_box" / "rel_static_cache"
    else:
        cold_cache_arg = tmp_path / dir_label / "cache"
        warm_cache_arg = cold_cache_arg

    repos: list[Path] = []
    meta_inodes: list[int] = []
    for phase, cache_arg in (("cold", cold_cache_arg), ("warm", warm_cache_arg)):
        if dir_label == "RELATIVE_CWD" and phase == "warm":
            monkeypatch.chdir(other_cwd)
        repo = tmp_path / f"repo_{phase}"
        returned = import_snapshots(
            repo,
            (("baseline", base, base_id), ("candidate", cand, cand_id)),
            cache_dir=cache_arg,
        )
        assert returned == PINNED_XPLAT_CAND_OID
        assert _git_out(repo, "rev-parse", "refs/heads/baseline") == PINNED_XPLAT_BASE_OID
        assert (repo / "objects" / "info" / "alternates").is_file()
        entries = _cache_entries(cache_arg)
        assert len(entries) == 1
        meta_inodes.append((entries[0] / "meta.json").stat().st_ino)
        repos.append(repo)

    assert len(meta_inodes) == 2 and meta_inodes[0] == meta_inodes[1]
    if dir_label == "RELATIVE_CWD":
        monkeypatch.chdir(tmp_path)
    for repo in repos:
        _git_fsck(repo)


def test_large_streaming_blobs_and_concurrent_cold_build_race(tmp_path: Path) -> None:
    big_a = (b"0123456789abcdef" * 98304)
    big_b = (b"fedcba9876543210" * 98304)
    assert len(big_a) > 1024 * 1024

    base = tmp_path / "big_base"
    cand_same = tmp_path / "big_same"
    cand_mut = tmp_path / "big_mut"
    for folder, blob, tag in ((base, big_a, 1), (cand_same, big_a, 2), (cand_mut, big_b, 3)):
        folder.mkdir()
        (folder / "weights.bin").write_bytes(blob)
        (folder / "step.py").write_text(f"STEP = {tag}\n", encoding="utf-8")

    base_id = identity(base)
    same_id = identity(cand_same)
    mut_id = identity(cand_mut)
    big_cache = tmp_path / "big_cache"

    direct_same = import_snapshots(
        tmp_path / "direct_same",
        (("baseline", base, base_id), ("candidate", cand_same, same_id)),
    )
    direct_mut = import_snapshots(
        tmp_path / "direct_mut",
        (("baseline", base, base_id), ("candidate", cand_mut, mut_id)),
    )
    assert import_snapshots(
        tmp_path / "cold_same",
        (("baseline", base, base_id), ("candidate", cand_same, same_id)),
        cache_dir=big_cache,
    ) == direct_same
    warm_mut_repo = tmp_path / "warm_mut"
    assert import_snapshots(
        warm_mut_repo,
        (("baseline", base, base_id), ("candidate", cand_mut, mut_id)),
        cache_dir=big_cache,
    ) == direct_mut
    _git_fsck(warm_mut_repo)

    race_base, _ = _make_xplat_dirs(tmp_path / "race_src")
    race_base_id = identity(race_base)
    race_cache = tmp_path / "race_cache"
    candidates_info: list[tuple[Path, str, str]] = []
    for idx in range(4):
        cdir = tmp_path / f"race_cand_{idx}"
        (cdir / "pkg").mkdir(parents=True)
        (cdir / "pkg" / "core.py").write_text(f"VAL = {idx}\n", encoding="utf-8")
        cid = identity(cdir)
        expected = import_snapshots(
            tmp_path / f"race_direct_{idx}",
            (("baseline", race_base, race_base_id), ("candidate", cdir, cid)),
        )
        candidates_info.append((cdir, cid, expected))

    barrier = threading.Barrier(4)

    def worker(idx: int) -> str:
        cdir, cid, _ = candidates_info[idx]
        repo = tmp_path / f"race_out_{idx}"
        barrier.wait(timeout=10)
        oid = import_snapshots(
            repo,
            (("baseline", race_base, race_base_id), ("candidate", cdir, cid)),
            cache_dir=race_cache,
        )
        _git_fsck(repo)
        return oid

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker, idx) for idx in range(4)]
        results = [fut.result() for fut in futures]

    assert results == [expected for _, _, expected in candidates_info]
    assert len(_cache_entries(race_cache)) == 1
    assert not [
        p for p in race_cache.iterdir() if p.name.startswith((".snap-tmp-", ".snap-stale-"))
    ]


@pytest.mark.parametrize("platform", ["nt", "posix"])
def test_git_environment_preserves_existing_git_config_entries(
    monkeypatch: pytest.MonkeyPatch, platform: str,
) -> None:
    host = SimpleNamespace(
        name=platform,
        devnull=os.devnull,
        environ={"PATH": "tools", "GIT_CONFIG_COUNT": "9", "GIT_CONFIG_KEY_0": "core.hooksPath"},
    )
    monkeypatch.setattr(candidates, "os", host)
    env = _snapshot_git._git_environment()
    if platform == "nt":
        assert env["GIT_CONFIG_COUNT"] == "2"
        assert env["GIT_CONFIG_KEY_0"] == "core.longpaths"
        assert env["GIT_CONFIG_VALUE_0"] == "true"
        assert env["GIT_CONFIG_KEY_1"] == "pack.writeReverseIndex"
        assert env["GIT_CONFIG_VALUE_1"] == "false"
    else:
        assert env["GIT_CONFIG_COUNT"] == "1"
        assert env["GIT_CONFIG_KEY_0"] == "pack.writeReverseIndex"
        assert env["GIT_CONFIG_VALUE_0"] == "false"

    monkeypatch.setattr(
        _snapshot_git,
        "private_git_environment",
        lambda: {
            "PATH": "tools",
            "GIT_CONFIG_COUNT": "2",
            "GIT_CONFIG_KEY_0": "core.longpaths",
            "GIT_CONFIG_VALUE_0": "true",
            "GIT_CONFIG_KEY_1": "core.protectNTFS",
            "GIT_CONFIG_VALUE_1": "true",
        },
    )
    appended = _snapshot_git._git_environment()
    assert appended["GIT_CONFIG_COUNT"] == "3"
    assert appended["GIT_CONFIG_KEY_0"] == "core.longpaths"
    assert appended["GIT_CONFIG_KEY_1"] == "core.protectNTFS"
    assert appended["GIT_CONFIG_KEY_2"] == "pack.writeReverseIndex"
    assert appended["GIT_CONFIG_VALUE_2"] == "false"


def test_multistage_s0_worker_and_legacy_cleanup_options_with_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "session"
    attempt = root / "rounds" / "round-01" / "attempt-a1"
    attempt.mkdir(parents=True)
    (root / "plan.json").write_text("{}", encoding="utf-8")
    (root / "state.json").write_text("{}", encoding="utf-8")
    base = root / "frozen" / "baseline"
    cand = attempt / "candidate"
    (base / "models").mkdir(parents=True)
    (cand / "models").mkdir(parents=True)
    (base / "models" / "layer.py").write_text("VAL = 1\n", encoding="utf-8")
    (cand / "models" / "layer.py").write_text("VAL = 2\n", encoding="utf-8")
    base_id, cand_id = identity(base), identity(cand)
    cancel = attempt / "static-cancellation.json"
    cache_path = _static_round.private_static_cache_path(root)

    policy = {"version": _s0_precision.VERSION, "allow": []}
    plan_s0 = {
        "candidate_pre_check": "multistage",
        "candidate_kind": "directory",
        "candidate_static_check": {
            "level": "multistage",
            "precision_policy": policy,
        },
    }
    plan_legacy_ms = {
        "candidate_pre_check": "multistage",
        "candidate_kind": "directory",
        "candidate_static_check": {"level": "multistage"},
    }
    pending = {"attempt_id": "a1", "pre_check": {"workload_id": "wl-1"}}
    opts_s0 = _static_round.scan_options(plan_s0, pending, root=root)
    assert opts_s0["mode"] == "l1"
    assert opts_s0["require_cleanup"] is True
    assert opts_s0["precision_policy"] == policy
    assert "cache_dir" not in opts_s0
    opts_legacy_ms = _static_round.scan_options(plan_legacy_ms, pending, root=root)
    assert opts_legacy_ms["mode"] == "l1"
    assert opts_legacy_ms["require_cleanup"] is True
    assert opts_legacy_ms["cache_dir"] == str(cache_path)

    legacy_opts = {
        "mode": "l1",
        "single_file_name": "candidate.py",
        "require_cleanup": True,
        "workload_id": "wl-1",
        "attempt_id": "a1",
    }
    legacy_inputs = (base, cand, base_id, cand_id, static_check.rules_version())
    handoff = _static_round.scan_handoff(
        legacy_inputs, time.time() + 15.0, cancel, options=legacy_opts,
    )
    assert handoff is not None and handoff["raw_status"] == "PASS"
    assert len(_cache_entries(cache_path)) == 1
    assert "cache_dir" not in legacy_opts

    _snapshot_git._rmtree_best_effort(cache_path)
    cache_path.write_text("blocking file", encoding="utf-8")
    fallback_handoff = _static_round.scan_handoff(
        legacy_inputs, time.time() + 15.0, cancel, options=legacy_opts,
    )
    assert fallback_handoff is not None and fallback_handoff["raw_status"] == "PASS"
    cache_path.unlink()

    seen_s0_options: list[dict] = []
    real_run = _static_round._git_worker.run

    def capture_s0(argv, *args, **kwargs):
        if "inferrsi.harness.evaluator._s0_worker" in argv:
            seen_s0_options.append(json.loads(argv[-1]))
        return real_run(argv, *args, **kwargs)

    s0_opts = {
        "mode": "l1",
        "single_file_name": "candidate.py",
        "require_cleanup": True,
        "precision_policy": policy,
        "workload_id": "wl-1",
        "attempt_id": "a1",
    }
    s0_inputs = (base, cand, base_id, cand_id, _s0_precision.rules_version())
    with monkeypatch.context() as patch:
        patch.setattr(_static_round._git_worker, "run", capture_s0)
        s0_handoff = _static_round.scan_handoff(
            s0_inputs, time.time() + 15.0, cancel, options=s0_opts,
        )
    assert s0_handoff is not None and s0_handoff["raw_status"] == "PASS"
    assert s0_handoff["cleanup_verified"] is True
    assert len(seen_s0_options) == 1
    assert "cache_dir" not in seen_s0_options[0]

    cancel.write_text("{}", encoding="utf-8")
    incomplete_s0 = _static_round.scan_handoff(
        s0_inputs, time.time() + 15.0, cancel, options=s0_opts,
    )
    assert incomplete_s0["status"] == "scan_incomplete"
    assert incomplete_s0["cleanup_verified"] is True
    assert "s0_precision_unresolved" in incomplete_s0["coverage_errors"]
