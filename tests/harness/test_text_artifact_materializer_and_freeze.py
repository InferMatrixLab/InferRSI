"""Offline CPU tests for Q1-S1 private bare-repo materializer, freeze/resume, and AST gates."""

from __future__ import annotations

import ast
import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from inferrsi.benchmark.text_artifact_slot import (
    CONTROLLER_VERSION,
    FORMAT_VERSION,
    SECTION_BOUNDARY_SCHEMA_VERSION,
    apply_section_edits,
    compose_candidates,
    compute_candidate_identity,
    validate_slot_config,
)
from inferrsi.harness.executor.candidates import private_git_environment
from inferrsi.harness.executor.text_artifact_materializer import (
    materialize_text_artifact_repo,
    read_materialized_tree,
    stage_injected_records,
    validate_injected_relpath,
)
from inferrsi.harness.manager.search.text_artifact_freeze import (
    Q1_CONTROLLERS,
    Q1_DEFAULT_VERIFIER_PATHS,
    Q1ResumeError,
    register_candidate_receipt,
    require_q1_resume_valid,
    verify_q1_resume,
    write_q1_freeze_plan,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_SHA = "c" * 40
SKILL_ROOT = "src/inferrsi/knowledge/data/skill_library/playbooks/sample"

WORKFLOW_MD = (
    "# Planning Workflow\n"
    "<!-- Q1:PLANNING:BEGIN -->\n"
    "Step 1: measure baseline before edits.\n"
    "<!-- Q1:PLANNING:END -->\n"
    "<!-- Q1:SEQUENCING:BEGIN -->\n"
    "Step 2: prioritize bottleneck stages.\n"
    "<!-- Q1:SEQUENCING:END -->\n"
    "Footer stays immutable.\n"
).encode("utf-8")

CHECKLIST_TXT = (
    "#!/bin/sh\n"  # Shebang text must still materialize strictly as 100644 non-executable blob.
    "[[CHECKLIST_START]]\n"
    "Verify evidence receipts.\n"
    "[[CHECKLIST_END]]\n"
).encode("utf-8")

SKILL_MD = b"---\nname: sample-skill\n---\n# Read-only sibling\n"


def _fixture_bundle():
    baseline = {
        "SKILL.md": SKILL_MD,
        "references/workflow.md": WORKFLOW_MD,
        "references/checklist.txt": CHECKLIST_TXT,
    }
    config = {
        "format_version": FORMAT_VERSION,
        "controller_version": CONTROLLER_VERSION,
        "skill": "sample-skill",
        "skill_root": SKILL_ROOT,
        "baseline_sha": BASELINE_SHA,
        "allowlist_version": "d2a-v1",
        "allowed_paths": ["references/workflow.md", "references/checklist.txt"],
        "section_boundary_schema_version": SECTION_BOUNDARY_SCHEMA_VERSION,
        "section_boundaries": {
            "references/workflow.md": [
                {
                    "section_id": "planning",
                    "begin_marker": "<!-- Q1:PLANNING:BEGIN -->",
                    "end_marker": "<!-- Q1:PLANNING:END -->",
                },
                {
                    "section_id": "sequencing",
                    "begin_marker": "<!-- Q1:SEQUENCING:BEGIN -->",
                    "end_marker": "<!-- Q1:SEQUENCING:END -->",
                },
            ],
            "references/checklist.txt": [
                {
                    "section_id": "checklist",
                    "begin_marker": "[[CHECKLIST_START]]",
                    "end_marker": "[[CHECKLIST_END]]",
                }
            ],
        },
        "max_diff_bytes_per_proposal": 128,
    }
    validated = validate_slot_config(config, baseline)
    return baseline, validated["slot_config"]


@pytest.mark.parametrize(
    "raw_path",
    [
        "a//b",
        "a/./b",
        "./a",
        "../a",
        "/a/b",
        "a/b/",
        "a\\b",
        ".git/config",
        "__pycache__/mod.py",
        "pkg/mod.pyc",
        "dir/CON.txt",
        "dir /file.md",
        "dir./file.md",
        "dir/e\u0301.md",
        "",
    ],
)
def test_direct_harness_materializer_rejects_normalized_or_unsafe_paths(tmp_path, raw_path):
    with pytest.raises(ValueError):
        validate_injected_relpath(raw_path)

    with pytest.raises(ValueError):
        materialize_text_artifact_repo(
            tmp_path / "bare.git",
            skill_root=SKILL_ROOT,
            baseline_sha=BASELINE_SHA,
            baseline_records={raw_path: b"hello\n"},
        )


def test_private_bare_repo_materializes_100644_blobs_without_caller_repo(tmp_path):
    baseline, slot_config = _fixture_bundle()
    inv = apply_section_edits(
        baseline,
        slot_config,
        {"references/workflow.md": {"planning": "\nStep 1: warm up then measure.\n"}},
    )
    dom = apply_section_edits(
        baseline,
        slot_config,
        {"references/workflow.md": {"sequencing": "\nStep 2: rank dominant kernels.\n"}},
    )
    composed = compose_candidates(
        baseline, slot_config, inv["candidate_files"], dom["candidate_files"]
    )

    identities = {
        "h0": compute_candidate_identity(baseline, slot_config, baseline_files=baseline),
        "inv": compute_candidate_identity(
            inv["candidate_files"], slot_config, baseline_files=baseline
        ),
        "dom": compute_candidate_identity(
            dom["candidate_files"], slot_config, baseline_files=baseline
        ),
        "composed": compute_candidate_identity(
            composed["candidate_files"], slot_config, baseline_files=baseline
        ),
    }

    repo_dir = tmp_path / "private_bare.git"
    receipts_dir = tmp_path / "run" / "candidates"
    mat = materialize_text_artifact_repo(
        repo_dir,
        skill_root=SKILL_ROOT,
        baseline_sha=BASELINE_SHA,
        baseline_records=baseline,
        candidate_records={
            "inv": inv["candidate_files"],
            "dom": dom["candidate_files"],
            "composed": composed["candidate_files"],
        },
        candidate_identities=identities,
        receipts_dir=receipts_dir,
    )

    # Verify every Git object in every arm is a 100644 blob (never 100755, even with shebang).
    env = private_git_environment()
    for arm, rev in mat["revisions"].items():
        raw = subprocess.check_output(
            ["git", "-C", str(repo_dir), "ls-tree", "-rz", rev], env=env
        )
        entries = [e for e in raw.split(b"\0") if e]
        assert len(entries) == len(baseline)
        for entry in entries:
            header, _name = entry.split(b"\t", 1)
            mode, kind, _oid = header.decode("ascii").split()
            assert mode == "100644" and kind == "blob"

        # Receipt explicitly records caller-asserted provenance and matching identity.
        receipt = mat["receipts"][arm]
        assert receipt["baseline_sha_provenance"] == "caller_asserted"
        assert receipt["baseline_tree_oid_verified"] is False
        assert receipt["candidate_identity_sha256"] == identities[arm]["candidate_identity_sha256"]
        assert receipt["artifact_tree_sha256"] == identities[arm]["artifact_tree_sha256"]

    # Round-trip tree read matches exact injected bytes.
    assert read_materialized_tree(repo_dir, mat["revisions"]["h0"], SKILL_ROOT) == baseline
    assert (
        read_materialized_tree(repo_dir, mat["revisions"]["composed"], SKILL_ROOT)
        == composed["candidate_files"]
    )

    # Optional pinned tree OID verification passes on exact match and fails closed on mismatch.
    h0_root_tree = mat["receipts"]["h0"]["root_tree_oid"]
    h0_skill_tree = mat["receipts"]["h0"]["skill_root_tree_oid"]
    verified_mat = materialize_text_artifact_repo(
        tmp_path / "private_bare_verified.git",
        skill_root=SKILL_ROOT,
        baseline_sha=BASELINE_SHA,
        baseline_records=baseline,
        baseline_tree_oid=h0_root_tree,
        baseline_skill_root_tree_oid=h0_skill_tree,
    )
    assert verified_mat["receipts"]["h0"]["baseline_tree_oid_verified"] is True
    assert verified_mat["receipts"]["h0"]["baseline_skill_root_tree_oid_verified"] is True

    wrong_oid = ("0" if h0_root_tree[0] != "0" else "1") + h0_root_tree[1:]
    mismatch_repo = tmp_path / "private_bare_mismatch.git"
    with pytest.raises(ValueError, match="disagrees with pinned baseline_tree_oid"):
        materialize_text_artifact_repo(
            mismatch_repo,
            skill_root=SKILL_ROOT,
            baseline_sha=BASELINE_SHA,
            baseline_records=baseline,
            baseline_tree_oid=wrong_oid,
        )
    # Atomic publish guarantee: failed tree OID verification publishes no destination repo.
    assert not mismatch_repo.exists()


def test_stage_injected_records_is_exact_and_non_executable(tmp_path):
    baseline, _ = _fixture_bundle()
    staged_dir = tmp_path / "staged"
    meta = stage_injected_records(staged_dir, baseline)
    assert set(meta.keys()) == set(baseline.keys())
    for relpath, info in meta.items():
        target = staged_dir / relpath
        assert target.is_file() and not target.is_symlink()
        assert info["mode"] == "100644"
        if os.name == "posix":
            assert (os.lstat(target).st_mode & 0o111) == 0
            assert stat.S_IMODE(os.lstat(target).st_mode) == 0o644

    # Refuses pre-existing destination directory.
    with pytest.raises(ValueError, match="must not already exist"):
        stage_injected_records(staged_dir, baseline)


def _setup_frozen_run(tmp_path: Path):
    baseline, slot_config = _fixture_bundle()
    inv = apply_section_edits(
        baseline,
        slot_config,
        {"references/workflow.md": {"planning": "\nStep 1: measure twice with warmup.\n"}},
    )
    identities = {
        "h0": compute_candidate_identity(baseline, slot_config, baseline_files=baseline),
        "inv": compute_candidate_identity(
            inv["candidate_files"], slot_config, baseline_files=baseline
        ),
    }
    run_root = tmp_path / "run"
    repo_dir = tmp_path / "private.git"
    mat = materialize_text_artifact_repo(
        repo_dir,
        skill_root=SKILL_ROOT,
        baseline_sha=BASELINE_SHA,
        baseline_records=baseline,
        candidate_records={"inv": inv["candidate_files"]},
        candidate_identities=identities,
        receipts_dir=run_root / "candidates",
    )
    write_q1_freeze_plan(
        run_root,
        REPO_ROOT,
        slot_config=slot_config,
        baseline_receipt=mat["receipts"]["h0"],
        baseline_receipt_relpath="candidates/h0/candidate_receipt.json",
    )
    register_candidate_receipt(
        run_root,
        candidate_name="inv",
        receipt_relpath="candidates/inv/candidate_receipt.json",
    )
    return run_root, repo_dir, mat


def test_freeze_and_resume_verify_cleanly_and_fail_closed_on_tampering(tmp_path):
    run_root, repo_dir, _mat = _setup_frozen_run(tmp_path)

    ok = require_q1_resume_valid(run_root, REPO_ROOT, private_repo_dir=repo_dir)
    assert ok["ok"] is True
    assert ok["verdict"] == "PASS"
    assert ok["verified_candidates"] == ["h0", "inv"]
    assert ok["plan"]["format_version"] == 2
    assert ok["plan"]["controller_version"] == 3

    # 1. Tampered candidate_receipt.json fails closed to INCONCLUSIVE.
    inv_receipt_path = run_root / "candidates/inv/candidate_receipt.json"
    orig_receipt = inv_receipt_path.read_text(encoding="utf-8")
    tampered = json.loads(orig_receipt)
    tampered["candidate_identity_sha256"] = "0" * 64
    inv_receipt_path.write_text(json.dumps(tampered), encoding="utf-8")
    res = verify_q1_resume(run_root, REPO_ROOT, private_repo_dir=repo_dir)
    assert res["ok"] is False and res["verdict"] == "INCONCLUSIVE"
    assert res["reason"] == "candidate_identity_mismatch"
    with pytest.raises(Q1ResumeError) as exc_info:
        require_q1_resume_valid(run_root, REPO_ROOT, private_repo_dir=repo_dir)
    assert exc_info.value.verdict == "INCONCLUSIVE"
    inv_receipt_path.write_text(orig_receipt, encoding="utf-8")

    # 2. Tampered plan.json (narrowed verifier_manifest, even if plan_digest updated) fails closed.
    plan_path = run_root / "plan.json"
    state_path = run_root / "state.json"
    orig_plan = plan_path.read_text(encoding="utf-8")
    orig_state = state_path.read_text(encoding="utf-8")
    narrowed_plan = json.loads(orig_plan)
    narrowed_plan["verifier_manifest"].pop(Q1_DEFAULT_VERIFIER_PATHS[0])
    from inferrsi.harness.records.artifact_primitives import digest as _harness_digest

    new_digest = _harness_digest({k: v for k, v in narrowed_plan.items() if k != "plan_digest"})
    narrowed_plan["plan_digest"] = new_digest
    narrowed_state = json.loads(orig_state)
    narrowed_state["plan_digest"] = new_digest
    plan_path.write_text(json.dumps(narrowed_plan), encoding="utf-8")
    state_path.write_text(json.dumps(narrowed_state), encoding="utf-8")
    res_narrow = verify_q1_resume(run_root, REPO_ROOT, private_repo_dir=repo_dir)
    assert res_narrow["ok"] is False and res_narrow["verdict"] == "INCONCLUSIVE"
    assert res_narrow["reason"] == "verifier_manifest_key_mismatch"
    plan_path.write_text(orig_plan, encoding="utf-8")
    state_path.write_text(orig_state, encoding="utf-8")

    # 3. Drifted controller or verifier file on disk fails closed to INCONCLUSIVE.
    mirror_repo = tmp_path / "mirror_repo"
    for rel in set(Q1_CONTROLLERS) | set(Q1_DEFAULT_VERIFIER_PATHS):
        dst = mirror_repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, dst)
    assert verify_q1_resume(run_root, mirror_repo, private_repo_dir=repo_dir)["ok"] is True

    # Drift a controller file.
    ctrl_target = mirror_repo / "src/inferrsi/harness/records/usage.py"
    ctrl_target.write_bytes(ctrl_target.read_bytes() + b"\n# drift\n")
    res_ctrl_drift = verify_q1_resume(run_root, mirror_repo, private_repo_dir=repo_dir)
    assert res_ctrl_drift["ok"] is False and res_ctrl_drift["verdict"] == "INCONCLUSIVE"
    assert res_ctrl_drift["reason"] == "controller_drift"
    shutil.copy2(REPO_ROOT / "src/inferrsi/harness/records/usage.py", ctrl_target)

    # Drift a verifier file.
    ver_target = mirror_repo / "src/inferrsi/contracts/claim.py"
    ver_target.write_bytes(ver_target.read_bytes() + b"\n# drift\n")
    res_ver_drift = verify_q1_resume(run_root, mirror_repo, private_repo_dir=repo_dir)
    assert res_ver_drift["ok"] is False and res_ver_drift["verdict"] == "INCONCLUSIVE"
    assert res_ver_drift["reason"] == "verifier_drift"

    # 4. Drifted bytes inside the private bare repo (receipt pointing to mutated commit) fails.
    env = private_git_environment()
    mutated_blob = subprocess.check_output(
        ["git", "-C", str(repo_dir), "hash-object", "-w", "--stdin"],
        input=WORKFLOW_MD + b"# mutated after freeze\n",
        env=env,
    ).decode("ascii").strip()
    orig_inv_data = json.loads(orig_receipt)
    orig_rev = orig_inv_data["private_repo_revision"]
    orig_entries = subprocess.check_output(
        ["git", "-C", str(repo_dir), "ls-tree", "-rz", orig_rev], env=env
    )
    index_lines = []
    for entry in orig_entries.split(b"\0"):
        if not entry:
            continue
        header, name = entry.split(b"\t", 1)
        mode, _kind, oid = header.decode("ascii").split()
        if name.decode("utf-8").endswith("references/workflow.md"):
            oid = mutated_blob
        index_lines.append(f"{mode} {oid}\t{name.decode('utf-8')}\0".encode("utf-8"))
    temp_env = {
        **env,
        "GIT_INDEX_FILE": str(tmp_path / "drift.index"),
        "GIT_AUTHOR_NAME": "InferRSI Test",
        "GIT_COMMITTER_NAME": "InferRSI Test",
        "GIT_AUTHOR_EMAIL": "snapshot@example.invalid",
        "GIT_COMMITTER_EMAIL": "snapshot@example.invalid",
    }
    subprocess.run(
        ["git", "-C", str(repo_dir), "update-index", "-z", "--index-info"],
        input=b"".join(index_lines),
        env=temp_env,
        check=True,
    )
    drifted_tree = subprocess.check_output(
        ["git", "-C", str(repo_dir), "write-tree"], env=temp_env
    ).decode("ascii").strip()
    drifted_commit = subprocess.check_output(
        ["git", "-C", str(repo_dir), "-c", "commit.gpgsign=false", "commit-tree", drifted_tree],
        input=b"drift\n",
        env=temp_env,
    ).decode("ascii").strip()
    drifted_receipt = dict(orig_inv_data)
    drifted_receipt["private_repo_revision"] = drifted_commit
    drifted_receipt["root_tree_oid"] = drifted_tree
    drifted_receipt["skill_root_tree_oid"] = subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", f"{drifted_commit}:{SKILL_ROOT}"], env=env
    ).decode("ascii").strip()
    inv_receipt_path.write_text(json.dumps(drifted_receipt), encoding="utf-8")
    res_bytes_drift = verify_q1_resume(run_root, REPO_ROOT, private_repo_dir=repo_dir)
    assert res_bytes_drift["ok"] is False and res_bytes_drift["verdict"] == "INCONCLUSIVE"
    assert res_bytes_drift["reason"] == "candidate_bytes_drift"

    # 5. Symlinked candidate_receipt.json fails closed to INCONCLUSIVE.
    if os.name == "posix":
        external = tmp_path / "external_receipt.json"
        external.write_text(orig_receipt, encoding="utf-8")
        inv_receipt_path.unlink()
        inv_receipt_path.symlink_to(external)
        res_sym = verify_q1_resume(run_root, REPO_ROOT, private_repo_dir=repo_dir)
        assert res_sym["ok"] is False and res_sym["verdict"] == "INCONCLUSIVE"
        assert res_sym["reason"] == "candidate_receipt_unreadable"
        inv_receipt_path.unlink()
        inv_receipt_path.write_text(orig_receipt, encoding="utf-8")

    # 6. Executable (100755) or symlink (120000) Git entry inside private bare repo fails closed.
    for bad_mode in ("100755", "120000"):
        bad_lines = []
        for entry in orig_entries.split(b"\0"):
            if not entry:
                continue
            header, name = entry.split(b"\t", 1)
            mode, _kind, oid = header.decode("ascii").split()
            if name.decode("utf-8").endswith("references/workflow.md"):
                mode = bad_mode
            bad_lines.append(f"{mode} {oid}\t{name.decode('utf-8')}\0".encode("utf-8"))
        bad_env = {**temp_env, "GIT_INDEX_FILE": str(tmp_path / f"bad_{bad_mode}.index")}
        subprocess.run(
            ["git", "-C", str(repo_dir), "update-index", "-z", "--index-info"],
            input=b"".join(bad_lines),
            env=bad_env,
            check=True,
        )
        bad_tree = subprocess.check_output(
            ["git", "-C", str(repo_dir), "write-tree"], env=bad_env
        ).decode("ascii").strip()
        bad_commit = subprocess.check_output(
            ["git", "-C", str(repo_dir), "-c", "commit.gpgsign=false", "commit-tree", bad_tree],
            input=b"bad mode\n",
            env=bad_env,
        ).decode("ascii").strip()
        with pytest.raises(ValueError, match="100644 blob"):
            read_materialized_tree(repo_dir, bad_commit, SKILL_ROOT)
        bad_receipt = dict(orig_inv_data)
        bad_receipt["private_repo_revision"] = bad_commit
        bad_receipt["root_tree_oid"] = bad_tree
        bad_receipt["skill_root_tree_oid"] = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", f"{bad_commit}:{SKILL_ROOT}"], env=env
        ).decode("ascii").strip()
        inv_receipt_path.write_text(json.dumps(bad_receipt), encoding="utf-8")
        res_bad_mode = verify_q1_resume(run_root, REPO_ROOT, private_repo_dir=repo_dir)
        assert res_bad_mode["ok"] is False and res_bad_mode["verdict"] == "INCONCLUSIVE"
        assert res_bad_mode["reason"] == "materialized_tree_unreadable"


def test_resume_binds_optional_baseline_tree_pins_and_keeps_unpinned_distinct(tmp_path):
    from inferrsi.harness.records.artifact_primitives import digest as harness_digest

    baseline, slot_config = _fixture_bundle()
    inv = apply_section_edits(
        baseline,
        slot_config,
        {"references/workflow.md": {"planning": "\nStep 1: warm up twice.\n"}},
    )
    identities = {
        "h0": compute_candidate_identity(baseline, slot_config, baseline_files=baseline),
        "inv": compute_candidate_identity(
            inv["candidate_files"], slot_config, baseline_files=baseline
        ),
    }

    # First build an unpinned run to discover deterministic tree OIDs.
    unpinned_run = tmp_path / "unpinned_run"
    unpinned_repo = tmp_path / "unpinned.git"
    unpinned_mat = materialize_text_artifact_repo(
        unpinned_repo,
        skill_root=SKILL_ROOT,
        baseline_sha=BASELINE_SHA,
        baseline_records=baseline,
        candidate_records={"inv": inv["candidate_files"]},
        candidate_identities=identities,
        receipts_dir=unpinned_run / "candidates",
    )
    write_q1_freeze_plan(
        unpinned_run,
        REPO_ROOT,
        slot_config=slot_config,
        baseline_receipt=unpinned_mat["receipts"]["h0"],
    )
    register_candidate_receipt(
        unpinned_run,
        candidate_name="inv",
        receipt_relpath="candidates/inv/candidate_receipt.json",
    )
    ok_unpinned = verify_q1_resume(unpinned_run, REPO_ROOT, private_repo_dir=unpinned_repo)
    assert ok_unpinned["ok"] is True
    assert ok_unpinned["plan"]["baseline_tree_oid"] is None
    assert ok_unpinned["plan"]["baseline_tree_oid_verified"] is False

    # Unpinned run: flipping baseline_tree_oid_verified=True on a receipt fails closed.
    h0_rec_path = unpinned_run / "candidates/h0/candidate_receipt.json"
    orig_h0_rec = h0_rec_path.read_text(encoding="utf-8")
    flipped = json.loads(orig_h0_rec)
    flipped["baseline_tree_oid_verified"] = True
    h0_rec_path.write_text(json.dumps(flipped), encoding="utf-8")
    res_flip = verify_q1_resume(unpinned_run, REPO_ROOT, private_repo_dir=unpinned_repo)
    assert res_flip["ok"] is False and res_flip["verdict"] == "INCONCLUSIVE"
    assert res_flip["reason"] == "candidate_baseline_pin_mismatch"
    h0_rec_path.write_text(orig_h0_rec, encoding="utf-8")

    # write_q1_freeze_plan rejects inconsistent baseline_receipt pin state.
    inconsistent_receipt = dict(unpinned_mat["receipts"]["h0"])
    inconsistent_receipt["baseline_tree_oid_verified"] = True
    with pytest.raises(ValueError, match="unpinned baseline_tree_oid"):
        write_q1_freeze_plan(
            tmp_path / "bad_freeze",
            REPO_ROOT,
            slot_config=slot_config,
            baseline_receipt=inconsistent_receipt,
        )

    # Now build a pinned run with exact baseline_tree_oid + baseline_skill_root_tree_oid.
    h0_root_oid = unpinned_mat["receipts"]["h0"]["root_tree_oid"]
    h0_skill_oid = unpinned_mat["receipts"]["h0"]["skill_root_tree_oid"]
    wrong_root_oid = ("0" if h0_root_oid[0] != "0" else "1") + h0_root_oid[1:]

    pinned_run = tmp_path / "pinned_run"
    pinned_repo = tmp_path / "pinned.git"
    pinned_mat = materialize_text_artifact_repo(
        pinned_repo,
        skill_root=SKILL_ROOT,
        baseline_sha=BASELINE_SHA,
        baseline_records=baseline,
        candidate_records={"inv": inv["candidate_files"]},
        candidate_identities=identities,
        receipts_dir=pinned_run / "candidates",
        baseline_tree_oid=h0_root_oid,
        baseline_skill_root_tree_oid=h0_skill_oid,
    )
    write_q1_freeze_plan(
        pinned_run,
        REPO_ROOT,
        slot_config=slot_config,
        baseline_receipt=pinned_mat["receipts"]["h0"],
    )
    register_candidate_receipt(
        pinned_run,
        candidate_name="inv",
        receipt_relpath="candidates/inv/candidate_receipt.json",
    )
    ok_pinned = verify_q1_resume(pinned_run, REPO_ROOT, private_repo_dir=pinned_repo)
    assert ok_pinned["ok"] is True
    assert ok_pinned["plan"]["baseline_tree_oid"] == h0_root_oid
    assert ok_pinned["plan"]["baseline_tree_oid_verified"] is True
    assert ok_pinned["plan"]["baseline_skill_root_tree_oid"] == h0_skill_oid
    assert ok_pinned["plan"]["baseline_skill_root_tree_oid_verified"] is True

    # Pinned run: tampering receipt to flip verified flag or change pinned OID fails closed.
    pinned_h0_path = pinned_run / "candidates/h0/candidate_receipt.json"
    orig_pinned_h0 = pinned_h0_path.read_text(encoding="utf-8")
    for mutation in (
        {"baseline_tree_oid_verified": False},
        {"baseline_tree_oid": wrong_root_oid},
        {"baseline_tree_oid": None, "baseline_tree_oid_verified": False},
        {"baseline_skill_root_tree_oid_verified": False},
    ):
        tampered = {**json.loads(orig_pinned_h0), **mutation}
        pinned_h0_path.write_text(json.dumps(tampered), encoding="utf-8")
        res = verify_q1_resume(pinned_run, REPO_ROOT, private_repo_dir=pinned_repo)
        assert res["ok"] is False and res["verdict"] == "INCONCLUSIVE"
        assert res["reason"] == "candidate_baseline_pin_mismatch"
    pinned_h0_path.write_text(orig_pinned_h0, encoding="utf-8")

    # Pinned run: tampering plan.json (even with recomputed plan_digest) to alter pinned OID fails.
    plan_path = pinned_run / "plan.json"
    state_path = pinned_run / "state.json"
    bad_plan = json.loads(plan_path.read_text(encoding="utf-8"))
    bad_plan["baseline_tree_oid"] = wrong_root_oid
    bad_digest = harness_digest({k: v for k, v in bad_plan.items() if k != "plan_digest"})
    bad_plan["plan_digest"] = bad_digest
    bad_state = json.loads(state_path.read_text(encoding="utf-8"))
    bad_state["plan_digest"] = bad_digest
    plan_path.write_text(json.dumps(bad_plan), encoding="utf-8")
    state_path.write_text(json.dumps(bad_state), encoding="utf-8")
    res_plan_pin = verify_q1_resume(pinned_run, REPO_ROOT, private_repo_dir=pinned_repo)
    assert res_plan_pin["ok"] is False and res_plan_pin["verdict"] == "INCONCLUSIVE"
    assert res_plan_pin["reason"] == "plan_baseline_pin_invalid"


def test_q1_ast_bans_tools_imports_and_preserves_controller_closure():
    q1_modules = (
        "src/inferrsi/benchmark/text_artifact_slot.py",
        "src/inferrsi/harness/executor/text_artifact_materializer.py",
        "src/inferrsi/harness/manager/search/text_artifact_freeze.py",
    )
    # Self-including Q1_CONTROLLERS covers every Q1-S1 module plus required shared primitives.
    required_shared = {
        "src/inferrsi/benchmark/improvement.py",
        "src/inferrsi/harness/executor/_snapshot_git.py",
        "src/inferrsi/harness/executor/candidates.py",
        "src/inferrsi/harness/executor/confinement.py",
        "src/inferrsi/harness/manager/_agent_sessions.py",
        "src/inferrsi/harness/records/artifact_primitives.py",
        "src/inferrsi/harness/records/atomic_json.py",
        "src/inferrsi/harness/records/optimization_log.py",
        "src/inferrsi/harness/records/usage.py",
        *q1_modules,
    }
    assert required_shared.issubset(set(Q1_CONTROLLERS))

    # Zero `tools` imports anywhere across Q1_CONTROLLERS and Q1 modules under src/inferrsi/.
    for relpath in sorted(set(Q1_CONTROLLERS) | set(q1_modules)):
        full = REPO_ROOT / relpath
        assert full.is_file(), f"Missing Q1 controller file: {relpath}"
        tree = ast.parse(full.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "tools" and not alias.name.startswith("tools."), (
                        relpath,
                        alias.name,
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "tools" and not mod.startswith("tools."), (relpath, mod)
                if relpath in q1_modules:
                    # Q1 Harness modules must never import analyzer_evolution (Q0 A7 immutability).
                    assert "analyzer_evolution" not in mod, (relpath, mod)
                    if relpath.startswith("src/inferrsi/harness/"):
                        assert not mod.startswith(
                            ("inferrsi.benchmark", "inferrsi.knowledge", "inferrsi.apps")
                        ), (relpath, mod)
