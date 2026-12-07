"""Offline checks for the revision bound to an Ascend replay index."""

import hashlib
import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Ascend replay uses POSIX device locks")


def _write_arm(root, profile, revision, cards, manifest, *, arm="hot", receipt=None):
    suite = root / profile
    stage = suite / "results" / arm
    output = stage / "output"
    output.mkdir(parents=True)
    inputs = suite / "input"
    inputs.mkdir(exist_ok=True)
    (inputs / "manifest.json").write_bytes(manifest)
    spec = {
        "profile": profile,
        "revision": revision,
        "cards": cards,
        "model_attestation_sha256": hashlib.sha256(manifest).hexdigest(),
    }
    (suite / "runspec.json").write_text(json.dumps(spec))
    (stage / "runspec.json").write_text(json.dumps({**spec, "arm": arm}))
    evidence = {"arm": arm, "complete": True, "final_cleanup": {"domain_empty": True}}
    evidence.update(receipt or {})
    (output / "evidence.json").write_text(json.dumps(evidence))
    for phase in ("before", "settled"):
        (stage / f"device-{phase}.txt").write_text("No process in device\n" * len(cards))
        (stage / f"memory-{phase}.txt").write_text("HBM Usage Rate : 0\n" * len(cards))
    (stage / "container-exit.txt").write_text("exited 0\n")
    (stage / "container-cleanup.txt").write_text("removed\n")
    return stage


@pytest.mark.parametrize("mixed", [True, False], ids=["different-revisions", "same-revision"])
def test_audit_requires_one_revision_across_profiles(tmp_path, monkeypatch, mixed):
    monkeypatch.syspath_prepend(str(Path(__file__).with_name("vllm_ascend") / "launchers"))
    from results import audit, check_case

    revision = "a" * 40
    tp4_revision = "b" * 40 if mixed else revision
    _write_arm(tmp_path, "native-single", revision, [0], b"single-card snapshot")
    _write_arm(tmp_path, "native-tp4", tp4_revision, [1, 2, 3, 4], b"four-card snapshot")
    selected = {"native-single": ("hot",), "native-tp4": ("hot",)}

    assert all(check_case(tmp_path / profile, profile, "hot")["verified"] for profile in selected)
    assert audit(tmp_path, selected, filename="index.json") is (not mixed)
    report = json.loads((tmp_path / "index.json").read_text())
    assert report["verified"] is (not mixed)
    assert report["verified_device_cases"] == report["required_device_cases"] == 2
    assert report["revision"] == (None if mixed else revision)
    assert report["profile_revisions"] == {"native-single": revision, "native-tp4": tp4_revision}


@pytest.mark.parametrize("mode", ["eager", "full"])
@pytest.mark.parametrize("binding", ["matching", "wrong", "missing"])
def test_triton_cold_receipt_must_match_its_profile(tmp_path, monkeypatch, mode, binding):
    monkeypatch.syspath_prepend(str(Path(__file__).with_name("vllm_ascend") / "launchers"))
    from results import audit

    profile = f"triton-{mode}"
    revision = "a" * 40
    cards = [0, 1, 2, 3]
    manifest = b"four-card snapshot"
    hot = _write_arm(tmp_path, profile, revision, cards, manifest, receipt={"profile": mode})
    observed = mode if binding == "matching" else {"eager": "full", "full": "eager"}[mode]
    cold = _write_arm(
        tmp_path,
        profile,
        revision,
        cards,
        manifest,
        arm="cold-candidate",
        receipt={} if binding == "missing" else {"profile": observed},
    )
    hot_receipt = (hot / "output" / "evidence.json").read_bytes()
    (cold / "hot-reference.sha256").write_text(hashlib.sha256(hot_receipt).hexdigest())

    expected = binding == "matching"
    assert audit(tmp_path, {profile: ("cold-candidate",)}, filename="index.json") is expected
    case = json.loads((tmp_path / "index.json").read_text())["cases"][f"{profile}/cold-candidate"]
    assert case["verified"] is expected
    assert case["checks"]["run_bound"] is expected


def test_legacy_replay_retains_the_archived_activation_fixtures(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).with_name("vllm_ascend") / "launchers"))
    from replay import REPO, SCRIPTS, retain_legacy_fixtures

    workspace = tmp_path / "workspace"
    source = workspace / SCRIPTS.relative_to(REPO) / "fixtures" / "legacy"
    source.mkdir(parents=True)
    fixtures = {"sitecustomize.py": b"# startup fixture\n", "run_activation_fault.py": b"# fault\n"}
    for name, data in fixtures.items():
        (source / name).write_bytes(data)
    root = tmp_path / "legacy"
    root.mkdir()

    retain_legacy_fixtures(workspace, root)
    retain_legacy_fixtures(workspace, root)
    directory = root / "activation-fixture"
    assert {fixture.name: fixture.read_bytes() for fixture in directory.iterdir()} == fixtures

    (source / "sitecustomize.py").write_bytes(b"# changed checkout\n")
    with pytest.raises(RuntimeError, match="retained activation fixture differs"):
        retain_legacy_fixtures(workspace, root)
    assert (directory / "sitecustomize.py").read_bytes() == fixtures["sitecustomize.py"]
