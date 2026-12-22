"""Tests for the standalone Antigravity plugin bundle."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from tests.apps.test_codex_plugin import assert_installed_feedback
from tests.fixtures.plugin_feedback import HELPER_CASES, damage_feedback_helper
from tests.fixtures.plugin_references import (
    assert_packaged_skill_references,
    assert_relative_links_resolve,
)
from tools.plugins.build_antigravity_plugin import MAX_SKILL_BODY_BYTES, build_plugin
from tools.plugins.plugin_bundle import FEEDBACK_SCRIPTS, PROJECT, _io_path
from tools.release.check_release import check_manual_feedback

ALLOWED_PLUGIN_JSON_KEYS = {
    "name",
    "displayName",
    "version",
    "description",
    "logo",
    "suggestedPrompts",
    "author",
    "homepage",
    "repository",
    "disabled",
}


@pytest.fixture(scope="module")
def antigravity_archive(tmp_path_factory):
    output = tmp_path_factory.mktemp("antigravity-build") / "antigravity-plugin"
    archive = Path(build_plugin(output)["archive"])
    check_manual_feedback(archive, "antigravity")
    return archive


def test_antigravity_plugin_bundle_layout_and_manifest(tmp_path, antigravity_archive):
    archive_path = antigravity_archive

    extracted = _io_path(tmp_path / "extracted")
    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        assert "inferrsi/plugin.json" in names
        assert "inferrsi/assets/infermatrix-icon.png" in names
        assert "inferrsi/skills/inferrsi/SKILL.md" in names
        assert "inferrsi/skills/inferrsi/scripts/inferrsi.py" in names
        assert "inferrsi/skills/inferrsi-feedback/SKILL.md" in names
        for name in FEEDBACK_SCRIPTS:
            assert archive.read(f"inferrsi/skills/inferrsi-feedback/scripts/{name}") == (
                PROJECT / "tools/evidence" / name
            ).read_bytes()
        assert "inferrsi/skills/inferrsi-grilling/SKILL.md" in names
        assert "inferrsi/skills/inferrsi-grilling/references/grilling.md" in names
        assert "inferrsi/skills/inferrsi-grilling/references/brief-template.md" in names
        assert "inferrsi/runtime/manifest.json" in names
        assert "inferrsi/runtime/inferrsi/__init__.py" in names
        assert not any("agents/openai.yaml" in name for name in names)
        assert archive.read("inferrsi/README.md") == (
            PROJECT / "docs/guides/plugins/antigravity-plugin.md"
        ).read_bytes()
        assert archive.read("inferrsi/skills/inferrsi/SKILL.md") == (
            PROJECT / "plugins/inferrsi/skills/inferrsi/SKILL.md"
        ).read_bytes()
        expected_refs = {
            "comparison.md": "# Controlled comparison",
            "dsh-remote.md": "# DSH remote execution",
            "knowledge-search.md": "# Knowledge search and read details",
            "mindie-lookup.md": "### Consult MindIE for unresolved Ascend questions",
            "evidence-and-attribution.md": "### Record research and campaign evidence",
        }
        entry_text = archive.read("inferrsi/skills/inferrsi/SKILL.md").decode("utf-8")
        for ref_name, heading in expected_refs.items():
            ref_member = f"inferrsi/skills/inferrsi/references/{ref_name}"
            assert ref_member in names
            ref_bytes = archive.read(ref_member)
            assert ref_bytes == (
                PROJECT / "plugins/inferrsi/skills/inferrsi/references" / ref_name
            ).read_bytes()
            assert heading in ref_bytes.decode("utf-8")
            assert f"references/{ref_name}" in entry_text
        assert archive.read("inferrsi/skills/inferrsi-grilling/SKILL.md") == (
            PROJECT / "plugins/inferrsi/skills/inferrsi-grilling/SKILL.md"
        ).read_bytes()
        assert archive.read("inferrsi/assets/infermatrix-icon.png") == (
            PROJECT / "plugins/inferrsi/assets/infermatrix-icon.png"
        ).read_bytes()
        archive.extractall(extracted)

    plugin = extracted / "inferrsi"
    assert_packaged_skill_references(plugin / "skills/inferrsi")
    metadata = json.loads((plugin / "plugin.json").read_text(encoding="utf-8"))
    assert set(metadata) <= ALLOWED_PLUGIN_JSON_KEYS
    assert metadata["name"] == "inferrsi"
    assert metadata["logo"] == "assets/infermatrix-icon.png"
    assert (plugin / metadata["logo"]).is_file()
    assert 1 <= len(metadata["suggestedPrompts"]) <= 3

    launcher = plugin / "skills/inferrsi/scripts/inferrsi.py"
    info_run = subprocess.run(
        [sys.executable, "-I", "-S", "-X", "utf8", str(launcher), "--plugin-info"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=45,
        env=dict(os.environ, LOCALAPPDATA=str(tmp_path / "runtime-cache")),
    )
    assert info_run.returncode == 0, info_run.stderr
    info = json.loads(info_run.stdout)
    assert info["runtime"] == "bundled"
    assert info["plugin_version"] == "0.0.0+source"

    enter_run = subprocess.run(
        [
            sys.executable, "-I", "-S", "-X", "utf8", str(launcher),
            "read", "--task", "task-performance",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=45,
        env=dict(os.environ, LOCALAPPDATA=str(tmp_path / "runtime-cache")),
    )
    assert enter_run.returncode == 0, enter_run.stderr
    entered = json.loads(enter_run.stdout)
    assert entered["name"] == "task-performance"
    assert entered["instructions"]


def test_installed_feedback_previews_then_reviews_one_record(
    tmp_path, antigravity_archive, monkeypatch,
):
    extracted = _io_path(tmp_path / "extracted")
    with zipfile.ZipFile(antigravity_archive) as archive:
        archive.extractall(extracted)
    assert_installed_feedback(extracted / "inferrsi/skills", tmp_path, monkeypatch)


@pytest.mark.parametrize("name", [
    "inferrsi/SKILL.md", "inferrsi-feedback/SKILL.md", "inferrsi/scripts/inferrsi.py",
])
@pytest.mark.parametrize("damage", ["missing", "stale"])
def test_antigravity_rejects_incomplete_feedback_package(
    tmp_path, antigravity_archive, name, damage,
):
    broken = tmp_path / "broken-feedback.zip"
    with zipfile.ZipFile(antigravity_archive) as source, zipfile.ZipFile(broken, "w") as dest:
        for item in source.infolist():
            if item.filename == f"inferrsi/skills/{name}":
                if damage == "missing":
                    continue
                dest.writestr(item, b"previous release")
            else:
                dest.writestr(item, source.read(item))
    message = "Missing feedback" if damage == "missing" else "Stale"
    with pytest.raises(ValueError, match=message) as error:
        check_manual_feedback(broken, "antigravity")
    assert name in str(error.value)


@pytest.mark.parametrize(("damage", "name"), HELPER_CASES)
def test_antigravity_rejects_damaged_feedback_helper(tmp_path, antigravity_archive, damage, name):
    broken = tmp_path / "broken-helper.zip"
    with zipfile.ZipFile(antigravity_archive) as source:
        files = {path: source.read(path) for path in source.namelist()}
    message = damage_feedback_helper(
        files, "inferrsi/skills/inferrsi-feedback/scripts", "inferrsi/runtime/manifest.json",
        damage, name,
    )
    with zipfile.ZipFile(broken, "w") as dest:
        for path, data in files.items():
            dest.writestr(path, data)
    with pytest.raises(ValueError) as error:
        check_manual_feedback(broken, "antigravity")
    assert str(error.value) == message


@pytest.mark.parametrize(
    ("link", "error"),
    [
        ("[Guide](guide.md#setup)", None),
        ("[Guide][setup]\n\n[setup]: <guide.md#setup>", None),
        ("[Guide](guide.md#missing)", "Missing packaged link anchor"),
        ("[Guide][setup]\n\n[setup]: missing.md", "Missing packaged link target"),
    ],
)
def test_packaged_reference_checks_links_inside_references(tmp_path, link, error):
    (tmp_path / "SKILL.md").write_text("[Procedure](references/procedure.md)\n", encoding="utf-8")
    references = tmp_path / "references"
    references.mkdir()
    (references / "procedure.md").write_text(link + "\n", encoding="utf-8")
    (references / "guide.md").write_text("# Setup\n", encoding="utf-8")

    if error is None:
        assert_relative_links_resolve(tmp_path)
    else:
        with pytest.raises(AssertionError, match=error):
            assert_relative_links_resolve(tmp_path)


def test_antigravity_build_counts_raw_crlf_body_bytes(tmp_path):
    project = tmp_path / "repo"
    for rel in ("plugins/inferrsi", "plugins/inferrsi-antigravity", "src/inferrsi"):
        shutil.copytree(_io_path(PROJECT / rel), _io_path(project / rel))
    (project / "tools/evidence").mkdir(parents=True)
    for name in FEEDBACK_SCRIPTS:
        shutil.copyfile(PROJECT / "tools/evidence" / name, project / "tools/evidence" / name)
    shutil.copyfile(PROJECT / "LICENSE", project / "LICENSE")
    guide = project / "docs/guides/plugins/antigravity-plugin.md"
    guide.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PROJECT / "docs/guides/plugins/antigravity-plugin.md", guide)

    skill_md = project / "plugins/inferrsi/skills/inferrsi/SKILL.md"
    header = b"---\r\nname: inferrsi\r\ndescription: test\r\n---\r\n"

    # 24,000 raw CRLF bytes (12,000 * b"a\r\n" is 36k, so use 200 CRLF lines + padding = 24,000)
    crlf_block = b"x" * 78 + b"\r\n"  # 80 raw bytes (79 LF bytes)
    body_24000 = crlf_block * 300  # 24,000 raw bytes, 23,700 LF bytes
    assert len(body_24000) == MAX_SKILL_BODY_BYTES
    skill_md.write_bytes(header + body_24000)
    ok_result = build_plugin(tmp_path / "out-ok", project=project)
    assert Path(ok_result["archive"]).is_file()

    # 24,001 raw CRLF bytes (23,701 LF bytes) must fail even though LF-folded < 24,000
    body_24001 = body_24000 + b"z"
    assert len(body_24001) == MAX_SKILL_BODY_BYTES + 1
    assert len(body_24001.replace(b"\r\n", b"\n")) < MAX_SKILL_BODY_BYTES
    skill_md.write_bytes(header + body_24001)
    with pytest.raises(ValueError, match="exceeding Antigravity's 24000-byte cap"):
        build_plugin(tmp_path / "out-fail", project=project)
