"""Check the native bundle and its isolated launcher without requiring DSH in CI."""

import base64
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile

import pytest

from tests.apps.test_project_optimization import project, start_arguments  # noqa: F401
from tests.fixtures.campaign_intake import approved_start
from tests.fixtures.plugin_preview import assert_preview_contract
from tests.fixtures.plugin_references import assert_packaged_skill_references
from tools.build_dsh_plugin import build_bundle
from tools.plugin_bundle import PROJECT, _io_path


@pytest.fixture(scope="module", autouse=True)
def require_node_in_ci():
    """CI must exercise the native form, bridge and real SSH transport checks."""
    if os.environ.get("CI") and shutil.which("node") is None:
        pytest.fail("Node.js is required for DSH form, bridge and SSH checks in CI")


def test_bundle_file_and_stdin_preview_match_the_public_cli(tmp_path):
    archive = tmp_path / "inferrsi-dsh.tgz"
    build_bundle(archive)
    installed = _io_path(tmp_path / "extracted")
    with tarfile.open(archive) as bundle:
        bundle.extractall(installed)
    package = installed / "package"
    assert_preview_contract(
        package / "assets/inferrsi/scripts/inferrsi.py",
        package / "runtime/manifest.json", tmp_path / "workspace with spaces",
    )


def test_manual_bundle_runs_from_an_external_workspace(tmp_path, project):  # noqa: F811
    archive = tmp_path / "inferrsi-dsh.tgz"
    result = build_bundle(archive)
    assert result["sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()

    installed = _io_path(tmp_path / "extracted")
    with tarfile.open(archive) as bundle:
        assert all(member.isfile() and member.name.startswith("package/")
                   for member in bundle.getmembers())
        bundle.extractall(installed)

    package = installed / "package"
    metadata = json.loads((package / "package.json").read_text(encoding="utf-8"))
    assert metadata["name"] == "inferrsi-dsh"
    assert (package / metadata["dsh"]["bundle"]["patch"]).is_file()
    assert (package / metadata["main"]).is_file()
    assert metadata["dsh"]["client"]["platform"] == "web"
    client = package / metadata["exports"]["./client"]
    assert client.is_file()
    if shutil.which("node"):
        subprocess.run([
            "node", str(PROJECT / "tests/apps/check_dsh_form.cjs"),
            str(PROJECT / "plugins/inferrsi-dsh/form.cjs"), str(client),
        ], check=True, capture_output=True, text=True, timeout=30)
        subprocess.run([
            "node", str(PROJECT / "tests/apps/check_dsh_bridge.cjs"),
            str(package / "remote-host.cjs"),
        ], check=True, capture_output=True, text=True, timeout=30)
    assert (package / "LICENSE").read_bytes() == (PROJECT / "LICENSE").read_bytes()
    skill = package / "assets/inferrsi"
    shared_skill = PROJECT / "plugins/inferrsi/skills/inferrsi"
    for relative in ("SKILL.md", "scripts/inferrsi.py"):
        assert (skill / relative).read_bytes() == (shared_skill / relative).read_bytes()
    for ref_file in (shared_skill / "references").glob("*.md"):
        assert (skill / "references" / ref_file.name).read_bytes() == ref_file.read_bytes()
    assert_packaged_skill_references(skill)
    guide = PROJECT / "docs/dashboard.md"
    assert (skill / "docs/dashboard.md").read_bytes() == guide.read_bytes()

    runtime = package / "runtime"
    manifest = json.loads((runtime / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["files"]) == result["runtime_files"]
    for relative, digest in manifest["files"].items():
        installed_bytes = (runtime / relative).read_bytes()
        assert installed_bytes == _io_path(PROJECT / "src" / relative).read_bytes()
        assert hashlib.sha256(installed_bytes).hexdigest() == digest
    remote_bytes = (package / "remote-runtime.zip").read_bytes()
    remote_metadata = metadata["inferrsiRemoteRuntime"]
    assert remote_metadata["sha256"] == hashlib.sha256(remote_bytes).hexdigest()
    assert not (runtime / "inferrsi/_entry_protocol.txt").exists()
    with zipfile.ZipFile(io.BytesIO(remote_bytes)) as remote:
        protocol = remote.read("inferrsi/_entry_protocol.txt").decode()
        assert protocol == remote_metadata["entryProtocol"]
        assert remote.read("inferrsi/apps/views/template.html") == (
            runtime / "inferrsi/apps/views/template.html"
        ).read_bytes()

    target = tmp_path / "external workspace"
    target.mkdir()
    launcher = [sys.executable, "-I", "-S", "-X", "utf8", str(skill / "scripts/inferrsi.py")]

    def invoke(*args):
        response = subprocess.run(
            [*launcher, *args], cwd=target, capture_output=True,
            text=True, encoding="utf-8", timeout=45,
        )
        assert response.returncode == 0, response.stderr
        return json.loads(response.stdout)

    info = invoke("--plugin-info")
    assert info["plugin_version"] == metadata["version"]
    assert info["runtime_version"] == manifest["runtime_version"]
    assert info["content_sha256"] == manifest["content_sha256"]
    hit, = invoke("find", "Qwen", "--kinds", "record", "--no-external",
                  "--limit", "1", "--json")["items"]
    item = invoke(*hit["read_args"])
    assert item["content"]
    record = invoke("read", item["ref"], "--revision", item["revision"])
    assert record["revision"] == item["revision"]

    start = approved_start(start_arguments(project))
    original = project[3].with_suffix(".intake.json").read_bytes()
    started = invoke(*start)
    session = project[3]
    retained = (session / "intake.json").read_bytes()
    digest = hashlib.sha256(retained).hexdigest()
    assert b"\r\n" not in retained
    assert json.loads(retained) == json.loads(original)
    assert session.with_suffix(".intake.json").read_bytes() == original
    assert started["intake"]["sha256"] == digest
    plan = json.loads((session / "plan.json").read_bytes())
    assert plan["intake_receipt"] == f"plan/intake-{digest}.json"
    assert json.loads((session / plan["intake_receipt"]).read_bytes()) == started["intake"]

    # The remote bootstrap runs on Linux and installs POSIX signal handlers.
    if os.name == "posix":
        _check_remote_runtime(package, target)

    campaign = target / "campaign"
    campaign.mkdir()
    (campaign / "campaign.json").write_text(
        json.dumps({"campaign_id": "synthetic-dashboard", "synthetic": True}), encoding="utf-8",
    )
    dashboard = invoke("dashboard", "--input", str(campaign))
    html = campaign / "dashboard.html"
    assert dashboard["dashboard"] == str(html)
    assert "InferRSI · Optimization dashboard" in html.read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="already exists"):
        build_bundle(archive)


def _check_remote_runtime(package, target):
    # The remote bootstrap unpacks a fresh runtime for each command. A read
    # that depends on the find invocation's temporary path fails here.
    source = (package / "remote.cjs").read_text(encoding="utf-8")
    bootstrap = source.split("const BOOTSTRAP = String.raw`", 1)[1].split("`;", 1)[0]
    metadata = json.loads((package / "package.json").read_text(encoding="utf-8"))
    remote_payload = {
        "mode": "cli",
        "repository": str(target.resolve()),
        "archive": base64.b64encode((package / "remote-runtime.zip").read_bytes()).decode("ascii"),
    }
    protocol = metadata["inferrsiRemoteRuntime"]["entryProtocol"]

    def invoke_remote(*args, entry_protocol=protocol):
        payload = {**remote_payload, "args": args}
        if entry_protocol is not None:
            payload["entry_protocol"] = entry_protocol
        return subprocess.run(
            [sys.executable, "-I", "-S", "-u", "-c", bootstrap],
            input=json.dumps(payload),
            capture_output=True, text=True, encoding="utf-8", timeout=45,
        )

    found = invoke_remote("find", "Qwen Ascend", "--kinds", "case", "--limit", "1", "--json")
    assert found.returncode == 0, found.stderr
    hit = json.loads(found.stdout)["items"][0]
    assert hit["id"] == "case.qwen-ascend-rejected-directions"
    read = invoke_remote(*hit["read_args"])
    assert read.returncode == 0, read.stderr
    opened = json.loads(read.stdout)
    assert opened["id"] == hit["id"]
    assert opened["revision"].startswith("sha256:")
    library = package / "runtime/inferrsi/knowledge/data/skill_library"
    assert opened["content"] == (library / hit["path"]).read_bytes().decode("utf-8")

    evidence = target / "remote-evidence"
    init = ("init", "--directory", evidence.name, "--id", "dsh-cutover")
    rejected = invoke_remote("evidence", *init, entry_protocol=None)
    assert rejected.returncode == 2
    assert "DSH plugin/runtime version mismatch" in rejected.stderr
    assert not evidence.exists()

    created = invoke_remote("evidence", *init)
    assert created.returncode == 0, created.stderr
    manifest = evidence / "campaign.json"
    original = manifest.read_bytes()
    assert json.loads(original)["campaign_id"] == "dsh-cutover"

    old = invoke_remote("campaign", *init, entry_protocol=None)
    assert old.returncode == 2
    assert "campaign init has retired. Use inferrsi evidence init" in old.stderr
    assert list(evidence.iterdir()) == [manifest]
    assert manifest.read_bytes() == original


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is needed for native SSH checks")
def test_remote_ssh_connection_and_scoped_operations():
    completed = subprocess.run(
        ["node", str(PROJECT / "tests/apps/check_dsh_remote.cjs")], cwd=PROJECT,
        capture_output=True, text=True, timeout=60,
        env={**os.environ, "INFERRSI_TEST_PYTHON": sys.executable},
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
