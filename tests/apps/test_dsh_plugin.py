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

from inferrsi.knowledge.atomic.generation import RELEASE_INTAKE_PIN, SEAL
from tests.apps.test_project_optimization import project, start_arguments  # noqa: F401
from tests.apps.test_result_delivery import make_campaign
from tests.fixtures.campaign_intake import approved_start
from tests.fixtures.plugin_preview import assert_preview_contract
from tests.fixtures.plugin_references import assert_packaged_skill_references
from tests.knowledge.test_atomic_generation import build_release, make_author_root
from tests.knowledge.test_atomic_reader import allow
from tools.plugins import build_dsh_plugin
from tools.plugins.build_dsh_plugin import build_bundle
from tools.plugins.plugin_bundle import FEEDBACK_SCRIPTS, PROJECT, _io_path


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
            str(package / "remote-host.cjs"), str(package / metadata["main"]),
        ], check=True, capture_output=True, text=True, timeout=30)
    assert (package / "LICENSE").read_bytes() == (PROJECT / "LICENSE").read_bytes()
    skill = package / "assets/inferrsi"
    shared_skill = PROJECT / "plugins/inferrsi/skills/inferrsi"
    for relative in ("SKILL.md", "scripts/inferrsi.py"):
        assert (skill / relative).read_bytes() == (shared_skill / relative).read_bytes()
    for ref_file in (shared_skill / "references").glob("*.md"):
        assert (skill / "references" / ref_file.name).read_bytes() == ref_file.read_bytes()
    assert_packaged_skill_references(skill)
    assert (skill.parent / "inferrsi-feedback/SKILL.md").read_bytes() == (
        shared_skill.parent / "inferrsi-feedback/SKILL.md"
    ).read_bytes()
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
    assert not invoke("find", "Qwen", "--kinds", "record", "--no-external",
                      "--limit", "1", "--json")["items"]
    hit, = invoke("find", "performance-ceiling-analysis", "--kinds", "skill",
                  "--no-external", "--limit", "1", "--json")["items"]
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


def test_strict_bundle_pins_the_same_generation_in_local_and_remote_runtimes(tmp_path, monkeypatch):
    stage = tmp_path / "stage"
    source = _io_path(stage / "src/inferrsi")
    shutil.copytree(_io_path(PROJECT / "src/inferrsi"), source,
                    ignore=shutil.ignore_patterns("skill_library", "__pycache__"))
    for relative in ("plugins/inferrsi-dsh", "plugins/inferrsi/skills"):
        shutil.copytree(PROJECT / relative, stage / relative)
    for relative in ("LICENSE", "docs/dashboard.md", "docs/guides/plugins/dsh-plugin.md",
                     *(f"tools/evidence/{name}" for name in FEEDBACK_SCRIPTS)):
        destination = stage / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT / relative, destination)
    atomic = source / "_atomic"
    generation = build_release(make_author_root(tmp_path), atomic, permits=allow)
    pin = source / RELEASE_INTAKE_PIN
    pin.write_bytes((generation + "\n").encode("ascii"))
    monkeypatch.setattr(build_dsh_plugin, "PROJECT", stage)

    archive = tmp_path / "inferrsi-dsh.tgz"
    build_bundle(archive)
    installed = _io_path(tmp_path / "extracted")
    with tarfile.open(archive) as bundle:
        bundle.extractall(installed)
    package = installed / "package"
    runtime = package / "runtime"

    prefix = "inferrsi/_atomic/"
    seal = (atomic / SEAL).read_bytes()
    files = {prefix + name: digest for name, digest in json.loads(seal)["files"].items()}
    files[prefix + SEAL] = hashlib.sha256(seal).hexdigest()
    manifest = (runtime / "manifest.json").read_bytes()
    manifest_files = json.loads(manifest)["files"]
    atomic_files = {name: sha for name, sha in manifest_files.items() if name.startswith(prefix)}
    assert atomic_files == files
    pin_path = f"inferrsi/{RELEASE_INTAKE_PIN}"
    assert (runtime / pin_path).read_bytes() == pin.read_bytes()
    remote_bytes = (package / "remote-runtime.zip").read_bytes()
    metadata = json.loads((package / "package.json").read_bytes())
    assert metadata["inferrsiRemoteRuntime"]["sha256"] == hashlib.sha256(remote_bytes).hexdigest()
    with zipfile.ZipFile(io.BytesIO(remote_bytes)) as remote:
        assert remote.read("manifest.json") == manifest
        assert remote.read(pin_path) == pin.read_bytes()
        for name, digest in files.items():
            data = remote.read(name)
            assert data == (runtime / name).read_bytes()
            assert hashlib.sha256(data).hexdigest() == digest

    stale_revision = "sha256:" + "0" * 64
    monkeypatch.setenv("INFERRSI_KNOWLEDGE_GENERATION", stale_revision)
    target = tmp_path / "external workspace"
    target.mkdir()
    launcher = package / "assets/inferrsi/scripts/inferrsi.py"

    def invoke_local(*args):
        return subprocess.run(
            [sys.executable, "-I", "-S", "-X", "utf8", str(launcher), *args],
            cwd=target, capture_output=True, text=True, encoding="utf-8", timeout=45,
        )

    invocations = [invoke_local]
    if os.name == "posix":
        invocations.append(_remote_invocation(package, target))
    for invoke in invocations:
        found = invoke("find", "analysis-example", "--no-external", "--limit", "1", "--json")
        assert found.returncode == 0, found.stderr
        found_payload = json.loads(found.stdout)
        assert found_payload["knowledge_generation"] == generation
        [hit] = found_payload["items"]
        read_args = hit["read_args"]
        assert read_args[:3] == ["read", "package:entry-analysis-example", "--revision"]
        read = invoke(*read_args)
        assert read.returncode == 0, read.stderr
        opened = json.loads(read.stdout)
        assert (opened["ref"], opened["revision"], opened["knowledge_generation"]) == (
            read_args[1], read_args[3], generation,
        )
        assert opened["bodies"] == [{"text": "See [criteria](references/criteria.md).\n"}]

        rejected = invoke(*read_args[:3], stale_revision, *read_args[4:])
        assert rejected.returncode == 0, rejected.stderr
        unavailable = json.loads(rejected.stdout)
        assert unavailable["status"] == "unavailable_revision" and unavailable["bodies"] == []

    # A v2 development bundle may omit the pin. This release declares one.
    def reject_pin():
        refused = invoke_local("collect", "--limit", "1", "--json")
        assert refused.returncode == 2 and not refused.stdout

    (runtime / pin_path).unlink()
    reject_pin()
    stale = (stale_revision + "\n").encode("ascii")
    (runtime / pin_path).write_bytes(stale)
    wrong = json.loads(manifest)
    wrong["files"][pin_path] = hashlib.sha256(stale).hexdigest()
    (runtime / "manifest.json").write_text(json.dumps(wrong), encoding="utf-8")
    reject_pin()  # Manifest and pin agree with each other but disagree with the seal.
    (runtime / pin_path).write_bytes(pin.read_bytes())
    reject_pin()  # The right pin with the wrong manifest checksum.
    del wrong["files"][pin_path]
    (runtime / "manifest.json").write_text(json.dumps(wrong), encoding="utf-8")
    reject_pin()  # Omitting a declared release file must not disable verification.


def _remote_invocation(package, target):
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

    return invoke_remote


def _check_remote_runtime(package, target):
    invoke_remote = _remote_invocation(package, target)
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

    workspace = target / "feedback workspace"
    campaign = make_campaign(workspace)
    delivery = workspace / "delivery"
    exported = invoke_remote("export", "--input", str(campaign), "--output", str(delivery))
    assert exported.returncode == 0, exported.stderr
    assert {file.name for file in delivery.iterdir()} == {
        "campaign-result.json", "artifacts.json", "report.md", "report.html",
    }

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
