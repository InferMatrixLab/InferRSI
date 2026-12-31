"""Exercise a distributed plugin outside a checkout, without site packages."""

import hashlib
import io
import json
import os
import posixpath
import re
import shutil
import subprocess
import sys
import venv
import zipfile
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
import yaml

from inferrsi.knowledge.catalog import _split_skill_metadata
from plugins._shared.compact_runtime import cache_runtime
from tests.apps import test_project_optimization
from tests.apps.test_result_delivery import make_campaign
from tests.fixtures.campaign_intake import write_start_record
from tests.fixtures.diagnosis import diagnosis_args
from tests.fixtures.plugin_preview import assert_preview_contract
from tests.fixtures.plugin_references import assert_packaged_skill_references
from tools.plugins.build_codex_plugin import build_plugin
from tools.plugins.build_workswarm_plugin import build_plugin as build_workswarm_plugin
from tools.plugins.plugin_bundle import FEEDBACK_SCRIPTS, PROJECT, _io_path, _version
from tools.release.check_release import CODEX_MAX_ZIP_ENTRIES, check_plugin

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10: pytest supplies tomli.
    import tomli as tomllib


cpu_project = test_project_optimization.project


@pytest.fixture(scope="module", params=["codex", "workswarm"])
def distribution(tmp_path_factory, request):
    root = tmp_path_factory.mktemp(request.param + "-plugin") / "distribution"
    builder = build_plugin if request.param == "codex" else build_workswarm_plugin
    result = builder(root)
    extracted = _io_path(root.parent / "extracted")
    with zipfile.ZipFile(result["archive"]) as archive:
        archive.extractall(extracted)
    return extracted / "inferrsi"


def invoke(distribution, cwd, *args, skill="inferrsi", timeout=45):
    return _invoke_skill(distribution / "skills", cwd, *args, skill=skill, timeout=timeout)


def _invoke_skill(skills, cwd, *args, skill="inferrsi", timeout=45):
    launcher = skills / skill / "scripts/inferrsi.py"
    cache_base = skills.parent.parent / "runtime-cache"
    cache_base.mkdir(exist_ok=True)
    return subprocess.run(
        [sys.executable, "-I", "-S", "-X", "utf8", str(launcher), *args],
        cwd=cwd, capture_output=True, text=True, encoding="utf-8", timeout=timeout,
        env=dict(os.environ, LOCALAPPDATA=str(cache_base), TMPDIR=str(cache_base),
                 TEMP=str(cache_base), TMP=str(cache_base)),
    )


def test_bundle_file_and_stdin_preview_match_the_public_cli(distribution, tmp_path):
    assert_preview_contract(
        distribution / "skills/inferrsi/scripts/inferrsi.py",
        distribution / "runtime/manifest.json", tmp_path / "workspace with spaces",
    )


def test_capabilities_use_the_actual_bundle_identity_without_optional_dependencies(
    distribution, tmp_path,
):
    manifest = json.loads((distribution / "runtime/manifest.json").read_text(encoding="utf-8"))
    before = invoke(distribution, tmp_path, "--plugin-info")
    result = invoke(distribution, tmp_path, "plugin", "capabilities", "--json")
    assert result.returncode == 0, result.stderr
    document = json.loads(result.stdout)
    assert document["runtime_version"] == manifest["runtime_version"]
    assert document["content_sha256"] == manifest["content_sha256"]
    operation, = document["operations"]
    assert operation["id"] == "task.preview" and operation["effect"] == "read_only"
    assert not operation["available"] and operation["reason_code"] == "missing_pyyaml"
    after = invoke(distribution, tmp_path, "--plugin-info")
    assert before.returncode == after.returncode == 0
    assert json.loads(before.stdout) == json.loads(after.stdout)


def test_bundled_project_uses_approved_intake_and_pinned_read(distribution, cpu_project):
    repo, protocol, _, campaign = cpu_project
    skill = (distribution / "skills/inferrsi/SKILL.md").read_text(encoding="utf-8")
    assert "session start project --prepare-intake --intake" in skill
    assert "q:task_brief:" in skill

    def cli(*args, expected=0):
        result = invoke(distribution, repo, *args)
        assert result.returncode == expected, result.stdout + result.stderr
        return json.loads(result.stdout)

    schema_path = cli("skills", "resource", "task-performance", "intake.json")["path"]
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    assert (schema["task"], schema["schema_version"]) == ("task-performance", 1)

    (protocol / "quality.py").write_text(
        "import json, sys\nfrom pathlib import Path\n"
        "candidate = Path(sys.argv[1]).name == 'candidate'\n"
        "quality = {'errors': 0.005, 'unit': 'fraction'} if candidate "
        "else {'errors': 0.5, 'unit': '%'}\n"
        "quality.update(correct=True, dataset='fixture-exact-v1')\n"
        "Path(sys.argv[2]).write_text(json.dumps(quality))\n",
        encoding="utf-8",
    )
    start = test_project_optimization.start_arguments(cpu_project)
    assert cli(*start, expected=2)["reason"] == "missing_intake"
    assert not campaign.exists()

    record = write_start_record(start, overrides={
        "environment.backend": "cpu", "environment.device_model": "fixture CPU",
        "optimization.model": "fixture compute", "optimization.model_revision": "1",
        "optimization.framework": "Python", "optimization.workload": "compute(16)",
        "protocol.quality_metric": "errors", "protocol.quality_comparator": "at_most",
        "protocol.quality_limit": 1, "protocol.quality_unit": "%",
    })
    intake = ["task", "intake"]
    record_args = ["--record", str(record), "--json"]
    assert cli(*intake, "evaluate", *record_args)["brief_review"] == "awaiting_confirmation"
    launch = [*start, "--intake", str(record)]
    prepared = cli(*launch, "--prepare-intake")
    assert prepared["brief_review"] == "awaiting_confirmation"
    assert prepared["task_brief"]["campaign_launch"]
    blocked = cli(*launch, expected=2)
    assert (blocked["status"], blocked["execution"]) == ("blocked", "not started")
    assert not campaign.exists()

    approved = cli(*intake, "answer", *record_args, "--question",
                   prepared["task_brief"]["id"], "--value", "approve")
    assert approved["brief_review"] == "approved"
    drift = invoke(distribution, repo, *launch, "--warmups", "2")
    assert drift.returncode == 2 and "not comparable" in drift.stderr
    assert cli(*launch, "--final-reserve-seconds", "25", expected=2)["reason"] == "launch_changed"
    assert not campaign.exists()
    started = cli(*launch)
    assert started["intake"]["gate"] == "ready"
    retained_intake = (campaign / "intake.json").read_bytes()
    assert json.loads(retained_intake) == json.loads(record.read_bytes())
    assert started["intake"]["sha256"] == hashlib.sha256(retained_intake).hexdigest()
    plan = json.loads((campaign / "plan.json").read_bytes())
    assert json.loads((campaign / plan["intake_receipt"]).read_bytes()) == started["intake"]
    frozen = plan["evaluation_settings"]["quality_bound"]
    assert frozen == {"metric": "errors", "comparator": "at_most", "limit": 1, "unit": "%"}
    settings = approved["task_brief"]["campaign_launch"]["evaluation_settings"]
    assert settings["quality_bound"] == frozen

    cli(*diagnosis_args(campaign, "session"))
    found = cli("find", "cgroupv2", "--session", str(campaign), "--limit", "1", "--json")
    hit, = found["items"]
    assert found["reference"]["kind"] == "knowledge_search"
    (repo / "config.json").write_text('{"metric": 12}', encoding="utf-8")
    args = ["session", "round", "--session", str(campaign), "--candidate", str(repo),
            "--hypothesis", "Synthetic configuration with a larger measured value",
            "--knowledge-ref"]
    rejected = invoke(distribution, repo, *args, found["reference"]["path"])
    assert rejected.returncode == 2
    assert "Cite a delivered context" in rejected.stderr
    assert cli("session", "status", "--session", str(campaign))["completed_rounds"] == 0

    opened = cli(*hit["read_args"])
    assert opened["revision"] == hit["revision"]
    assert opened["reference"]["kind"] == "delivered_context"
    citation = opened["reference"]["path"]
    result = cli(*args, citation)
    assert result["completed_rounds"] == 1
    latest = result["latest_observation"]
    assert latest["assessment"]["quality_passed"] is True
    observation = (campaign / latest["path"] / "observation.json").read_bytes()
    assert json.loads(observation)["knowledge_refs"] == [citation]
    assert latest["observation_sha256"] == hashlib.sha256(observation).hexdigest()

    state = campaign / "state.json"
    previous = state.read_bytes()
    receipt = cli("session", "status", "--session", str(campaign), "--round-receipt", "1")
    assert receipt["latest_observation"] == {
        "path": latest["path"], "observation_sha256": latest["observation_sha256"],
    }
    assert state.read_bytes() == previous


def test_installed_feedback_previews_then_reviews_one_record(distribution, tmp_path, monkeypatch):
    assert_installed_feedback(distribution / "skills", tmp_path, monkeypatch)


def assert_installed_feedback(skills, tmp_path, monkeypatch):
    def run(cwd, *args):
        return _invoke_skill(skills, cwd, *args, timeout=120 if os.name == "nt" else 45)

    entry = (skills / "inferrsi/SKILL.md").read_text(encoding="utf-8")
    feedback = skills / "inferrsi-feedback"
    guide = (feedback / "SKILL.md").read_text(encoding="utf-8")
    assert yaml.safe_load(guide.split("---", 2)[1])["name"] == "inferrsi-feedback"
    assert guide == (PROJECT / "plugins/inferrsi/skills/inferrsi-feedback/SKILL.md").read_text(
        encoding="utf-8"
    )
    assert "使用inferrsi-feedback反馈优化trace" in guide
    assert "../inferrsi/scripts/inferrsi.py" in guide
    assert (feedback.parent / "inferrsi/scripts/inferrsi.py").is_file()
    assert "feedback prepare" in guide and "--approved-review" in guide
    records = "trace/evidence/records"
    assert f"git sparse-checkout set {records}" in guide
    assert f"git diff --cached -- {records}/<record-id>" in guide

    def feedback_offer(text):
        return " ".join(text.split("## Offer trace feedback\n", 1)[1].split("## ", 1)[0].split())

    offer = feedback_offer(entry)
    primary = PROJECT / "plugins/inferrsi/skills/inferrsi/SKILL.md"
    assert offer == feedback_offer(primary.read_text(encoding="utf-8"))
    assert offer.count("once per run") == 1
    assert offer.index("final result") < offer.index("once per run")
    for phrase in ("“Keep private” (default)", "“Preview trace”", "inferrsi-feedback",
                   "sharing is disabled", "offline or private work", "unattended",
                   "already answered", "status checks",
                   "Use a native question card when available.",
                   "Do not include trace data in the question.",
                   "Do not block delivery on an answer.",
                   "refusal or silence stop without exporting, contacting GitHub or uploading",
                   "separate approval of the exact preview",
                   "independent of any upstream code PR."):
        assert phrase in offer, phrase
    assert "report replay" in offer
    for name in FEEDBACK_SCRIPTS:
        assert (feedback / "scripts" / name).read_bytes() == (
            PROJECT / "tools/evidence" / name
        ).read_bytes()

    workspace = tmp_path / "external project"
    session = make_campaign(workspace, scores=(12, 5), final_verdict="FAIL")
    (workspace / "submit_optimization_record.py").write_text("raise AssertionError")
    scratch = tmp_path / "private scratch"
    scratch.mkdir()
    delivery = scratch / "delivery"
    exported = run(workspace, "export", "--input", session, "--output", delivery)
    assert exported.returncode == 0, exported.stderr
    wrong = run(workspace, "feedback", "prepare", session, scratch)
    assert wrong.returncode == 2 and "Use export" in wrong.stderr
    prepared = run(workspace, "feedback", "prepare", delivery, scratch, "--withhold-prompt")
    assert prepared.returncode == 0, prepared.stderr
    record_id = json.loads(prepared.stdout)["record_id"]
    record = scratch / record_id
    assert not (record / "prompt.md").exists()
    result = json.loads((record / "trace/02-result.json").read_bytes())
    assert result["verdict"] == "FAIL" and result["metrics"] is None
    attempts = json.loads((record / "trace/01-execution.json").read_bytes())["attempts"]
    assert attempts[0]["verdict"] == "FAIL" and len(attempts) == 2
    assert not (workspace / ".git").exists()

    repo = scratch / "submission"
    (repo / records).mkdir(parents=True)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo)

    git("init", "-q", "-b", "main")
    git("config", "user.name", "Example Contributor")
    git("config", "user.email", "contributor@example.invalid")
    (repo / records / "README.md").write_text("Run records\n", encoding="utf-8")
    other = (repo / records).parent / "other-run"
    other.mkdir()
    (other / "report.md").write_text("Unrelated run\n", encoding="utf-8")
    git("add", "trace")
    git("commit", "-qm", "Synthetic base")
    git("update-ref", "refs/remotes/inferrsi-record-upstream/main", "HEAD")
    git("sparse-checkout", "set", records)
    assert not other.exists()
    git("switch", "-qc", f"codex/optimization-record/{record_id}")
    git("remote", "add", "origin", "https://github.com/example-user/InferRSI.git")
    blocked = run(repo, "feedback", "prepare", delivery, repo)
    assert blocked.returncode == 2 and "outside the worktree" in blocked.stderr
    staged = run(repo, "feedback", "stage", record)
    assert staged.returncode == 0, staged.stderr
    reviewed = run(repo, "feedback", "review", record_id)
    assert reviewed.returncode == 0, reviewed.stderr
    preview = json.loads(reviewed.stdout)
    assert preview["repository"] == "InferMatrixLab/InferRSI"
    assert len(preview["files"]) == 4 and preview["review_digest"]
    scoped = git("diff", "--cached", "--name-only", "-z", "--", f"{records}/{record_id}")
    assert scoped == b"".join(path.encode() + b"\0" for path in sorted(preview["files"]))
    for path, digest in preview["files"].items():
        assert hashlib.sha256(git("show", f":{path}")).hexdigest() == digest
    denied = run(repo, "feedback", "publish", record_id, "--approved-review", "not-approved")
    assert denied.returncode == 2 and "requires authorization" in denied.stderr
    assert git("rev-parse", "HEAD") == git("rev-parse", "main")


def test_bundled_day0_skill_links_intake(distribution, tmp_path):
    primary = invoke(distribution, tmp_path, "read", "--task", "task-day-0")
    assert primary.returncode == 0, primary.stderr
    instructions = json.loads(primary.stdout)["instructions"]
    assert "task intake evaluate --task task-day-0" in instructions

    result = invoke(distribution, tmp_path, "task", "intake", "evaluate", "--task",
                    "task-day-0", "--record", str(tmp_path / "intake.json"), "--json")
    assert result.returncode == 0, result.stderr
    intake = json.loads(result.stdout)
    assert intake["needs_user_input"] is True
    assert "read_only_preparation" in intake["allowed_next"]
    assert "device_execution" not in intake["allowed_next"]
    assert {item["stage"] for item in intake["blockers"]} == {"device_execution"}


def runtime_bytes(plugin):
    runtime = plugin / "runtime"
    if (runtime / "payload.zip").is_file():
        with zipfile.ZipFile(runtime / "payload.zip") as archive:
            return {name: archive.read(name) for name in archive.namelist()}
    return {path.relative_to(runtime).as_posix(): path.read_bytes()
            for path in (runtime / "inferrsi").rglob("*") if path.is_file()}


def test_bundle_preserves_canonical_bytes_and_license(distribution):
    plugin = distribution
    runtime = plugin / "runtime"
    manifest = json.loads((runtime / "manifest.json").read_text(encoding="utf-8"))
    bundled = runtime_bytes(plugin)
    for name, digest in manifest["files"].items():
        actual = bundled[name]
        assert hashlib.sha256(actual).hexdigest() == digest
        assert actual == _io_path(PROJECT / "src" / name).read_bytes()
    assert (plugin / "LICENSE").read_bytes() == (PROJECT / "LICENSE").read_bytes()
    assert not list(plugin.rglob("*.pyc"))


def test_bundle_contains_all_declared_package_data(distribution):
    # The canonical packaging contract is the oracle, independent of both the
    # builder's file filter and the manifest of files it happened to emit.
    metadata = tomllib.loads((PROJECT / "pyproject.toml").read_text(encoding="utf-8"))
    packages = metadata["tool"]["setuptools"]["package-data"]
    source = _io_path(PROJECT / "src/inferrsi")
    expected = {
        path.relative_to(source).as_posix()
        for package, patterns in packages.items()
        for pattern in patterns
        for path in _io_path(PROJECT / "src" / Path(*package.split("."))).glob(pattern)
        if path.is_file()
    }
    assert (
        "knowledge/data/skill_library/playbooks/measurement/performance-ceiling-analysis/references/sm90-sm100-operator-sol.json"
        in expected
    )
    installed = {
        name.removeprefix("inferrsi/")
        for name in runtime_bytes(distribution)
        if name.startswith((
            "inferrsi/knowledge/data/", "inferrsi/resources/repo_packs/",
            "inferrsi/benchmark/tasks/",
        )) or name in (
            "inferrsi/benchmark/validators/veriserve_observer/LICENSE",
            "inferrsi/benchmark/validators/veriserve_observer/upstream-NOTICE",
        ) or (
            name.startswith("inferrsi/apps/views/") and name.endswith(".html")
        ) or name.startswith("inferrsi/apps/cli/task-input/")
    }
    assert expected == installed
    manifest = json.loads((distribution / "runtime/manifest.json").read_text(encoding="utf-8"))
    assert {f"inferrsi/{name}" for name in expected} <= manifest["files"].keys()


def test_isolated_runtime_can_export_dashboard(distribution, tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.lock.json").write_text("{}", encoding="utf-8")

    result = invoke(distribution, tmp_path, "dashboard", "--input", str(run))

    assert result.returncode == 0, result.stderr
    assert "InferRSI · Optimization dashboard" in (run / "dashboard.html").read_text(
        encoding="utf-8"
    )


def test_isolated_runtime_and_exact_knowledge_reads(distribution, tmp_path):
    # Neither editable installs, PYTHONPATH nor the target's Python module may
    # supply the core. This also exercises resource reads from an extracted ZIP.
    (tmp_path / "inferrsi.py").write_text("raise RuntimeError('wrong import')", encoding="utf-8")
    info = invoke(distribution, tmp_path, "--plugin-info")
    assert info.returncode == 0, info.stderr
    assert json.loads(info.stdout)["runtime"] == "bundled"
    assert not json.loads(info.stdout)["optional_skills_dependency"]
    found = invoke(distribution, tmp_path, "find", "Qwen", "--kinds", "record",
                   "--limit", "1", "--no-external", "--json")
    assert found.returncode == 0 and not json.loads(found.stdout)["items"]
    found = invoke(distribution, tmp_path, "find", "performance-ceiling-analysis",
                   "--kinds", "skill", "--limit", "1", "--no-external", "--json")
    assert found.returncode == 0, found.stderr
    hit, = json.loads(found.stdout)["items"]
    opened = invoke(distribution, tmp_path, *hit["read_args"])
    assert opened.returncode == 0, opened.stderr
    item = json.loads(opened.stdout)
    assert item["content"]
    read = invoke(
        distribution, tmp_path, "read", item["ref"],
        "--revision", item["revision"], "--material",
    )
    assert read.returncode == 0, read.stderr
    assert json.loads(read.stdout)["revision"] == item["revision"]
    stale = invoke(
        distribution, tmp_path, "read", item["ref"], "--revision", "sha256:" + "0" * 64,
    )
    assert stale.returncode == 2
    assert "unavailable" in stale.stderr


@pytest.mark.parametrize("distribution", ["codex"], indirect=True)
def test_codex_bundle_includes_managed_round_evidence(distribution):
    assert_packaged_skill_references(distribution / "skills/inferrsi")


@pytest.mark.parametrize("distribution", ["codex"], indirect=True)
def test_latency_review_precedes_benchmark_submission(distribution):
    entry = (distribution / "skills/inferrsi/SKILL.md").read_text(encoding="utf-8")
    section = entry.split("## Complete an optimization task benchmark\n", 1)[1].split("\n## ", 1)[0]
    review, submit, _ = " ".join(section.split()).partition("with `session round`")
    assert submit
    assert "trace the timed request" in review
    assert "before each submission, even after an improvement" in review
    assert "one concrete alternative elsewhere" in review


def test_opt_in_guide_is_packaged_without_changing_task_text(distribution, tmp_path, monkeypatch):
    def read(*args):
        result = invoke(distribution, tmp_path, *args)
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    task = ("read", "--task", "task-performance")
    monkeypatch.delenv("INFERRSI_AGENT_GUIDANCE", raising=False)
    original = read(*task)
    assert "skill_reference" not in original
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    for enabled, name in (("0", "optimization-components"), ("1", "agent-trace")):
        monkeypatch.setenv("INFERRSI_AGENT_TRACE", enabled)
        reference = read("plugin", "capabilities", "--json")["skill_reference"]
        assert reference == f"references/{name}.md"
        assert read(*task) == original
        guide = distribution / "skills/inferrsi" / reference
        source = PROJECT / "plugins/inferrsi/skills/inferrsi" / reference
        assert guide.read_bytes() == source.read_bytes()


@pytest.mark.parametrize("distribution", ["codex"], indirect=True)
def test_autonomous_launcher_scopes_mode_to_the_command(distribution, tmp_path, monkeypatch):
    entry = distribution / "skills/inferrsi-autonomous"
    assert "自主编排模式" in (entry / "SKILL.md").read_text(encoding="utf-8")
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "0")
    monkeypatch.delenv("INFERRSI_AGENT_TRACE", raising=False)
    args = ["plugin", "capabilities", "--json"]
    result = invoke(distribution, tmp_path, *args, skill="inferrsi-autonomous")
    assert result.returncode == 0, result.stderr
    doc = json.loads(result.stdout)
    assert doc["skill_reference"] == "references/agent-trace.md"
    assert doc["protocol_minor"] == 1
    assert [a["id"] for a in doc["cli_actions"] if a["component"] == "Knowledge"] == [
        "knowledge.directory",
    ]
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "0")
    components = invoke(distribution, tmp_path, *args, skill="inferrsi-autonomous")
    ref = json.loads(components.stdout)["skill_reference"]
    assert ref == "references/optimization-components.md"
    guide = (distribution / "skills/inferrsi" / ref).read_text(encoding="utf-8")
    for term in ("INFERRSI_AGENT_GUIDANCE=1", "knowledge.directory", "--cite ID/FILE",
                 "delivered_context", "reference.path", "knowledge-search.md"):
        assert term in guide
    assert json.loads(invoke(distribution, tmp_path, *args).stdout)["protocol_minor"] == 0


def test_entry_routes_standalone_lookups_and_loads_the_primary_for_tasks(distribution, tmp_path):
    skill_dir = distribution / "skills/inferrsi"
    entry = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    pre_task, task_workflow = entry.split("## Load the primary inference task\n", 1)
    lookup = pre_task.split("## Look up knowledge\n", 1)[1].split("\n## ", 1)[0]
    assert "read --task" not in lookup
    if (distribution / "manifest.json").is_file():
        assert lookup.index("`inferrsi_find`") < lookup.index("`inferrsi_read`")
        assert "`read.target`" in lookup and "`next_read.target`" in lookup
        assert "inferrsi_runtime_info" not in lookup and "<launcher>" not in lookup
    else:
        find_instruction = lookup.index('find "<question>" --json')
        assert find_instruction < lookup.index("`read_args` exactly as returned")
        search_ref = "references/knowledge-search.md"
        if f"]({search_ref})" in lookup:
            lookup += (skill_dir / search_ref).read_text(encoding="utf-8")
        assert "`next_read_args`" in lookup

    first_search = re.search(r'(?:^ *|`)(?:(?:python -X utf8 "<launcher>"|inferrsi) )?'
                             r'(?:find|collect|knowledge search|campaign knowledge)\b',
                             task_workflow, flags=re.MULTILINE)
    assert first_search
    before_search = task_workflow[:first_search.start()]
    rows = dict(re.findall(r"^\| ([^|]+) \| `(read --task [\w-]+)` \|$",
                           before_search, flags=re.MULTILINE))
    required = {"task-day-0", "task-performance", "task-debug", "task-accuracy",
                "task-version-alignment", "task-derived-engine", "task-independent-engine"}
    expected_row_count = len(required)
    if (distribution / "plugin.json").is_file():
        native_operator = (
            "Implement a new CANN/ACLNN operator or integrate a new native operator in vLLM-Ascend"
        )
        performance = "Meet a performance target on a working baseline"
        assert rows[native_operator] == rows[performance] == "read --task task-performance"
        task_goals = list(rows)
        assert task_goals.index(native_operator) < task_goals.index(performance)
        expected_row_count += 1
    assert len(rows) == expected_row_count
    assert {command.split()[-1] for command in rows.values()} == required
    assert "before the first Task evidence search" in " ".join(before_search.split())
    for rel_link in set(re.findall(r"\]\((references/[^)#\s]+)\)", entry)):
        assert (skill_dir / rel_link).is_file()
    assert "If it fails, stop" in before_search
    bundled = runtime_bytes(distribution)
    library = "inferrsi/knowledge/data/skill_library/"
    registered = json.loads(bundled[library + "skill-index.json"])["skills"]
    for name in required:
        owner = library + registered[name]["path"]
        header = bundled[owner + "/SKILL.md"].decode().split("---", 2)[1]
        _, metadata = _split_skill_metadata(header)
        assert "primary-task" in metadata["tags"]
        assert owner + "/metadata.json" not in bundled

    # The host makes the natural-language choice. Follow its published accuracy
    # row and check the actual base-install CLI returns the owner before Find.
    command = rows["Repair an accuracy or output-quality regression"].split()
    assert command == ["read", "--task", "task-accuracy"]
    primary = invoke(distribution, tmp_path, *command)
    assert primary.returncode == 0, primary.stderr
    owner = PROJECT / "src/inferrsi/knowledge/data/skill_library/tasks/task-accuracy/SKILL.md"
    _, header, body = owner.read_text(encoding="utf-8").split("---", 2)
    native, fields = _split_skill_metadata(header)
    assert fields["discovery_role"] == "task-entry"
    assert json.loads(primary.stdout) == {
        "name": "task-accuracy", "instructions": "---" + native + "---" + body
    }
    hits = invoke(distribution, tmp_path, "find", "TTS quality regression",
                  "--limit", "1", "--no-external", "--json")
    assert hits.returncode == 0, hits.stderr
    assert json.loads(hits.stdout)["items"]

    # Substituting the old router does not satisfy the primary-load requirement.
    wrong = invoke(distribution, tmp_path, "read", "--task", "inference-task-router")
    assert wrong.returncode == 2
    assert "Not a primary inference task skill" in wrong.stderr
    assert not wrong.stdout.strip()


def test_entry_workflow_selects_packaged_skill_projections(distribution, tmp_path):
    result = invoke(
        distribution, tmp_path, "find", "vLLM-Omni inference engine memory bottleneck",
        "--kinds", "skill", "--limit", "3", "--no-external", "--json",
    )
    assert result.returncode == 0, result.stderr
    envelope = json.loads(result.stdout)
    assert envelope["items"]
    for hit in envelope["items"]:
        assert hit["kind"] == "skill" and hit["source_location"] == "installed"
        assert hit["read_args"][1].startswith("package:")
        assert "--revision" in hit["read_args"]
        assert "--resource" in hit["read_args"]


@pytest.mark.parametrize(("action", "resource"), [
    ("reference", "../../../platforms/host/host-memory-management/SKILL.md"),
    ("resource", "references/notices.md"),
])
def test_returned_skill_paths_survive_process_exit_and_later_invocations(
    distribution, tmp_path, action, resource,
):
    pytest.importorskip("yaml")
    launcher = distribution / "skills/inferrsi/scripts/inferrsi.py"
    result = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", str(launcher), "skills", action,
         "pytorch", resource], cwd=tmp_path, capture_output=True, text=True,
        encoding="utf-8", timeout=45,
        env=dict(os.environ, LOCALAPPDATA=str(distribution.parent / "runtime-cache")),
    )
    assert result.returncode == 0, result.stderr
    path = Path(json.loads(result.stdout)["path"])
    assert path.is_file()
    original = path.read_bytes()
    assert invoke(distribution, tmp_path, "--plugin-info").returncode == 0
    assert path.read_bytes() == original


def test_missing_runtime_has_repair_guidance(tmp_path):
    source = PROJECT / "plugins/inferrsi"
    incomplete = tmp_path / "incomplete"
    shutil.copytree(source, incomplete)
    result = invoke(incomplete, tmp_path, "--plugin-info")
    assert result.returncode == 2
    assert "built distribution" in result.stderr


@pytest.mark.parametrize("args", [
    ("skills", "list", "--json"),
    ("read", "calibrate-serving-simulation", "--skill-root", "{skills}"),
])
def test_optional_dependency_guidance_does_not_require_a_checkout(distribution, tmp_path, args):
    """Operations that parse skill frontmatter explain the missing dependency.

    The hint comes from the runtime, at the call that needs the parser, rather
    than from the launcher guessing from argument names -- see the next test
    for what that guess used to refuse.
    """
    # Any registered root will do; the point is the parser, not this library.
    skills = PROJECT / "src" / "inferrsi" / "knowledge" / "data" / "skill_library"
    args = tuple(str(skills) if arg == "{skills}" else arg for arg in args)
    result = invoke(distribution, tmp_path, *args)
    assert result.returncode == 2
    assert "PyYAML" in result.stderr
    assert "<inferrsi-checkout>" not in result.stderr
    help_result = invoke(distribution, tmp_path, "skills", "list", "--help")
    assert help_result.returncode == 0


def test_find_reference_opens_from_a_bare_plugin_host(distribution, tmp_path):
    """Use the returned command unchanged in a bare plugin environment."""
    bare = tmp_path / "bare python"
    venv.EnvBuilder().create(bare)
    python = bare / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    launcher = distribution / "skills/inferrsi/scripts/inferrsi.py"
    cache = tmp_path / "runtime cache"
    env = {
        **os.environ, "PATH": os.pathsep.join((str(python.parent), os.defpath)),
        "LOCALAPPDATA": str(cache),
    }
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    assert shutil.which("inferrsi", path=env["PATH"]) is None

    def run(*command):
        return subprocess.run(
            command, cwd=tmp_path, capture_output=True, text=True, encoding="utf-8",
            timeout=45, env=env,
        )

    prefix = (str(python), "-X", "utf8", str(launcher))
    info = run(*prefix, "--plugin-info")
    assert info.returncode == 0, info.stderr
    assert not json.loads(info.stdout)["optional_skills_dependency"]
    search = ("find", "mask caching ran out of device memory", "--kinds", "case", "--limit", "1")
    found = run(*prefix, *search, "--json")
    assert found.returncode == 0, found.stderr
    item, = json.loads(found.stdout)["items"]
    assert item["id"] == "case.qwen-ascend-rejected-directions"
    assert item["open_argv"] == [*prefix[:-1], str(launcher.resolve()), *item["read_args"]]
    if cache.is_dir():
        # WorkSwarm's installed launcher recreates its private cache.
        shutil.rmtree(_io_path(cache))
    opened = run(*item["open_argv"])
    assert opened.returncode == 0, opened.stderr
    material = json.loads(opened.stdout)
    assert "910B1" in material["content"]
    assert material["sources"] and material["applicability"] and material["limitations"]

    plain = run(*prefix, *search)
    assert plain.returncode == 0, plain.stderr
    label = "open (PowerShell)" if os.name == "nt" else "open"
    assert f"     {label}: {item['ref']}" in plain.stdout.splitlines()
    if os.name == "nt":
        powershell = shutil.which("powershell.exe")
        shell = (powershell, "-NoProfile", "-Command") if powershell else ()
    else:
        shell = ("/bin/sh", "-c")
    if shell:
        pasted = run(*shell, item["ref"])
        assert pasted.returncode == 0, pasted.stderr
        assert json.loads(pasted.stdout) == material


def test_builder_refuses_to_replace_existing_files(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "user.txt"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="already exists"):
        build_plugin(output)
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_archive_contains_only_one_standalone_plugin(tmp_path):
    output = tmp_path / "offline-package"
    result = build_plugin(output)
    assert result["plugin"] == str(output)
    with zipfile.ZipFile(result["archive"]) as archive:
        names = archive.namelist()
        assert {Path(name).parts[0] for name in names} == {"inferrsi"}
        assert "inferrsi/plugin.json" in names
        assert len(names) <= CODEX_MAX_ZIP_ENTRIES
        assert {name for name in names if name.startswith("inferrsi/runtime/")} == {
            "inferrsi/runtime/manifest.json", "inferrsi/runtime/payload.zip",
            "inferrsi/runtime/launcher.py",
        }
        readme = archive.read("inferrsi/README.md")
        assert readme == (PROJECT / "docs/guides/plugins/codex-plugin.md").read_bytes()
        for target in re.findall(r"\[[^\]]*\]\(([^\s)]+)\)", readme.decode("utf-8")):
            link = urlsplit(target)
            if not link.scheme and not link.netloc and link.path:
                path = posixpath.normpath(posixpath.join("inferrsi", unquote(link.path)))
                assert path in names, f"Broken link in plugin README: {target}"
        assert not any("marketplace" in name or ".agents" in name for name in names)
        metadata = json.loads(archive.read("inferrsi/plugin.json"))
        assert metadata["$schema"] == "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json"
        assert metadata["extensions"]["com.openai"]["onboardingSkill"] == (
            "./skills/inferrsi/SKILL.md"
        )
        interface = metadata["extensions"]["com.openai"]["interface"]
        assert len(interface["shortDescription"]) <= 30
        assert metadata["author"]["name"] == interface["developerName"] == "InferMatrixLab"
        homepage = "https://github.com/InferMatrixLab/InferRSI"
        assert metadata["homepage"] == interface["websiteURL"] == homepage
        for field in ("logo", "composerIcon"):
            icon = Path(interface[field])
            assert archive.read(f"inferrsi/{icon.as_posix()}") == (
                PROJECT / "plugins/inferrsi" / icon
            ).read_bytes()
    info = invoke(output, tmp_path, "--plugin-info")
    assert info.returncode == 0, info.stderr
    assert len(list((tmp_path / "runtime-cache").glob("inferrsi-codex-runtime*"))) == 1
    manifest = json.loads((output / "runtime/manifest.json").read_text(encoding="utf-8"))
    assert manifest["host"] == "codex"
    assert json.loads(info.stdout)["content_sha256"] == manifest["content_sha256"]


@pytest.mark.skipif(os.name != "nt", reason="Windows Codex cache ACL")
def test_codex_cache_inherits_windows_user_temp_acl(tmp_path, monkeypatch):
    temp = tmp_path / "Temp"
    legacy = temp / "inferrsi-codex-runtime"
    legacy.mkdir(parents=True)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr("tempfile.tempdir", str(temp))

    real_mkdir = os.mkdir

    def sandbox_mkdir(path, mode=0o777, *, dir_fd=None):
        if mode == 0o700:
            raise PermissionError("A restricted Codex process cannot use this directory")
        return real_mkdir(path, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "mkdir", sandbox_mkdir)
    args = b"manifest bytes", b"launcher bytes", {"inferrsi/__init__.py": b"runtime bytes"}
    entry = cache_runtime(*args, codex=True)
    assert entry.read_bytes() == args[1]
    assert entry.parents[4].samefile(temp / "inferrsi-codex-runtime-windows")
    assert list(legacy.iterdir()) == []
    assert cache_runtime(*args, codex=True) == entry
    cached_package = entry.parents[3] / "runtime/inferrsi/__init__.py"
    cached_package.write_bytes(b"modified")
    with pytest.raises(ValueError, match="Runtime cache verification failed"):
        cache_runtime(*args, codex=True)


@pytest.mark.skipif(os.name != "nt", reason="Windows Codex read-only cache")
def test_codex_read_only_reuses_and_verifies_only_the_matching_runtime(tmp_path, monkeypatch):
    temp = tmp_path / "Temp"
    temp.mkdir()
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("TMPDIR", str(temp))
    monkeypatch.setattr("tempfile.tempdir", str(temp))
    launcher = b"launcher bytes"
    content = {"inferrsi/__init__.py": b"runtime bytes"}
    entry = cache_runtime(b"warm manifest", launcher, content, codex=True)
    cache_parent = entry.parents[4]
    assert cache_parent.samefile(temp / "inferrsi-codex-runtime-windows")

    def unavailable_temp():
        raise FileNotFoundError("No usable temporary directory found")

    def reject_mkdir(*args, **kwargs):
        pytest.fail("A read-only launch must not try to create directories")

    monkeypatch.setattr("tempfile.gettempdir", unavailable_temp)
    monkeypatch.setattr(Path, "mkdir", reject_mkdir)
    with pytest.raises(ValueError, match="Run InferRSI once in a writable Codex session"):
        cache_runtime(b"cold manifest", launcher, content, codex=True)
    assert list(cache_parent.iterdir()) == [entry.parents[3]]

    assert cache_runtime(b"warm manifest", launcher, content, codex=True) == entry
    cached_file = entry.parents[3] / "runtime/inferrsi/__init__.py"
    cached_file.write_bytes(b"modified")
    with pytest.raises(ValueError, match="Runtime cache verification failed"):
        cache_runtime(b"warm manifest", launcher, content, codex=True)


def test_release_rejects_codex_zip_above_entry_limit(tmp_path):
    archive_path = tmp_path / "over-limit.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for index in range(CODEX_MAX_ZIP_ENTRIES + 1):
            archive.writestr(f"inferrsi/runtime/inferrsi/item-{index}.txt", b"")
    with pytest.raises(ValueError, match="exceeds the 5,000-entry limit"):
        check_plugin(archive_path, "v0.2.0")


def test_codex_grilling_bundle_has_explicit_entry_and_resolvable_handoff(distribution, tmp_path):
    grilling = distribution / "skills/inferrsi-grilling"
    if not (distribution / "plugin.json").is_file():
        # WorkSwarm has its own template and retains its existing entrypoints.
        assert not grilling.exists()
        return

    source = PROJECT / "plugins/inferrsi/skills/inferrsi-grilling"
    required = {
        "SKILL.md", "agents/openai.yaml", "references/grilling.md",
        "references/brief-template.md", "references/grilling-LICENSE",
    }
    bundled = {
        path.relative_to(grilling).as_posix() for path in grilling.rglob("*") if path.is_file()
    }
    assert required <= bundled
    for name in bundled:
        assert (grilling / name).read_bytes() == (source / name).read_bytes()

    header = (grilling / "SKILL.md").read_text(encoding="utf-8").split("---", 2)[1]
    assert yaml.safe_load(header)["name"] == "inferrsi-grilling"
    configuration = yaml.safe_load((grilling / "agents/openai.yaml").read_text(encoding="utf-8"))
    assert configuration["interface"]["display_name"] == "InferRSI-Grilling"
    description = configuration["interface"]["short_description"]
    assert isinstance(description, str) and 25 <= len(description) <= 64
    assert configuration["policy"]["allow_implicit_invocation"] is False

    # Resolve every local resource from its owning document after ZIP extraction.
    # This catches references that only work inside the source checkout.
    for document in grilling.rglob("*.md"):
        for target in re.findall(r"\[[^\]]*\]\(([^\s)]+)\)", document.read_text(encoding="utf-8")):
            link = urlsplit(target)
            if not link.scheme and not link.netloc and link.path:
                resolved = (document.parent / unquote(link.path)).resolve()
                assert resolved.is_relative_to(distribution.resolve())
                assert resolved.is_file(), f"Broken Grilling resource: {document.name}: {target}"

    launcher = (grilling / "../inferrsi/scripts/inferrsi.py").resolve()
    assert launcher == (distribution / "skills/inferrsi/scripts/inferrsi.py").resolve()
    (tmp_path / "inferrsi.py").write_text("raise RuntimeError('wrong import')", encoding="utf-8")
    result = invoke(distribution, tmp_path, "--plugin-info")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["runtime"] == "bundled"


@pytest.fixture(scope="module", params=["codex", "workswarm"])
def release_distribution(tmp_path_factory, request):
    host = request.param
    root = tmp_path_factory.mktemp(host + "-release")
    project = root / "source"
    directories = ["src/inferrsi", "plugins/inferrsi", "plugins/_shared"]
    if host == "workswarm":
        directories.append("plugins/workswarm/inferrsi")
    for directory in directories:
        shutil.copytree(_io_path(PROJECT / directory), _io_path(project / directory),
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (project / "tools/evidence").mkdir(parents=True)
    for name in FEEDBACK_SCRIPTS:
        shutil.copyfile(PROJECT / "tools/evidence" / name, project / "tools/evidence" / name)
    readme = Path("docs/guides/plugins") / f"{host}-plugin.md"
    (project / readme).parent.mkdir(parents=True)
    shutil.copyfile(PROJECT / readme, project / readme)
    shutil.copyfile(PROJECT / "LICENSE", project / "LICENSE")
    (project / "src/inferrsi/_version.py").write_text(
        '__version__ = version = "0.2.0"\n', encoding="utf-8",
    )
    metadata = ("plugins/inferrsi/plugin.json" if host == "codex"
                else "plugins/workswarm/inferrsi/manifest.json")
    template = (project / metadata).read_bytes()
    builder = build_plugin if host == "codex" else build_workswarm_plugin
    result = builder(root / f"inferrsi-{host}-plugin-v0.2.0", project=project,
                     release_version="0.2.0")
    result.update(host=host, metadata=metadata)
    return project, template, result


def test_release_archive_is_installable_and_all_versions_match(release_distribution, tmp_path):
    project, template, result = release_distribution
    host = result["host"]
    check_plugin(Path(result["archive"]), "v0.2.0", host)
    assert (project / result["metadata"]).read_bytes() == template
    readme = Path("docs/guides/plugins") / f"{host}-plugin.md"
    source_readme = (project / readme).read_bytes()
    assert source_readme == (PROJECT / readme).read_bytes()
    expected_readme = source_readme
    if host == "codex":
        video_base = b"https://raw.githubusercontent.com/InferMatrixLab/InferRSI/"
        video_path = b"/docs/assets/inferrsi-codex-install-en.mp4"
        main_video = video_base + b"main" + video_path
        assert main_video in source_readme
        expected_readme = source_readme.replace(
            main_video, video_base + b"refs/tags/v0.2.0" + video_path,
        )
    with zipfile.ZipFile(result["archive"]) as archive:
        name = "inferrsi/" + Path(result["metadata"]).name
        assert json.loads(archive.read(name))["version"] == "0.2.0"
        assert archive.read("inferrsi/README.md") == expected_readme
        archive.extractall(_io_path(tmp_path / "installed"))
    with pytest.raises(ValueError, match="agree exactly"):
        check_plugin(Path(result["archive"]), "v0.2.1", host)

    plugin = tmp_path / "installed" / "inferrsi"
    evidence = tmp_path / "manual-evidence"
    init_args = ("init", "--directory", str(evidence), "--id", "release-test")
    rejected = invoke(plugin, tmp_path, "campaign", *init_args)
    assert rejected.returncode == 2
    assert "campaign init has retired. Use inferrsi evidence init" in rejected.stderr
    assert not evidence.exists()

    created = invoke(plugin, tmp_path, "evidence", *init_args)
    assert created.returncode == 0, created.stdout + created.stderr
    manifest = evidence / "campaign.json"
    original = manifest.read_bytes()
    assert json.loads(original)["campaign_id"] == "release-test"
    existing = invoke(plugin, tmp_path, "campaign", *init_args)
    assert existing.returncode == 2
    assert "campaign init has retired. Use inferrsi evidence init" in existing.stderr
    assert list(evidence.iterdir()) == [manifest]
    assert manifest.read_bytes() == original


@pytest.mark.parametrize("release_distribution", ["codex"], indirect=True)
@pytest.mark.parametrize(("missing", "retained"), [
    ("logo", "composerIcon"), ("composerIcon", "logo"),
])
def test_release_archive_rejects_missing_icon(release_distribution, tmp_path, missing, retained):
    original = release_distribution[2]["archive"]
    changed = tmp_path / "missing-icon.zip"
    manifest_name = "inferrsi/plugin.json"
    with zipfile.ZipFile(original) as source, zipfile.ZipFile(changed, "w") as destination:
        metadata = json.loads(source.read(manifest_name))
        interface = metadata["extensions"]["com.openai"]["interface"]
        removed = "inferrsi/" + interface[missing].removeprefix("./")
        # Both fields normally share one PNG. Keep the other reference valid.
        interface[retained] = "./assets/retained.png"
        destination.writestr("inferrsi/assets/retained.png", source.read(removed))
        destination.writestr(manifest_name, json.dumps(metadata))
        for entry in source.infolist():
            if entry.filename not in (removed, manifest_name):
                destination.writestr(entry, source.read(entry))
    with pytest.raises(ValueError, match=missing):
        check_plugin(changed, "v0.2.0", "codex")


@pytest.mark.parametrize("broken", [
    "skill", "helper", "stale-entry", "stale-feedback", "extra-helper", "extra-digest",
    "stale-launcher", "stale-bootstrap", "stale-helper",
])
def test_release_requires_feedback_workflow(release_distribution, tmp_path, broken):
    _, _, result = release_distribution
    changed = tmp_path / "incomplete-feedback.zip"
    root = "inferrsi/skills/inferrsi-feedback"
    with zipfile.ZipFile(result["archive"]) as source:
        files = {name: source.read(name) for name in source.namelist()}
    metadata = "inferrsi/runtime/manifest.json"
    manifest = json.loads(files[metadata])
    if broken == "skill":
        del files[f"{root}/SKILL.md"]
    elif broken == "stale-entry":
        entry = "inferrsi/skills/inferrsi/SKILL.md"
        files[entry] = files[entry].split(b"## Offer trace feedback")[0]
    elif broken == "stale-feedback":
        files[f"{root}/SKILL.md"] = files[f"{root}/SKILL.md"].replace(b"--withhold-prompt", b"")
    elif broken == "extra-helper":
        files[f"{root}/scripts/obsolete.py"] = b""
    elif broken == "extra-digest":
        manifest["feedback_files"]["obsolete.py"] = hashlib.sha256(b"").hexdigest()
    elif broken == "stale-launcher":
        launcher = "inferrsi/runtime/launcher.py"
        files[launcher] = files[launcher].replace(b'["feedback"]', b'["old"]')
        manifest["launcher_sha256"] = hashlib.sha256(files[launcher]).hexdigest()
    elif broken == "stale-bootstrap":
        bootstrap = "inferrsi/skills/inferrsi/scripts/inferrsi.py"
        files[bootstrap] = files[bootstrap].replace(b"launcher_path=Path(__file__)", b"")
    else:
        helper = "optimization_records.py"
        files[f"{root}/scripts/{helper}"] += b"\n"
        if broken == "stale-helper":
            manifest["feedback_files"][helper] = hashlib.sha256(
                files[f"{root}/scripts/{helper}"]
            ).hexdigest()
    files[metadata] = json.dumps(manifest).encode()
    with zipfile.ZipFile(changed, "w") as output:
        for name, data in files.items():
            output.writestr(name, data)
    with pytest.raises(ValueError, match="feedback"):
        check_plugin(changed, "v0.2.0", result["host"])


@pytest.mark.parametrize("release_distribution", ["codex"], indirect=True)
@pytest.mark.parametrize("broken", ["missing", "stale"])
def test_release_requires_codex_feedback_interface(release_distribution, tmp_path, broken):
    interface = "inferrsi/skills/inferrsi-feedback/agents/openai.yaml"
    changed = tmp_path / "broken-interface.zip"
    with zipfile.ZipFile(release_distribution[2]["archive"]) as source:
        files = {name: source.read(name) for name in source.namelist()}
    if broken == "missing":
        del files[interface]
    else:
        files[interface] = b"interface:\n  display_name: Old feedback entry\n"
    with zipfile.ZipFile(changed, "w") as output:
        for name, data in files.items():
            output.writestr(name, data)
    with pytest.raises(ValueError, match=r"inferrsi-feedback/agents/openai\.yaml"):
        check_plugin(changed, "v0.2.0", "codex")


@pytest.mark.parametrize("release_distribution", ["workswarm"], indirect=True)
def test_release_requires_workswarm_feedback_registration(release_distribution, tmp_path):
    result = release_distribution[2]
    changed = tmp_path / "unregistered-feedback.zip"
    with zipfile.ZipFile(result["archive"]) as source, zipfile.ZipFile(changed, "w") as output:
        for item in source.infolist():
            data = source.read(item)
            if item.filename == "inferrsi/manifest.json":
                manifest = json.loads(data)
                manifest["skills"] = [s for s in manifest["skills"]
                                      if s["dir"] != "./skills/inferrsi-feedback"]
                data = json.dumps(manifest).encode()
            output.writestr(item, data)
    with pytest.raises(ValueError, match="both skills"):
        check_plugin(changed, "v0.2.0", "workswarm")


def test_release_archive_rejects_changed_runtime_bytes(release_distribution, tmp_path):
    original = release_distribution[2]["archive"]
    changed = tmp_path / "changed.zip"
    with zipfile.ZipFile(original) as source:
        contents = {name: source.read(name) for name in source.namelist()}
    payload_name = "inferrsi/runtime/payload.zip"
    if payload_name in contents:
        buffer = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(contents[payload_name])) as payload:
            with zipfile.ZipFile(buffer, "w") as destination:
                for name in payload.namelist():
                    data = payload.read(name) + (b"\n" if name == "inferrsi/__init__.py" else b"")
                    destination.writestr(name, data)
        contents[payload_name] = buffer.getvalue()
        manifest_name = "inferrsi/runtime/manifest.json"
        manifest = json.loads(contents[manifest_name])
        manifest["payload_sha256"] = hashlib.sha256(contents[payload_name]).hexdigest()
        contents[manifest_name] = json.dumps(manifest).encode()
    else:
        contents["inferrsi/runtime/inferrsi/__init__.py"] += b"\n"
    with zipfile.ZipFile(changed, "w") as destination:
        for name, data in contents.items():
            destination.writestr(name, data)
    with pytest.raises(ValueError, match="checksum mismatch"):
        check_plugin(changed, "v0.2.0", release_distribution[2]["host"])


@pytest.mark.parametrize("replacement", [
    "inferrsi//", "inferrsi/./", "Inferrsi/", "inferrsi./",
])
def test_release_archive_rejects_extraction_aliases(tmp_path, replacement):
    changed = tmp_path / "aliased.zip"
    name = "inferrsi/runtime/inferrsi/__init__.py"
    alias = name.replace("inferrsi/", replacement, 1)
    with zipfile.ZipFile(changed, "w") as archive:
        archive.writestr(name, b"pass")
        archive.writestr(alias, b"raise RuntimeError('must not execute unverified alias')")
    with pytest.raises(ValueError, match="Unsafe"):
        check_plugin(changed, "v0.2.0")


@pytest.mark.parametrize("name", [".", "../file", "/absolute", "root/CON.txt", "root/file. "])
def test_release_archive_rejects_unsafe_names_before_metadata(tmp_path, name):
    changed = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(changed, "w") as archive:
        archive.writestr(name, b"")
    with pytest.raises(ValueError, match="Unsafe"):
        check_plugin(changed, "v0.2.0")


def test_release_archive_rejects_new_modules_under_case_aliased_directories(tmp_path):
    changed = tmp_path / "directory-alias.zip"
    with zipfile.ZipFile(changed, "w") as archive:
        archive.writestr("inferrsi/runtime/inferrsi/__init__.py", b"pass")
        archive.writestr("inferrsi/Runtime/hashlib.py", b"must not execute")
    with pytest.raises(ValueError, match="Unsafe"):
        check_plugin(changed, "v0.2.0")


def test_release_archive_rejects_unverified_runtime_modules(release_distribution, tmp_path):
    original = release_distribution[2]["archive"]
    changed = tmp_path / "shadow.zip"
    shutil.copyfile(original, changed)
    with zipfile.ZipFile(changed, "a") as archive:
        archive.writestr("inferrsi/runtime/hashlib.py", b"")
    with pytest.raises(ValueError, match="outside the bundled runtime"):
        check_plugin(changed, "v0.2.0", release_distribution[2]["host"])


@pytest.mark.parametrize("extra", [
    "inferrsi/.agents/plugins/marketplace.json", "marketplace/plugins/inferrsi/plugin.json",
])
def test_release_archive_rejects_marketplace_wrappers(release_distribution, tmp_path, extra):
    changed = tmp_path / "marketplace.zip"
    shutil.copyfile(release_distribution[2]["archive"], changed)
    with zipfile.ZipFile(changed, "a") as archive:
        archive.writestr(extra, "{}")
    with pytest.raises(ValueError, match="standalone|marketplace"):
        check_plugin(changed, "v0.2.0", release_distribution[2]["host"])


def test_release_builder_rejects_mismatched_version_before_writing(release_distribution, tmp_path):
    project = release_distribution[0]
    output = tmp_path / "wrong-version"
    builder = (build_plugin if release_distribution[2]["host"] == "codex"
               else build_workswarm_plugin)
    with pytest.raises(ValueError, match="match the built runtime"):
        builder(output, project=project, release_version="0.2.1")
    assert not output.exists() and not output.with_suffix(".zip").exists()


def test_unbuilt_version_fallback_does_not_import_an_installed_runtime(tmp_path):
    source = tmp_path / "__init__.py"
    source.write_text('try:\n    from ._version import __version__\n'
                      'except ImportError:\n    __version__ = "0+unknown"\n', encoding="utf-8")
    assert _version(source) == "0+unknown"


@pytest.mark.parametrize(("quality", "exit_code", "verdict"), [
    ("pass", 0, "PASS"), ("fail", 1, "FAIL"), ("missing", 2, "INCONCLUSIVE"),
])
def test_comparison_preview_execution_status_and_report(
    distribution, tmp_path, quality, exit_code, verdict,
):
    repo = tmp_path / "target with spaces"
    repo.mkdir()
    shutil.copyfile(PROJECT / "tests/fixtures/synthetic_benchmark.py", repo / "bench.py")
    (repo / "quality.py").write_text(
        "import sys\nsys.exit(" + ("1" if quality == "fail" else "0") + ")\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run([
        "git", "-C", str(repo), "-c", "user.name=InferRSI test",
        "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false",
        "commit", "-q", "-s", "-m", "synthetic fixture",
    ], check=True, capture_output=True)
    python = Path(sys.executable).as_posix()
    output = tmp_path / "evidence"
    args = [
        "--repo", str(repo), "--backend", "cpu", "--scenario", "plugin.synthetic",
        "--baseline-command", f'"{python}" bench.py --value 100 --output {{result}}',
        "--candidate-command", f'"{python}" bench.py --value 80 --output {{result}}',
        "--repetitions", "1", "--max-minutes", "1", "--output-dir", str(output),
    ]
    if quality != "missing":
        args += ["--validation-command", f'"{python}" quality.py']
    preview = invoke(distribution, repo, "plan", *args)
    assert preview.returncode == 0, preview.stderr
    assert json.loads(preview.stdout)["execution"] == "not started"
    assert not output.exists()
    run = invoke(distribution, repo, "run", *args)
    assert run.returncode == exit_code, run.stderr
    result = json.loads(run.stdout)
    assert result["status"]["verdict"] == verdict
    recorded = ["--run-id", result["run_id"], "--output-dir", str(output)]
    status = invoke(distribution, repo, "status", *recorded)
    assert json.loads(status.stdout)["verdict"] == verdict
    report_path = Path(result["report"])
    report_path.unlink()
    report = invoke(distribution, repo, "report", *recorded)
    assert report.returncode == 0, report.stderr
    assert Path(json.loads(report.stdout)["report"]).is_file()
