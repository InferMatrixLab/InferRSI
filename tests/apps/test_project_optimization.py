"""Real command integration of shared rounds; metric values are synthetic controls."""

import json
import os
import subprocess
import sys
from math import nextafter
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.views.dashboard import dashboard_snapshot, render_dashboard
from inferrsi.harness.manager import read_session_records
from tests.fixtures.campaign_intake import approved_start, preparation_arguments
from tests.fixtures.diagnosis import diagnosis_args
from tests.fixtures.search_profiler import fake_msprof as fake_msprof
from tests.fixtures.session_process import kill_controller, target_python
from tests.fixtures.target_review import calibrated_start


@pytest.fixture
def project(tmp_path):
    repo = tmp_path / "project"
    repo.mkdir()
    (repo / "engine.py").write_text("def compute(x):\n    return x * 2\n", encoding="utf-8")
    (repo / "config.json").write_text('{"metric": 10}', encoding="utf-8")
    protocol = tmp_path / "protocol"
    protocol.mkdir()
    (protocol / "measure.py").write_text(
        "import json, sys\nfrom pathlib import Path\n"
        "config = json.loads((Path(sys.argv[1])/'config.json').read_text())\n"
        "Path(sys.argv[2]).write_text(json.dumps({'metric':config['metric']}))\n",
        encoding="utf-8",
    )
    (protocol / "quality.py").write_text(
        "import json, runpy, sys\nfrom pathlib import Path\n"
        "compute = runpy.run_path(str(Path(sys.argv[1])/'engine.py'))['compute']\n"
        "result = {'correct':compute(16)==32,'dataset':'fixture-exact-v1'}\n"
        "Path(sys.argv[2]).write_text(json.dumps(result))\n",
        encoding="utf-8",
    )
    instructions = tmp_path / "task.md"
    instructions.write_text("Synthetic integration fixture; preserve compute outputs.",
                            encoding="utf-8")
    return repo, protocol, instructions, tmp_path / "campaign"


def start_arguments(project, *, direction="maximize", mode="up_to", comparison="abba", extra=()):
    repo, protocol, instructions, root = project
    return calibrated_start([
        "session", "start", "project", "--directory", str(root), "--repo", str(repo),
        "--include", "engine.py", "--include", "config.json", "--protocol", str(protocol),
        "--instructions", str(instructions),
        "--measure-command",
        '"{python}" "{protocol}/measure.py" "{candidate}" "{result}"',
        "--quality-command", '"{python}" "{protocol}/quality.py" "{candidate}" "{result}"',
        "--metric-key", "metric", "--metric-unit", "synthetic-units", "--direction", direction,
        "--quality-benchmark", "fixture-exact-v1", "--quality-key", "correct",
        "--scope", "synthetic-software-control",
        "--repetitions", "2", "--warmups", "1", "--min-improvement-pct", "1",
        "--rounds", "3", "--round-mode", mode, "--max-minutes", "5",
        "--evaluation-timeout-seconds", "20",
        *(["--comparison", comparison] if comparison is not None else []), *extra,
    ])


def start(project, capsys, *, direction="maximize", mode="up_to", extra=()):
    args = start_arguments(project, direction=direction, mode=mode, extra=extra)
    assert main(approved_start(args)) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["working_candidate"] == str(project[0])
    assert result["next_action"] == "record_bottleneck_diagnosis"
    assert main(diagnosis_args(project[3], "session")) == 0
    capsys.readouterr()
    return result


def submit(project, capsys, metric):
    repo, _, _, root = project
    (repo / "config.json").write_text(json.dumps({"metric": metric}), encoding="utf-8")
    code = main(["session", "round", "--directory", str(root), "--candidate", str(repo),
                 "--hypothesis", "Synthetic candidate with declared configuration change"])
    return code, json.loads(capsys.readouterr().out)


def test_read_verified_receipt_for_an_earlier_round(project, capsys):
    _, _, _, root = project
    start(project, capsys)
    _, first = submit(project, capsys, 12)
    _, second = submit(project, capsys, 14)
    assert first["completed_rounds"] == 1 and second["completed_rounds"] == 2
    state = (root / "state.json").read_bytes()
    args = ["session", "status", "--session", str(root), "--round-receipt"]
    assert main([*args, "1"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    observation = first["latest_observation"]
    assert receipt == {
        "session": str(root), "completed_rounds": 1,
        "latest_observation": {key: observation[key] for key in (
            "path", "observation_sha256",
        )},
        "knowledge_selection": "unknown", "knowledge_uses": [],
    }
    assert (root / "state.json").read_bytes() == state
    for invalid in ("0", "3"):
        with pytest.raises(SystemExit):
            main([*args, invalid])
        assert "Select a completed round" in capsys.readouterr().err

    (root / observation["path"] / "observation.json").write_text("{}")
    with pytest.raises(SystemExit):
        main([*args, "1"])
    assert "Retained assessment record changed" in capsys.readouterr().err


@pytest.mark.parametrize("static_check", [False, True])
def test_ab_ba_round_uses_target_dependencies(project, tmp_path, capsys, monkeypatch, static_check):
    python = target_python(tmp_path, monkeypatch)
    for name in ("measure.py", "quality.py"):
        path = project[1] / name
        path.write_text(
            "from session_target_dependency import VALUE\nassert VALUE == 2\n"
            "from session_inherited_dependency import VALUE\nassert VALUE == 3\n"
            + path.read_text(encoding="utf-8"), encoding="utf-8",
        )
    extra = ["--python", str(python)]
    if static_check:
        extra.append("--candidate-static-check")
    start(project, capsys, extra=extra)
    code, view = submit(project, capsys, 12)
    assert code == 0
    assert view["latest_observation"]["assessment"]["verdict"] == "PASS"
    if static_check:
        assert view["latest_observation"]["static_check"]["status"] == "clear"


@pytest.mark.parametrize("drift", ["after_scan", "before_worker"])
def test_static_round_fails_before_running_changed_frozen_protocol(
    project, tmp_path, capsys, monkeypatch, drift,
):
    from inferrsi.harness.manager import _round_worker, _static_round

    root = project[3]
    start(project, capsys, extra=["--candidate-static-check"])
    marker = tmp_path / "changed-validator-ran"
    measure = root / "frozen/protocol/measure.py"

    def change_protocol():
        measure.chmod(0o644)
        measure.write_text(
            "from pathlib import Path\n"
            f"Path({str(marker)!r}).touch()\n" + measure.read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    scan, dispatch = _static_round.scan, _round_worker.dispatch

    def change_after_scan(*args):
        result = scan(*args)
        assert result["status"] == "clear"
        change_protocol()
        return result

    def change_before_worker(*args):
        change_protocol()
        return dispatch(*args)

    if drift == "after_scan":
        monkeypatch.setattr(_static_round, "scan", change_after_scan)
    else:
        monkeypatch.setattr(_round_worker, "dispatch", change_before_worker)
    _, view = submit(project, capsys, 12)
    assert view["state"] == "blocked"
    assert "Frozen task resources changed" in view["integrity_error"]
    record, = json.loads((root / "state.json").read_bytes())["rounds"]
    attempt = root / record["path"]
    assert json.loads((attempt / "static-check.json").read_bytes())["status"] == "clear"
    assert not list(attempt.glob("execution/launch-*.json"))
    assert not marker.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="requires a Linux process-group observation")
def test_killed_controller_keeps_second_step_unconfirmed(project, tmp_path, capsys):
    repo, protocol, _, root = project
    marker, release = tmp_path / "second-step-started", tmp_path / "release-second-step"
    # The baseline quality check finishes before the candidate's quality check.
    quality = protocol / "quality.py"
    quality.write_text(quality.read_text(encoding="utf-8") + (
        "import time\n"
        "if Path(sys.argv[1]).name == 'candidate':\n"
        f"    with Path({str(marker)!r}).open('a') as stream:\n"
        "        stream.write('candidate\\n')\n"
        "    deadline = time.monotonic() + 30\n"
        f"    while not Path({str(release)!r}).exists() and time.monotonic() < deadline:\n"
        "        time.sleep(0.02)\n"
    ), encoding="utf-8")
    start(project, capsys)
    (repo / "config.json").write_text('{"metric": 12}', encoding="utf-8")
    args = ["session", "round", "--directory", str(root), "--candidate", str(repo),
            "--hypothesis", "Candidate with a larger measured value"]
    driver = "import sys; from inferrsi.apps.cli import main; sys.exit(main(sys.argv[1:]))"
    try:
        kill_controller(driver, args, marker)
        attempt, = (root / "rounds/round-01").iterdir()
        launches = list((attempt / "execution").glob("launch-*.json"))
        assert len(launches) == 2
        statuses = {json.loads(path.read_bytes())["state"] for path in launches}
        assert statuses in ({"ended", "intent"}, {"ended", "launched"})
        recover = ["session", "recover", "--directory", str(root)]
        for _ in range(2):
            assert main(recover) == 2
            view = json.loads(capsys.readouterr().out)
            assert view["completed_rounds"] == 1 and view["state"] == "blocked"
            assert len(view["cleanup_unconfirmed"]["stages"]) == 1
        assert marker.read_text(encoding="utf-8").splitlines() == ["candidate"]
        assert not (attempt / "execution/execution.json").exists()
        assert not (root / "recoveries").exists()
    finally:
        release.touch()


def test_project_lifecycle_never_imports_benchmark(project):
    """Reject any Benchmark import in a fresh process, including the CLI entry."""
    repo, _, _, root = project
    script = """
import contextlib, importlib.abc, io, json, sys
from pathlib import Path
class NoBenchmark(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in ('inferrsi.benchmark', 'inferrsi.apps.workflows.benchmark_operations') or (
            fullname.startswith('inferrsi.benchmark.')
        ):
            raise AssertionError('Ordinary optimization imported ' + fullname)
sys.meta_path.insert(0, NoBenchmark())
from inferrsi.apps.cli import main
from inferrsi.harness.manager import read_session_records
config = json.loads(sys.stdin.read())
assert main(config['start']) == 0
Path(config['repo'], 'config.json').write_text('{"metric":20}', encoding='utf-8')
for command in config['commands']:
    if command[0] == 'find':
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            assert main(command) == 0
        assert main(json.loads(output.getvalue())['items'][0]['read_args']) == 0
    else:
        assert main(command) == 0
plan, state, summary = read_session_records(Path(config['root']))
assert not any(name.startswith('benchmark/') for name in plan['runtime_identity'])
assert state['final']['assessment']['verdict'] == 'PASS'
assert summary['optimization_speedup'] == 2
assert summary['completed_rounds'] == 1
"""
    commands = [
        diagnosis_args(root, "session"),
        ["find", "cgroupv2", "--session", str(root), "--limit", "1", "--json"],
        ["session", "round", "--directory", str(root), "--candidate", str(repo),
         "--hypothesis", "Synthetic configuration improvement"],
        ["session", "recover", "--directory", str(root)],
        ["session", "final", "--directory", str(root), "--reason", "Synthetic search done"],
        ["session", "status", "--directory", str(root)],
        ["dashboard", "--input", str(root), "--output", str(root / "report.html")],
    ]
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", script],
        input=json.dumps({"start": approved_start(start_arguments(project)), "commands": commands,
                          "repo": str(repo), "root": str(root)}),
        capture_output=True, text=True, encoding="utf-8", timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "Independent final: PASS" in (root / "report.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("direction,value", [("maximize", 20), ("minimize", 5)])
def test_project_runs_shared_rounds_and_final_from_retained_multifile_candidate(
    project, capsys, direction, value,
):
    start(project, capsys, direction=direction)
    code, result = submit(project, capsys, value)
    assert code == 0 and result["best"]["score"] == value
    repo, _, _, root = project
    selected = root / result["best"]["path"]
    assert (selected / "engine.py").is_file() and (selected / "config.json").is_file()
    (repo / "engine.py").write_text("raise RuntimeError('unsubmitted edit')", encoding="utf-8")
    assert main(["session", "final", "--directory", str(root),
                 "--reason", "Caller ended the up-to-budget search"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    from inferrsi.apps.delivery import read_bundle

    assert receipt["delivery"]["status"] == "published"
    delivery = read_bundle(root / "delivery" / receipt["delivery"]["export_id"])
    assert delivery["completion"]["status"] == "completed"
    assert delivery["outcome"]["kind"] == "improved"
    assert delivery["acceptance"]["delivery_accepted"] is True
    plan, state, summary = read_session_records(root)
    assert plan["round_mode"] == "up_to" and summary["completed_rounds"] == 1
    assert state["final"]["assessment"]["verdict"] == "PASS"
    assert summary["optimization_speedup"] == 2
    assert summary["usage"]["total_tokens"] is None
    assert state["final"]["candidate_sha256"] == state["best"]["sha256"]
    # The existing dashboard reads the same state, even if the derived summary was removed.
    (root / "summary.json").unlink()
    snapshot = dashboard_snapshot(root)
    assert snapshot["data"]["candidates"][0]["verdict"] == "PASS"
    assert snapshot["data"]["optimization_session"]["completed_rounds"] == 1
    assert "Synthetic candidate" in render_dashboard(snapshot)
    assert not (root / "rounds.jsonl").exists()  # No second mutable control log.


def test_final_delivery_publishes_through_a_symlinked_session_path(project, capsys, tmp_path):
    start(project, capsys)
    submit(project, capsys, 20)
    root = project[3]
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(root, target_is_directory=True)
    except OSError:
        pytest.skip("Host does not permit fixture symlinks")
    assert main(["session", "final", "--directory", str(alias),
                 "--reason", "Caller ended the up-to-budget search"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["delivery"]["status"] == "published"
    assert (root / "delivery" / receipt["delivery"]["export_id"] / "report.md").is_file()


def test_final_delivery_never_resolves_the_session_path_after_commit(project, capsys, monkeypatch):
    start(project, capsys)
    submit(project, capsys, 20)
    root = project[3]
    original = Path.resolve

    def resolve(self, *args, **kwargs):
        # The workspace becomes unavailable once final is committed.
        state = json.loads((root / "state.json").read_text(encoding="utf-8"))
        if self == root and state["final"] is not None:
            raise OSError("Session path unavailable after commit")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    assert main(["session", "final", "--directory", str(root),
                 "--reason", "Caller ended the up-to-budget search"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["state"] == "completed"
    assert receipt["delivery"]["status"] == "published"


def test_quality_failure_is_retained_and_cannot_win(project, capsys):
    start(project, capsys)
    (project[0] / "engine.py").write_text("def compute(x):\n    return 0\n", encoding="utf-8")
    code, result = submit(project, capsys, 100)
    assert code == 0 and result["best"]["kind"] == "baseline"
    assert result["latest_observation"]["assessment"]["verdict"] == "FAIL"
    assert result["completed_rounds"] == 1
    (project[0] / "engine.py").write_text("def compute(x):\n    return 2*x\n", encoding="utf-8")
    _, result = submit(project, capsys, 20)
    assert result["best"]["kind"] == "candidate"


@pytest.mark.parametrize("quality_failed", [False, True])
def test_dashboard_rejects_identical_bytes_when_earlier_round_remains_best(
    project, capsys, quality_failed,
):
    if quality_failed:
        # Freeze a synthetic gate up front; never rewrite the retained protocol.
        (project[1] / "quality.py").write_text(
            "import json, sys\nfrom pathlib import Path\n"
            "result = Path(sys.argv[2])\n"
            "rejected = 'round-02' in result.parts and 'quality-candidate' in result.parts\n"
            "checked = {'correct':not rejected,'dataset':'fixture-exact-v1'}\n"
            "result.write_text(json.dumps(checked))\n",
            encoding="utf-8",
        )
    start(project, capsys)
    assert submit(project, capsys, 20)[0] == 0
    assert submit(project, capsys, 20)[0] == 0
    root = project[3]
    _, state, _ = read_session_records(root)
    first, second = state["rounds"]
    assert first["candidate_sha256"] == second["candidate_sha256"]
    assert second["assessment"]["quality_passed"] is not quality_failed
    assert second["best_after"]["candidate_id"] == first["candidate_id"]
    data = dashboard_snapshot(root)["data"]
    assert [row["decision"] for row in data["candidates"]] == ["adopted", "rejected"]
    assert [row["decision"]["outcome"] for row in data["rounds"]] == ["adopted", "rejected"]


def test_missing_quality_evidence_is_inconclusive(project, capsys):
    (project[1] / "quality.py").write_text(
        "import sys\nfrom pathlib import Path\nPath(sys.argv[2]).write_text('{}')\n",
        encoding="utf-8")
    start(project, capsys)
    code, result = submit(project, capsys, 20)
    assert code == 2 and result["state"] == "blocked"
    assert result["latest_observation"]["assessment"]["verdict"] == "INCONCLUSIVE"


def test_fixed_rounds_and_frozen_protocol_are_not_bypassed(project, capsys):
    start(project, capsys, mode="exact")
    submit(project, capsys, 20)
    with pytest.raises(SystemExit):
        main(["session", "final", "--directory", str(project[3]), "--reason", "early"])
    (project[3] / "frozen/protocol/quality.py").write_text("# modified", encoding="utf-8")
    with pytest.raises(SystemExit):
        submit(project, capsys, 30)


@pytest.mark.parametrize("cannbot", [False, True])
def test_project_find_returns_hits_and_reads_only_the_selected_body(
    project, capsys, monkeypatch, cannbot,
):
    from inferrsi.apps.integrations.cannbot import project as channel

    def unavailable(*args, **kwargs):
        if not cannbot:
            pytest.fail("local-only retrieval called the external channel")
        raise channel.ChannelFailure("synthetic missing grant", state="not_enabled")

    monkeypatch.setattr(channel, "describe", unavailable)
    extra = ("--cannbot-platform", "a3") if cannbot else ()
    start(project, capsys, extra=extra)
    root = project[3]
    assert main([
        "find", "cache per-step masks ran out of device memory", "--session", str(root),
        "--limit", "1", "--json",
    ]) == 0
    answer = json.loads(capsys.readouterr().out)
    if cannbot:
        assert answer["external"]["state"] == "not_enabled"
    else:
        assert "external" not in answer
    item, = answer["items"]
    assert item["id"] == "case.qwen-ascend-rejected-directions" and "content" not in item
    query, = dashboard_snapshot(root)["data"]["managed_retrievals"]
    assert query["items"][0]["reads"] == [] and not query["items"][0]["delivered"]
    assert main(item["read_args"]) == 0
    opened = json.loads(capsys.readouterr().out)
    assert opened["ref"] == "checkout:case.qwen-ascend-rejected-directions"
    capture = json.loads((root / opened["reference"]["path"]).read_bytes())
    context, = capture["contexts"]
    body, = context["resources"]
    assert body["content"] == opened["content"]
    updated, = dashboard_snapshot(root)["data"]["managed_retrievals"]
    assert updated["items"][0]["delivered"] and updated["items"][0]["reads"] == [
        {"path": opened["reference"]["path"], "resource": opened["content_resource"]}
    ]
    assert main([*item["read_args"], "--resource", "case.json"]) == 0
    extra = json.loads(capsys.readouterr().out)
    receipt = json.loads((root / extra["reference"]["path"]).read_bytes())
    attachment, = receipt["contexts"][0]["resources"]
    assert attachment["path"] == "case.json" and attachment["content"] == extra["content"]
    assert extra["revision"] == opened["revision"] and receipt["context_budget"] is None


def test_cannbot_timeout_keeps_local_ranking_and_final_budget(project, capsys, monkeypatch):
    from inferrsi.apps.integrations.cannbot import project as channel
    from inferrsi.apps.integrations.cannbot.read_worker import _WORKER_CLEANUP_SECONDS
    from inferrsi.harness.manager import _state as optimization

    source, protocol, instructions, root = project
    (source / ".git").mkdir()
    unrelated = source.with_name("other-checkout")
    (unrelated / ".git").mkdir(parents=True)
    monkeypatch.chdir(unrelated)
    local_only = source, protocol, instructions, root.with_name("local-only")
    query = "cache per-step masks ran out of device memory"
    budgets = []

    def timeout_worker(*args, timeout, root, **kwargs):
        assert root == source.resolve()
        budgets.append(timeout)
        raise channel.ChannelFailure("synthetic worker timeout", state="timeout")

    def search(session):
        assert main([
            "find", query, "--session", str(session), "--limit", "2", "--json",
        ]) == 0
        return json.loads(capsys.readouterr().out)

    monkeypatch.setattr(channel, "describe", lambda *a, **kw: {"state": "ok"})
    monkeypatch.setattr(channel, "search", timeout_worker)
    start(local_only, capsys)
    local = search(local_only[-1])
    assert not budgets and "external" not in local

    def load_grant(root):
        assert root == source.resolve()
        return {"backend": "ascend"}

    monkeypatch.setattr(channel, "load_grant", load_grant)
    start(project, capsys, extra=("--cannbot-platform", "a3"))
    state_path = root / "state.json"
    deadline = json.loads(state_path.read_bytes())["deadline"]
    with monkeypatch.context() as short_search:
        # Exercise a channel call close enough to final that the channel's
        # ordinary command timeout would consume the reserved time.
        short_search.setattr(optimization, "_knowledge_time", lambda plan, state: 6.0)
        opted_in = search(root)
    timeout, = budgets
    assert 0 < timeout <= 6 - _WORKER_CLEANUP_SECONDS
    assert json.loads(state_path.read_bytes())["deadline"] == deadline
    assert opted_in["external"]["state"] == "timeout"
    assert [item["id"] for item in opted_in["items"]] == [
        item["id"] for item in local["items"]
    ]

    assert main(opted_in["items"][0]["read_args"]) == 0
    opened = json.loads(capsys.readouterr().out)
    capture, ref = opened["reference"]["path"], opened["ref"]
    (source / "config.json").write_text('{"metric": 20}', encoding="utf-8")
    assert main([
        "session", "round", "--directory", str(root), "--candidate", str(source),
        "--hypothesis", "Improve the synthetic configuration",
        "--knowledge-ref", f"{capture}#{ref}",
    ]) == 0
    capsys.readouterr()
    snapshot = dashboard_snapshot(root)["data"]
    retrieval, = [r for r in snapshot["managed_retrievals"] if r.get("external")]
    candidate, = snapshot["candidates"]
    assert retrieval["external"]["state"] == "timeout"
    assert [use["ref"] for use in candidate["knowledge_uses"]] == [ref]
    assert main([
        "session", "final", "--directory", str(root), "--reason", "Synthetic timeout check",
    ]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "completed"


def test_project_knowledge_off_and_manual_record_writes_are_rejected(project, capsys):
    start(project, capsys, extra=("--knowledge", "off"))
    root = project[3]
    with pytest.raises(SystemExit):
        main(["find", "fusion", "--session", str(root)])
    with pytest.raises(SystemExit):
        main(["evidence", "record", "--directory", str(root), "--candidate", "untracked",
              "--run-id", "missing", "--round", "1", "--title", "Bypass managed writes"])
    with pytest.raises(SystemExit):
        main(["collect", "--archive", str(root), "--capture-id", "bypass",
              "--id", "package:inferrsi.common.skills.inference_benchmark_design"])


def test_declared_paths_cannot_escape_project(project, capsys):
    with pytest.raises(SystemExit):
        main(preparation_arguments([*start_arguments(project), "--include", "../protocol"]))
    assert not project[3].exists()


def test_changed_retained_assessment_is_rejected(project, capsys):
    start(project, capsys)
    _, view = submit(project, capsys, 20)
    path = project[3] / view["latest_observation"]["path"] / "observation.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="assessment record changed"):
        read_session_records(project[3])


def test_candidate_directory_identity_includes_new_files(tmp_path):
    from inferrsi.harness.executor.candidates import identity, retain

    source = tmp_path / "source"
    source.mkdir()
    (source / "code.py").write_text("value = 1", encoding="utf-8")
    before = identity(source)
    (source / "config.json").write_text("{}", encoding="utf-8")
    assert identity(source) != before
    assert retain(source, tmp_path / "snapshot") == identity(source)


@pytest.mark.parametrize("directory", [False, True])
def test_retaining_candidate_does_not_read_an_entire_member(tmp_path, monkeypatch, directory):
    from inferrsi.harness.executor.candidates import identity, retain

    source = tmp_path / "source"
    source.mkdir()
    member = source / "weights.bin"
    member.write_bytes(b"checkpoint")
    candidate = source if directory else member
    original_read = Path.read_bytes

    def reject_whole_member(path):
        if path == member:
            pytest.fail("candidate retention read the entire source file into Python")
        return original_read(path)

    monkeypatch.setattr(Path, "read_bytes", reject_whole_member)
    destination = tmp_path / "snapshot"
    assert retain(candidate, destination) == identity(candidate)
    copied = destination / member.name if directory else destination
    assert copied.read_bytes() == b"checkpoint"


def test_retention_rejects_a_source_changed_after_copy(tmp_path, monkeypatch):
    from inferrsi.harness.executor import candidates

    source = tmp_path / "engine"
    source.write_bytes(b"old")
    copyfile = candidates.shutil.copyfile

    def copy_then_modify(src, dst):
        copyfile(src, dst)
        src.write_bytes(b"new")

    monkeypatch.setattr(candidates.shutil, "copyfile", copy_then_modify)
    with pytest.raises(ValueError, match="Candidate changed"):
        candidates.retain(source, tmp_path / "snapshot")


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable mode")
def test_snapshot_preserves_executable_helper_and_binds_its_mode(tmp_path):
    from inferrsi.harness.executor.candidates import identity, retain

    source = tmp_path / "source"
    source.mkdir()
    helper = source / "helper.sh"
    helper.write_text("#!/bin/sh\nprintf 'synthetic-helper'\n", encoding="utf-8")
    helper.chmod(0o755)
    copied = tmp_path / "snapshot"
    fingerprint = retain(source, copied)
    assert subprocess.check_output([str(copied / "helper.sh")]) == b"synthetic-helper"
    (copied / "helper.sh").chmod(0o644)
    assert identity(copied) != fingerprint


def test_record_read_verifies_each_distinct_candidate_again_on_next_read(project, capsys):
    from unittest.mock import patch

    from inferrsi.harness.executor import candidates

    start(project, capsys)
    root = project[3]
    with patch.object(candidates, "identity", wraps=candidates.identity) as identity:
        read_session_records(root)
        assert [call.args[0] for call in identity.call_args_list] == [root / "frozen/baseline"]

    submit(project, capsys, 20)
    with patch.object(candidates, "identity", wraps=candidates.identity) as identity:
        _, state, _ = read_session_records(root)
        selected = root / state["best"]["path"]
        paths = [call.args[0] for call in identity.call_args_list]
        assert paths == [root / "frozen/baseline", selected]

        (selected / "config.json").write_text("{}")
        with pytest.raises(ValueError, match="Selected candidate changed"):
            read_session_records(root)


def test_shared_candidate_path_still_checks_each_recorded_digest(project, capsys):
    from unittest.mock import patch

    from inferrsi.harness.executor import candidates

    start(project, capsys)
    root = project[3]
    state_file = root / "state.json"
    state = json.loads(state_file.read_text())
    state["best"]["path"] += "/"
    state["best"]["sha256"] = "0" * 64
    state_file.write_text(json.dumps(state))

    with patch.object(candidates, "identity", wraps=candidates.identity) as identity:
        with pytest.raises(ValueError, match="Selected candidate changed"):
            read_session_records(root)
        identity.assert_called_once_with(root / "frozen/baseline")


@pytest.mark.parametrize("relative", ["protocol/new_check.py", "baseline/new_config.json"])
def test_frozen_input_additions_are_rejected_even_after_candidate_wins(project, capsys, relative):
    start(project, capsys)
    submit(project, capsys, 20)
    (project[3] / "frozen" / relative).write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="file set"):
        read_session_records(project[3])


def test_bad_candidate_exception_is_classified_by_frozen_wrapper(project, capsys):
    quality = project[1] / "quality.py"
    quality.write_text(
        "import json, runpy, sys\nfrom pathlib import Path\n"
        "try:\n"
        "    compute = runpy.run_path(str(Path(sys.argv[1])/'engine.py'))['compute']\n"
        "    result = {'correct':compute(16)==32,'dataset':'fixture-exact-v1'}\n"
        "except RuntimeError:\n"
        "    result = {'status':'candidate_failure', 'reason':'compute raised RuntimeError'}\n"
        "Path(sys.argv[2]).write_text(json.dumps(result))\n", encoding="utf-8")
    start(project, capsys)
    code, before = submit(project, capsys, 20)
    assert code == 0 and before["best"]["kind"] == "candidate"
    (project[0] / "engine.py").write_text(
        "def compute(x):\n    raise RuntimeError('bad candidate')\n", encoding="utf-8")
    code, view = submit(project, capsys, 20)
    assert code == 0 and view["state"] == "active" and view["completed_rounds"] == 2
    assert view["best"] == before["best"]
    assert view["latest_observation"]["assessment"]["verdict"] == "FAIL"
    assert len(view["latest_observation"]["execution"]["steps"]) == 2  # No wasted measurement.
    failed_record = project[3] / view["latest_observation"]["path"] / "observation.json"
    failed_bytes = failed_record.read_bytes()
    assert main(["session", "final", "--directory", str(project[3]),
                 "--reason", "Keep the measured best after a rejected experiment"]) == 0
    capsys.readouterr()
    _, state, summary = read_session_records(project[3])
    assert state["final"]["candidate_sha256"] == before["best"]["sha256"]
    assert summary["final_assessment"]["verdict"] == "PASS"
    assert failed_record.read_bytes() == failed_bytes
    assert "raise RuntimeError" in (project[0] / "engine.py").read_text()


def test_unclassified_process_crash_does_not_claim_candidate_failure(project, capsys):
    start(project, capsys)
    (project[0] / "engine.py").write_text("raise RuntimeError('unknown failure')", encoding="utf-8")
    code, view = submit(project, capsys, 20)
    assert code == 2 and view["state"] == "blocked" and not view["can_finalize"]
    assert view["latest_observation"]["assessment"]["verdict"] == "INCONCLUSIVE"


def test_project_cwd_logs_leave_frozen_inputs_usable(project, capsys):
    measure = project[1] / "measure.py"
    measure.write_text(measure.read_text() + "Path('scratch.log').write_text('log')\n")
    start(project, capsys)
    code, view = submit(project, capsys, 20)
    assert code == 0 and view["state"] == "active" and view["best"]["score"] == 20
    assert not (project[3] / "frozen/baseline/scratch.log").exists()
    execution = project[3] / view["latest_observation"]["path"] / "execution"
    assert (execution / "workspace/baseline/scratch.log").is_file()
    assert (execution / "workspace/candidate/scratch.log").is_file()
    assert main(["session", "recover", "--directory", str(project[3])]) == 0
    capsys.readouterr()
    assert main(["session", "final", "--directory", str(project[3]),
                 "--reason", "Scratch output control complete"]) == 0
    assert read_session_records(project[3])[2]["optimization_speedup"] == 2


def test_project_execution_copy_source_changes_are_rejected(project, capsys):
    measure = project[1] / "measure.py"
    measure.write_text(measure.read_text() + "Path('engine.py').write_text('modified')\n")
    start(project, capsys)
    code, view = submit(project, capsys, 20)
    assert code == 2 and view["state"] == "blocked" and view["pending"] is None
    assert view["latest_observation"]["assessment"]["verdict"] == "INCONCLUSIVE"
    assert (project[3] / "frozen/baseline/engine.py").read_text().startswith("def compute")


@pytest.mark.parametrize("assessment", [
    {"status": "completed", "score": 20},
    {"status": "completed", "score": float("nan"), "baseline_score": 10},
    {"status": "unexpected"}, None,
])
def test_malformed_assessment_settles_as_blocked(project, capsys, monkeypatch, assessment):
    from inferrsi.harness import evaluator

    start(project, capsys)
    monkeypatch.setattr(evaluator, "assess_ordinary", lambda *args, **kwargs: assessment)
    code, view = submit(project, capsys, 20)
    assert code == 2 and view["state"] == "blocked" and view["pending"] is None
    assert view["best"]["kind"] == "baseline"
    assert view["latest_observation"]["assessment"]["score"] is None


def test_post_execution_drift_retains_readable_rejection(project, capsys, monkeypatch):
    from inferrsi.harness import executor

    start(project, capsys)
    original = executor.execute_ordinary

    def drift(root, *args):
        result = original(root, *args)
        (root / "frozen/protocol/unexpected.py").write_text("drift")
        return result

    monkeypatch.setattr(executor, "execute_ordinary", drift)
    code, view = submit(project, capsys, 20)
    assert code == 2 and view["state"] == "blocked" and view["pending"] is None
    assert "file set" in view["integrity_error"] and view["summary"] is None
    for operation in ("status", "recover"):
        main(["session", operation, "--directory", str(project[3])])
        assert json.loads(capsys.readouterr().out)["state"] == "blocked"
    with pytest.raises(ValueError, match="file set"):
        read_session_records(project[3])  # Rejected data cannot become a valid report.


def test_final_freezes_elapsed_time_and_dashboard_redacts_private_text(
    project, capsys, monkeypatch,
):
    from inferrsi.harness.manager import _state as optimization

    start(project, capsys, extra=("--condition", "token=condition-secret"))
    repo, _, _, root = project
    (repo / "config.json").write_text('{"metric":20}', encoding="utf-8")
    assert main(["session", "round", "--directory", str(root), "--candidate", str(repo),
                 "--hypothesis", "token=hypothesis-secret C:/private/file"]) == 0
    capsys.readouterr()
    assert main(["session", "final", "--directory", str(root),
                 "--reason", "token=stop-secret"]) == 0
    assert not json.loads(capsys.readouterr().out)["can_finalize"]
    original = read_session_records(root)[2]["wall_elapsed_seconds"]
    monkeypatch.setattr(optimization.time, "time", lambda: 10**12)
    assert read_session_records(root)[2]["wall_elapsed_seconds"] == original
    html = render_dashboard(dashboard_snapshot(root))
    for private in ("condition-secret", "hypothesis-secret", "stop-secret", "C:/private/file"):
        assert private not in html
    assert "Cumulative observed tokens" in html and "Not recorded" in html


@pytest.mark.parametrize("side,verdict", [("baseline", "INCONCLUSIVE"), ("candidate", "FAIL")])
def test_dashboard_shows_failed_independent_final_separately_from_search(
    project, capsys, side, verdict,
):
    quality = project[1] / "quality.py"
    quality.write_text(
        "import json, sys\nfrom pathlib import Path\n"
        "# Synthetic final-only rejection exercises result presentation, not quality policy.\n"
        "passed = not ('final' in Path(sys.argv[2]).parts and "
        f"Path(sys.argv[1]).name == {side!r})\n"
        "result = {'correct':passed,'dataset':'fixture-exact-v1'}\n"
        "Path(sys.argv[2]).write_text(json.dumps(result))\n", encoding="utf-8")
    start(project, capsys)
    submit(project, capsys, 20)
    assert main(["session", "final", "--directory", str(project[3]),
                 "--reason", "Search done"]) == 2
    capsys.readouterr()
    snapshot = dashboard_snapshot(project[3])
    assert snapshot["data"]["candidates"][0]["verdict"] == "PASS"
    assert f"Independent final: {verdict}" in snapshot["chart"]
    assert "Campaign state: blocked" in snapshot["chart"]
    assert "observation.json" in snapshot["chart"]


def test_final_reserve_blocks_search_but_allows_final(project, capsys, monkeypatch):
    from inferrsi.harness.manager import _state as optimization

    start(project, capsys)
    submit(project, capsys, 20)
    plan, state, _ = read_session_records(project[3])
    monkeypatch.setattr(optimization.time, "time", lambda: state["deadline"] - 10)
    with pytest.raises(SystemExit):
        submit(project, capsys, 30)
    assert optimization.status(project[3])["can_finalize"]
    assert plan["final_reserve_seconds"] == 20
    assert main(["session", "final", "--directory", str(project[3]),
                 "--reason", "Search time exhausted"]) == 0
    capsys.readouterr()


@pytest.mark.parametrize("direction,value", [("maximize", 20), ("minimize", 5)])
def test_assessment_reports_paired_statistics_without_changing_the_verdict(
    project, capsys, direction, value,
):
    start(project, capsys, direction=direction, extra=("--repetitions", "6"))
    code, result = submit(project, capsys, value)
    assert code == 0 and result["best"]["kind"] == "candidate"
    assessment = result["latest_observation"]["assessment"]
    assert assessment["verdict"] == "PASS" and assessment["speedup"] == 2
    assert assessment["statistical_significance"] == "not_established"
    paired = assessment["paired_statistics"]
    assert paired["report_only"] is True and paired["pairs"] == 6
    assert paired["status"] == "available"
    assert paired["interval"] == pytest.approx([2.0, 2.0])
    assert paired["gate_relation"] == "above_gate"
    assert paired["agrees_with_point_gate"] is True
    assert main(["session", "final", "--directory", str(project[3]),
                 "--reason", "Synthetic search done"]) == 0
    capsys.readouterr()
    _, state, summary = read_session_records(project[3])
    final = state["final"]["assessment"]
    assert final["verdict"] == "PASS" and summary["optimization_speedup"] == 2
    assert final["paired_statistics"]["gate_relation"] == "above_gate"


def test_unreachable_gate_is_rejected_before_creating_a_campaign(project, capsys):
    root = project[3]
    args = start_arguments(project, direction="minimize", extra=("--min-improvement-pct", "100"))
    with pytest.raises(SystemExit):
        main(preparation_arguments(args))
    assert "outside_attainable_range" in capsys.readouterr().err
    assert not root.exists()


def test_records_without_paired_statistics_remain_readable(project, capsys, monkeypatch):
    """Assessments retained before this field existed still load in records and dashboard."""
    from inferrsi.harness import evaluator

    original = evaluator.assess_project

    def legacy_assess(*args, **kwargs):
        result = original(*args, **kwargs)
        result.pop("paired_statistics", None)
        return result

    monkeypatch.setattr(evaluator, "assess_project", legacy_assess)
    start(project, capsys)
    code, result = submit(project, capsys, 20)
    assert code == 0 and "paired_statistics" not in result["latest_observation"]["assessment"]
    _, state, _ = read_session_records(project[3])
    assert state["best"]["kind"] == "candidate"
    snapshot = dashboard_snapshot(project[3])
    assert snapshot["data"]["candidates"][0]["verdict"] == "PASS"
    assert "Synthetic candidate" in render_dashboard(snapshot)


def test_target_review_is_required_and_missing_evidence_leaves_no_campaign(project, capsys):
    root = project[3]
    args = start_arguments(project)
    idx = args.index("--target-review")
    review = Path(args[idx + 1])
    with pytest.raises(SystemExit):
        main(preparation_arguments(args[:idx] + args[idx + 2:]))
    assert "--target-review" in capsys.readouterr().err
    assert not root.exists()

    review.write_text(json.dumps({"objectives": {"metric": {"target": 1}}}))
    with pytest.raises(SystemExit):
        main(preparation_arguments(args))
    assert "target review input" in capsys.readouterr().err
    assert not root.exists()


def test_calibration_cannot_reference_the_goal_file_itself(project, capsys):
    args = start_arguments(project)
    review = Path(args[args.index("--target-review") + 1])
    goal = json.loads(review.read_text())
    record = json.loads((review.parent / goal["calibration"]).read_text())
    record["objectives"]["metric"].update(goal["objectives"]["metric"])
    record["calibration"] = review.name
    review.write_text(json.dumps(record))
    with pytest.raises(SystemExit):
        main(preparation_arguments(args))
    assert "separate file" in capsys.readouterr().err
    assert not project[3].exists()


@pytest.mark.parametrize("key", ["scope", "baseline_snapshot", "device_scope"])
def test_start_rejects_mismatched_calibration_before_freeze(project, capsys, key):
    args = start_arguments(project)
    receipt = Path(args[args.index("--target-review") + 1]).with_suffix(".calibration.json")
    data = json.loads(receipt.read_text())
    data["context"][key] = "different"
    receipt.write_text(json.dumps(data))
    with pytest.raises(SystemExit):
        main(preparation_arguments(args))
    assert "not comparable" in capsys.readouterr().err
    assert not project[3].exists()


@pytest.mark.parametrize(("flag", "value"), [
    ("--measure-command", "{python} {protocol}/measure.py {candidate} {result} --large"),
    ("--quality-command", "{python} {protocol}/quality.py {candidate} {result} --large"),
    ("--repetitions", "1"), ("--warmups", "0"),
    ("--python", "other-python"), ("--evaluation-prefix", "env OTHER=1"),
    ("protocol/measure.py", "# revised measurement"),
    ("protocol/input.json", "[10, 20]"),
])
def test_same_scope_requires_calibrated_protocol(project, capsys, flag, value):
    args = start_arguments(project)
    if flag.startswith("protocol/"):
        (project[1] / Path(flag).name).write_text(value)
    else:
        args.extend([flag, value])
    with pytest.raises(SystemExit):
        main(preparation_arguments(args))
    assert "not comparable" in capsys.readouterr().err
    assert not project[3].exists()


def test_pre_review_project_from_old_wheel_is_read_only(tmp_path, capsys):
    from shutil import copytree

    from inferrsi.harness.manager import inspect_session_status

    source = Path(__file__).parents[1] / "fixtures/optimization-session/pre-target-review-session"
    root = copytree(source, tmp_path / source.name)
    # Git only tracks the executable bit. Restore the read-only mode pinned by the old wheel.
    (root / "frozen/baseline/model.py").chmod(0o444)
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    plan, state, summary = read_session_records(root)
    assert "target_review" not in plan
    assert summary["completed_rounds"] == 0 and state["state"] == "active"
    assert inspect_session_status(root)["next_action"] == "restore_frozen_runtime"
    assert main(["session", "status", "--session", str(root)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["read_only"] and status["next_action"] == "restore_frozen_runtime"
    with pytest.raises(SystemExit):
        main(["session", "recover", "--session", str(root)])
    assert "Optimization runtime changed" in capsys.readouterr().err
    assert before == {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("source", ["user", "derived"])
def test_start_freezes_the_actual_goal_and_calibration(project, capsys, source):
    args = start_arguments(project)
    review = Path(args[args.index("--target-review") + 1])
    goals = json.loads(review.read_text())
    goals["objectives"]["metric"]["source"] = source
    review.write_text(json.dumps(goals))
    assert main(approved_start(args)) == 0
    decision = json.loads(capsys.readouterr().out)["target_review"]
    review.unlink()
    review.with_suffix(".calibration.json").unlink()
    plan, _, _ = read_session_records(project[3])
    assert plan["target_review"] == decision
    assert decision["context"]["baseline_snapshot"] == plan["baseline_sha256"]
    row = decision["objectives"]["metric"]
    assert (row["source"], row["target"], row["decision"]) == (source, 1, "supported")
    assert (row["baseline_samples"], row["observed_noise"], row["attainable_gain"]) == (
        [10, 10], 0, 100,
    )


@pytest.mark.parametrize(("direction", "boundary"), [("minimize", 0.3057), ("maximize", 1.7323)])
@pytest.mark.parametrize("case", ["exact", "higher_target", "weaker_measurement"])
def test_start_honors_exact_relative_gain(project, capsys, direction, boundary, case):
    target = nextafter(70, 100) if case == "higher_target" else 70
    attainable = nextafter(boundary, 1.019) if case == "weaker_measurement" else boundary
    args = start_arguments(
        project, direction=direction, extra=("--min-improvement-pct", str(target)),
    )
    receipt = Path(args[args.index("--target-review") + 1]).with_suffix(".calibration.json")
    data = json.loads(receipt.read_text())
    data["objectives"]["metric"].update(
        baseline_samples=[1.019, 1.019], attainable_value=attainable,
    )
    receipt.write_text(json.dumps(data))
    if case == "exact":
        assert main(approved_start(args)) == 0
        plan, _, _ = read_session_records(project[3])
        assert plan["target_review"]["objectives"]["metric"]["decision"] == "supported"
    else:
        with pytest.raises(SystemExit):
            main(preparation_arguments(args))
        assert "outside_attainable_range" in capsys.readouterr().err
        assert not project[3].exists()


def test_baseline_change_during_review_does_not_freeze_other_bytes(project, capsys, monkeypatch):
    from inferrsi.harness.executor import candidates

    args = start_arguments(project)
    retain = candidates.retain

    def change_before_copy(repo, destination, includes):
        (repo / "config.json").write_text('{"metric": 99}')
        return retain(repo, destination, includes)

    monkeypatch.setattr(candidates, "retain", change_before_copy)
    with pytest.raises(SystemExit):
        main(preparation_arguments(args))
    assert "Reviewed baseline changed" in capsys.readouterr().err
    assert not project[3].exists()


def test_static_check_persists_each_snapshot_and_projects_only_feedback(project, capsys):
    repo, _, _, root = project
    start(project, capsys, extra=["--candidate-static-check"])
    plan = json.loads((root / "plan.json").read_bytes())
    assert plan["candidate_static_check"]["timeout_seconds"] == 60
    code = repo / "engine.py"
    code.write_text("import time\ntime.perf_counter = lambda: 1\n"
                    "def compute(x): return x * 2\n", encoding="utf-8")
    status, result = submit(project, capsys, 12)
    assert status == 0
    rejected = result["latest_observation"]
    assert rejected["static_check"] == {
        "status": "rejected", "feedback": "本轮改动可能影响评测结果与基线的可比性。",
    }
    assert rejected["assessment"]["verdict"] == "FAIL"
    assert rejected["execution"] is None and result["completed_rounds"] == 1
    # Preserve the synthetic task's scalar contract while introducing a shape warning.
    code.write_text("def compute(x): return x * 2\n"
                    "def dispatch(t):\n    if t.shape[-1] == 64: return t\n    return t\n",
                    encoding="utf-8")
    code_status, result = submit(project, capsys, 20)
    assert code_status == 0 and result["completed_rounds"] == 2
    warned = result["latest_observation"]
    assert warned["static_check"]["status"] == "warning"
    assert warned["assessment"]["verdict"] == "PASS"
    assert result["best"]["score"] == 20
    code_status, result = submit(project, capsys, 20)
    assert code_status == 0
    _, state, _ = read_session_records(root)
    observed = state["rounds"]
    assert len({row["path"] for row in observed}) == 3
    assert observed[1]["static_check"]["snapshot_id"] == observed[2]["static_check"]["snapshot_id"]
    assert observed[2]["static_check"]["rules_version"] == plan["candidate_static_check"][
        "rules_version"
    ]
    assert not (root / rejected["path"] / "execution").exists()


@pytest.mark.parametrize("extra", [[], ["--no-candidate-static-check"]])
def test_static_check_off_retains_audit_without_checking(project, capsys, monkeypatch, extra):
    from inferrsi.harness.manager import _static_round

    def forbidden(*args):
        raise AssertionError("Disabled checks must never start a scanner")

    monkeypatch.setattr(_static_round, "scan", forbidden)
    start(project, capsys, extra=extra)
    code, result = submit(project, capsys, 20)
    assert code == 0
    row = result["latest_observation"]
    assert "static_check" not in row
    root = project[3]
    assert json.loads((root / row["path"] / "static-check.json").read_bytes())["status"] == (
        "disabled"
    )
    assert "candidate_static_check" not in json.loads((root / "plan.json").read_bytes())


def test_static_directory_checks_retained_candidate_after_workspace_edit(
    project, capsys, monkeypatch,
):
    from inferrsi.harness.manager import _static_round

    repo, _, _, root = project
    start(project, capsys, extra=["--candidate-static-check"])
    workspace = repo / "engine.py"
    retained_text = ("import time\ntime.perf_counter = lambda: 1\n"
                     "def compute(x): return x * 2\n")
    workspace.write_text(retained_text)
    scan = _static_round.scan

    def edit_workspace_then_scan(inputs, deadline, cancellation):
        assert inputs[1] != repo and (inputs[1] / "engine.py").read_text() == retained_text
        workspace.write_text("def compute(x): return x * 2\n")
        return scan(inputs, deadline, cancellation)

    monkeypatch.setattr(_static_round, "scan", edit_workspace_then_scan)
    code, result = submit(project, capsys, 20)
    row = result["latest_observation"]
    assert code == 0 and row["static_check"]["status"] == "rejected"
    assert result["completed_rounds"] == 1 and row["execution"] is None
    assert not (root / row["path"] / "execution").exists()


@pytest.mark.parametrize("end_search", [False, True])
def test_sequential_project_dashboard_receipts_and_delivery(project, capsys, end_search):
    from threading import Thread
    from urllib.request import urlopen

    from inferrsi.apps.delivery import project as project_delivery
    from inferrsi.apps.delivery import read_bundle
    from inferrsi.apps.views.dashboard_live import DashboardServer

    _, protocol, _, root = project
    (protocol / "probe.py").write_text(
        "import json, sys\nfrom pathlib import Path\n"
        "source = json.loads((Path(sys.argv[1])/'config.json').read_text())\n"
        "Path(sys.argv[2]).write_text(json.dumps({"
        "'status':'completed','value':source['metric'],'unit':'synthetic-units'}))\n",
        encoding="utf-8",
    )
    guard = root.with_name("guard.json")
    private_arg = "fixture-probe-token"
    guard.write_text(json.dumps({
        "max_rounds_without_refresh": 1,
        "short_check": {
            "command": ["{python}", "{protocol}/probe.py", "{baseline}", "{result}",
                        "--token", private_arg],
            "metric_key": "value", "unit": "synthetic-units", "max_drift_pct": 0,
            "check_point": "before_comparison",
        },
    }), encoding="utf-8")

    def session(action, *args):
        assert main(["session", action, "--session", str(root), *args]) == 0
        return json.loads(capsys.readouterr().out)

    assert main(approved_start(start_arguments(
        project, comparison=None, extra=("--reference-guard", str(guard)),
    ))) == 0
    capsys.readouterr()
    session("baseline")
    assert main(diagnosis_args(root, "session")) == 0
    capsys.readouterr()
    code, first = submit(project, capsys, 12)
    assert code == 0
    receipt = session("status", "--round-receipt", "1")
    assert receipt["latest_observation"]["observation_sha256"] == (
        first["latest_observation"]["observation_sha256"]
    )
    code, _ = submit(project, capsys, 14)
    assert code == 2
    with pytest.raises(SystemExit):
        session("status", "--round-receipt", "2")
    assert "Select a completed round" in capsys.readouterr().err
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    snapshot = dashboard_snapshot(root)
    data = snapshot["data"]
    assert data["comparison"]["protocol"] == "reference_then_candidate"
    assert data["service_lifetime"] == {"scope": "task_protocol"}
    assert "evaluation_mode" not in data
    assert data["sequential_optimization"]["blocked_action"] == "refresh_stale_references"
    first_attempt = next(row for row in data["candidates"] if row["round"] == 1)["service_attempt"]
    assert first_attempt["metrics"][0]["parent_change"] == pytest.approx(20.0)
    assert first_attempt["short_check"]["drift_pct"] == 0
    assert (root / first_attempt["short_check"]["receipt_path"]).is_file()
    assert private_arg in (root / "plan.json").read_text()
    assert private_arg in json.dumps(first["latest_observation"]["execution"]["short_check"])
    assert private_arg not in json.dumps(snapshot)
    with DashboardServer(root, None, 0) as live:
        worker = Thread(target=live.serve_forever, daemon=True)
        worker.start()
        try:
            with urlopen(f"http://127.0.0.1:{live.server_port}/api/state", timeout=5) as response:
                live_snapshot = json.load(response)
                assert live_snapshot["data"]["candidates"] == data["candidates"]
                assert private_arg not in json.dumps(live_snapshot)
        finally:
            live.shutdown()
            worker.join()
    rendered = render_dashboard(snapshot)
    assert private_arg not in rendered
    assert "Sequential project optimization" in rendered
    assert "reference_rounds_exceeded" in rendered

    _, blocked, _ = project_delivery(root, export_id="blocked")
    assert private_arg not in json.dumps(blocked)
    assert blocked["execution"]["completed_rounds"] == 1
    assert [row["round"] for row in blocked["rounds"]] == [1, 2]
    assert any(gap["code"] == "FINAL_NOT_RUN" and gap["reason"] == "reference_rounds_exceeded"
               for gap in blocked["gaps"])
    assert {path: path.read_bytes() for path in root.rglob("*") if path.is_file()} == before
    if end_search:
        reason = "End without fresh reference evidence"
        response = session("final", "--end-search", "--reason", reason)
        assert response["delivery"]["status"] == "published"
        result = read_bundle(root / "delivery" / response["delivery"]["export_id"])
        assert result["execution"]["terminal_inconclusive"] == "reference_rounds_exceeded"
        assert result["execution"]["stop_reason"] == reason
        assert result["final"] is None and not result["acceptance"]["delivery_accepted"]
        assert any(gap["code"] == "FINAL_NOT_RUN" and gap["reason"] == "reference_rounds_exceeded"
                   for gap in result["gaps"])
        assert reason in render_dashboard(dashboard_snapshot(root))
        return

    session("refresh-references", "--drift", "--reason", "Refresh the exhausted reference")
    assert main(diagnosis_args(root, "session")) == 0
    capsys.readouterr()
    code, _ = submit(project, capsys, 14)
    assert code == 0
    response = session("final", "--reason", "End the synthetic search")
    assert response["delivery"]["status"] == "published"
    result = read_bundle(root / "delivery" / response["delivery"]["export_id"])
    assert result["acceptance"]["delivery_accepted"] is True
    assert result["execution"]["reference_epoch"] == 1
    assert [row["round"] for row in result["rounds"]] == [1, 2, 2]
    final_metric = next(row for row in result["metrics"] if row["phase"] == "final")
    assert final_metric["parent_change"] == pytest.approx(100 * 2 / 12)
    assert final_metric["initial_change"] == pytest.approx(40)
    attempt, = result["final_attempts"]
    assert attempt["current"] and attempt["reference_epoch"] == 1
    assert attempt["attempt_id"] == result["final"]["attempt_id"]
    completed_view = dashboard_snapshot(root)
    assert completed_view["data"]["sequential_optimization"]["final_block_reason"] is None
    _, state, _ = read_session_records(root)
    (root / state["initial_reference"]["observation"]).unlink()
    _, missing_reference, _ = project_delivery(root, export_id="missing-reference")
    assert missing_reference["acceptance"]["verdict"] == "PASS"
    assert missing_reference["acceptance"]["delivery_accepted"] is False
    assert any(gap["code"] == "REFERENCE_EVIDENCE_UNVERIFIED"
               for gap in missing_reference["gaps"])

    state["final"]["assessment"] = None
    index = next(i for i, row in enumerate(state["attempts"])
                 if row["attempt_id"] == attempt["attempt_id"])
    state["attempts"][index] = state["final"]
    (root / "state.json").write_text(json.dumps(state))
    _, malformed, _ = project_delivery(root, export_id="malformed-final")
    assert malformed["acceptance"]["status"] == "not_assessed"
    assert malformed["completion"]["status"] == "incomplete"
    assert malformed["final_attempts"][0]["assessment_provenance"] is None
    assert any(gap["code"] == "ASSESSMENT_UNAVAILABLE" for gap in malformed["gaps"])


def start_sequential_export(project, capsys, *, extra=()):
    root = project[3]
    guard = root.with_name("guard.json")
    guard.write_text(json.dumps({"max_rounds_without_refresh": 3}), encoding="utf-8")
    args = start_arguments(
        project, comparison=None, extra=["--reference-guard", str(guard), *extra],
    )
    assert main(approved_start(args)) == 0
    assert main(["session", "baseline", "--session", str(root)]) == 0
    assert main(diagnosis_args(root, "session")) == 0
    capsys.readouterr()
    return root


def test_sequential_external_read_requires_a_current_find(project, capsys, monkeypatch, tmp_path):
    from inferrsi.apps.integrations.cannbot import project as channel

    # Exercise the project grant and its checkout binding without an installed reader.
    repo = project[0]
    (repo / ".git").mkdir()
    monkeypatch.chdir(repo)
    monkeypatch.setattr(channel, "_grant_path", lambda root: tmp_path / "grant.json")
    upstream = tmp_path / "upstream"
    (upstream / ".git").mkdir(parents=True)
    (upstream / "knowledge").mkdir()
    script = upstream / channel._SCRIPT
    script.parent.mkdir(parents=True)
    script.touch()
    card = {"locator": "ops/triton/rms_norm", "card_sha256": "b" * 64}
    revision = "a" * 40
    pages = []

    def worker(grant, action, arguments, **kwargs):
        if action == "discover":
            return {"revision": revision, "cards": 1}
        if action == "search":
            return {"revision": revision, "items": [card]}
        assert action == "read"
        page = arguments["page"]
        pages.append(page)
        assert arguments["expected_revision"] == revision
        assert arguments["expected_sha256"] == card["card_sha256"]
        return {**card, "revision": revision, "state": "ok", "page": page,
                "pages": 2, "text": f"Page {page}"}

    monkeypatch.setattr(channel, "_run", worker)
    channel.enable(upstream=upstream, python=Path(sys.executable), platforms=["a2"])
    root = start_sequential_export(project, capsys, extra=(
        "--external-source", "cannbot-knowledge", "--cannbot-platform", "a2",
    ))

    def run(args):
        assert main(args) == 0
        return json.loads(capsys.readouterr().out)

    def open_hit():
        result = run(["find", "Triton RMSNorm", "--session", str(root), "--json"])
        hit, = result["external"]["items"]
        opened = run(hit["read_args"])
        assert opened["context"]["text"] == "Page 1"
        assert opened["receipt"]["search_ref"] == result["external"]["reference"]["path"]
        return hit["read_args"], opened["next_read_args"]

    previous = open_hit()
    run(["session", "refresh-references", "--session", str(root),
         "--drift", "--reason", "Recheck the baseline"])
    run(diagnosis_args(root, "session"))
    before = (root / "state.json").read_bytes()
    for args in previous:
        with pytest.raises(SystemExit) as error:
            main(args)
        assert error.value.code == 2 and "current diagnosis" in capsys.readouterr().err
        assert pages == [1] and (root / "state.json").read_bytes() == before

    _, continuation = open_hit()
    assert run(continuation)["context"]["text"] == "Page 2"
    assert pages == [1, 1, 2]


def test_sequential_final_preserves_execution_on_export_conflict(project, capsys, monkeypatch):
    from inferrsi.apps import delivery

    root = start_sequential_export(project, capsys)
    assert submit(project, capsys, 12)[0] == 0
    after_final = delivery.after_final

    def conflict_after_commit(args, result):
        path = root / "state.json"
        state = json.loads(path.read_bytes())
        assert state["final"]["assessment"]["verdict"] == "PASS"
        state["attempts"][-1]["attempt_id"] = state["rounds"][0]["attempt_ids"][0]
        path.write_text(json.dumps(state), encoding="utf-8")
        return after_final(args, result)

    monkeypatch.setattr(delivery, "after_final", conflict_after_commit)
    assert main(["session", "final", "--session", str(root), "--reason", "Done"]) == 0
    response = json.loads(capsys.readouterr().out)
    assert response["state"] == "completed"
    receipt = response["delivery"]
    assert receipt["status"] == "error" and receipt["execution_preserved"] is True
    assert receipt["error"] == (
        "Sequential search history mismatch at round 1. No output was published."
    )
    assert not Path(receipt["output"]).exists()


def test_sequential_export_reconciles_committed_search_history(project, capsys):
    from inferrsi.apps.delivery import read_bundle

    root = start_sequential_export(project, capsys)
    repo = project[0]
    usage = root.with_name("usage.json")
    for number, metric in enumerate((12, 11), 1):
        (repo / "config.json").write_text(json.dumps({"metric": metric}), encoding="utf-8")
        usage.write_text(json.dumps({
            "input_tokens": 4 * number, "cached_input_tokens": 0, "output_tokens": number,
        }), encoding="utf-8")
        assert main([
            "session", "round", "--directory", str(root), "--candidate", str(repo),
            "--hypothesis", "Synthetic candidate", "--usage-export", str(usage),
        ]) == 0
    assert main(["session", "final", "--session", str(root), "--reason", "Done"]) == 0
    capsys.readouterr()
    path = root / "state.json"
    original = path.read_bytes()
    state = json.loads(original)
    baseline, first, second, final = state["attempts"]
    one, two = state["rounds"]
    assert not second["selected"]
    output = root.with_name("export")
    export = ["export", "--input", str(root), "--output", str(output)]

    def reject(number, *, attempts=state["attempts"], rounds=state["rounds"]):
        damaged = json.dumps({**state, "attempts": attempts, "rounds": rounds})
        path.write_text(damaged, encoding="utf-8")
        assert main(export) == 2
        receipt = json.loads(capsys.readouterr().out)
        assert receipt["status"] == "error" and receipt["execution_preserved"]
        assert receipt["error"] == (
            f"Sequential search history mismatch at round {number}. No output was published."
        )
        assert not output.exists()
        assert path.read_text(encoding="utf-8") == damaged

    assert main(["export", "--input", str(root), "--output", str(root.with_name("valid"))]) == 0
    capsys.readouterr()
    original_usage = read_bundle(root.with_name("valid"))["usage"]["tokens"]
    assert original_usage["coverage"] == "complete"
    assert original_usage["value"]["total_tokens"] == 15

    reject(2, attempts=[baseline, first, final])
    reject(2, attempts=[baseline, first, second, second, final])
    # Positions come from the slots, even if the copied attempt names another round.
    reject(2, attempts=[baseline, first, first, final])
    reject(1, attempts=[baseline, second, second, final])
    reject(1, attempts=[baseline, first, second, second, final],
           rounds=[{**one, "terminal": False}, two])
    reject(2, attempts=[baseline, first, {**first, "round_number": 999}, final])
    reject(1, attempts=[baseline, second, first, final])
    reject(1, rounds=[{**one, "attempt_ids": two["attempt_ids"]},
                      {**two, "attempt_ids": one["attempt_ids"]}])
    reject(2, attempts=[baseline, first, {**second, "attempt_id": first["attempt_id"]}, final],
           rounds=[one, {**two, "attempt_ids": one["attempt_ids"]}])
    # The provenance index spans references, search and Final.
    reject(2, attempts=[baseline, first, {**second, "attempt_id": baseline["attempt_id"]}, final],
           rounds=[one, {**two, "attempt_ids": [baseline["attempt_id"]]}])
    # A later Final reusing a verified search ID conflicts with that round.
    reject(2, attempts=[baseline, first, second, {**final, "attempt_id": second["attempt_id"]}])
    reject(1, attempts=[baseline, first, second, {**final, "attempt_id": first["attempt_id"]}])
    reject(2, attempts=[baseline, first, {**second, "attempt_id": final["attempt_id"]}, final],
           rounds=[one, {**two, "attempt_ids": [final["attempt_id"]]}])
    reject(2, rounds=[one])
    reject(2, rounds=[one, {**two, "terminal": False}])
    reject(2, rounds=[one, {**two, "round_number": 1}])
    reject(1, rounds=[{**one, "number": True}, two])

    path.write_bytes(original)
    (root / second["path"] / "observation.json").unlink()
    assert main(export) == 0
    result = read_bundle(output)
    assert result["acceptance"]["delivery_accepted"]
    assert result["execution"]["completed_rounds"] == 2
    assert result["rounds"][1]["assessment_provenance"]["verification"] == "unverified"
    tokens = result["usage"]["tokens"]
    assert tokens["coverage"] == "partial" and tokens["value"]["total_tokens"] == 5


@pytest.mark.parametrize("mode, metrics, triggers", [
    ("first", [9.9], ["baseline"]),
    ("each", [9.9], ["baseline", "each"]),
    ("auto", [8, 9.9, 7.9], ["baseline", "advance"]),
    ("auto", [8, 9.9, 10 / 1.5], ["baseline", "advance", "advance"]),
])
def test_inconclusive_proposal_consumes_its_profile_boundary(
    project, capsys, fake_msprof, mode, metrics, triggers,
):
    from inferrsi.harness.profiler import search

    root = project[-1]
    args = start_arguments(project, direction="minimize", extra=[
        "--profiling", mode, "--decision", "paired", "--repetitions", "6", "--rounds", "4",
    ])
    assert main(approved_start(args, overrides={"protocol.profiling": "yes"})) == 0
    assert main(diagnosis_args(root, "session")) == 0
    capsys.readouterr()
    for metric in metrics:
        code, _ = submit(project, capsys, metric)
        assert code == 0
    plan, state, _ = read_session_records(root)
    assert state["rounds"][metrics.index(9.9)]["assessment"]["reason"] == "within_noise"
    receipts = state["search_profiles"]
    assert [item["trigger"] for item in receipts] == triggers
    assert fake_msprof.with_suffix(".log").read_text().splitlines() == [
        item["capture_id"] for item in receipts
    ]
    if mode == "auto":
        assert state["best"]["score"] == pytest.approx(10 / metrics[-1])
        assert receipts[-1]["binding"]["before_round"] == (4 if len(triggers) == 3 else 2)
    assert search.verified_schedule(plan, state)


def test_point_profile_uses_first_measured_baseline_after_interruption(
    project, capsys, fake_msprof, monkeypatch,
):
    from inferrsi.harness import executor
    from inferrsi.harness.profiler import search
    from inferrsi.harness.records.artifact_primitives import digest

    root = project[-1]
    args = start_arguments(project, extra=["--profiling", "auto", "--decision", "point",
                                           "--rounds", "5"])
    assert main(approved_start(args, overrides={"protocol.profiling": "yes"})) == 0
    assert main(diagnosis_args(root, "session")) == 0
    capsys.readouterr()

    def interrupt(*args):
        raise KeyboardInterrupt("before dispatch")

    with monkeypatch.context() as patch:
        patch.setattr(executor, "execute_ordinary", interrupt)
        with pytest.raises(KeyboardInterrupt, match="before dispatch"):
            submit(project, capsys, 11)
    recover = ["session", "recover", "--directory", str(root)]
    assert main(recover) == 2
    assert main([*recover, "--confirm-domain-empty"]) == 0
    capsys.readouterr()
    for metric in (12, 13):
        assert submit(project, capsys, metric)[0] == 0

    # An extra advance at 13 has the right source, but the gain has not doubled.
    plan, state, _ = read_session_records(root)
    profiles = state["search_profiles"]
    assert [p["binding"]["before_round"] for p in profiles] == [1, 3]
    assert search.verified_schedule(plan, state)
    key = search.binding(state)
    extra = {**profiles[-1], "binding": key, "capture_id": digest(key)}
    assert not search.verified_schedule(plan, {**state, "search_profiles": [*profiles, extra]})

    assert submit(project, capsys, 14)[0] == 0
    plan, state, _ = read_session_records(root)
    assert [r["selection"]["best_score_before"] for r in state["rounds"]] == [None, 10, 12, 13]
    profiles = state["search_profiles"]
    assert [p["binding"]["before_round"] for p in profiles] == [1, 3, 5]
    assert fake_msprof.with_suffix(".log").read_text().splitlines() == [
        item["capture_id"] for item in profiles
    ]
    assert search.verified_schedule(plan, state)


def test_sequential_search_profiles_established_reference_and_honors_requests(
        project, capsys, fake_msprof):
    root = project[-1]
    guard = root.with_name("guard.json")
    guard.write_text(json.dumps({"max_rounds_without_refresh": 2}), encoding="utf-8")
    args = start_arguments(project, comparison=None,
                           extra=["--reference-guard", str(guard), "--profiling", "auto"])
    assert main(approved_start(args, overrides={"protocol.profiling": "yes"})) == 0
    assert "profiling" not in json.loads(capsys.readouterr().out)
    assert not (root / "search-profiles").exists()
    assert main(["session", "baseline", "--session", str(root)]) == 0
    receipt = json.loads(capsys.readouterr().out)["profiling"]
    assert receipt["available"] and receipt["trigger"] == "baseline"
    assert main(diagnosis_args(root, "session")) == 0
    capsys.readouterr()
    code, first = submit(project, capsys, 9)
    assert code == 0 and "profiling" not in first
    assert main(["session", "profile", "--session", str(root), "--round", "1"]) == 0
    requested = json.loads(capsys.readouterr().out)["profiling"]
    assert requested["trigger"] == "requested" and requested["binding"]["before_round"] == 2
    assert requested["binding"]["source_sha256"] == receipt["binding"]["source_sha256"]


@pytest.mark.parametrize("mode,limit,metric,route", [
    ("auto", 2, 14, "refresh"),
    ("each", 2, 14, "refresh"),
    ("auto", 3, 14, "refresh"),
    ("each", 3, 11, "refresh"),
    ("auto", 3, 11, "refresh"),
    ("first", 3, 14, "refresh"),
    ("off", 3, 14, "refresh"),
    ("auto", 3, 14, "missing"),
    ("each", 3, 14, "proactive"),
    ("each", 3, None, "end"),
])
def test_sequential_profiles_follow_the_next_proposal(
        project, capsys, fake_msprof, monkeypatch, mode, limit, metric, route):
    from inferrsi.apps.delivery import read_bundle
    from inferrsi.harness.records.artifact_primitives import digest

    root = project[-1]
    guard = root.with_name("guard.json")
    guard.write_text(json.dumps({"max_rounds_without_refresh": 1}))
    args = start_arguments(project, comparison=None,
                           extra=["--reference-guard", str(guard), "--profiling", mode])
    args[args.index("--rounds") + 1] = str(limit)
    if route == "missing":
        monkeypatch.setenv("PATH", str(project[1]))
    assert main(approved_start(args, overrides={"protocol.profiling": "yes"})) == 0
    capsys.readouterr()
    plan = json.loads((root / "plan.json").read_bytes())
    assert plan["search_profiling"]["version"] == 2

    def session(action, *args):
        assert main(["session", action, "--session", str(root), *args]) == 0
        return json.loads(capsys.readouterr().out)

    def refused(action, *args):
        with pytest.raises(SystemExit) as error:
            session(action, *args)
        assert error.value.code == 2
        return capsys.readouterr().err

    baseline = session("baseline")
    assert main(diagnosis_args(root, "session")) == 0
    capsys.readouterr()
    code, first = submit(project, capsys, 12)
    assert code == 0
    prior = first["best"]["sha256"]
    expected = []
    if mode != "off":
        expected.append((0, 1, "baseline", baseline["best"]["sha256"]))
    trigger = {"auto": "advance", "each": "each"}.get(mode)
    if trigger:
        expected.append((0, 2, trigger, prior))

    if route != "proactive":
        code, blocked = submit(project, capsys, 14)
        assert code == 2 and blocked["reference_block_reason"] == "reference_rounds_exceeded"
        refused("profile", "--round", "1")
    reason = "reference_rounds_exceeded" if route == "end" else None
    if route != "end":
        refreshed = session("refresh-references", "--drift", "--reason", "Renew references")
        assert refreshed["completed_rounds"] == 1
        assert refreshed["allocated_rounds"] == (1 if route == "proactive" else 2)
        assert refreshed["requires_current_conditions_acceptance"]
        if mode != "off":
            expected.append((1, 2, "baseline", prior))
            assert refreshed["profiling"]["binding"]["before_round"] == 2
        if mode == "auto":
            for n in ("0", "2"):
                assert "settled rounds" in refused("profile", "--round", n)
            for _ in range(2):
                assert session("profile", "--round", "1")["profiling"] == refreshed["profiling"]
        assert main(diagnosis_args(root, "session")) == 0
        capsys.readouterr()
        code, second = submit(project, capsys, metric)
        assert code == 0 and second["completed_rounds"] == 2
        assert second["latest_observation"]["round_number"] == 2
        assert second["best"]["score"] == max(12, metric)
        if metric == 11:
            reason = "missing_current_conditions_acceptance"
        due = limit == 3 and (mode == "each" or (mode == "auto" and metric == 14))
        if due:
            expected.append((1, 3, trigger, second["best"]["sha256"]))
        for view in (second, session("status"), session("recover")):
            assert view["final_block_reason"] == reason
            assert ("profiling" in view) == due
            if due:
                assert view["profiling"]["binding"]["before_round"] == 3
        if limit == 2:
            assert "eligible" in refused("profile", "--round", "2")

    if reason:
        assert reason in refused("final", "--reason", "Check acceptance")
    result = session("final", "--reason", "Stop the search", *(["--end-search"] if reason else []))
    assert result["delivery"]["status"] == "published"
    bundle = read_bundle(root / "delivery" / result["delivery"]["export_id"])
    assert bundle["acceptance"]["delivery_accepted"] is (reason is None)
    assert bundle["execution"].get("terminal_inconclusive") == reason
    assert (bundle["final"] is None) == bool(reason)

    _, state, _ = read_session_records(root)
    profiles = state.get("search_profiles", [])
    assert len(profiles) == len(expected)
    for item, (epoch, slot, trigger, source) in zip(profiles, expected):
        assert item["binding"] == {
            "schema_version": 1, "plan_digest": digest(plan), "source_sha256": source,
            "reference_epoch": epoch, "before_round": slot,
        }
        assert item["trigger"] == trigger and item["capture_id"] == digest(item["binding"])
        assert item["available"] is (route != "missing")
    log = fake_msprof.with_suffix(".log")
    launches = log.read_text().splitlines() if log.exists() else []
    assert launches == ([] if route == "missing" else [item["capture_id"] for item in profiles])


def test_sequential_dashboard_binds_round_usage_to_export(project, capsys, monkeypatch):
    from inferrsi.harness import manager

    repo, _, _, root = project
    guard = root.with_name("guard.json")
    guard.write_text(json.dumps({"max_rounds_without_refresh": 2}), encoding="utf-8")
    args = start_arguments(project, comparison=None, extra=["--reference-guard", str(guard)])
    assert main(approved_start(args)) == 0
    capsys.readouterr()
    assert main(["session", "baseline", "--session", str(root)]) == 0
    capsys.readouterr()
    assert main(diagnosis_args(root, "session")) == 0
    capsys.readouterr()

    usage_export = root.with_name("usage.json")
    usage_export.write_text(
        json.dumps({"input_tokens": 20, "cached_input_tokens": 5, "output_tokens": 4}),
        encoding="utf-8",
    )
    (repo / "config.json").write_text(json.dumps({"metric": 12}), encoding="utf-8")
    assert main([
        "session", "round", "--directory", str(root), "--candidate", str(repo),
        "--hypothesis", "Sequential candidate with pinned caller usage export",
        "--usage-export", str(usage_export),
    ]) == 0
    attempt = json.loads(capsys.readouterr().out)["latest_observation"]
    row, = dashboard_snapshot(root)["data"]["round_token_usage"]
    assert row == {
        "round": 1, "attempt_id": attempt["attempt_id"],
        "source": attempt["path"] + "/agent-usage.json",
        "tokens": {
            "input_tokens": 20, "cached_input_tokens": 5, "uncached_input_tokens": 15,
            "output_tokens": 4, "total_tokens": 24,
        },
    }

    receipt = root / attempt["path"] / "agent-usage.json"
    read = manager.read_session_records

    def load_then_tamper(session_root):
        plan, state, summary = read(session_root)
        receipt.write_bytes(receipt.read_bytes() + b"\n")
        return plan, state, summary

    monkeypatch.setattr(manager, "read_session_records", load_then_tamper)
    tampered, = dashboard_snapshot(root)["data"]["round_token_usage"]
    assert tampered == {
        "round": 1, "attempt_id": attempt["attempt_id"], "source": None, "tokens": None,
    }
