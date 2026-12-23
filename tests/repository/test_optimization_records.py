"""Exercise public submission from a real native export with synthetic Git/GitHub data."""

import json
import re
import shutil
from pathlib import Path

import pytest

from inferrsi.apps import delivery
from tests.apps.test_result_delivery import make_campaign, state
from tools.evidence import optimization_records as records
from tools.evidence import submit_optimization_record as submit
from tools.evidence.validate_evidence import validate_inventory

FACTS = {
    "agent_tool": "ExampleAgent",
    "agent_version": "1.2.0",
    "inferrsi_commit": "a" * 40,
    "agent_model": {"id": "example/agent", "temperature": 0.2},
    "optimized_model": {"id": "example/target", "dtype": "bfloat16", "tp": 2},
}
PRIVATE = ("private.example", "fake-secret-trace", "fake-secret-config", "fake-secret-prompt",
           "198.51.100.91")
PROMPT = "Optimize the synthetic operation.\npassword: fake-secret-prompt\nHost private.example\n"


def export_for_record(tmp_path, *, failed=False, missing_start=False, private=False):
    source = make_campaign(tmp_path, scores=(12, 5), final_verdict="FAIL" if failed else "PASS")
    if missing_start or private:
        control = source / "state.json"
        saved = state(source)
        if missing_start:
            saved.pop("started_at", None)
        if private:
            saved["rounds"][0]["hypothesis"] = "fake-secret-trace 198.51.100.91"
            saved["stop_reason"] = "private.example"
        control.write_text(json.dumps(saved), encoding="utf-8")
    if failed:
        (source / state(source)["final"]["path"] / "observation.json").unlink()
    target = tmp_path / "delivery"
    output = delivery.export_bundle(source, target)
    assert output["status"] == "published", output
    return target


def json_file(files, name):
    return json.loads(files[name])


def test_partial_record_keeps_cached_verdict_and_fallback_basis(tmp_path):
    bundle = export_for_record(tmp_path, failed=True, missing_start=True)
    folder = records.prepare_record(bundle, tmp_path, facts={}, omit_prompt=True)
    manifest, files = records.load_record(folder)
    assert re.fullmatch(records.RECORD_ID, folder.name)
    assert manifest["timestamp_basis"] == "first_capture"
    assert manifest["run_started_at"] is None
    assert manifest["omissions"]["agent_version"] == "unavailable"
    assert manifest["omissions"]["run_start"] == "unavailable"
    assert manifest["assessment_verdict"] == "FAIL"
    assert manifest["artifacts"][-1]["availability"] == "withheld"
    trace = json_file(files, "trace/02-result.json")
    assert trace["verification"] == "unverified"
    assert trace["provenance"] == "cached_state"
    assert trace["delivery_accepted"] is False
    assert trace["verdict"] == "FAIL"
    assert "prompt.md" not in files


def test_same_start_and_collision_create_distinct_records(tmp_path, monkeypatch):
    bundle = export_for_record(tmp_path)
    hexadecimal = iter(("a", "a", "b"))

    class UUID:
        hex = ""

    def next_uuid():
        item = UUID()
        item.hex = next(hexadecimal) * 32
        return item

    monkeypatch.setattr(records, "uuid4", next_uuid)
    first = records.prepare_record(bundle, tmp_path, facts=FACTS, prompt=PROMPT)
    second = records.prepare_record(bundle, tmp_path, facts=FACTS, prompt=PROMPT)
    assert first != second
    assert first.name.split("-")[0] == second.name.split("-")[0]
    manifest, files = records.load_record(second)
    assert manifest["timestamp_basis"] == "run_start"
    assert manifest["agent_version"] == "1.2.0"
    assert manifest["inferrsi_commit"] == "a" * 40
    assert json_file(files, "trace/01-execution.json")["attempts"][0]["verdict"] == "FAIL"
    assert json_file(files, "trace/02-result.json")["verdict"] == "PASS"
    assert json_file(files, "trace/02-result.json")["metrics"] is None


def test_invalid_export_does_not_publish_a_partial_record(tmp_path):
    bundle = export_for_record(tmp_path)
    (bundle / "campaign-result.json").write_text("{}", encoding="utf-8")
    before = set(tmp_path.iterdir())
    with pytest.raises(ValueError, match="integrity"):
        records.prepare_record(bundle, tmp_path, facts={})
    assert set(tmp_path.iterdir()) == before


def test_measured_values_keep_source_units_with_public_acceptance_reference(tmp_path):
    bundle = export_for_record(tmp_path)
    folder = records.prepare_record(bundle, tmp_path, facts=FACTS, acceptance_issue=1)
    manifest, files = records.load_record(folder)
    assert manifest["acceptance_issue"] == 1
    final = next(row for row in json_file(files, "trace/02-result.json")["metrics"]
                 if row["phase"] == "final")
    assert (final["name"], final["unit"], final["statistic"]) == ("latency", "ms", "median")
    assert final["sample_counts"] == {"baseline": 2, "candidate": 2}


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    root.mkdir()
    monkeypatch.chdir(root)
    # A developer's own insteadOf rules would change the effective push URL.
    isolated = tmp_path / "gitconfig"
    isolated.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(isolated))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    submit.git("init", "-b", "main")
    submit.git("config", "user.name", "Example Contributor")
    submit.git("config", "user.email", "contributor@example.invalid")
    submit.git("config", "core.autocrlf", "false")
    submit.git("config", "commit.gpgsign", "false")
    records_dir = root / "trace/evidence/records"
    records_dir.mkdir(parents=True)
    (records_dir / "README.md").write_text("Synthetic layout\n", encoding="utf-8")
    submit.git("add", ".")
    submit.git("commit", "-m", "Synthetic base")
    submit.git("update-ref", submit.BASE_REF, "HEAD")
    submit.git("remote", "add", "origin", "https://github.com/example-user/InferRSI.git")
    return root


@pytest.mark.parametrize(("filename", "parent", "message"), [
    ("record.json", (), "manifest fields"),
    ("record.json", ("omissions",), "record omissions"),
    ("record.json", ("artifacts", 0), "artifact fields"),
    ("model-config.json", (), "model config fields"),
    ("model-config.json", ("agent_model",), "model config fields"),
    ("trace/01-execution.json", (), "execution trace fields"),
    ("trace/01-execution.json", ("attempts", 0), "attempt fields"),
    ("trace/02-result.json", (), "result trace fields"),
    ("trace/02-result.json", ("metrics", 0), "result metric fields"),
    ("trace/02-result.json", ("metrics", 0, "sample_counts"), "result metric fields"),
])
def test_stage_rejects_fields_outside_the_public_schema(tmp_path, checkout, filename, parent,
                                                        message):
    bundle = export_for_record(tmp_path)
    prepared = records.prepare_record(bundle, tmp_path, facts=FACTS, acceptance_issue=1)
    submit.git("switch", "-c", submit.branch_name(prepared.name))

    artifact = prepared / filename
    data = records.read_object(artifact)
    section = data
    for key in parent:
        section = section[key]
    section["synthetic_extra"] = "unavailable"
    raw = records.json_bytes(data)
    artifact.write_bytes(raw)
    if filename != "record.json":
        manifest = prepared / "record.json"
        recorded = records.read_object(manifest)
        entry = next(row for row in recorded["artifacts"] if row["path"] == filename)
        entry["sha256"] = records.sha256(raw)
        manifest.write_bytes(records.json_bytes(recorded))

    with pytest.raises(ValueError, match=message):
        submit.stage(prepared)
    assert not (checkout / submit.RECORD_ROOT / prepared.name).exists()
    assert not submit.clean_changes()


def test_load_record_rejects_duplicate_public_fields(tmp_path):
    bundle = export_for_record(tmp_path)
    prepared = records.prepare_record(bundle, tmp_path, facts=FACTS)
    manifest = prepared / "record.json"
    raw = manifest.read_bytes().replace(
        b'"agent_tool":', b'"agent_tool": "synthetic-extra",\n  "agent_tool":', 1
    )
    manifest.write_bytes(raw)
    assert json.loads(raw)["agent_tool"] == FACTS["agent_tool"]
    with pytest.raises(ValueError, match="Duplicate JSON object field"):
        records.load_record(prepared)


def test_stage_rejects_metrics_when_acceptance_reference_is_removed(tmp_path, checkout):
    bundle = export_for_record(tmp_path)
    prepared = records.prepare_record(bundle, tmp_path, facts=FACTS, acceptance_issue=1)
    submit.git("switch", "-c", submit.branch_name(prepared.name))

    manifest, files = records.load_record(prepared)
    assert json_file(files, "trace/02-result.json")["metrics"]
    manifest["acceptance_issue"] = None
    (prepared / "record.json").write_bytes(records.json_bytes(manifest))

    with pytest.raises(ValueError, match="Result metrics require a public acceptance issue"):
        submit.stage(prepared)
    assert not (checkout / submit.RECORD_ROOT / prepared.name).exists()
    assert not submit.clean_changes()


@pytest.mark.parametrize("parent", ["trace", "trace/evidence", "trace/evidence/records"])
def test_submission_rejects_links_to_another_record_tree(tmp_path, checkout, parent):
    delivery = export_for_record(tmp_path)
    prepared = records.prepare_record(delivery, tmp_path, facts=FACTS, prompt=PROMPT)
    submit.git("switch", "-c", submit.branch_name(prepared.name))
    root = checkout / parent
    target = root.rename(tmp_path / "other-tree")
    try:
        root.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(ValueError, match="without links"):
        submit.stage(prepared)
    with pytest.raises(ValueError, match="without links"):
        submit.review(prepared.name, None)
    assert not (checkout / submit.RECORD_ROOT / prepared.name).exists()


def test_ordinary_submission_reviews_exact_bytes_and_reuses_pr(tmp_path, checkout, monkeypatch):
    bundle = export_for_record(tmp_path, private=True)
    facts = {**FACTS, "optimized_model": {
        "id": "private.example", "backend": "198.51.100.91", "token": "fake-secret-config",
        "dtype": "bfloat16",
    }}
    prepared = records.prepare_record(bundle, tmp_path, facts=facts, prompt=PROMPT)
    submit.git("switch", "-c", submit.branch_name(prepared.name))
    assert submit.stage(prepared) == Path("trace/evidence/records") / prepared.name
    attribution = "ExampleAgent / example-model [effort=high] (author)"
    staged = submit.review(prepared.name, attribution)
    assert staged["repository"] == "InferMatrixLab/InferRSI"
    assert staged["base"] == "main"
    assert staged["commit"]["author"] == staged["commit"]["committer"]
    assert f"Agent-assisted-by: {attribution}" in staged["commit"]["message"]
    prefix = f"trace/evidence/records/{prepared.name}/"
    assert prefix in staged["body"]
    assert len(staged["files"]) == 5
    assert all(name.startswith(prefix) for name in staged["files"])
    _, staged_files = records.load_record(checkout / submit.RECORD_ROOT / prepared.name)
    public = repr(staged).encode() + b"".join(staged_files.values())
    assert all(secret.encode() not in public for secret in PRIVATE)
    assert b"Optimize the synthetic operation" in staged_files["prompt.md"]
    assert b"redacted-credential-line" in staged_files["prompt.md"]
    assert json_file(staged_files, "model-config.json")["optimized_model"]["id"] is None

    command = submit.command
    operations = []
    prs = []

    def stub(*args):
        if args[:2] == ("git", "push"):
            operations.append("push")
            assert args[-1] == (
                submit.git("rev-parse", "HEAD").decode().strip()
                + ":refs/heads/" + staged["branch"]
            )
            return b""
        if args[:3] == ("gh", "repo", "view"):
            return records.json_bytes({
                "nameWithOwner": staged["push_repository"],
                "parent": {"nameWithOwner": records.REPOSITORY},
            })
        if args[:2] == ("gh", "api"):
            assert f"repos/{records.REPOSITORY}/pulls" in args
            assert f"head=example-user:{staged['branch']}" in args
            return records.json_bytes(prs)
        if args[:3] == ("gh", "pr", "create"):
            operations.append("create")
            assert args[args.index("--base") + 1] == "main"
            assert args[args.index("--repo") + 1] == records.REPOSITORY
            assert args[args.index("--title") + 1] == staged["title"]
            body = Path(args[args.index("--body-file") + 1]).read_text(encoding="utf-8")
            assert body == staged["body"]
            prs.append({
                "base": {"ref": "main", "repo": {"full_name": records.REPOSITORY}},
                "head": {"ref": staged["branch"],
                         "repo": {"full_name": staged["push_repository"]},
                         "sha": submit.git("rev-parse", "HEAD").decode().strip()},
                "html_url": f"https://github.com/{records.REPOSITORY}/pull/1",
                "title": staged["title"], "body": body, "state": "open", "merged_at": None,
            })
            return b""
        return command(*args)

    monkeypatch.setattr(submit, "command", stub)
    with pytest.raises(ValueError, match="exact reviewed"):
        submit.publish(prepared.name, "unapproved", attribution)
    assert not operations
    assert submit.review(prepared.name, attribution)["committed_head"] is None
    (checkout / "unexpected.txt").write_text("Unrelated", encoding="utf-8")
    submit.git("add", "unexpected.txt")
    with pytest.raises(ValueError, match="PR diff"):
        submit.publish(prepared.name, staged["review_digest"], attribution)
    submit.git("restore", "--staged", "unexpected.txt")
    (checkout / "unexpected.txt").unlink()
    expected = f"https://github.com/{records.REPOSITORY}/pull/1"
    assert submit.publish(prepared.name, staged["review_digest"], attribution) == expected
    assert submit.publish(prepared.name, staged["review_digest"], attribution) == expected
    prs[0]["title"] = "Different title"
    with pytest.raises(ValueError, match="approved title/body"):
        submit.publish(prepared.name, staged["review_digest"], attribution)
    prs[0]["title"] = staged["title"]
    prs[0]["body"] = "Different body"
    with pytest.raises(ValueError, match="approved title/body"):
        submit.publish(prepared.name, staged["review_digest"], attribution)
    prs[0]["body"] = staged["body"]
    prs[0]["state"] = "closed"
    with pytest.raises(ValueError, match="closed without merging"):
        submit.publish(prepared.name, staged["review_digest"], attribution)
    prs[0]["merged_at"] = "2026-01-01T00:00:00Z"
    assert submit.publish(prepared.name, staged["review_digest"], attribution) == expected
    assert operations == ["push", "create"]
    assert b"Signed-off-by: Example Contributor <contributor@example.invalid>" in submit.git(
        "log", "-1", "--format=%B"
    )


@pytest.mark.parametrize("changed", ["message", "identity", "signoff"])
def test_retry_refuses_unapproved_commit_metadata(tmp_path, checkout, monkeypatch, changed):
    bundle = export_for_record(tmp_path)
    prepared = records.prepare_record(bundle, tmp_path, facts=FACTS)
    submit.git("switch", "-c", submit.branch_name(prepared.name))
    submit.stage(prepared)
    review = submit.review(prepared.name, None)
    expected = review["commit"]["message"]
    message = tmp_path / "message.txt"
    if changed == "message":
        message.write_text("Unexpected public text\n\n" + expected, encoding="utf-8")
    elif changed == "signoff":
        message.write_text(expected.split("\n\n")[0] + "\n", encoding="utf-8")
    else:
        message.write_text(expected, encoding="utf-8")
    author = ("--author", "Different Contributor <different@example.invalid>") if (
        changed == "identity"
    ) else ()
    submit.git("commit", "--cleanup=verbatim", "-F", str(message), *author)
    command = submit.command

    def checked(*args):
        assert args[0] == "git" and args[1] != "push", "Publication must stop before network I/O"
        return command(*args)

    monkeypatch.setattr(submit, "command", checked)
    with pytest.raises(submit.SubmissionError, match="Commit metadata differs"):
        submit.publish(prepared.name, review["review_digest"], None)


def staged_record(tmp_path):
    prepared = records.prepare_record(export_for_record(tmp_path), tmp_path, facts=FACTS)
    submit.git("switch", "-c", submit.branch_name(prepared.name))
    submit.stage(prepared)
    return prepared.name


def failed_cli(capsys, *argv):
    with pytest.raises(SystemExit) as exited:
        submit.main(list(argv))
    assert exited.value.code == 2
    return capsys.readouterr().err


ALIAS = "git@github-work:example-user/InferRSI.git"
NOT_DIRECT = "Record review failed. The push URL must name github.com directly"


def test_review_shows_why_an_ssh_alias_remote_is_rejected(tmp_path, checkout, capsys):
    record_id = staged_record(tmp_path)
    submit.git("remote", "set-url", "origin", ALIAS)
    error = failed_cli(capsys, "review", record_id)
    assert error.startswith(NOT_DIRECT)
    assert "github-work" not in error and "example-user" not in error


def test_review_checks_the_url_after_insteadof(tmp_path, checkout, capsys):
    record_id = staged_record(tmp_path)
    submit.git("config", "url.git@github-work:.insteadOf", "https://github.com/")
    assert submit.git("remote", "get-url", "--push", "--all", "origin").decode().strip() == ALIAS
    assert failed_cli(capsys, "review", record_id).startswith(NOT_DIRECT)

    # The documented remedy: a direct push URL that the rule does not rewrite.
    submit.git("remote", "set-url", "--push", "origin", "git@github.com:example-user/InferRSI.git")
    assert submit.review(record_id, None)["push_repository"] == "example-user/InferRSI"


def test_review_rejects_a_remote_with_two_push_urls(tmp_path, checkout, capsys):
    record_id = staged_record(tmp_path)
    for owner in ("example-user", "other-user"):
        submit.git("config", "--add", "remote.origin.pushurl",
                   f"https://github.com/{owner}/InferRSI.git")
    error = failed_cli(capsys, "review", record_id)
    assert error == "Record review failed. The push remote must have exactly one push URL\n"


def test_cli_shows_fixed_workflow_errors_and_hides_path_errors(tmp_path, checkout, capsys):
    bundle = export_for_record(tmp_path)
    error = failed_cli(capsys, "prepare", str(bundle), str(checkout / "scratch"),
                       "--withhold-prompt")
    assert error == (
        "Record prepare failed. Prepare records in private scratch space outside the worktree\n"
    )
    missing = tmp_path / "missing-record"
    error = failed_cli(capsys, "stage", str(missing))
    assert error == (
        "Record stage failed. Check the source, record layout, and workflow prerequisites.\n"
    )


@pytest.mark.parametrize("damage", [None, "traversal", "tampered", "stray", "symlink"])
def test_record_inventory_and_campaign_checks_coexist(tmp_path, damage):
    repo = tmp_path / "repo"
    records_root = repo / "trace/evidence/records"
    records_root.mkdir(parents=True)
    (records_root / "README.md").write_text("Synthetic documentation", encoding="utf-8")
    campaign = repo / "trace/evidence/synthetic-campaign"
    for name in ("plan", "results", "patch", "validator"):
        (campaign / name).mkdir(parents=True)
    inventory = repo / "tools/evidence/evidence_inventory.json"
    inventory.parent.mkdir(parents=True)
    inventory.write_bytes(records.json_bytes({"version": 1, "bundles": {
        "records": {"kind": "optimization-records", "manifests": []},
        "synthetic-campaign": {"kind": "campaign", "manifests": []},
    }}))
    bundle = export_for_record(tmp_path)
    folder = records.prepare_record(bundle, records_root, facts=FACTS)
    if damage == "traversal":
        manifest = folder / "record.json"
        data = records.read_object(manifest)
        data["artifacts"][0]["path"] = "../README.md"
        manifest.write_bytes(records.json_bytes(data))
    elif damage == "tampered":
        (folder / "model-config.json").write_text("{}", encoding="utf-8")
    elif damage == "stray":
        shutil.copyfile(folder / "record.json", folder / "unsanitized.json")
    elif damage == "symlink":
        payload = folder / "model-config.json"
        alias = folder / "symlink-target.json"
        payload.rename(alias)
        try:
            payload.symlink_to(alias)
        except OSError:
            pytest.skip("symlinks unavailable")
    result = validate_inventory(repo)
    if damage:
        assert "invalid record" in str(result["errors"])
    else:
        assert result["errors"] == []
        assert result["checked_hashes"] == 3


def make_campaign_trace(root: Path, record_id: str = "20261201T100000Z-abcdef012345") -> Path:
    folder = root / record_id
    (folder / "trace").mkdir(parents=True)
    model_cfg = {
        "agent_model": {
            "id": None, "reasoning": None, "temperature": None, "top_p": None, "top_k": None,
        },
        "relay_agent_models": [
            {"id": "model-a", "provider": "prov-a", "execution_turns": 3,
             "control_plane_turns": 2, "total_turns": 5},
            {"id": "model-b", "provider": "prov-b", "execution_turns": 4,
             "control_plane_turns": 0, "total_turns": 4},
        ],
        "unattributed_assistant_turns": 1,
        "optimized_model": {
            "id": "org/synthetic-model", "revision": "a" * 40, "dtype": "bfloat16",
            "quantization": "none", "backend": "cuda", "tp": 1, "pp": 1,
            "max_model_len": None,
        },
    }
    execution = {
        "namespace": "inferrsi.campaign-trace.reconstructed_multi_session",
        "status": "completed",
        "started_at": "2026-12-01T10:00:00Z",
        "ended_at": "2026-12-01T12:00:00Z",
        "completion": "completed",
        "stop_code": "fixed_round_budget_completed",
        "sessions": [
            {
                "alias": "S1", "plane": "execution", "user_turns": 2, "assistant_turns": 8,
                "unattributed_assistant_turns": 1, "models": {"model-a": 3, "model-b": 4},
                "tool_calls_total": 5,
                "tokens_by_provider": {
                    "prov-a": {"input_tokens": 10, "output_tokens": 20,
                               "cache_read_input_tokens": 30, "cache_creation_input_tokens": 0},
                    "prov-b": {"input_tokens": 5, "output_tokens": 6,
                               "cache_read_input_tokens": 7, "cache_creation_input_tokens": 0},
                },
            },
            {
                "alias": "S2", "plane": "control_plane", "user_turns": 1, "assistant_turns": 2,
                "unattributed_assistant_turns": 0, "models": {"model-a": 2},
                "tool_calls_total": 3,
                "tokens_by_provider": {
                    "prov-a": {"input_tokens": 1, "output_tokens": 2,
                               "cache_read_input_tokens": 3, "cache_creation_input_tokens": 4},
                },
            },
        ],
        "session_totals": {
            "session_count": 2, "execution_sessions": 1, "control_plane_sessions": 1,
            "user_turns": 3, "assistant_turns": 10, "attributed_assistant_turns": 9,
            "unattributed_assistant_turns": 1, "tool_calls_total": 8,
            "tokens_by_provider": {
                "prov-a": {"input_tokens": 11, "output_tokens": 22,
                           "cache_read_input_tokens": 33, "cache_creation_input_tokens": 4},
                "prov-b": {"input_tokens": 5, "output_tokens": 6,
                           "cache_read_input_tokens": 7, "cache_creation_input_tokens": 0},
            },
        },
        "total_candidates": 4,
        "baseline_and_control_runs": [
            {"candidate_id": "B0", "role": "baseline"},
            {
                "candidate_id": "S0_8step", "role": "competitor_reference",
                "metrics": [{"id": "e2e-8step", "mean_s": 10.5}],
            },
            {
                "candidate_id": "S0_50step", "role": "competitor_reference",
                "metrics": [{"id": "e2e-50step", "mean_s": 30.0}],
            },
        ],
        "attempts": [
            {
                "ordinal": 1, "campaign_round": 1, "phase": "search",
                "candidate_id": "C1", "status": "completed", "outcome": "retained",
                "round_decision": "adopted", "performance_verdict": "FAIL",
                "quality_verdict": "PASS",
            },
        ],
    }
    result = {
        "outcome": "undetermined",
        "final_status": "completed",
        "assessment": "assessed",
        "verdict": "INCONCLUSIVE",
        "provenance": "reconstructed_multi_session",
        "verification": "unverified",
        "delivery_accepted": False,
        "gap_codes": ["EVIDENCE_UNVERIFIED"],
        "track_verdicts": {
            "lossless": {"goal_cleared": False, "verdict": "FAIL",
                         "quality_verdict": "PASS", "lossy": False},
            "lossy": {"goal_cleared": True, "verdict": "INCONCLUSIVE",
                      "quality_verdict": "LOSSY_CAVEAT", "lossy": True},
        },
        "metrics": [
            {
                "candidate_id": "C1", "scenario": "8-step",
                "sample_count": 4, "samples_s": [10.0, 10.2, 10.4, 10.6],
                "mean_s": 10.3, "median_s": 10.3,
                "same_lease_s0_s": 10.5,
                "reference_binding": "bound_control",
                "reference_control_ids": ["S0_8step"],
                "target_minus_5pct_s": 9.975,
                "delta_pct_vs_s0": -1.9, "margin_to_gate_ms": 325.0,
                "clears_minus_5pct_gate": False,
                "quality": {
                    "verdict": "PASS",
                    "determinism": {"verdict": "PASS"},
                    "t2va_parity_vs_b0": {"verdict": "PASS"},
                    "t2va_parity_vs_bf16": {"verdict": "NOT_RUN"},
                    "ref2va_gate": {"verdict": "NOT_RUN"},
                },
                "notes": "Synthetic interleaved 4-sample check.",
            },
            {
                "candidate_id": "C1", "scenario": "50-step",
                "sample_count": 3, "samples_s": [29.0, 29.5, 30.0],
                "mean_s": 29.5, "median_s": 29.5,
                "same_lease_s0_s": 30.0,
                "reference_binding": "unverified_historical_reference",
                "reference_control_ids": [],
                "target_minus_5pct_s": 28.5,
                "delta_pct_vs_s0": -1.67, "margin_to_gate_ms": 1000.0,
                "clears_minus_5pct_gate": None,
                "quality": {
                    "verdict": "NOT_RUN",
                    "determinism": {"verdict": "NOT_RUN"},
                    "t2va_parity_vs_b0": {"verdict": "NOT_RUN"},
                    "t2va_parity_vs_bf16": {"verdict": "NOT_RUN"},
                    "ref2va_gate": {"verdict": "NOT_RUN"},
                },
                "notes": "Synthetic unbound historical comparison.",
            },
        ],
    }
    opt_log = {
        "schema_version": 2,
        "reviewed_by_caller": True,
        "campaign_id": "synthetic-campaign",
        "goal": {"statement": "Reduce synthetic latency", "metric": "e2e_s"},
        "knowledge": [],
        "search_space": {
            "state": "complete", "missing_reason": "",
            "dimensions": [{
                "id": "dim", "name": "Dim",
                "options": [{
                    "id": "opt", "description": "Synthetic option",
                    "status": "tried", "reason": "Tried in round 1",
                }],
            }],
        },
        "iterations": [{
            "round": 1,
            "hypothesis": "Synthetic option lowers latency",
            "rationale": "Baseline showed bottleneck before round 1.",
            "knowledge_refs": [],
            "candidates": [{"candidate_id": "C1", "option_ids": ["dim.opt"],
                              "why": "Test opt"}],
            "observations": ["C1 measured 10.3 s"],
            "decision": {"candidate_id": "C1", "outcome": "adopted",
                         "reason": "Measured -1.9% vs reference after round 1."},
        }],
        "summary": {
            "state": "complete", "missing_reason": "",
            "successes": [{"text": "C1 improved latency", "evidence": ["candidate:C1"]}],
            "failures": [],
            "lessons": ["Verify with even-length median"],
            "limitations": ["Reconstructed across two sessions"],
        },
    }
    payloads = {
        "model_config": ("model-config.json", records.json_bytes(model_cfg)),
        "execution": ("trace/01-execution.json", records.json_bytes(execution)),
        "result": ("trace/02-result.json", records.json_bytes(result)),
        "optimization_log": ("trace/03-optimization-log.json", records.json_bytes(opt_log)),
    }
    artifacts = []
    for role, (rel, raw) in payloads.items():
        (folder / rel).write_bytes(raw)
        artifacts.append({
            "role": role, "path": rel, "sha256": records.sha256(raw),
            "bytes": len(raw), "availability": "included",
        })
    manifest = {
        "schema_version": 1,
        "bundle_kind": "campaign-trace",
        "source_format": records.CAMPAIGN_TRACE_SCHEMA,
        "source_version": 1,
        "record_id": record_id,
        "campaign_id": "synthetic-campaign",
        "provenance_mode": "reconstructed_multi_session",
        "captured_at": "2026-12-01T13:00:00Z",
        "run_started_at": "2026-12-01T10:00:00Z",
        "run_ended_at": "2026-12-01T12:00:00Z",
        "timestamp_basis": "run_start",
        "agent_tool": "claude-code",
        "agent_version": None,
        "agent_versions": ["2.1.334"],
        "inferrsi_version": None,
        "inferrsi_commit": "a" * 40,
        "run_facts_provenance": "user_reported",
        "execution_status": "completed",
        "assessment_verdict": "INCONCLUSIVE",
        "acceptance_issue": None,
        "related_issue": 1467,
        "archive": None,
        "artifacts": artifacts,
        "omissions": {
            "agent_version": "unavailable",
            "inferrsi_version": "unavailable",
            "agent_model.id": "multiple_models_used",
            "agent_model.reasoning": "unavailable",
            "agent_model.temperature": "unavailable",
            "agent_model.top_p": "unavailable",
            "agent_model.top_k": "unavailable",
            "optimized_model.max_model_len": "unavailable",
            "prompt": "unavailable",
        },
        "privacy_audit": {"redacted": True},
    }
    (folder / "record.json").write_bytes(records.json_bytes(manifest))
    return folder


def _resign_campaign_trace(folder: Path) -> None:
    manifest = records.read_object(folder / "record.json")
    for row in manifest["artifacts"]:
        raw = (folder / row["path"]).read_bytes()
        row["sha256"] = records.sha256(raw)
        row["bytes"] = len(raw)
    (folder / "record.json").write_bytes(records.json_bytes(manifest))


def test_feedback_submission_is_limited_to_native_records(tmp_path, checkout):
    multi = make_campaign_trace(tmp_path)
    submit.git("switch", "-c", submit.branch_name(multi.name))
    with pytest.raises(submit.SubmissionError, match="Only native v1 records"):
        submit.stage(multi)
    assert not submit.clean_changes()
    shutil.copytree(multi, checkout / submit.RECORD_ROOT / multi.name)
    with pytest.raises(submit.SubmissionError, match="Only native v1 records"):
        submit.review(multi.name, None)


def test_campaign_trace_record_loads_and_coexists_with_native_records(tmp_path):
    repo = tmp_path / "repo"
    records_root = repo / "trace/evidence/records"
    records_root.mkdir(parents=True)
    (records_root / "README.md").write_text("Layout\n", encoding="utf-8")
    inventory = repo / "tools/evidence/evidence_inventory.json"
    inventory.parent.mkdir(parents=True)
    inventory.write_bytes(records.json_bytes({"version": 1, "bundles": {
        "records": {"kind": "optimization-records", "manifests": []},
    }}))
    native = records.prepare_record(export_for_record(tmp_path), records_root, facts=FACTS)
    ct = make_campaign_trace(records_root)
    manifest, files = records.load_record(ct)
    assert manifest["source_format"] == records.CAMPAIGN_TRACE_SCHEMA
    assert set(files) == {"record.json", *records.CAMPAIGN_TRACE_ARTIFACTS.values()}
    assert native.name != ct.name
    report = validate_inventory(repo)
    assert not report["errors"] and report["checked_hashes"] == 7


@pytest.mark.parametrize(("case", "pattern"), [
    ("tampered", "SHA-256"),
    ("primary_model", "agent_model.id"),
    ("duplicate_rationale", "Duplicate pre-run rationale"),
    ("bad_even_median", "median"),
    ("public_ipv4", "ipv4"),
    ("unix_mnt_path", "unix_local_path"),
    ("uuid_leak", "local_uuid"),
    ("non_allowlisted_url", "url host"),
    ("lossy_pass", "Lossy track"),
    ("masked_subgate", "Failing quality sub-gate"),
    ("stray_prompt", "unlisted"),
    ("unknown_provenance_mode", "provenance_mode"),
    ("unverified_pass", "Unverified campaign-trace"),
    ("missing_result_field", "result fields"),
    ("invalid_omission_reason", "omissions"),
    ("privacy_audit_false", "privacy_audit"),
    ("session_model_mismatch", "reconcile"),
    ("invalid_exec_stop_code", "execution trace metadata"),
    ("cross_scenario_control", "does not match metric scenario"),
    ("ref_control_mean_mismatch", "disagrees with same_lease_s0_s"),
    ("unbound_gate_claimed", "unverified_historical_reference"),
    ("non_object_track_verdict", "track_verdicts"),
    ("non_object_metric_quality", "metric quality"),
    ("non_object_quality_subgate", "quality sub-gate"),
    ("non_object_session", "sessions"),
    ("non_object_tokens_provider", "provider token counts"),
    ("non_object_relay_model", "relay_agent_models"),
    ("non_object_attempt", "attempts, controls, or iterations"),
])
def test_campaign_trace_validator_rejects_defects(tmp_path, case, pattern):
    folder = make_campaign_trace(tmp_path)
    if case == "tampered":
        p = folder / "model-config.json"
        p.write_text(p.read_text(encoding="utf-8") + " ", encoding="utf-8")
    elif case == "primary_model":
        p = folder / "model-config.json"
        doc = records.read_object(p)
        doc["agent_model"]["id"] = "model-a"
        p.write_bytes(records.json_bytes(doc))
        _resign_campaign_trace(folder)
    elif case == "duplicate_rationale":
        p = folder / "trace/03-optimization-log.json"
        doc = records.read_object(p)
        doc["iterations"][0]["rationale"] = doc["iterations"][0]["decision"]["reason"]
        p.write_bytes(records.json_bytes(doc))
        _resign_campaign_trace(folder)
    elif case == "bad_even_median":
        p = folder / "trace/02-result.json"
        doc = records.read_object(p)
        doc["metrics"][0]["median_s"] = 10.4
        p.write_bytes(records.json_bytes(doc))
        _resign_campaign_trace(folder)
    elif case == "public_ipv4":
        p = folder / "trace/02-result.json"
        doc = records.read_object(p)
        doc["metrics"][0]["notes"] += " 8.8.8.8"
        p.write_bytes(records.json_bytes(doc))
        _resign_campaign_trace(folder)
    elif case == "unix_mnt_path":
        p = folder / "trace/02-result.json"
        doc = records.read_object(p)
        doc["metrics"][0]["notes"] += " /mnt/private/run"
        p.write_bytes(records.json_bytes(doc))
        _resign_campaign_trace(folder)
    elif case == "uuid_leak":
        p = folder / "trace/02-result.json"
        doc = records.read_object(p)
        doc["metrics"][0]["notes"] += " 5e39c0e2-7db7-425f-ba88-c4ee589e9e52"
        p.write_bytes(records.json_bytes(doc))
        _resign_campaign_trace(folder)
    elif case == "non_allowlisted_url":
        p = folder / "trace/02-result.json"
        doc = records.read_object(p)
        doc["metrics"][0]["notes"] += " https://internal.corp.example/job/1"
        p.write_bytes(records.json_bytes(doc))
        _resign_campaign_trace(folder)
    elif case == "lossy_pass":
        p = folder / "trace/02-result.json"
        doc = records.read_object(p)
        doc["track_verdicts"]["lossy"]["quality_verdict"] = "PASS"
        p.write_bytes(records.json_bytes(doc))
        _resign_campaign_trace(folder)
    elif case == "masked_subgate":
        p = folder / "trace/02-result.json"
        doc = records.read_object(p)
        doc["metrics"][0]["quality"]["t2va_parity_vs_b0"]["verdict"] = "BELOW_GUARDRAIL"
        p.write_bytes(records.json_bytes(doc))
        _resign_campaign_trace(folder)
    elif case == "stray_prompt":
        (folder / "prompt.md").write_text("unexpected\n", encoding="utf-8")
    elif case == "unknown_provenance_mode":
        res_path = folder / "trace/02-result.json"
        res_doc = records.read_object(res_path)
        res_doc["provenance"] = "native_single_session"
        res_doc["verification"] = "verified"
        res_doc["delivery_accepted"] = True
        res_doc["gap_codes"] = []
        res_path.write_bytes(records.json_bytes(res_doc))
        man_path = folder / "record.json"
        man = records.read_object(man_path)
        man["provenance_mode"] = "native_single_session"
        man_path.write_bytes(records.json_bytes(man))
        _resign_campaign_trace(folder)
    elif case == "unverified_pass":
        res_path = folder / "trace/02-result.json"
        res_doc = records.read_object(res_path)
        res_doc["verdict"] = "PASS"
        res_path.write_bytes(records.json_bytes(res_doc))
        man_path = folder / "record.json"
        man = records.read_object(man_path)
        man["assessment_verdict"] = "PASS"
        man_path.write_bytes(records.json_bytes(man))
        _resign_campaign_trace(folder)
    elif case == "missing_result_field":
        res_path = folder / "trace/02-result.json"
        res_doc = records.read_object(res_path)
        del res_doc["delivery_accepted"]
        res_path.write_bytes(records.json_bytes(res_doc))
        _resign_campaign_trace(folder)
    elif case == "invalid_omission_reason":
        man_path = folder / "record.json"
        man = records.read_object(man_path)
        man["omissions"]["prompt"] = "custom_unapproved_reason"
        man_path.write_bytes(records.json_bytes(man))
    elif case == "privacy_audit_false":
        man_path = folder / "record.json"
        man = records.read_object(man_path)
        man["privacy_audit"]["redacted"] = False
        man_path.write_bytes(records.json_bytes(man))
    elif case == "session_model_mismatch":
        ex_path = folder / "trace/01-execution.json"
        ex_doc = records.read_object(ex_path)
        ex_doc["sessions"][0]["models"] = {"model-a": 4, "model-b": 3}
        ex_path.write_bytes(records.json_bytes(ex_doc))
        _resign_campaign_trace(folder)
    elif case == "invalid_exec_stop_code":
        ex_path = folder / "trace/01-execution.json"
        ex_doc = records.read_object(ex_path)
        ex_doc["stop_code"] = "unknown_stop"
        ex_path.write_bytes(records.json_bytes(ex_doc))
        _resign_campaign_trace(folder)
    elif case == "cross_scenario_control":
        res_path = folder / "trace/02-result.json"
        res_doc = records.read_object(res_path)
        res_doc["metrics"][0]["reference_control_ids"] = ["S0_50step"]
        res_path.write_bytes(records.json_bytes(res_doc))
        _resign_campaign_trace(folder)
    elif case == "ref_control_mean_mismatch":
        res_path = folder / "trace/02-result.json"
        res_doc = records.read_object(res_path)
        res_doc["metrics"][0]["same_lease_s0_s"] = 10.9
        res_doc["metrics"][0]["target_minus_5pct_s"] = 10.355
        res_doc["metrics"][0]["delta_pct_vs_s0"] = -5.5
        res_doc["metrics"][0]["margin_to_gate_ms"] = -55.0
        res_doc["metrics"][0]["clears_minus_5pct_gate"] = True
        res_path.write_bytes(records.json_bytes(res_doc))
        _resign_campaign_trace(folder)
    elif case == "unbound_gate_claimed":
        res_path = folder / "trace/02-result.json"
        res_doc = records.read_object(res_path)
        res_doc["metrics"][1]["clears_minus_5pct_gate"] = False
        res_path.write_bytes(records.json_bytes(res_doc))
        _resign_campaign_trace(folder)
    elif case == "non_object_track_verdict":
        res_path = folder / "trace/02-result.json"
        res_doc = records.read_object(res_path)
        res_doc["track_verdicts"]["lossless"] = "not-an-object"
        res_path.write_bytes(records.json_bytes(res_doc))
        _resign_campaign_trace(folder)
    elif case == "non_object_metric_quality":
        res_path = folder / "trace/02-result.json"
        res_doc = records.read_object(res_path)
        res_doc["metrics"][0]["quality"] = "not-an-object"
        res_path.write_bytes(records.json_bytes(res_doc))
        _resign_campaign_trace(folder)
    elif case == "non_object_quality_subgate":
        res_path = folder / "trace/02-result.json"
        res_doc = records.read_object(res_path)
        res_doc["metrics"][0]["quality"]["determinism"] = "not-an-object"
        res_path.write_bytes(records.json_bytes(res_doc))
        _resign_campaign_trace(folder)
    elif case == "non_object_session":
        ex_path = folder / "trace/01-execution.json"
        ex_doc = records.read_object(ex_path)
        ex_doc["sessions"][0] = "not-an-object"
        ex_path.write_bytes(records.json_bytes(ex_doc))
        _resign_campaign_trace(folder)
    elif case == "non_object_tokens_provider":
        ex_path = folder / "trace/01-execution.json"
        ex_doc = records.read_object(ex_path)
        ex_doc["sessions"][0]["tokens_by_provider"]["prov-a"] = "not-an-object"
        ex_path.write_bytes(records.json_bytes(ex_doc))
        _resign_campaign_trace(folder)
    elif case == "non_object_relay_model":
        mc_path = folder / "model-config.json"
        mc_doc = records.read_object(mc_path)
        mc_doc["relay_agent_models"][0] = "not-an-object"
        mc_path.write_bytes(records.json_bytes(mc_doc))
        _resign_campaign_trace(folder)
    elif case == "non_object_attempt":
        ex_path = folder / "trace/01-execution.json"
        ex_doc = records.read_object(ex_path)
        ex_doc["attempts"][0] = "not-an-object"
        ex_path.write_bytes(records.json_bytes(ex_doc))
        _resign_campaign_trace(folder)
    with pytest.raises(ValueError, match=pattern):
        records.load_record(folder)


def test_validate_inventory_reports_non_object_campaign_trace_as_invalid_record(tmp_path):
    repo = tmp_path / "repo"
    records_root = repo / "trace/evidence/records"
    records_root.mkdir(parents=True)
    (records_root / "README.md").write_text("Layout\n", encoding="utf-8")
    inventory = repo / "tools/evidence/evidence_inventory.json"
    inventory.parent.mkdir(parents=True)
    inventory.write_bytes(records.json_bytes({"version": 1, "bundles": {
        "records": {"kind": "optimization-records", "manifests": []},
    }}))
    ct = make_campaign_trace(records_root)
    res_path = ct / "trace/02-result.json"
    res_doc = records.read_object(res_path)
    res_doc["track_verdicts"]["lossless"] = "not-an-object"
    res_path.write_bytes(records.json_bytes(res_doc))
    _resign_campaign_trace(ct)
    report = validate_inventory(repo)
    assert report["errors"] == [f"records/{ct.name}: invalid record (ValueError)"]


def test_campaign_trace_optimization_log_error_does_not_echo_private_text(tmp_path):
    folder = make_campaign_trace(tmp_path)
    sentinel = "PRIVATE_OPTION_SENTINEL_12345"
    log_path = folder / "trace/03-optimization-log.json"
    doc = records.read_object(log_path)
    doc["iterations"][0]["candidates"][0]["option_ids"] = [f"dim.{sentinel}"]
    log_path.write_bytes(records.json_bytes(doc))
    _resign_campaign_trace(folder)
    with pytest.raises(
        ValueError, match="Invalid campaign-trace optimization_log v2 artifact"
    ) as err:
        records.load_record(folder)
    assert sentinel not in str(err.value)
