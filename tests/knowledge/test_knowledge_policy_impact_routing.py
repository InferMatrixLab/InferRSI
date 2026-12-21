"""Admission impact routing uses object graphs, never executes candidate code."""

import copy
import json
import subprocess
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest

from tools.governance import check_knowledge_model_policy as policy

BEFORE = "a" * 40
CURRENT = "b" * 40
HEAD = "c" * 40
REPOSITORY = "example/repository"
POLICY = {"base_branch": "main", "policy_paths": []}


def pr(number=1, head=HEAD, base="main"):
    return {"number": number, "head": {"sha": head}, "state": "open", "body": "fixture",
            "base": {"ref": base, "sha": CURRENT}}


def event(name="push"):
    value = {"repository": {"full_name": REPOSITORY}, "before": BEFORE,
             "ref": "refs/heads/main", "forced": False}
    if name == "closed":
        value.update(number=1, action="closed", pull_request=pr())
    return value


def api(prs=None):
    result = Mock()
    result.pages.return_value = [pr()] if prs is None else prs
    result.get.side_effect = lambda route: ({"object": {"sha": CURRENT}}
                                           if route.startswith("git/ref/") else
                                           {**pr(), "state": "closed"})
    return result


def graph(changed="src/example.py", unchanged=True):
    result = Mock()
    result.git.side_effect = lambda *args: changed if args[0] == "diff" else ""
    result.unchanged.return_value = unchanged
    return result


def route(client=None, payload=None, topology=None, name="push", config=None):
    return policy.admission_route(client or api(), payload or event(), name,
                                  config or POLICY, CURRENT, REPOSITORY, topology or graph())


def test_ordinary_push_skips_unaffected_admissions_without_status_or_history_reads():
    client, topology = api(), graph()
    numbers, routing, snapshot = route(client, topology=topology)
    assert numbers == []
    assert routing["mode"] == "push-impact"
    assert snapshot
    client.history.assert_not_called()
    client.status.assert_not_called()
    topology.prepare.assert_called_once_with([BEFORE, CURRENT, HEAD])
    topology.unchanged.assert_called_once_with(BEFORE, CURRENT, HEAD)
    # A queued push compares its before against freshly fetched current main, not event.after.
    payload = event()
    payload["after"] = "d" * 40
    assert route(payload=payload)[0] == []


@pytest.mark.parametrize("path", sorted(policy.ROUTING_POLICY_INPUTS))
def test_all_fixed_policy_inputs_force_refresh_even_if_policy_list_omits_them(path):
    numbers, routing, _ = route(topology=graph(changed=path))
    assert numbers is None
    assert routing["reason"] == "policy-inputs-changed"


def test_declared_additional_policy_dependency_forces_refresh():
    assert route(topology=graph(changed="tools/new_helper.py"), config={
        **POLICY, "policy_paths": ["tools/new_helper.py"]})[0] is None


def test_changed_merge_base_selects_pr_even_when_policy_is_unchanged():
    # Changed base-relative protected paths can invalidate an exact-path exception approval.
    assert route(topology=graph(unchanged=False))[0] == [1]


def test_shared_head_includes_peer_against_another_base():
    numbers, _, _ = route(client=api([pr(), pr(2, base="release")]))
    assert numbers == [1]


def test_closed_merge_event_targets_only_closed_trigger_and_remaining_head_peers():
    client = api([pr(2), pr(3, head="d" * 40)])
    numbers, routing, _ = route(client, event("closed"), name="pull_request_target")
    assert numbers == [1, 2]
    assert routing["mode"] == "closed-impact"
    client.status.assert_not_called()
    # The paired push does no unrelated writes either; the close itself receives existing N/A.
    assert route(client=api([pr(3, head="d" * 40)]))[0] == []


def test_closed_event_reopened_or_changed_head_falls_back():
    client = api([])
    client.get.side_effect = lambda route: pr() if route.startswith("pulls/") else None
    assert route(client, event("closed"), name="pull_request_target")[0] is None


@pytest.mark.parametrize("mutation", [
    {"before": "0" * 40}, {"before": "bad"}, {"forced": True},
    {"ref": "refs/heads/release"}, {"repository": {"full_name": "other/repository"}},
])
def test_unprovable_push_falls_back(mutation):
    assert route(payload={**event(), **mutation})[0] is None


@pytest.mark.parametrize("method", ["prepare", "git", "unchanged"])
def test_missing_shallow_ambiguous_or_timed_out_graph_does_not_skip(method):
    topology = graph()
    getattr(topology, method).side_effect = subprocess.TimeoutExpired("git", 60)
    assert route(topology=topology)[0] is None


def test_incomplete_or_changing_pr_collection_falls_back():
    client = api()
    client.pages.side_effect = [[pr()], [pr(head="d" * 40)]]
    assert route(client)[0] is None
    assert route(client=api([pr(), pr()]))[0] is None
    client = api()
    client.get.side_effect = lambda route: {"object": {"sha": "d" * 40}}
    assert route(client)[0] is None


@pytest.mark.parametrize("name,payload", [("workflow_dispatch", {}),
    ("pull_request_target", {"action": "edited"}),
    ("pull_request_target", {"action": "synchronize"}),
    ("issue_comment", {"action": "deleted"})])
def test_other_triggers_keep_full_refresh(name, payload):
    assert route(payload=payload or {"fixture": True}, name=name)[0] is None


def test_unique_merge_base_proof_and_criss_cross_ambiguity(tmp_path, monkeypatch):
    def git(*arguments, stdin=None):
        return subprocess.run(["git", *arguments], cwd=tmp_path, input=stdin, text=True,
                              capture_output=True, check=True).stdout.strip()

    git("init", "-q")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.invalid")
    tree = git("mktree", stdin="")

    def commit(name, *parents):
        args = [item for parent in parents for item in ("-p", parent)]
        return git("commit-tree", tree, *args, stdin=name)

    root = commit("root")
    before = commit("before", root)
    head = commit("head", root)
    current = commit("unrelated main advance", before)
    monkeypatch.setattr(policy, "ROOT", Path(tmp_path))
    topology = policy.AdmissionGraph(REPOSITORY)
    assert topology.unchanged(before, current, head)
    merged = commit("base now includes candidate ancestry", current, head)
    assert not topology.unchanged(before, merged, head)
    left = commit("left", before, head)
    right = commit("right", head, before)
    left_next = commit("left next", left)
    assert not topology.unchanged(left, left_next, right)  # two merge bases, never proof


def test_routing_snapshot_detects_body_head_base_and_lifecycle_changes():
    client = api()
    snapshot = policy.routing_snapshot([pr()])
    assert policy.routing_current(client, CURRENT, snapshot)
    for key, value in [("body", "edited"), ("head", {"sha": "d" * 40}),
                       ("base", {"ref": "release", "sha": CURRENT})]:
        changed = copy.deepcopy(pr())
        changed[key] = value
        client.pages.return_value = [changed]
        assert not policy.routing_current(client, CURRENT, snapshot)


def test_no_impact_report_never_claims_global_health(tmp_path, capsys):
    binding = {"trigger": None, "event_name": "push", "expected_head": None,
               "policy_sha": CURRENT}
    path = tmp_path / "report.json"
    policy.write_report(path, binding, [], {"mode": "push-impact", "targets": []},
                        {"complete": True, "targets": []})
    assert policy.report_exit(path, binding, 0) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["scope"] == "affected-admissions"
    assert summary["global_summary"] is None
    assert summary["scope_note"] == "No affected admissions; not a global health assessment"


def test_main_retries_when_empty_routing_snapshot_advances(tmp_path, monkeypatch, capsys):
    payload = tmp_path / "event.json"
    payload.write_text(json.dumps(event()))
    config = tmp_path / "policy.json"
    config.write_text(json.dumps({"schema_version": 1, **POLICY}))
    client = api()
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    monkeypatch.setenv("GITHUB_TOKEN", "FAKE_TEST_TOKEN")
    monkeypatch.setattr(policy, "GitHub", lambda *args: client)
    monkeypatch.setattr(policy, "admission_route", lambda *args: (
        [], {"mode": "push-impact", "targets": []}, policy.routing_snapshot([pr()])))
    monkeypatch.setattr(policy, "check_prs", lambda *args, **kwargs: [])
    monkeypatch.setattr(policy, "routing_current", lambda *args: False)
    assert policy.main(["--repository", REPOSITORY, "--policy-sha", CURRENT,
                        "--policy", str(config), "--event-path", str(payload)]) == policy.EXIT_RERUN
    output = capsys.readouterr().out
    assert '"kind": "deferred"' in output
    assert '"pull_request": 0' in output
    client.status.assert_not_called()


def test_graph_prepare_rejects_still_shallow_and_never_uses_candidate_remote(monkeypatch):
    topology = policy.AdmissionGraph(REPOSITORY)
    topology.git = Mock(side_effect=["true", "", "true"])
    with pytest.raises(ValueError, match="Incomplete routing graph"):
        topology.prepare([BEFORE, CURRENT, HEAD])
    assert topology.git.call_args_list[1].args == (
        "fetch", "--quiet", "--no-tags", "--unshallow",
        "https://github.com/example/repository.git", BEFORE, CURRENT, HEAD)


def lifecycle_client(prs, live):
    client = api(prs)
    client.get.side_effect = lambda path: ({"object": {"sha": CURRENT}}
                                          if path.startswith("git/ref/") else live)
    return client


def pr_event(action, head=HEAD):
    return {"repository": {"full_name": REPOSITORY}, "number": 1, "action": action,
            "pull_request": pr(head=head)}


def test_synchronize_selects_old_event_and_live_head_peers_only():
    old, new, latest = "d" * 40, "e" * 40, "f" * 40
    prs = [pr(1, latest), pr(2, old), pr(3, new), pr(4, latest), pr(5, HEAD)]
    client = lifecycle_client(prs, prs[0])
    payload = {**pr_event("synchronize", new), "before": old}
    numbers, routing, _ = route(client, payload, name="pull_request_target")
    assert numbers == [1, 2, 3, 4]
    assert routing["mode"] == "pr-impact"
    client.history.assert_not_called()
    client.status.assert_not_called()


@pytest.mark.parametrize("action", ["opened", "edited", "reopened", "ready_for_review"])
def test_body_or_lifecycle_edit_routes_trigger_and_shared_other_base_ownership(action):
    prs = [pr(), pr(2, base="release"), pr(3, head="d" * 40)]
    client = lifecycle_client(prs, prs[0])
    assert route(client, pr_event(action), name="pull_request_target")[0] == [1]
    # The unrelated-base peer stays in the ownership collection used by the actual evaluator.
    assert policy.head_owner(prs, 1, HEAD) is not None


def test_retargeting_trigger_outside_main_still_refreshes_main_head_peer():
    prs = [pr(base="release"), pr(2), pr(3, head="d" * 40)]
    client = lifecycle_client(prs, prs[0])
    assert route(client, pr_event("edited"), name="pull_request_target")[0] == [1, 2]


@pytest.mark.parametrize("action", ["created", "edited", "deleted"])
def test_approval_comments_refresh_trigger_and_current_head_peer(action):
    prs = [pr(), pr(2), pr(3, head="d" * 40)]
    client = lifecycle_client(prs, prs[0])
    payload = {"repository": {"full_name": REPOSITORY}, "action": action,
               "issue": {"number": 1, "pull_request": {}}}
    assert route(client, payload, name="issue_comment")[0] == [1, 2]


@pytest.mark.parametrize("before", [None, "bad", "0" * 40])
def test_synchronize_missing_or_invalid_old_head_keeps_conservative_full_sweep(before):
    client = lifecycle_client([pr()], pr())
    payload = pr_event("synchronize")
    if before is not None:
        payload["before"] = before
    assert route(client, payload, name="pull_request_target")[0] is None


def test_pr_event_identity_mismatch_and_head_race_fall_back():
    client = lifecycle_client([pr()], pr())
    payload = pr_event("edited")
    payload["pull_request"]["number"] = 2
    assert route(client, payload, name="pull_request_target")[0] is None
    client.pages.side_effect = [[pr()], [pr(head="d" * 40)]]
    assert route(client, pr_event("edited"), name="pull_request_target")[0] is None


@pytest.fixture
def retry_workflow(tmp_path, monkeypatch):
    """One serialized runner, real policy and reports, with in-memory GitHub and Git."""
    pulls = {1: pr(), 2: pr(2, "d" * 40)}
    client, topology = api(), graph()
    client.history.return_value = []
    client.pages.side_effect = lambda path: [p for p in pulls.values() if p["state"] == "open"]
    monkeypatch.setattr(policy, "GitHub", lambda *args: client)
    monkeypatch.setattr(policy, "AdmissionGraph", lambda *args: topology)
    monkeypatch.setenv("GITHUB_TOKEN", "FAKE_TEST_TOKEN")
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    payload, plan, report = (tmp_path / name for name in ("event", "plan", "report"))

    def attempt(step, *, push_targets=None, unreadable=False, protected=False, live_head=None):
        def get(path):
            if path.startswith("git/ref/"):
                return {"object": {"sha": CURRENT}}
            number = int(path.split("/")[1])
            if number == 2 and unreadable:
                raise OSError("temporarily unavailable")
            if "/files?" in path:
                name = "docs/knowledge-base.md" if protected and number == 2 else "src/module.py"
                return [{"filename": name, "status": "modified"}]
            live = pr(2, live_head) if live_head and number == 2 else pulls[number]
            return {**live, "changed_files": 1, "user": {"login": "example"}}

        client.get.side_effect = get
        client.status.reset_mock()
        if push_targets is None:
            monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request_target")
            payload.write_text(json.dumps(pr_event("edited")))
        else:
            monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
            payload.write_text(json.dumps(event()))
            changed = {pulls[n]["head"]["sha"] for n in push_targets}
            topology.unchanged.side_effect = lambda before, after, head: head not in changed
        args = ["--repository", REPOSITORY, "--event-path", str(payload),
                "--policy-sha", BEFORE if step == 1 else CURRENT, "--plan", str(plan),
                "--report", str(report), "--report-id", f"fixture:{step}"]
        code = policy.main(args)
        data = json.loads(report.read_text())
        assert data["sweep_exit"] == code
        if step == 1:
            assert code == policy.EXIT_RERUN and data["routing"]["mode"] == "full-sweep"
            assert [(r["pull_request"], r["kind"]) for r in data["results"]] == [
                (1, "deferred"), (2, "deferred")]
        if code != policy.EXIT_RERUN:
            assert policy.main([*args, "--report-exit", str(code)]) == 0
        return data

    return pulls, client, attempt


def test_narrow_retry_rechecks_deferred_heads_once(retry_workflow):
    pulls, client, attempt = retry_workflow
    attempt(1)
    pulls[3] = pr(3, "e" * 40)
    result = attempt(2)
    assert result["routing"]["targets"] == result["reconciliation"]["targets"] == [1, 2]
    assert result["sweep_exit"] == 0
    assert [call.args[:2] for call in client.status.call_args_list] == [
        (HEAD, "pending"), ("d" * 40, "pending"), (HEAD, "success"), ("d" * 40, "success")]


def test_second_read_failure_keeps_deferred_head_across_three_routes(retry_workflow):
    pulls, client, attempt = retry_workflow
    attempt(1, push_targets=[])
    pulls[3] = pr(3, "e" * 40)
    middle = attempt(2, push_targets=[1], unreadable=True)
    assert middle["sweep_exit"] == policy.EXIT_RERUN
    assert middle["routing"]["targets"] == [1, 2]
    assert all(call.args[0] == HEAD for call in client.status.call_args_list)
    last = attempt(3, push_targets=[3], protected=True)
    assert last["routing"]["targets"] == last["reconciliation"]["targets"] == [2, 3]
    assert last["summary"]["noncompliant_pull_requests"] == [2]
    assert last["sweep_exit"] == 0
    assert [call.args[1] for call in client.status.call_args_list
            if call.args[0] == "d" * 40] == ["pending", "failure"]


@pytest.mark.parametrize("narrow", [True, False], ids=["narrow", "full"])
@pytest.mark.parametrize("outcome", ["compliant", "noncompliant", "shared", "publication-failed"])
def test_omitted_deferred_head_needs_a_confirmed_replacement(
        retry_workflow, tmp_path, narrow, outcome):
    pulls, client, attempt = retry_workflow
    attempt(1)
    a, b = pulls.values()
    head = b["head"]["sha"]
    # A page shift can skip B in both route snapshots or in a fallback sweep.
    scans = iter([[a], [a]] if narrow else [[a, b, pr(3, "e" * 40)], [a, b], [a]])
    client.pages.side_effect = lambda path: next(scans, list(pulls.values()))
    client.history.reset_mock()
    middle = attempt(2)
    assert middle["sweep_exit"] == policy.EXIT_RERUN
    assert middle["routing"]["mode"] == ("pr-impact" if narrow else "full-sweep")
    assert middle["reconciliation"] == {"complete": False, "targets": [1, 2]}
    assert any(row["pull_request"] == 2 and row["rerun"] for row in middle["results"])
    assert all(call.args[0] == HEAD for call in client.history.call_args_list)
    assert all(call.args[0] == HEAD for call in client.status.call_args_list)
    assert json.loads((tmp_path / "plan").read_text())["deferred"] == {"2": head}

    if outcome == "shared":
        pulls[3] = pr(3, head)
    elif outcome == "publication-failed":
        def fail_replacement(sha, state, description):
            if sha == head and state == "success":
                raise OSError("status unavailable")

        client.status.side_effect = fail_replacement
    last = attempt(3, protected=outcome == "noncompliant")
    assert last["routing"]["targets"] == last["reconciliation"]["targets"] == [1, 2]
    assert last["results"][1]["kind"] == ("noncompliant" if outcome == "shared" else outcome)
    failed = outcome == "publication-failed"
    assert last["sweep_exit"] == (policy.EXIT_RERUN if failed else 0)
    assert last["reconciliation"]["complete"] is (not failed)
    expected = "failure" if outcome in {"noncompliant", "shared"} else "success"
    assert [call.args[1] for call in client.status.call_args_list
            if call.args[0] == head] == ["pending", expected]
    saved = json.loads((tmp_path / "plan").read_text())["deferred"]
    assert saved == ({"2": head} if failed else {})


@pytest.mark.parametrize("push", [False, True])
def test_absent_unreadable_head_stays_unresolved_at_exhaustion(retry_workflow, tmp_path, push):
    pulls, client, attempt = retry_workflow
    attempt(1, push_targets=[] if push else None)
    client.pages.side_effect = lambda path: [pulls[1]]
    for step in (2, 3):
        result = attempt(step, push_targets=[1] if push else None, unreadable=True)
        assert result["sweep_exit"] == policy.EXIT_RERUN
        assert result["routing"]["targets"] == [1, 2]
        assert result["reconciliation"] == {"complete": False, "targets": [1, 2]}
        assert result["results"][1]["kind"] == "unverified"
        assert all(call.args[0] == HEAD for call in client.status.call_args_list)
    job = policy.report_exit(tmp_path / "report", result["binding"], policy.EXIT_RERUN)
    assert job == int(push)


@pytest.mark.parametrize("change", ["closed", "moved", "retargeted"])
def test_omitted_pair_can_retire_after_a_direct_read(retry_workflow, tmp_path, change):
    pulls, client, attempt = retry_workflow
    attempt(1)
    client.pages.side_effect = lambda path: [pulls[1]]
    if change == "closed":
        pulls[2]["state"] = "closed"
    elif change == "moved":
        pulls[2] = pr(2, "e" * 40)
    else:
        pulls[2]["base"]["ref"] = "other"
    client.get.reset_mock()
    assert attempt(2)["routing"]["targets"] == [1]
    client.get.assert_any_call("pulls/2")
    assert all(call.args[0] == HEAD for call in client.status.call_args_list)
    assert json.loads((tmp_path / "plan").read_text())["deferred"] == {}


@pytest.mark.parametrize("kind", ["status-rejected", "budget-saturated"])
def test_terminal_failure_remains_visible_without_reposting(retry_workflow, kind):
    pulls, client, attempt = retry_workflow
    attempt(1)
    head = pulls[2]["head"]["sha"]

    def history(sha, deadline):
        if sha == HEAD:
            raise OSError("trigger needs another attempt")
        return [{"state": "failure"}] * policy.STATUS_LIMIT if kind == "budget-saturated" else []

    def reject(sha, state, description):
        if sha == head and state == "success":
            raise policy.GitHubHTTPError(HTTPError("statuses", 422, "", {}, BytesIO(b"{}")))

    client.history.side_effect = history
    client.status.side_effect = reject
    middle = attempt(2)
    assert middle["sweep_exit"] == policy.EXIT_RERUN
    assert middle["results"][1]["kind"] == kind
    client.history.side_effect = None
    client.history.reset_mock()
    last = attempt(3)
    assert last["sweep_exit"] == policy.EXIT_NONCOMPLIANT
    assert last["results"][1]["kind"] == kind
    assert all(call.args[0] == HEAD for call in client.history.call_args_list)
    assert all(call.args[0] == HEAD for call in client.status.call_args_list)


def test_invalid_saved_pairs_cannot_select_pr_reads(retry_workflow, tmp_path):
    pulls, client, attempt = retry_workflow
    attempt(1)
    plan = tmp_path / "plan"
    saved = json.loads(plan.read_text())
    saved["deferred"] = {"0": HEAD, "02": HEAD, "invalid": HEAD, "2": None}
    plan.write_text(json.dumps(saved))
    client.pages.side_effect = lambda path: [pulls[1]]
    client.get.reset_mock()
    assert attempt(2)["routing"]["targets"] == [1]
    assert all(call.args[0].split("/")[1] == "1" for call in client.get.call_args_list
               if call.args[0].startswith("pulls/"))


def test_retry_exhaustion_reports_the_unreadable_target(retry_workflow):
    _, client, attempt = retry_workflow
    attempt(1)
    for step in (2, 3):
        result = attempt(step, unreadable=True)
        assert result["sweep_exit"] == policy.EXIT_RERUN
        assert result["routing"]["targets"] == [1, 2]
        assert result["results"][1]["kind"] == "unverified"
        assert all(call.args[0] != "d" * 40 for call in client.status.call_args_list)


def test_only_a_current_route_can_target_a_replacement_head(retry_workflow):
    pulls, client, attempt = retry_workflow
    attempt(1, push_targets=[])
    # A new head appears after routing and before the first write.
    raced = attempt(2, push_targets=[1], live_head="e" * 40)
    assert raced["sweep_exit"] == policy.EXIT_RERUN
    assert all(call.args[0] == HEAD for call in client.status.call_args_list)
    pulls[2] = pr(2, "e" * 40)
    assert attempt(3, push_targets=[2])["routing"]["targets"] == [2]
    assert [call.args[:2] for call in client.status.call_args_list] == [
        ("e" * 40, "pending"), ("e" * 40, "success")]


@pytest.mark.parametrize("change", ["closed", "moved", "retargeted", "new-run", "new-event",
                                    "new-attempt", "no-retry"])
def test_retry_does_not_extend_an_unrelated_route(retry_workflow, monkeypatch, change):
    pulls, client, attempt = retry_workflow
    if change != "no-retry":
        attempt(1, push_targets=[] if change == "new-event" else None)
    if change == "closed":
        pulls[2]["state"] = "closed"
    elif change == "moved":
        pulls[2] = pr(2, "e" * 40)
    elif change == "retargeted":
        pulls[2] = pr(2, "d" * 40, base="other")
    elif change == "new-run":
        monkeypatch.setenv("GITHUB_RUN_ID", "456")
    elif change == "new-attempt":
        monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    assert attempt(2)["routing"]["targets"] == [1]
    assert [call.args[:2] for call in client.status.call_args_list] == [
        (HEAD, "pending"), (HEAD, "success")]
