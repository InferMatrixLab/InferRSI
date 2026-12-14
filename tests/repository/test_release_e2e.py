"""Offline release gate checks using only synthetic Buildkite responses."""

import json
import sys
from pathlib import Path
from uuid import UUID

import pytest
import yaml

from tools.release import check_release_e2e as gate

ROOT = Path(__file__).resolve().parents[2]
COMMIT = "1" * 40
BASELINE = "2" * 40
ATTEMPT = "3" * 32
JOB = str(UUID(int=1))
QUERY = f"{gate.BUILDS}?branch=main&commit={COMMIT}&per_page=1"
FILES = f"{gate.BUILDS}/12/jobs/{JOB}/artifacts"
AUTH = f"{FILES}/{UUID(int=2)}/download"
FINAL = f"{FILES}/{UUID(int=3)}/download"


@pytest.fixture
def evidence():
    job = {"id": JOB, "step_key": "qwen-image-agent-a2", "state": "passed",
           "type": "script", "soft_failed": False, "exit_status": 0}
    return {
        QUERY: [{"number": 12, "branch": "main", "commit": COMMIT, "state": "passed",
                 "blocked": False, "env": {"NIGHTLY": "1"}, "jobs": [job]}],
        FILES: [{"id": str(UUID(int=i)), "job_id": JOB, "state": "finished",
                 "path": f"buildkite-artifacts/{name}.json"}
                for i, name in enumerate(("ci-authorization", "final-retest"), 2)],
        AUTH: {"buildkite_job_id": JOB, "baseline_revision": BASELINE, "intake_sha256": "a" * 64,
               "authorization": {"inferrsi_revision": COMMIT, "rule": "qwen-a2-nightly",
                                 "policy_sha256": "b" * 64, "launch_sha256": "c" * 64}},
        FINAL: {"buildkite_job_id": JOB, "baseline_revision": BASELINE, "binding_verified": True,
                "verdict": "PASS", "campaign_result_sha256": "d" * 64, "final_attempt_id": ATTEMPT,
                "final_retest_initiator": "agent", "attempt_initiators": {ATTEMPT: "agent"}},
    }


def test_verified_job_allows_only_its_release_commit(evidence):
    assert gate.verify(COMMIT, "main", evidence.__getitem__) == 12
    evidence[FINAL].update(final_retest_initiator="pytest_fallback",
                           attempt_initiators={ATTEMPT: "pytest_fallback"})
    assert gate.verify(COMMIT, "main", evidence.__getitem__) == 12


@pytest.mark.parametrize("target,change", [
    ("build", {"state": state}) for state in ("running", "failed", "canceled", "skipped")
] + [
    ("job", {"state": state}) for state in ("failed", "skipped", "timed_out", "canceled")
] + [
    ("build", {"blocked": True}), ("build", {"branch": "topic"}),
    ("build", {"pull_request": {"id": 1}}), ("build", {"commit": BASELINE}),
    ("build", {"env": {}}),
    ("build", {"env": {"NIGHTLY": "1", "INFERRSI_E2E_PREPARE_INTAKE": "1"}}),
    ("build", {"jobs": []}), ("job", {"step_key": "build-qwen-image-agent-a2"}),
    ("job", {"soft_failed": True}), ("job", {"exit_status": 1}),
    ("artifact", {"job_id": str(UUID(int=20))}), ("artifact", {"state": "expired"}),
    ("launch", {"buildkite_job_id": None}), ("auth", {"inferrsi_revision": BASELINE}),
    ("auth", {"rule": "other"}), ("auth", {"policy_sha256": ""}),
    ("final", {"buildkite_job_id": str(UUID(int=4))}), ("final", {"verdict": "FAIL"}),
    ("final", {"verdict": "INCONCLUSIVE"}), ("final", {"binding_verified": False}),
    ("final", {"binding_verified": "true"}), ("final", {"baseline_revision": COMMIT}),
    ("final", {"campaign_result_sha256": ""}), ("final", {"final_attempt_id": ""}),
    ("final", {"attempt_initiators": {ATTEMPT: "pytest_fallback"}}),
])
def test_block_ineligible_results(evidence, target, change):
    build = evidence[QUERY][0]
    items = {"build": build, "job": build["jobs"][0], "artifact": evidence[FILES][0],
             "launch": evidence[AUTH], "auth": evidence[AUTH]["authorization"],
             "final": evidence[FINAL]}
    items[target].update(change)
    with pytest.raises(gate.Blocked):
        gate.verify(COMMIT, "main", evidence.__getitem__)


@pytest.mark.parametrize("path", [QUERY, FILES])
@pytest.mark.parametrize("copies", [0, 2])
def test_missing_or_ambiguous_evidence(evidence, path, copies):
    evidence[path] *= copies
    with pytest.raises(gate.Blocked):
        gate.verify(COMMIT, "main", evidence.__getitem__)


def test_read_token_never_reaches_artifact_storage(monkeypatch, evidence):
    calls = []

    class Connection:
        def __init__(self, host, timeout):
            self.host = host

        def request(self, method, path, headers):
            assert method == "GET"
            calls.append((self.host, path, headers))
            self.path = path
            self.status = 302 if path == FINAL else 200

        def getresponse(self):
            return self

        def getheader(self, name):
            return "https://buildkiteartifacts.com/file?signature=fake"

        def read(self, limit):
            key = FINAL if self.host == "buildkiteartifacts.com" else self.path
            return json.dumps(evidence[key]).encode()

        def close(self):
            pass

    monkeypatch.setattr(gate, "HTTPSConnection", Connection)
    monkeypatch.setenv("BUILDKITE_READ_TOKEN", "fake")
    monkeypatch.setattr(sys, "argv", ["gate", "--commit", COMMIT, "--branch", "main"])
    gate.main()
    assert calls[:-1] == [("api.buildkite.com", path, {"Authorization": "Bearer fake"})
                          for path in (QUERY, FILES, AUTH, FINAL)]
    assert calls[-1] == ("buildkiteartifacts.com", "/file?signature=fake", {})
    monkeypatch.setattr(Connection, "getheader", lambda *a: "https://example.invalid/file")
    with pytest.raises(SystemExit, match="1"):
        gate.main()
    assert len(calls) == 9


def test_missing_secret_or_unreadable_receipt_blocks_without_logging(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["gate", "--commit", COMMIT, "--branch", "main"])
    monkeypatch.delenv("BUILDKITE_READ_TOKEN", raising=False)
    with pytest.raises(SystemExit, match="1"):
        gate.main()

    def unavailable(*args, **kwargs):
        raise OSError("private signed URL")

    monkeypatch.setenv("BUILDKITE_READ_TOKEN", "fake")
    monkeypatch.setattr(gate, "_get", unavailable)
    with pytest.raises(SystemExit, match="1"):
        gate.main()
    assert "private" not in capsys.readouterr().err


def test_every_publisher_requires_success_from_the_planned_revision():
    jobs = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text("utf-8"))["jobs"]
    check = jobs["e2e"]
    assert check["needs"] == ["plan", "build"]
    assert not check.get("continue-on-error")
    assert check["steps"][0]["with"]["ref"] == "${{ needs.plan.outputs.commit }}"
    step = next(s for s in check["steps"] if s.get("id") == "verify")
    assert step["env"]["RELEASE_COMMIT"] == "${{ needs.plan.outputs.commit }}"
    assert step["env"]["DEFAULT_BRANCH"] == "${{ github.event.repository.default_branch }}"
    assert step["shell"] == "bash" and not step.get("continue-on-error")
    assert step["run"].splitlines() == [
        'python -I tools/release/check_release_e2e.py --commit "$RELEASE_COMMIT" '
        '--branch "$DEFAULT_BRANCH"',
        'echo "commit=$RELEASE_COMMIT" >> "$GITHUB_OUTPUT"',
    ]
    assert check["outputs"]["commit"] == "${{ steps.verify.outputs.commit }}"
    publish = jobs["publish"]
    assert "e2e" in publish["needs"]
    assert ("needs.e2e.result == 'success' && "
            "needs.e2e.outputs.commit == needs.plan.outputs.commit &&") in publish["if"]
    assert publish["env"]["E2E_COMMIT"] == "${{ needs.e2e.outputs.commit }}"
    assert "BUILDKITE_READ_TOKEN" not in json.dumps(publish)
    path = ROOT / ".buildkite/common/ci_mirror_hardwares.yml"
    presets = yaml.safe_load(path.read_text(encoding="utf-8"))
    docker = next(value for plugin in presets["910B4_1"]["plugins"]
                  for key, value in plugin.items() if key.startswith("docker#"))
    assert {"BUILDKITE_JOB_ID", "BUILDKITE_COMMIT"} <= set(docker["environment"])
