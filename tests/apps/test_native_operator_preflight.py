"""Verify that native preflight checks the checkout and reads the Find pin."""

import json
import subprocess
from unittest.mock import Mock

import pytest

from inferrsi.apps.cli import main, native_operator
from inferrsi.apps.cli.atomic_knowledge import AtomicKnowledgeCLI
from inferrsi.knowledge.atomic import skill_catalog


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def git(*args):
        return subprocess.run(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com",
             "-c", "commit.gpgsign=false", *args],
            check=True, capture_output=True, text=True,
        ).stdout.strip()

    git("init")
    git("commit", "--allow-empty", "-m", "older")
    git("tag", "v0.12.0")
    git("commit", "--allow-empty", "-m", "target")
    git("tag", "v0.13.0")
    return git("rev-parse", "HEAD")


@pytest.mark.parametrize("target,use_full_commit", [("vllm-ascend", False), ("cann", True)])
def test_reads_one_pinned_guide_from_local_find(checkout, monkeypatch, target, use_full_commit):
    guide_ref = "checkout:kernel-writing-guide"
    revision = "sha256:" + "a" * 64
    read_args = ["read", guide_ref, "--revision", revision, "--layer", "L0"]
    find = Mock(return_value={
        "items": [{"kind": "skill", "id": "kernel-writing-guide", "read_args": read_args}],
    })
    monkeypatch.setattr(native_operator, "find", find)
    knowledge = Mock()
    knowledge.read.side_effect = [
        {"status": "delivered"}, {"status": "delivered", "content": "Operator guide"},
    ]
    target_revision = checkout if use_full_commit else "v0.13.0"

    result = native_operator.native_operator_preflight(
        knowledge, target=target, revision=target_revision, context="RMSNorm Ascend 910B",
    )

    assert result["status"] == "guide_ready"
    assert result["checkout_commit"] == checkout
    assert result["read_args"] == read_args
    knowledge.corpus.assert_called_once_with(("skill",), backend="ascend")
    assert find.call_args.kwargs["backend"] == "ascend"
    assert find.call_args.kwargs["registry"] is None
    assert target_revision in find.call_args.args[0]
    first, second = [call.args[0] for call in knowledge.read.call_args_list]
    assert (first.id, first.revision, first.layer) == (guide_ref, revision, "L0")
    assert (second.id, second.revision, second.layer) == (guide_ref, revision, "L3")
    assert second.resource == (
        f"playbooks/optimization/kernel-writing-guide/references/{target}-custom-operator-development.md"
    )


@pytest.mark.parametrize("revision,status", [
    ("v99.99.0", "target_version_unavailable"),
    ("v0.12.0", "checkout_revision_mismatch"),
])
def test_stops_before_knowledge_on_wrong_checkout(checkout, monkeypatch, revision, status):
    find = Mock()
    monkeypatch.setattr(native_operator, "find", find)
    knowledge = Mock()

    result = native_operator.native_operator_preflight(
        knowledge, target="vllm-ascend", revision=revision, context="",
    )

    assert result["status"] == status
    assert result["checkout_commit"] == checkout
    find.assert_not_called()
    assert knowledge.mock_calls == []


def test_failed_native_entry_returns_only_read_only_handoff(checkout, monkeypatch, capsys):
    monkeypatch.setattr(AtomicKnowledgeCLI, "for_request", lambda _seal: None)
    instructions = Mock()
    monkeypatch.setattr(skill_catalog, "primary_task_instructions", instructions)

    exit_code = main([
        "skills", "enter", "task-performance", "--native", "vllm-ascend",
        "--target-revision", "v99.99.0",
    ])

    result = json.loads(capsys.readouterr().out)
    assert exit_code == 2
    assert result["native_preflight"] == {
        "status": "target_version_unavailable", "target": "vllm-ascend",
        "target_revision": "v99.99.0", "checkout_commit": checkout,
    }
    assert "read-only preparation" in result["next_action"]
    assert "Keep the requested target revision" in result["next_action"]
    assert "instructions" not in result
    instructions.assert_not_called()
