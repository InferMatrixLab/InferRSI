"""Verify that native preflight checks the checkout and reads the Find pin."""

import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from inferrsi.apps.cli import main, native_operator
from inferrsi.apps.cli.atomic_knowledge import AtomicKnowledgeCLI
from inferrsi.knowledge.atomic import skill_catalog
from inferrsi.knowledge.atomic.knowledge_operations import KnowledgeReader

_LIBRARY = Path(skill_catalog.__file__).parents[1] / "data/skill_library"
_GUIDE = Path("playbooks/optimization/kernel-writing-guide")


def _git(repo, *args):
    return subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com",
         "-c", "commit.gpgsign=false", *args],
        cwd=repo, check=True, capture_output=True, text=True,
    ).stdout.strip()


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    repo = tmp_path / "Ascend 算子"
    repo.mkdir()
    monkeypatch.chdir(repo)
    _git(repo, "init")
    _git(repo, "commit", "--allow-empty", "-m", "older")
    _git(repo, "tag", "v0.12.0")
    _git(repo, "commit", "--allow-empty", "-m", "target")
    _git(repo, "tag", "v0.13.0")
    _git(repo, "tag", "v8.5.0")
    return repo, _git(repo, "rev-parse", "HEAD")


def _native(repo, target, revision):
    return main([
        "read", "--task", "task-performance", "--native", target,
        "--target-revision", revision, "--target-checkout", str(repo),
    ])


@pytest.mark.parametrize("target,tag", [("vllm-ascend", "v0.13.0"), ("cann", None)])
def test_plain_library_reads_pinned_native_resource(checkout, capsys, monkeypatch, target, tag):
    repo, head = checkout
    monkeypatch.delenv("INFERRSI_KNOWLEDGE_GENERATION", raising=False)
    assert _native(repo, target, tag or head) == 0
    result = json.loads(capsys.readouterr().out)
    preflight = result["native_preflight"]
    assert result["instructions"]
    assert preflight["status"] == "source_guide_ready"
    assert preflight["knowledge_source"] == "unsealed_library"
    assert "knowledge_generation" not in preflight
    assert preflight["checkout_commit"] == head
    assert preflight["target_revision"] == (tag or head)
    pin = preflight["guide_revision"]
    assert pin.startswith("sha256:") and pin in preflight["read_args"]
    resource = _GUIDE / "references" / f"{target}-custom-operator-development.md"
    assert preflight["guide"]["content"] == (_LIBRARY / resource).read_bytes().decode()


def test_plain_library_rechecks_entire_bundle_before_delivery(checkout, capsys, monkeypatch):
    repo, head = checkout
    library = repo.parent / "library"
    shutil.copytree(_LIBRARY / _GUIDE, library / _GUIDE)
    index = json.loads((_LIBRARY / "skill-index.json").read_text(encoding="utf-8"))
    index["skills"] = {_GUIDE.name: index["skills"][_GUIDE.name]}
    (library / "skill-index.json").write_text(json.dumps(index), encoding="utf-8")
    monkeypatch.setattr("inferrsi.apps.cli._skill_library", lambda *_: (library, None))
    resource = KnowledgeReader.resource
    read = []

    def change_sibling(reader, *args, **kwargs):
        read.append(kwargs["revision"])
        with (library / _GUIDE / "SKILL.md").open("ab") as stream:
            stream.write(b" ")
        return resource(reader, *args, **kwargs)

    monkeypatch.setattr(KnowledgeReader, "resource", change_sibling)
    assert _native(repo, "cann", head) == 2
    result = json.loads(capsys.readouterr().out)
    assert read == [result["native_preflight"]["guide_revision"]]
    assert result["native_preflight"]["status"] == "pinned_guide_unavailable"
    assert "instructions" not in result


@pytest.mark.parametrize("generation", ["malformed", "sha256:" + "f" * 64])
def test_declared_generation_never_retries_plain_library(checkout, capsys, monkeypatch, generation):
    repo, head = checkout
    monkeypatch.setenv("INFERRSI_KNOWLEDGE_GENERATION", generation)
    monkeypatch.setattr(KnowledgeReader, "find", Mock(side_effect=AssertionError))
    with pytest.raises(SystemExit) as exc:
        _native(repo, "cann", head)
    assert exc.value.code == 2
    output = capsys.readouterr()
    assert "instructions" not in output.out
    assert "generation" in output.err.lower() or "_atomic" in output.err


@pytest.mark.parametrize("target,use_full_commit", [("vllm-ascend", False), ("cann", True)])
def test_reads_one_pinned_guide_from_local_find(checkout, monkeypatch, target, use_full_commit):
    repo, head = checkout
    subdir = repo / "src"
    subdir.mkdir()
    monkeypatch.chdir(subdir)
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
    target_revision = head if use_full_commit else "v0.13.0"

    result = native_operator.native_operator_preflight(
        knowledge, target=target, revision=target_revision, context="RMSNorm Ascend 910B",
        target_checkout=repo,
    )

    assert result["status"] == "guide_ready"
    assert result["checkout_commit"] == head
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
def test_stops_before_knowledge_on_wrong_revision(checkout, monkeypatch, revision, status):
    repo, head = checkout
    find = Mock()
    monkeypatch.setattr(native_operator, "find", find)
    knowledge = Mock()

    result = native_operator.native_operator_preflight(
        knowledge, target="vllm-ascend", revision=revision, context="", target_checkout=repo,
    )

    assert result["status"] == status
    assert result["checkout_commit"] == head
    find.assert_not_called()
    assert knowledge.mock_calls == []


def test_failed_native_entry_returns_only_read_only_handoff(checkout, monkeypatch, capsys):
    repo, head = checkout
    monkeypatch.setattr(AtomicKnowledgeCLI, "for_request", lambda _seal: None)
    instructions = Mock()
    monkeypatch.setattr(skill_catalog, "primary_task_instructions", instructions)

    exit_code = main([
        "read", "--task", "task-performance", "--native", "vllm-ascend",
        "--target-revision", "v99.99.0", "--target-checkout", str(repo),
    ])

    result = json.loads(capsys.readouterr().out)
    assert exit_code == 2
    assert result["native_preflight"] == {
        "status": "target_version_unavailable", "target": "vllm-ascend",
        "target_revision": "v99.99.0", "checkout_commit": head,
    }
    assert "read-only preparation" in result["next_action"]
    assert "Keep the requested target revision" in result["next_action"]
    assert "instructions" not in result
    instructions.assert_not_called()


@pytest.mark.parametrize("target,revision", [("vllm-ascend", "v0.13.0"), ("cann", "v8.5.0")])
def test_native_entry_rejects_another_checkout_with_same_tag(
    checkout, monkeypatch, capsys, target, revision,
):
    repo, head = checkout
    other = repo.parent / "other-project"
    other.mkdir()
    _git(other, "init")
    _git(other, "commit", "--allow-empty", "-m", "unrelated project")
    _git(other, "tag", revision)
    assert _git(other, "rev-parse", revision) == _git(other, "rev-parse", "HEAD") != head
    monkeypatch.chdir(other)
    find = Mock()
    knowledge = Mock()
    monkeypatch.setattr(native_operator, "find", find)
    monkeypatch.setattr(AtomicKnowledgeCLI, "for_request", lambda _seal: knowledge)

    exit_code = main([
        "read", "--task", "task-performance", "--native", target,
        "--target-revision", revision, "--target-checkout", str(repo),
    ])

    result = json.loads(capsys.readouterr().out)
    assert exit_code == 2
    assert result["native_preflight"]["status"] == "target_checkout_mismatch"
    assert "guide" not in result["native_preflight"]
    assert "instructions" not in result
    assert "read-only preparation" in result["next_action"]
    assert _git(other, "status", "--porcelain") == ""
    find.assert_not_called()
    assert knowledge.mock_calls == []


def test_native_entry_requires_a_confirmed_checkout(checkout, monkeypatch, capsys):
    find = Mock()
    monkeypatch.setattr(native_operator, "find", find)
    monkeypatch.setattr(AtomicKnowledgeCLI, "for_request", lambda _seal: None)

    exit_code = main([
        "read", "--task", "task-performance", "--native", "vllm-ascend",
        "--target-revision", "v0.13.0",
    ])

    result = json.loads(capsys.readouterr().out)
    assert exit_code == 2
    assert result["native_preflight"]["status"] == "target_checkout_unconfirmed"
    assert "instructions" not in result
    assert "read-only preparation" in result["next_action"]
    find.assert_not_called()


def test_plain_task_routes_to_readable_guide_and_scripts(capsys, monkeypatch):
    monkeypatch.delenv("INFERRSI_KNOWLEDGE_GENERATION", raising=False)

    def read(*args):
        assert main(list(args)) == 0
        return json.loads(capsys.readouterr().out)

    task = read("read", "--task", "task-performance")["instructions"]
    for term in ("kernel-writing-guide", "CUDA", "Triton", "--native", "knowledge-off"):
        assert term in task
    for backend in ("cuda", "ascend"):
        hits = read("find", "kernel-writing-guide Triton", "--kinds", "skill",
                    "--backend", backend, "--no-external", "--json")
        hit = next(item for item in hits["items"] if item["id"] == "kernel-writing-guide")
        guide = read(*hit["read_args"])["content"]
        for term in ("ops-perf-optimize", "torch_npu", "MindIE-Agent", "Triton-CUDA"):
            assert term in guide
    for script in ("verify_kernel.py", "triton_tail.py"):
        resolved = read("skills", "resource", "kernel-writing-guide", f"scripts/{script}")
        assert Path(resolved["path"]).samefile(_LIBRARY / _GUIDE / "scripts" / script)
