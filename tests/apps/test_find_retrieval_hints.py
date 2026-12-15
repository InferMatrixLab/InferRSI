from __future__ import annotations

import hashlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from inferrsi.apps import cli
from inferrsi.apps.cli.retrieval_hints import (
    EXTERNAL_CHANNEL_DEGRADED,
    HINT_CODES,
    LOCAL_NO_MATCH_EXTERNAL_HITS,
    LOCAL_NO_MATCH_EXTERNAL_UNAVAILABLE,
    LOCAL_NO_MATCH_TRY_REFORMULATE,
    build_retrieval_hints,
    with_retrieval_hints,
)
from inferrsi.apps.views import capture_delivery, codex_knowledge
from inferrsi.benchmark import registry
from inferrsi.harness.records.knowledge_capture import read_retained
from inferrsi.knowledge import atomic_generation
from tests.apps.test_codex_knowledge_search import _cli, _import, _operation
from tests.fixtures.diagnosis import diagnosis_args
from tests.knowledge.test_atomic_generation import build_release, make_author_root
from tests.knowledge.test_atomic_reader import allow


@pytest.fixture
def benchmark_task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    library = tmp_path / "library"
    task = library / "test-work"
    task.mkdir(parents=True)
    (library / "index.json").write_text(
        json.dumps({"schema_version": 1, "packages": [task.name]}),
        encoding="utf-8",
    )
    (task / "TASK.md").write_text("Synthetic protocol control\n", encoding="utf-8")
    (task / "baseline.py").write_text("FACTOR = 1\n", encoding="utf-8")
    (task / "optimization.py").write_text(
        "import json\n"
        "def validate_arguments(args):\n    assert not args\n    return {}\n"
        "def arguments(candidate, output, settings):\n"
        "    return [str(candidate), str(output)]\n"
        "def assess(directory, settings, execution):\n"
        "    return json.loads((directory / 'measurement/result.json').read_text())\n",
        encoding="utf-8",
    )
    (task / "benchmark.py").write_text(
        "import json, runpy, sys\nfrom pathlib import Path\n"
        "value = runpy.run_path(sys.argv[1])['FACTOR']\n"
        "output = Path(sys.argv[2])\noutput.mkdir()\n"
        "result = {'status': 'completed', 'verdict': 'PASS', 'score': value}\n"
        "(output / 'result.json').write_text(json.dumps(result))\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(registry, "_library_root", lambda: library)
    return task


@pytest.fixture
def managed_session(
    tmp_path: Path,
    benchmark_task: Path,
    capsys: pytest.CaptureFixture,
) -> Path:
    root = tmp_path / "session"
    assert (
        cli.main(
            [
                "benchmarks",
                "session",
                "start",
                benchmark_task.name,
                "--session",
                str(root),
                "--rounds",
                "3",
                "--max-minutes",
                "5",
                "--evaluation-timeout-seconds",
                "15",
                "--condition",
                "synthetic-agent",
                "--evaluation-args",
                "",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert cli.main(diagnosis_args(root, "session")) == 0
    capsys.readouterr()
    return root


@pytest.fixture
def installed_generation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    author = make_author_root(tmp_path)
    generation = build_release(author, tmp_path / "_atomic", permits=allow)
    monkeypatch.setattr(
        atomic_generation,
        "__file__",
        str(tmp_path / "knowledge" / "atomic" / "generation.py"),
    )
    monkeypatch.setenv("INFERRSI_KNOWLEDGE_GENERATION", generation)


def _render_find_text(payload: dict) -> str:
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        cli._print_find(payload)
    return buffer.getvalue()


def _has_key(value: object, target: str) -> bool:
    if isinstance(value, dict):
        return target in value or any(_has_key(child, target) for child in value.values())
    if isinstance(value, list):
        return any(_has_key(child, target) for child in value)
    return False


def test_happy_path_and_non_find_envelopes_stay_byte_identical(capsys: pytest.CaptureFixture):
    hit_payload = {
        "query": "cgroupv2",
        "matched": 1,
        "returned": 1,
        "no_match": False,
        "corpus_size": 12,
        "items": [
            {
                "id": "rec",
                "authority": "package",
                "kind": "record",
                "state": "unverified",
                "score": 1.5,
            }
        ],
        "external": [
            {"channel": "cannbot-knowledge", "state": "not_enabled"},
            {"channel": "mindie-agent", "state": "backend_unknown"},
        ],
    }
    assert build_retrieval_hints(hit_payload) == []
    assert with_retrieval_hints(hit_payload) is hit_payload

    for non_search in (
        {"status": "ticket_issued", "ticket": "t-1"},
        {"receipt_directory": "mindie/r1", "result": {"results": []}},
    ):
        assert build_retrieval_hints(non_search) == []
        assert with_retrieval_hints(non_search) is non_search

    assert cli.main(["find", "cgroupv2", "--limit", "1", "--json"]) == 0
    json_out = capsys.readouterr().out
    parsed = json.loads(json_out)
    assert parsed["matched"] >= 1
    assert "retrieval_hints" not in parsed
    assert "retrieval_hints" not in json_out

    assert cli.main(["find", "cgroupv2", "--limit", "1"]) == 0
    text_out = capsys.readouterr().out
    assert "  hint [" not in text_out


def test_all_four_hint_codes_and_cuda_no_external_isolation(capsys: pytest.CaptureFixture):
    assert set(HINT_CODES) == {
        LOCAL_NO_MATCH_EXTERNAL_HITS,
        LOCAL_NO_MATCH_EXTERNAL_UNAVAILABLE,
        LOCAL_NO_MATCH_TRY_REFORMULATE,
        EXTERNAL_CHANNEL_DEGRADED,
    }

    ext_hits = with_retrieval_hints(
        {
            "query": "custom ascend op",
            "matched": 0,
            "returned": 0,
            "no_match": False,
            "corpus_size": 25,
            "items": [],
            "external": [
                {
                    "channel": "cannbot-knowledge",
                    "state": "ok",
                    "count": 1,
                    "elapsed_ms": 14,
                    "revision": "a" * 40,
                    "score_scale": "rrf",
                    "items": [
                        {
                            "score": 0.92,
                            "title": "Ascend custom op guide",
                            "locator": "cannbot://ops/custom",
                            "open": "inferrsi read --locator cannbot://ops/custom",
                        }
                    ],
                }
            ],
        }
    )
    assert [item["code"] for item in ext_hits["retrieval_hints"]] == [
        LOCAL_NO_MATCH_EXTERNAL_HITS
    ]
    assert ext_hits["retrieval_hints"][0]["channels"] == ["cannbot-knowledge"]

    ext_unavailable = with_retrieval_hints(
        {
            "query": "missing ascend topic",
            "matched": 0,
            "returned": 0,
            "no_match": None,
            "corpus_size": 25,
            "items": [],
            "external": [{"channel": "cannbot-knowledge", "state": "not_enabled"}],
        }
    )
    assert [item["code"] for item in ext_unavailable["retrieval_hints"]] == [
        LOCAL_NO_MATCH_EXTERNAL_UNAVAILABLE,
        LOCAL_NO_MATCH_TRY_REFORMULATE,
    ]
    assert ext_unavailable["retrieval_hints"][0]["channels"] == ["cannbot-knowledge"]
    for hint in ext_unavailable["retrieval_hints"]:
        assert "http://" not in hint["message"] and "https://" not in hint["message"]

    degraded_with_local = with_retrieval_hints(
        {
            "query": "cgroupv2",
            "matched": 1,
            "returned": 1,
            "no_match": False,
            "corpus_size": 25,
            "items": [
                {
                    "id": "inferrsi.common.skills.cgroup_resource_controls",
                    "authority": "package",
                    "kind": "record",
                    "state": "unverified",
                    "score": 4.2,
                    "ref": "inferrsi read package:inferrsi.common.skills.cgroup_resource_controls",
                    "next_read_content_bytes": 512,
                }
            ],
            "external": [{"channel": "cannbot-knowledge", "state": "timeout"}],
        }
    )
    assert [item["code"] for item in degraded_with_local["retrieval_hints"]] == [
        EXTERNAL_CHANNEL_DEGRADED
    ]
    assert degraded_with_local["retrieval_hints"][0]["channels"] == ["cannbot-knowledge"]

    degraded_no_match = with_retrieval_hints(
        {
            "query": "missing ascend topic",
            "matched": 0,
            "returned": 0,
            "no_match": None,
            "corpus_size": 25,
            "items": [],
            "external": [{"channel": "mindie-agent", "state": "unreachable"}],
        }
    )
    assert [item["code"] for item in degraded_no_match["retrieval_hints"]] == [
        EXTERNAL_CHANNEL_DEGRADED,
        LOCAL_NO_MATCH_EXTERNAL_UNAVAILABLE,
        LOCAL_NO_MATCH_TRY_REFORMULATE,
    ]

    for extra_flags in (["--no-external"], ["--backend", "cuda"]):
        assert cli.main(["find", "zzzxqjvkwm987", *extra_flags, "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert [item["code"] for item in payload["retrieval_hints"]] == [
            LOCAL_NO_MATCH_TRY_REFORMULATE
        ]
        assert "channels" not in payload["retrieval_hints"][0]
        assert "cannbot" not in json.dumps(payload["retrieval_hints"]).lower()

        assert cli.main(["find", "zzzxqjvkwm987", *extra_flags]) == 0
        rendered = capsys.readouterr().out
        assert f"  hint [{LOCAL_NO_MATCH_TRY_REFORMULATE}]: " in rendered
        assert LOCAL_NO_MATCH_EXTERNAL_UNAVAILABLE not in rendered


def test_codex_knowledge_decodes_text_and_json_find_outputs_with_hints():
    ext_hits_payload = with_retrieval_hints(
        {
            "query": "custom ascend op",
            "matched": 0,
            "returned": 0,
            "no_match": False,
            "corpus_size": 25,
            "items": [],
            "external": [
                {
                    "channel": "cannbot-knowledge",
                    "state": "ok",
                    "count": 1,
                    "elapsed_ms": 14,
                    "revision": "a" * 40,
                    "score_scale": "rrf",
                    "items": [
                        {
                            "score": 0.92,
                            "title": "Ascend custom op guide",
                            "locator": "cannbot://ops/custom",
                            "open": "inferrsi read --locator cannbot://ops/custom",
                        }
                    ],
                }
            ],
        }
    )
    text_ext_hits = _render_find_text(ext_hits_payload)
    assert f"  hint [{LOCAL_NO_MATCH_EXTERNAL_HITS}]: " in text_ext_hits
    call = codex_knowledge.invocation(["inferrsi", "find", "custom ascend op"])
    event, ok, spec = codex_knowledge.decode(call, 0, text_ext_hits)
    assert ok and spec["decoded"] is True
    assert event["materials"] == [{"ref": "cannbot-knowledge:ops/custom"}]

    degraded_hit_payload = with_retrieval_hints(
        {
            "query": "cgroupv2",
            "matched": 1,
            "returned": 1,
            "no_match": False,
            "corpus_size": 25,
            "items": [
                {
                    "id": "inferrsi.common.skills.cgroup_resource_controls",
                    "authority": "package",
                    "kind": "record",
                    "state": "unverified",
                    "score": 4.2,
                    "ref": "inferrsi read package:inferrsi.common.skills.cgroup_resource_controls",
                    "next_read_content_bytes": 512,
                }
            ],
            "external": [{"channel": "cannbot-knowledge", "state": "unreachable"}],
        }
    )
    text_degraded = _render_find_text(degraded_hit_payload)
    assert f"  hint [{EXTERNAL_CHANNEL_DEGRADED}]: " in text_degraded
    call_hit = codex_knowledge.invocation(["inferrsi", "find", "cgroupv2"])
    event_hit, ok_hit, _ = codex_knowledge.decode(call_hit, 0, text_degraded)
    assert ok_hit
    assert event_hit["materials"] == [
        {"ref": "package:inferrsi.common.skills.cgroup_resource_controls"}
    ]

    call_json = codex_knowledge.invocation(["inferrsi", "find", "custom ascend op", "--json"])
    event_json, ok_json, _ = codex_knowledge.decode(
        call_json, 0, json.dumps(ext_hits_payload, indent=2)
    )
    assert ok_json
    assert event_json["materials"] == [{"ref": "cannbot-knowledge:ops/custom"}]

    _, ok_orphan, _ = codex_knowledge.decode(
        call,
        0,
        f"  hint [{LOCAL_NO_MATCH_TRY_REFORMULATE}]: No matches found.\n",
    )
    assert not ok_orphan


def test_session_capture_and_delegated_ticket_digests_remain_untouched(
    installed_generation,
    managed_session: Path,
    capsys: pytest.CaptureFixture,
):
    query = "zzzxqjvkwm987"
    assert (
        cli.main(["find", query, "--session", str(managed_session), "--no-external"]) == 0
    )
    direct = json.loads(capsys.readouterr().out)
    assert [item["code"] for item in direct["retrieval_hints"]] == [
        LOCAL_NO_MATCH_TRY_REFORMULATE
    ]

    capture_path = managed_session / direct["reference"]["path"]
    raw_bytes = capture_path.read_bytes()
    assert hashlib.sha256(raw_bytes).hexdigest() == direct["reference"]["sha256"]
    capture_doc = json.loads(raw_bytes)
    assert not _has_key(capture_doc, "retrieval_hints")
    assert read_retained(managed_session, direct["reference"]) == capture_doc

    assert (
        cli.main(
            [
                "find",
                query,
                "--session",
                str(managed_session),
                "--no-external",
                "--delegate-indexer",
            ]
        )
        == 0
    )
    issued = json.loads(capsys.readouterr().out)
    assert "retrieval_hints" not in issued

    assert (
        cli.main(
            [
                "session",
                "indexer-ticket",
                "prepare",
                "--session",
                str(managed_session),
                "--ticket",
                issued["ticket"],
            ]
        )
        == 0
    )
    prepared = json.loads(capsys.readouterr().out)
    assert "retrieval_hints" not in prepared
    prepared_file = managed_session / "indexer-tickets" / issued["ticket"] / "prepared.json"
    assert not _has_key(json.loads(prepared_file.read_bytes()), "retrieval_hints")

    assert (
        cli.main(
            [
                "session",
                "indexer-ticket",
                "commit",
                "--session",
                str(managed_session),
                "--ticket",
                issued["ticket"],
            ]
        )
        == 0
    )
    committed = json.loads(capsys.readouterr().out)
    assert "retrieval_hints" not in committed
    committed_bytes = (managed_session / committed["reference"]["path"]).read_bytes()
    assert hashlib.sha256(committed_bytes).hexdigest() == committed["reference"]["sha256"]
    committed_doc = json.loads(committed_bytes)
    assert not _has_key(committed_doc, "retrieval_hints")


def test_knowledge_off_session_stays_silent_at_both_layers(
    tmp_path: Path,
    benchmark_task: Path,
    capsys: pytest.CaptureFixture,
):
    session_dir = tmp_path / "knowledge-off-session"
    assert (
        cli.main(
            [
                "benchmarks",
                "session",
                "start",
                benchmark_task.name,
                "--session",
                str(session_dir),
                "--condition",
                "ablation-off",
                "--knowledge",
                "off",
                "--rounds",
                "4",
                "--max-minutes",
                "2",
                "--evaluation-timeout-seconds",
                "10",
                "--evaluation-args",
                "",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert cli.main(diagnosis_args(session_dir, "session")) == 0
    capsys.readouterr()

    state_before = (session_dir / "state.json").read_bytes()
    with pytest.raises(SystemExit) as refused:
        cli.main(["find", "zzzxqjvkwm987", "--session", str(session_dir)])
    assert refused.value.code == 2
    streams = capsys.readouterr()
    assert "retrieval_hints" not in streams.out
    assert "retrieval_hints" not in streams.err
    assert (session_dir / "state.json").read_bytes() == state_before

    assert cli.main(["session", "status", "--session", str(session_dir)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert "retrieval_guidance" not in status


def test_evidence_import_search_accepts_standalone_and_managed_find_with_hints(tmp_path: Path):
    campaign = tmp_path / "campaign"
    cli.create_campaign(campaign, "hints-attribution", backend="cuda")

    text_argv, text_out = _cli(
        tmp_path, "find", "zzzxqjvkwm987", "--no-external"
    )
    assert f"  hint [{LOCAL_NO_MATCH_TRY_REFORMULATE}]: " in text_out

    json_argv, json_out = _cli(
        tmp_path, "find", "zzzxqjvkwm987", "--no-external", "--json"
    )
    assert json.loads(json_out)["retrieval_hints"][0]["code"] == LOCAL_NO_MATCH_TRY_REFORMULATE

    scoped_argv, scoped_out = _cli(
        tmp_path,
        "find",
        "zzzxqjvkwm987",
        "--session",
        str(campaign),
        "--no-external",
    )
    scoped_parsed = json.loads(scoped_out)
    assert scoped_parsed["retrieval_hints"][0]["code"] == LOCAL_NO_MATCH_TRY_REFORMULATE
    context_id = Path(scoped_parsed["reference"]["path"]).stem

    rows = [
        *_operation(tmp_path, text_argv, text_out, "find-text"),
        *_operation(tmp_path, json_argv, json_out, "find-json"),
        *_operation(tmp_path, scoped_argv, scoped_out, "find-scoped"),
    ]
    local_report, archive_report = _import(
        tmp_path, rows, context_ids=[context_id], campaign=campaign
    )
    for report in (local_report, archive_report):
        assert report["coverage"] == "complete"
        assert report["unresolved_command_lines"] == []
        assert report["observed"] == {"searches": 3, "hits": 0, "unique_hits": 0, "used": 0}
    scoped_event = next(
        event for event in archive_report["events"] if event.get("context_id") == context_id
    )
    assert scoped_event["delivery"]["output_state"] == "verified"

    base_envelope = capture_delivery.managed_local_output(scoped_out.rstrip("\n"))
    joint_with_hints = (
        base_envelope[:-2]
        + ',\n  "external": '
        + json.dumps(
            {
                "channel": "cannbot-knowledge",
                "state": "timeout",
                "count": 0,
                "items": [],
                "context_ref": scoped_parsed["reference"]["path"],
            },
            indent=2,
        )
        + ',\n  "retrieval_hints": '
        + json.dumps(
            [
                {
                    "code": EXTERNAL_CHANNEL_DEGRADED,
                    "message": "External channel timed out.",
                    "channels": ["cannbot-knowledge"],
                }
            ],
            indent=2,
        )
        + "\n}"
    )
    assert capture_delivery.managed_local_output(joint_with_hints) == base_envelope
    matched, external = capture_delivery._matched_envelope(
        "Output:\n" + joint_with_hints,
        capture_delivery.portable_find_return(base_envelope),
    )
    assert matched is True
    assert external["channel"] == "cannbot-knowledge"

    tampered = joint_with_hints.replace(EXTERNAL_CHANNEL_DEGRADED, "bogus_code")
    assert capture_delivery.managed_local_output(tampered) == tampered
    assert (
        capture_delivery._matched_envelope(
            "Output:\n" + tampered,
            capture_delivery.portable_find_return(base_envelope),
        )[0]
        is False
    )


def test_workswarm_find_json_consumer_projection_accepts_hit_and_no_match(
    capsys: pytest.CaptureFixture,
):
    def project_workswarm_find(query: str) -> dict:
        assert cli.main(["find", "--no-external", "--limit", "3", "--json", "--", query]) == 0
        raw = json.loads(capsys.readouterr().out)
        items = [
            {
                "ref": f"{row['authority']}:{row['id']}",
                "kind": row["kind"],
                "title": row.get("title", ""),
                "score": row["score"],
                "read_args": row.get("read_args", []),
            }
            for row in raw["items"]
        ]
        return {
            "query": raw["query"],
            "matched": raw["matched"],
            "no_match": raw["no_match"],
            "corpus_size": raw["corpus_size"],
            "knowledge_generation": raw.get("knowledge_generation"),
            "items": items,
            "has_hints": "retrieval_hints" in raw,
        }

    hit = project_workswarm_find("cgroupv2")
    assert hit["matched"] >= 1
    assert hit["no_match"] is False
    assert hit["has_hints"] is False
    assert len(hit["items"]) >= 1

    miss = project_workswarm_find("zzzxqjvkwm987")
    assert miss["matched"] == 0
    assert miss["no_match"] is True
    assert miss["items"] == []
    assert miss["has_hints"] is True


def test_views_do_not_import_cli_for_retrieval_hint_codes():
    import ast

    views_dir = Path(codex_knowledge.__file__).resolve().parent
    for name in ("codex_knowledge.py", "capture_delivery.py", "retrieval_hints.py"):
        tree = ast.parse((views_dir / name).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert not (node.level >= 2 and module.startswith("cli")), (name, module)
                assert not module.startswith("inferrsi.apps.cli"), (name, module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("inferrsi.apps.cli"), (name, alias.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert (node.module or "") != "cli.retrieval_hints", name
                assert (node.module or "") != "inferrsi.apps.cli.retrieval_hints", name

