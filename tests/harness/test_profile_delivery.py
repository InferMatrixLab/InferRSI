"""Frozen capture lifecycle, vendor export replay and session-clock attribution."""

import gzip
import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.views.profile_report import profile_panels
from inferrsi.harness.analyzer.attribution import suggestions
from inferrsi.harness.evaluator import service_measurement_decision, service_trial_gate
from inferrsi.harness.profiler.capture import collect_traces
from inferrsi.harness.profiler.decoders import decode_bytes
from inferrsi.harness.profiler.plan import ProfilerPlan
from inferrsi.harness.records import load_profile_receipt
from tests.fixtures.service_reuse import begin, call, settings, submit
from tests.fixtures.service_reuse import campaign as campaign

FIXTURE = Path(__file__).parents[1] / "fixtures/profile/single-trace.json"


def spec(driver="script", version="kineto-summary-v1"):
    return {
        "version": 1,
        "driver": driver,
        "backend": "torch-cuda",
        "decoder_version": version,
        "timeout_seconds": 30,
        "max_raw_bytes": 1 << 20,
        "scopes": [],
        "workload": "diagnostic",
        "window": {"kind": "requests", "warmup": 1, "active": 1},
    }


def _retained_summary_args(root, version):
    from inferrsi.harness.profiler import decode_profile
    from inferrsi.harness.records import retain_profile
    from tests.harness.test_profiler import _receipt

    raw = FIXTURE.read_bytes()
    if version == "chrome-trace-gzip-v1":
        raw = gzip.compress(raw, mtime=0)
    receipt = _receipt(raw, version)
    source = root / "source"
    source.write_bytes(raw)
    retain_profile(root, source, receipt, decode=decode_profile)
    source.unlink()
    return ["profile", "summarize", "--directory", str(root), "--capture-id", receipt.capture_id]


@pytest.mark.parametrize(
    "version", ["chrome-trace-json-v1", "chrome-trace-gzip-v1", "kineto-summary-v1"]
)
@pytest.mark.parametrize("scopes", [[], ["stage"]], ids=["empty", "named"])
def test_retained_summary_with_planned_scope_projection(tmp_path, capsys, version, scopes):
    args = _retained_summary_args(tmp_path, version)

    def replay(*options):
        assert main([*args, *options]) == 0
        return json.loads(capsys.readouterr().out)

    original = replay()
    draft = replay("--diagnosis-draft")
    plan = tmp_path / "plan.json"
    profiler = {**spec("script", version), "scopes": scopes}
    plan.write_text(json.dumps({"profiler": profiler}), encoding="utf-8")
    full = replay()
    projection, = full.pop("projection")
    assert full == original
    assert replay("--diagnosis-draft") == draft
    assert projection["member"] is None
    if version == "kineto-summary-v1":
        assert projection["breakdown"] == ({"stage": 30} if scopes else {})
    else:
        assert projection == {
            "member": None, "unavailable": "Chrome overviews do not provide scope durations",
        }
        assert "decoder_version" not in full["summary"]


@pytest.mark.parametrize(
    "version", ["chrome-trace-json-v1", "chrome-trace-gzip-v1", "kineto-summary-v1"]
)
@pytest.mark.parametrize("compact", [True, False], ids=["absent", "other"])
def test_retained_summary_omits_unmatched_projection(tmp_path, capsys, version, compact):
    args = _retained_summary_args(tmp_path, version)
    assert main(args) == 0
    original = json.loads(capsys.readouterr().out)
    assert "projection" not in original
    profiler = {"workload": "load", "scopes": ["stage"]}
    if not compact:
        profiler["decoder_version"] = "torch-npu-trace-v1"
    (tmp_path / "plan.json").write_text(json.dumps({"profiler": profiler}), encoding="utf-8")
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == original


@pytest.mark.parametrize("content", ["{", "[]", '{"profiler":["invalid"]}', '{"profiler":"bad"}'])
def test_retained_summary_survives_an_unusable_optional_plan(tmp_path, capsys, content):
    args = _retained_summary_args(tmp_path, "chrome-trace-json-v1")
    assert main(args) == 0
    reference = capsys.readouterr().out
    (tmp_path / "plan.json").write_text(content, encoding="utf-8")
    assert main(args) == 0
    assert capsys.readouterr().out == reference


@pytest.mark.parametrize(
    "version", ["chrome-trace-json-v1", "chrome-trace-gzip-v1", "kineto-summary-v1"]
)
@pytest.mark.parametrize("fields", [{}, {"scopes": None}, {"scopes": {"stage": 30}}])
def test_retained_summary_with_unusable_planned_scopes(tmp_path, capsys, version, fields):
    args = _retained_summary_args(tmp_path, version)
    assert main(args) == 0
    original = json.loads(capsys.readouterr().out)
    plan = {"profiler": {"decoder_version": version, **fields}}
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    reason = ("Invalid planned profile scopes" if version == "kineto-summary-v1"
              else "Chrome overviews do not provide scope durations")
    assert report.pop("projection") == [{"member": None, "unavailable": reason}]
    assert report == original


def test_plan_rejects_ambiguous_workload_or_driver():
    config = settings()
    with pytest.raises(ValueError, match="conflicting"):
        ProfilerPlan.parse(spec(), config)
    config["commands"].pop("profile")
    for overrides in (
        {"workload": config["scenarios"][0]["workload"]},
        {"max_raw_bytes": 2**31},
        {"driver": "wrap"},
        {"window": {"kind": "requests", "active": True}},
    ):
        with pytest.raises(ValueError):
            ProfilerPlan.parse({**spec(), **overrides}, config)


@pytest.mark.parametrize(
    "driver,version", [("script", "kineto-summary-v1"), ("http", "kineto-dir-tar-v1")]
)
def test_managed_inline_backfill_and_readonly_report(campaign, driver, version):
    root = campaign["root"]
    config = json.loads(campaign["config"].read_text())
    config["commands"].pop("profile")
    config["commands"]["profile_workload"] = ["{python}", "{protocol}/diagnostic.py", "{result}"]
    config["profiler"] = spec(driver, version)
    campaign["config"].write_text(json.dumps(config))
    protocol = root.parent / "protocol"
    (protocol / "trace.json").write_bytes(FIXTURE.read_bytes())
    (protocol / "diagnostic.py").write_text(
        "import json, os, shutil, sys\nfrom pathlib import Path\n"
        'request = Path(os.environ["INFERRSI_ATTEMPT_REQUEST"])\n'
        'shutil.copyfile(Path(__file__).with_name("trace.json"), request.parent / "script.json")\n'
        "Path(sys.argv[1]).write_text(json.dumps(dict(binding=json.loads(request.read_text()),"
        'status="completed", workload=os.environ["INFERRSI_PROFILE_WORKLOAD"],'
        'window=json.loads(os.environ["INFERRSI_PROFILE_WINDOW"]),raw_artifact="script.json")))\n'
    )
    p = protocol / "protocol.py"
    p.write_text(
        p.read_text()
        .replace(
            "        def do_GET(self):",
            """        def do_POST(self):
            if self.path == "/stop_profile":
                traces = attempt / "traces"
                traces.mkdir()
                fixture = Path(__file__).with_name("trace.json")
                (traces / "worker.json").write_bytes(fixture.read_bytes())
            self.send_response(200)
            self.end_headers()

        def do_GET(self):""",
        )
        .replace(
            "                    ready=True,",
            """                    ready=True,
                    profiler={"endpoint": "http://127.0.0.1:" + str(self.server.server_port),
                              "trace_directory": "traces"},""",
        )
    )
    begin(campaign)
    assert json.loads((root / "plan.json").read_text())["profiler"] == config["profiler"]
    manifest = json.loads((root / "campaign.json").read_text())
    assert manifest["profiler"] == config["profiler"]
    observation = submit(campaign, a=90)["latest_observation"]
    inline = observation["profiling"]
    later = call(campaign, "profile", "--round", 1)["profiling"]
    assert inline["capture_id"] != later["capture_id"]
    for capture in (inline, later):
        assert (
            main(
                [
                    "profile",
                    "summarize",
                    "--directory",
                    str(root),
                    "--capture-id",
                    capture["capture_id"],
                    "--diagnosis-draft",
                ]
            )
            == 0
        )
        report = json.loads(campaign["capsys"].readouterr().out)
        assert report["suggestions"][0]["evidence"]["decoder_version"] == version
        assert profile_panels(root, [{"profiling": capture}])[capture["capture_id"]]["traces"]
    manifest["profiler"]["workload"] = "changed"
    (root / "campaign.json").write_text(json.dumps(manifest))
    with pytest.raises(SystemExit) as error:
        main(["session", "status", "--session", str(root)])
    assert error.value.code == 2


@pytest.mark.parametrize(
    "status,cleanup", [("completed", False), ("timeout", None), ("exception", None)]
)
def test_planned_phase_unverified_cleanup_preserves_checkpoint(
    campaign, monkeypatch, status, cleanup,
):
    from inferrsi.harness.executor.trials import external

    root = campaign["root"]
    config = json.loads(campaign["config"].read_text())
    config["commands"].pop("profile")
    (root.parent / "protocol/diagnostic.py").write_text("pass\n")
    config["commands"]["profile_workload"] = ["{python}", "{protocol}/diagnostic.py", "{result}"]
    config["profiler"] = spec()
    campaign["config"].write_text(json.dumps(config))
    begin(campaign)
    execute = external.execute_trial
    phases = []

    def unconfirmed(command, workspace, directory, *args, **kwargs):
        result = execute(command, workspace, directory, *args, **kwargs)
        if directory.parent.name == "profile":
            phases.append(directory.name)
            assert result["returncode"] == 0
            if status == "exception":
                raise OSError("lost the diagnostic client's receipt")
            result.update(status=status, cleanup_verified=cleanup)
        return result

    monkeypatch.setattr(external, "execute_trial", unconfirmed)
    submit(campaign, a=90, expected=2)
    receipt, = (root / "rounds/round-01").glob("attempt-*/execution/execution.json")
    record = json.loads(receipt.read_text())
    assert record["client_cleanup_verified"] is False
    assert phases == ["warmup"]
    assert record["external_cleanup_verified"] is True
    assert record["cleanup_verified"] is False
    assert record["checkpoint"]["measurements"] and record["checkpoint"]["quality"]
    assert record["checkpoint"]["assessment"]["verdict"] == "PASS"
    assert record["assessment"]["verdict"] == "INCONCLUSIVE"
    assert not record.get("profile")


def test_multi_rank_replay_and_archive_limits(tmp_path):
    for rank in (1, 0):
        raw = json.loads(FIXTURE.read_text())
        raw["distributedInfo"] = {"rank": rank}
        (tmp_path / f"{rank}.json.gz").write_bytes(gzip.compress(json.dumps(raw).encode()))
    packed = collect_traces(tmp_path, 1 << 20, archive=True)
    assert collect_traces(tmp_path, 1 << 20, archive=True) == packed
    summary = decode_bytes(packed, "kineto-dir-tar-v1")
    assert [t["summary"]["coverage"]["rank"] for t in summary["traces"]] == [0, 1]
    assert summary["coverage"]["clock"] == "independent_trace_clocks"
    with pytest.raises(ValueError):
        collect_traces(tmp_path, 128, archive=True)


def test_msprof_decimal_epoch_preserves_submicrosecond_kernel_time(tmp_path):
    trace = [
        {"ph": "M", "name": "process_name", "pid": 12, "args": {"name": "Ascend Hardware"}},
        {"ph": "X", "name": "PROFILING_ENABLE", "pid": 12, "tid": 49,
         "ts": "1796306809783475.660", "dur": 0.02},
        {"ph": "X", "name": "Add", "pid": 12, "tid": 47, "ts": "1796306809783475.760", "dur": 0.04},
    ]
    (tmp_path / "msprof_device.json").write_text(json.dumps(trace))
    raw = collect_traces(tmp_path, 16384, archive=True, pattern="msprof_*.json")
    summary = decode_bytes(raw, "msprof-tar-v1")["traces"][0]["summary"]
    assert summary["coverage"]["timestamp_origin_us"] == 1796306809783475
    assert summary["devices"][0]["category_us"]["compute"] == pytest.approx(0.04)
    assert summary["devices"][0]["start_us"] == pytest.approx(0.760)


def test_native_ascend_exports_are_offline(tmp_path):
    trace = [
        {"ph": "M", "name": "process_name", "pid": 12, "args": {"name": "Ascend Hardware"}},
        {"ph": "X", "name": "MatMul", "pid": 12, "tid": 2, "ts": 10, "dur": 5},
        {"ph": "X", "name": "HCCL_Reduce", "pid": 12, "tid": 2, "ts": 18, "dur": 3},
    ]
    raw = json.dumps(trace).encode()
    (tmp_path / "msprof_001.json").write_bytes(raw)
    summary = decode_bytes(raw, "torch-npu-trace-v1")
    assert summary["devices"][0]["category_us"] == {"communication": 3, "compute": 5, "idle": 3}
    bundle = collect_traces(tmp_path, 16384, archive=True, pattern="msprof_*.json")
    assert decode_bytes(bundle, "msprof-tar-v1")["traces"][0]["summary"] == summary


def test_nsys_sqlite_clock_and_name_resolution(tmp_path):
    path = tmp_path / "vendor.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
            INSERT INTO StringIds VALUES (1,'gemm');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
                (start INTEGER,end INTEGER,globalPid INTEGER,streamId INTEGER,deviceId INTEGER,
                 shortName INTEGER);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(1000,5500,123,2,0,1);
        """)
    raw = path.read_bytes()
    summary = decode_bytes(raw, "nsys-sqlite-v1")
    assert summary["operators"] == [{"kind": "device", "name": "gemm", "self_us": 4.5, "calls": 1}]
    assert decode_bytes(raw, "nsys-sqlite-v1") == summary
    with pytest.raises(ValueError):
        decode_bytes(b"invalid", "nsys-sqlite-v1")


@pytest.fixture
def omni_ledger():
    return {
        "schema_version": 1,
        "clock": {"source": "CLOCK_MONOTONIC", "unit": "ns", "origin": "session_opened"},
        "dropped_spans": 0,
        "dropped_turns": 0,
        "stages": [{"stage_id": 0, "name": "thinker"}],
        "turns": [
            {
                "epoch": 0,
                "turn_id": 1,
                "late_spans": 0,
                "final": True,
                "chunks": [
                    {
                        "seq": 1,
                        "submitted_ns": 0,
                        "done_ns": 9000,
                        "stage_work": [{"stage_id": 0, "spans": [[1000, 4000], [4000, 2000]]}],
                    }
                ],
            }
        ],
    }


def test_omni_stage_union_preserves_separate_profile_clocks(omni_ledger):
    summary = decode_bytes(FIXTURE.read_bytes(), "kineto-summary-v1")
    drafts = suggestions(summary, "capture", "digest", (omni_ledger, "ledger-digest"))
    assert drafts[0]["kind"] == "stage" and drafts[0]["observed_us"] == 5
    assert drafts[0]["evidence"]["ledger_sha256"] == "ledger-digest"
    assert drafts[0]["evidence"]["clock"] != drafts[1]["evidence"]["clock"]


def test_profile_summarize_chrome_preserves_omni_attribution(tmp_path, capsys, omni_ledger):
    ledger = tmp_path / "ledger.json"
    ledger.write_bytes(json.dumps(omni_ledger).encode())
    args = [
        "profile", "summarize", "--source", str(FIXTURE),
        "--decoder-version", "chrome-trace-json-v1", "--capture-id", "capture",
        "--ledger", str(ledger), "--diagnosis-draft",
    ]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["timeline"] == "independent_session_clock"
    (stage,) = report["suggestions"]
    assert (stage["kind"], stage["name"], stage["observed_us"]) == ("stage", "thinker", 5)
    evidence = stage["evidence"]
    assert evidence["clock"] == "CLOCK_MONOTONIC/session_opened"
    assert evidence["ledger_sha256"] == hashlib.sha256(ledger.read_bytes()).hexdigest()
    assert evidence["raw_sha256"] == hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    assert evidence["capture_id"] == "capture"
    assert evidence["decoder_version"] == "chrome-trace-json-v1"

    ledger.write_bytes(b"{}")
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    assert "unsupported vLLM-Omni session ledger or clock" in capsys.readouterr().err


def test_wrap_is_backfill_only_and_exports_after_cleanup(campaign, monkeypatch, tmp_path):
    from types import SimpleNamespace

    from inferrsi.harness.profiler import wrap

    events = []
    config = json.loads(campaign["config"].read_text())
    config["commands"]["profile_workload"] = ["{python}", "{protocol}/window.py", "{result}"]
    del config["commands"]["profile"]
    config["profiler"] = {**spec("wrap", "nsys-sqlite-v1"), "backend": "nsys"}
    campaign["config"].write_text(json.dumps(config))
    (tmp_path / "protocol/window.py").write_text(
        "import os,json,sys\nfrom pathlib import Path\n"
        'Path(sys.argv[1]).write_text(json.dumps({"status":"completed",'
        '"binding":json.loads(Path(os.environ["INFERRSI_ATTEMPT_REQUEST"]).read_text()),'
        '"workload":os.environ["INFERRSI_PROFILE_WORKLOAD"],'
        '"window":json.loads(os.environ["INFERRSI_PROFILE_WINDOW"])}))\n'
    )

    class Backend:
        def __init__(self, backend, decoder, directory, identity):
            self.attempt = directory.parent

        def launch(self, argv):
            events.append("launch")
            return argv

        def signal(self, action, timeout):
            events.append(action)

        def export(self, timeout):
            assert json.loads((self.attempt / "service/owner.json").read_text())["domain_empty"]
            events.append("export")
            path = self.attempt / "test.sqlite"
            with sqlite3.connect(path) as db:
                db.executescript("""
                    CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY
                    (start INTEGER,end INTEGER,globalPid INTEGER,streamId INTEGER,
                     deviceId INTEGER,bytes INTEGER);
                    INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (10,50,1,0,0,4);
                """)
            return path, None

    monkeypatch.setattr(wrap, "entry_points", lambda **kw: (SimpleNamespace(load=lambda: Backend),))
    begin(campaign)
    result = submit(campaign, a=90)["latest_observation"]
    assert result["assessment"]["verdict"] == "PASS"
    assert not result["profiling"]["available"] and not events
    backfill = call(campaign, "profile", "--round", 1)
    assert backfill["profiling"]["available"] and events == ["launch", "start", "stop", "export"]


@pytest.mark.parametrize("archive", [False, True], ids=["single", "archive"])
def test_compare_cli_reports_mechanism_without_writing_evidence(
    tmp_path, capsys, archive, monkeypatch
):
    from dataclasses import asdict

    from tests.harness.test_profiler import _MECHANISM, _captures, _frozen_plan

    other_scopes = [("stage-z", 5), ("stage-a", 5)]
    base = _captures(tmp_path, "base", 30, archive=archive, other_scopes=other_scopes)
    candidate = _captures(tmp_path, "candidate", 20, archive=archive, other_scopes=other_scopes)
    scopes = ["stage", "stage-z", "stage-a"]
    doc = {
        "baseline": [asdict(c) for c in base],
        "candidate": [asdict(c) for c in candidate],
        "baseline_revision": "base",
        "candidate_revision": "candidate",
        "repetitions": list(range(len(base))),
        "scopes": scopes,
        "mechanism": _MECHANISM,
    }
    plan = _frozen_plan(tmp_path, member="worker-a.json" if archive else None)
    directory = tmp_path / "profile-evidence"
    plan["manifest"].rename(directory / "diagnostic-bindings.json")
    digest = plan["manifest_sha256"]
    (tmp_path / "diagnostic-bindings.sha256").write_text(digest + "\n")
    manifest = directory / "comparison.json"
    observation = tmp_path / "observation.json"
    formal_plan = {"evaluation_settings": settings()}
    reference = {"measurements": {"values": {"a": 100, "b": 100}}}
    round_request = {"role": "candidate", "parent": reference, "initial": reference}
    measurements = {"values": {"a": 120, "b": 100}}
    gate = service_trial_gate(formal_plan, round_request, measurements)
    assessment = service_measurement_decision("candidate", None, gate, {}).assessment
    assert assessment["verdict"] == "FAIL"
    observation.write_text(json.dumps({"assessment": assessment, "measurements": measurements}))
    attempts = [{"profiling": {"capture_id": candidate[0].capture_id}}]

    def check(evidence_status, mechanism_status, expected_digest=digest, *, expected_gap=None):
        manifest.write_text(json.dumps(doc))
        before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        args = ["profile", "compare", "--directory", str(tmp_path), "--manifest", str(manifest)]
        if expected_digest is None:
            monkeypatch.delenv("INFERRSI_PROFILE_BINDINGS_SHA256", raising=False)
        else:
            args.extend(["--bindings-sha256", expected_digest])
            monkeypatch.setenv("INFERRSI_PROFILE_BINDINGS_SHA256", expected_digest)
        assert main(args) == 0
        result = json.loads(capsys.readouterr().out)
        assert set(result) == {"evidence", "mechanism"}
        assert result["evidence"]["status"] == evidence_status
        assert result["mechanism"]["status"] == mechanism_status
        assert main([*args, "--analysis-report"]) == 0
        replay = json.loads(capsys.readouterr().out)
        analysis = replay.pop("analysis_report")
        assert replay == result
        assert analysis["schema_version"] == 1
        assert analysis["source"] == "retained_profile_replay"
        assert analysis["formal_evidence"] is False
        assert analysis["required_formal_evidence"] == [
            "executor_performance_samples", "executor_quality_samples",
        ]
        assert service_trial_gate(
            formal_plan, round_request, {**measurements, "analysis_report": analysis},
        ) == gate
        if evidence_status == "available":
            assert analysis["status"] == "available"
            assert analysis["coverage_gaps"] == [] and analysis["retest_request"] is None
            assert analysis["conditions"]["bindings_sha256"] == digest
            assert analysis["conditions"]["workload"] == "load"
            assert analysis["conditions"]["clock"] == "single_trace_us"
            assert [row["scope"] for row in analysis["hotspots"]] == ["stage", "stage-a", "stage-z"]
            first_hotspot = analysis["hotspots"][0]
            assert first_hotspot["path"] == ["stage"]
            assert first_hotspot["baseline_median_us"] == 30
            assert first_hotspot["candidate_median_us"] == 20
            refs = analysis["evidence_references"]
            assert [ref["capture_id"] for ref in refs] == [c.capture_id for c in base + candidate]
            first_capture = load_profile_receipt(tmp_path, base[0].capture_id)
            assert refs[0]["raw_sha256"] == first_capture.raw_sha256
            assert refs[0]["decoder_version"] == first_capture.decoder_version
            assert refs[0]["member"] == ("worker-a.json" if archive else None)
            with pytest.raises(KeyError, match="values"):
                service_trial_gate(formal_plan, round_request, {"analysis_report": analysis})
        else:
            assert analysis["status"] == "unavailable"
            gap = expected_gap or result["evidence"]["reason"]
            assert analysis["coverage_gaps"] == [gap]
            assert analysis["retest_request"] == {
                "action": "replay_with_matching_retained_profiles", "reason": gap,
            }
            assert analysis["hotspots"] == [] and analysis["evidence_references"] == []
        panel = profile_panels(tmp_path, attempts)[candidate[0].capture_id]
        assert panel["mechanism"] == mechanism_status
        assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        return analysis

    frozen = {"profiler": {"workload": "load", "scopes": scopes}}
    (tmp_path / "plan.json").write_text(json.dumps(frozen))
    report = check("available", "explained")
    doc["baseline"].reverse()
    doc["candidate"].reverse()
    assert check("available", "explained") == report
    doc["baseline"].reverse()
    doc["candidate"].reverse()
    missing = doc["candidate"].pop()
    expected = list(range(len(candidate)))
    check(
        "unavailable", "unverifiable",
        expected_gap=f"Expected candidate repetitions {expected}, found {expected[:-1]}",
    )
    doc["candidate"].append(missing)
    first, second = doc["candidate"][:2]
    binding_gap = "Frozen binding mismatch for candidate repetition 0"
    first["capture_id"], second["capture_id"] = second["capture_id"], first["capture_id"]
    check("unavailable", "unverifiable", expected_gap=binding_gap)
    first["capture_id"], second["capture_id"] = second["capture_id"], first["capture_id"]
    if archive:
        first["member"] = "worker-b.json"
        check("unavailable", "unverifiable", expected_gap=binding_gap)
        first["member"] = "worker-a.json"
    first["workload"] = "unplanned"
    check("unavailable", "unverifiable")
    first["workload"] = "load"
    check("unavailable", "unverifiable", "0" * 64)
    check("unavailable", "unverifiable", None)
    (tmp_path / "diagnostic-bindings.sha256").unlink()
    check("available", "explained")
