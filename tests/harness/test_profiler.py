import gzip
import hashlib
import io
import json
import os
import socketserver
import sqlite3
import tarfile
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from inferrsi.harness.analyzer import profile_diagnostics as analyzer_profiles
from inferrsi.harness.analyzer import replay_profile
from inferrsi.harness.evaluator import MIN_PAIRS, explain
from inferrsi.harness.evaluator.profile_diagnostics import DiagnosticCapture, compare_diagnostics
from inferrsi.harness.profiler import decode_profile, project, summarize
from inferrsi.harness.profiler.decoders import decode_bytes
from inferrsi.harness.records import ProfileReceipt, retain_profile

_FIXTURES = Path(__file__).parents[1] / "fixtures/profile"
_RAW = (_FIXTURES / "single-trace.json").read_bytes()
_MECHANISM = {
    "mechanism": "shorter stage",
    "expect": [{"region": "stage", "direction": "decrease"}],
}


def _receipt(raw, version, revision="base", rep=0):
    ident = f"{revision}-{rep}"
    return ProfileReceipt(
        f"capture-{ident}",
        f"attempt-{ident}",
        "service",
        revision,
        "latency",
        "us",
        "2026-01-01T00:00:00Z",
        "2026-01-01T00:00:01Z",
        "2026-01-01T00:00:02Z",
        hashlib.sha256(raw).hexdigest(),
        version,
    )


@pytest.mark.parametrize("compressed", [False, True])
def test_versioned_offline_bytes_and_legacy_overview(tmp_path, compressed):
    raw = gzip.compress(_RAW) if compressed else _RAW
    path = tmp_path / "source"
    path.write_bytes(raw)
    receipt = _receipt(raw, "kineto-summary-v1")
    retain_profile(tmp_path, path, receipt, decode=decode_profile)
    legacy = _receipt(raw, "chrome-trace-gzip-v1" if compressed else "chrome-trace-json-v1", "old")
    retain_profile(tmp_path, path, legacy)
    path.unlink()

    actual = replay_profile(tmp_path, receipt)
    assert (json.dumps(actual, sort_keys=True, indent=2) + "\n").encode() == (
        _FIXTURES / "kineto-summary-v1.json"
    ).read_bytes()
    old = json.dumps(replay_profile(tmp_path, legacy), sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(old.encode()).hexdigest() == (
        "71d3be6d78b1ecc05d01ccacc868c4d482c64cef34f7ef45da1a9eb34fb7491f"
    )


@pytest.mark.parametrize(
    "version", ["chrome-trace-json-v1", "chrome-trace-gzip-v1", "kineto-summary-v1"]
)
@pytest.mark.parametrize("source", ["external", "retained"])
@pytest.mark.parametrize("draft", [False, True])
def test_profile_summarize_replays_single_trace(tmp_path, capsys, version, source, draft):
    raw = gzip.compress(_RAW, mtime=0) if version == "chrome-trace-gzip-v1" else _RAW
    path = tmp_path / "capture"
    path.write_bytes(raw)
    receipt = _receipt(raw, version)
    args = ["profile", "summarize", "--capture-id", receipt.capture_id]
    if source == "retained":
        retain_profile(tmp_path, path, receipt, decode=decode_profile)
        path.unlink()
        args.extend(["--directory", str(tmp_path)])
    else:
        args.extend(["--source", str(path), "--decoder-version", version])
    if draft:
        args.append("--diagnosis-draft")

    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["source"] == source
    assert report["capture_id"] == receipt.capture_id
    assert report["decoder_version"] == version
    assert report["raw_sha256"] == receipt.raw_sha256
    if draft:
        assert "summary" not in report
    else:
        assert report["summary"] == decode_bytes(raw, version)
    if version == "kineto-summary-v1":
        assert report["suggestions"][0]["evidence"]["decoder_version"] == version
    else:
        assert report["suggestions"] == []


@pytest.mark.parametrize(
    "version,raw,options,error",
    [
        ("chrome-trace-json-v1", b'{"traceEvents":[', [], "truncated profile"),
        ("chrome-trace-gzip-v1", b"\x1f\x8b", [], "invalid compressed profile"),
        ("chrome-trace-json-v1", _RAW, ["--cross-rank"], "registered archive decoder"),
    ],
    ids=["truncated-json", "truncated-gzip", "cross-rank"],
)
def test_profile_summarize_rejects_invalid_chrome(tmp_path, capsys, version, raw, options, error):
    path = tmp_path / "capture"
    path.write_bytes(raw)
    args = ["profile", "summarize", "--source", str(path), "--decoder-version", version]
    with pytest.raises(SystemExit) as exc:
        main([*args, "--capture-id", "capture", *options])
    assert exc.value.code == 2
    assert error in capsys.readouterr().err


@pytest.mark.parametrize(
    "raw",
    [
        gzip.compress(_RAW)[:-4],
        _RAW[:-2],
        b"[]",
        b"not a trace",
        _RAW.replace(b'"rank": 0', b'"rank": NaN'),
        b'{"traceEvents":[],"traceEvents":[]}',
    ],
    ids=["truncated-gzip", "truncated-json", "array", "text", "nan", "duplicate-key"],
)
def test_bad_kineto_bytes_do_not_publish_any_artifact(tmp_path, raw):
    path = tmp_path / "source"
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        retain_profile(tmp_path, path, _receipt(raw, "kineto-summary-v1"), decode=decode_profile)
    assert list(tmp_path.iterdir()) == [path]


def test_crossing_ranges_and_separate_processes_limit_coverage():
    events = json.loads(_RAW)["traceEvents"]
    stage = events[1]
    events.extend(
        [
            dict(stage, name="cross", ts=28, dur=5),
            dict(events[3], pid=11),
            dict(events[7], ts=40, pid=1),
        ]
    )
    result = summarize(json.dumps(events).encode())
    assert len(result["devices"]) == 2
    assert [d["idle_gap_count"] for d in result["devices"]] == [1, 0]
    assert all(d["idle_with_host_preparation_us"] is None for d in result["devices"])
    with pytest.raises(ValueError, match="incomplete"):
        project(result, ["stage"])


def test_projection_rejects_ambiguous_or_missing_scope_and_omits_partial_counters():
    events = json.loads(_RAW)["traceEvents"]
    events.append(dict(events[1], tid=3))
    copy = next(e for e in events if e.get("cat") == "gpu_memcpy")
    events.append(dict(copy, ts=30, args={}))
    summary = summarize(json.dumps(events).encode())
    for name in ("stage", "absent"):
        with pytest.raises(ValueError, match="missing or ambiguous"):
            project(summary, [name])
    assert project(summary, ["stage.prepare"]) == {
        "breakdown": {"stage.prepare": 10},
        "counters": {"kernel_launches": 1, "synchronizations": 0},
    }


def test_kineto_domain_keeps_projection_shape_and_requires_one_path():
    events = json.loads(_RAW)["traceEvents"]
    stage = events[1]
    events.append(dict(stage, cat="gpu_user_annotation", dur=7))
    summary = summarize(json.dumps(events).encode())
    with pytest.raises(ValueError, match="missing or ambiguous"):
        project(summary, ["stage"])
    assert project(summary, ["stage"], scope_domain="device") == {
        "breakdown": {"stage": 7}, "counters": summary["counters"]
    }
    events.append(dict(stage, ts=40, dur=3, name="stage.prepare"))
    with pytest.raises(ValueError, match="missing or ambiguous"):
        project(summarize(json.dumps(events).encode()), ["stage.prepare"], scope_domain="host")


def test_summary_bounds_and_deterministic_order():
    events = [
        dict(ph="X", cat="cpu_op", name=f"op-{i}", pid=1, tid=1, ts=i, dur=1) for i in range(200)
    ]
    events += [dict(e, cat="user_annotation") for e in events]
    summary = summarize(json.dumps(events).encode())
    assert len(summary["operators"]) == 32
    assert summary["coverage"]["omitted_operator_groups"] == 168
    assert len(summary["scopes"]) == 128
    assert summarize(json.dumps(events[::-1]).encode()) == summary
    with pytest.raises(ValueError, match="incomplete"):
        project(summary, ["op-0"])


def test_legacy_comparison_imports_use_analyzer():
    assert DiagnosticCapture is analyzer_profiles.DiagnosticCapture
    assert compare_diagnostics is analyzer_profiles.compare_diagnostics


def _captures(
    root, revision, duration, *, category="user_annotation", nested=False, archive=False,
    other_scopes=(), extra_events=(),
):
    result = []
    for rep in range(MIN_PAIRS):
        event = dict(ph="X", cat=category, name="stage", pid=1, tid=1, ts=20 * rep, dur=duration)
        events = [event]
        if nested:
            events.append(dict(event, name="parent", dur=duration + 1))
        start = event["ts"] + duration + 10
        for name, elapsed in other_scopes:
            events.append(dict(event, name=name, ts=start, dur=elapsed))
            start += elapsed
        events.extend(extra_events)
        raw = json.dumps({"traceEvents": events, "distributedInfo": {"rank": 0}}).encode()
        version = "kineto-summary-v1"
        member = None
        if archive:
            from inferrsi.harness.profiler.capture import collect_traces

            directory = root / "workers"
            directory.mkdir(exist_ok=True)
            member = "worker-a.json"
            (directory / member).write_bytes(raw)
            other = json.loads(raw)
            for span in other["traceEvents"]:
                if span["name"] == "stage":
                    span["dur"] /= 2
            (directory / "worker-b.json").write_text(json.dumps(other))
            raw = collect_traces(directory, 1 << 20, archive=True)
            version = "kineto-dir-tar-v1"
        receipt = _receipt(raw, version, revision, rep)
        path = root / "source"
        path.write_bytes(raw)
        retain_profile(root, path, receipt, decode=decode_profile)
        result.append(
            DiagnosticCapture(
                receipt.capture_id,
                rep,
                "comparison",
                "load",
                "0",
                "single_trace_us",
                "one request",
                member,
            )
        )
    return result


def _frozen_plan(root, *, member=None, scope_domain=None):
    plan = {
        f"attempt-{rev}-{rep}": {
            "capture_id": f"capture-{rev}-{rep}",
            **({"member": member} if member is not None else {}),
            **({"scope_domain": scope_domain} if scope_domain is not None else {}),
            "revision": rev,
            "repetition": rep,
            "comparison": "comparison",
            "workload": "load",
            "rank": "0",
            "clock": "single_trace_us",
            "window": "one request",
        }
        for rev in ("base", "candidate")
        for rep in range(MIN_PAIRS)
    }
    path = root / "diagnostic-manifest.json"
    raw = json.dumps(plan).encode()
    path.write_bytes(raw)
    return {"manifest": path, "manifest_sha256": hashlib.sha256(raw).hexdigest()}


def _paired_manifest(base, candidate, **options):
    return {
        "baseline": [asdict(c) for c in base],
        "candidate": [asdict(c) for c in candidate],
        "baseline_revision": "base",
        "candidate_revision": "candidate",
        "repetitions": list(range(MIN_PAIRS)),
        "scopes": ["stage"],
        "mechanism": _MECHANISM,
        **options,
    }


@pytest.mark.parametrize("archive", [False, True])
def test_kineto_domain_binds_duration_path_and_reference_to_one_trace(tmp_path, archive):
    def capture(revision, host, device, reference):
        gpu = dict(ph="X", cat="gpu_user_annotation", pid=0, tid=7)
        return _captures(
            tmp_path, revision, host, nested=True, archive=archive, other_scopes=[("ref", 4)],
            extra_events=[
                dict(gpu, name="stream", ts=0, dur=30),
                dict(gpu, name="stage", ts=1, dur=device),
                dict(gpu, name="ref", ts=40, dur=reference),
            ],
        )

    base = capture("base", 20, 10, 2)
    candidate = capture("candidate", 10, 20, 3)
    doc = _paired_manifest(base, candidate, scopes=["stage", "ref"], reference_regions=["ref"])
    member = "worker-a.json" if archive else None
    bindings = tmp_path / "profile-evidence/diagnostic-bindings.json"
    for domain, parent, before, after, ratio, status in (
        ("host", "parent", 20, 10, 0.5, "explained"),
        ("device", "stream", 10, 20, 4 / 3, "contradicted"),
    ):
        plan = _frozen_plan(tmp_path, member=member, scope_domain=domain)
        plan["manifest"].replace(bindings)
        qualified = dict(doc, scope_domain=domain)

        def compare(manifest):
            return analyzer_profiles.compare_manifest(
                tmp_path, manifest, bindings_sha256=plan["manifest_sha256"], include_analysis=True
            )

        result = compare(qualified)
        reversed_doc = dict(
            qualified, baseline=doc["baseline"][::-1], candidate=doc["candidate"][::-1]
        )
        assert compare(reversed_doc) == result
        assert result["mechanism"]["status"] == status
        stage = result["evidence"]["regions"]["stage"]
        assert stage["normalized"]["ratio_median"] == pytest.approx(ratio)
        report = result["analysis_report"]
        assert report["conditions"]["scope_domain"] == domain
        assert report["conditions"]["clock"] == "single_trace_us"
        assert report["formal_evidence"] is False
        assert report["hotspots"][0] == {
            "scope": "stage", "path": [parent, "stage"], "clock_domain": domain,
            "baseline_median_us": before, "candidate_median_us": after,
        }
        assert {r["member"] for r in report["evidence_references"]} == {member}


def test_scope_domain_requires_an_independent_pin_on_every_attempt(tmp_path):
    base = _captures(tmp_path, "base", 20)
    candidate = _captures(tmp_path, "candidate", 10)
    doc = _paired_manifest(base, candidate, scope_domain="host")
    plan = _frozen_plan(tmp_path, scope_domain="host")
    frozen = plan["manifest"].read_bytes()
    path = tmp_path / "profile-evidence/diagnostic-bindings.json"
    path.write_bytes(frozen)

    def check_unavailable(manifest, digest):
        result = analyzer_profiles.compare_manifest(
            tmp_path, manifest, bindings_sha256=digest, include_analysis=True
        )
        assert result["evidence"]["status"] == "unavailable"
        assert result["mechanism"]["status"] == "unverifiable"
        assert result["analysis_report"]["hotspots"] == []
        assert result["analysis_report"]["status"] == "unavailable"

    check_unavailable(doc, "0" * 64)
    check_unavailable(_paired_manifest(base, candidate), plan["manifest_sha256"])
    for invalid in ("device", "cpu", "", None, False, ["host"]):
        check_unavailable(dict(doc, scope_domain=invalid), plan["manifest_sha256"])
    for replacement in ({}, {"scope_domain": "device"}, {"scope_domain": None}):
        bindings = json.loads(frozen)
        last = bindings[f"attempt-candidate-{MIN_PAIRS - 1}"]
        del last["scope_domain"]
        last.update(replacement)
        raw = json.dumps(bindings).encode()
        path.write_bytes(raw)
        check_unavailable(doc, hashlib.sha256(raw).hexdigest())

    legacy = _frozen_plan(tmp_path)
    legacy["manifest"].replace(path)
    check_unavailable(doc, legacy["manifest_sha256"])
    check_unavailable(dict(doc, scope_domain=None), legacy["manifest_sha256"])
    unqualified = analyzer_profiles.compare_manifest(
        tmp_path, _paired_manifest(base, candidate),
        bindings_sha256=legacy["manifest_sha256"], include_analysis=True,
    )
    assert unqualified["mechanism"]["status"] == "explained"
    assert "scope_domain" not in unqualified["analysis_report"]["conditions"]


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        ("missing", "missing or ambiguous"),
        ("duplicate", "missing or ambiguous"),
        ("incomplete", "incomplete scope coverage"),
        ("path", "scope path or clock domain mismatch"),
    ],
)
def test_qualified_scope_never_falls_back_to_another_row(tmp_path, failure, reason):
    event = dict(ph="X", cat="user_annotation", name="stage", ts=1, dur=15, pid=1, tid=1)
    base = _captures(tmp_path, "base", 20)
    candidate = _captures(
        tmp_path, "candidate", 10, nested=failure == "path",
        category="gpu_user_annotation" if failure == "missing" else "user_annotation",
        extra_events={
            "duplicate": [dict(event, tid=2)],
            "incomplete": [dict(event, name="cross")],
        }.get(failure, []),
    )
    plan = _frozen_plan(tmp_path, scope_domain="host")
    result = compare_diagnostics(
        tmp_path, base, candidate, baseline_revision="base", candidate_revision="candidate",
        repetitions=range(MIN_PAIRS), scopes=["stage"], scope_domain="host", **plan,
    )
    assert result["status"] == "unavailable"
    assert reason in result["reason"]
    assert explain(_MECHANISM, result)["status"] == "unverifiable"


def test_only_complete_independent_pairs_can_explain_a_mechanism(tmp_path):
    plan = _frozen_plan(tmp_path)
    baseline = _captures(tmp_path, "base", 20)
    candidate = _captures(tmp_path, "candidate", 10)
    observation = tmp_path / "rounds" / "1" / "observation.json"
    observation.parent.mkdir(parents=True)
    observation.write_text(
        json.dumps(
            {"assessment": {"verdict": "PASS"}, "measurements": [120], "quality": {"passed": True}}
        )
    )
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    def compare(captures, *, scopes=("stage",), base=baseline, frozen=plan):
        return compare_diagnostics(
            tmp_path,
            base,
            captures,
            baseline_revision="base",
            candidate_revision="candidate",
            repetitions=range(MIN_PAIRS),
            scopes=scopes,
            **frozen,
        )

    evidence = compare(candidate[::-1])
    assert evidence["pairs"] == MIN_PAIRS
    assert explain(_MECHANISM, evidence)["status"] == "explained"
    reverse = {
        "mechanism": "longer stage",
        "expect": [{"region": "stage", "direction": "increase"}],
    }
    assert explain(reverse, evidence)["status"] == "contradicted"
    swapped = [
        replace(candidate[0], capture_id=candidate[1].capture_id),
        replace(candidate[1], capture_id=candidate[0].capture_id),
        *candidate[2:],
    ]
    swapped_evidence = compare(swapped)
    assert "frozen diagnostic binding" in swapped_evidence["reason"]
    cases = [candidate[:-1], [candidate[0], *candidate[:-1]]]
    for change in (
        {"capture_id": candidate[0].capture_id},
        {"clock": "external wall clock"},
        {"workload": "other"},
        {"rank": "rank1"},
        {"window": "two requests"},
        {"comparison": "other"},
        {"capture_id": baseline[0].capture_id},
    ):
        cases.append([*candidate[:-1], replace(candidate[-1], **change)])
    wrong_rank = [replace(c, rank="1") for c in candidate]
    wrong_base = [replace(c, rank="1") for c in baseline]
    assert "rank does not match" in compare(wrong_rank, base=wrong_base)["reason"]
    for observed in [
        *(compare(c) for c in cases),
        swapped_evidence,
        compare(candidate, frozen={}),
        compare(candidate, frozen={**plan, "manifest_sha256": "0" * 64}),
        compare(
            [replace(c, workload="another load") for c in candidate],
            base=[replace(c, workload="another load") for c in baseline],
        ),
        compare(candidate, scopes=["absent"]),
        compare(candidate[:-1], base=baseline[:-1]),
    ]:
        assert observed["status"] == "unavailable"
        assert explain(_MECHANISM, observed)["status"] == "unverifiable"
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize(
    ("category", "nested"), [("gpu_user_annotation", False), ("user_annotation", True)]
)
def test_same_leaf_in_different_scope_or_domain_cannot_explain(tmp_path, category, nested):
    plan = _frozen_plan(tmp_path)
    baseline = _captures(tmp_path, "base", 20)
    candidate = _captures(tmp_path, "candidate", 10, category=category, nested=nested)
    observed = compare_diagnostics(
        tmp_path,
        baseline,
        candidate,
        baseline_revision="base",
        candidate_revision="candidate",
        repetitions=range(MIN_PAIRS),
        scopes=["stage"],
        **plan,
    )
    assert observed["status"] == "unavailable"
    assert explain(_MECHANISM, observed)["status"] == "unverifiable"


def _tar_bytes(members):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:") as archive:
        for name, payload in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


@pytest.mark.parametrize("kind", ["truncated", "corrupt-deflate", "bad-header"])
@pytest.mark.parametrize("decoder", ["torch-npu-trace-v1", "msprof-tar-v1"])
def test_ascend_decoders_normalize_corrupt_gzip_streams_to_value_error(kind, decoder):
    trace = json.dumps(
        [{"ph": "X", "cat": "kernel", "name": "MatMul", "pid": 12, "tid": 2, "ts": 10, "dur": 5}]
    ).encode()
    compressed = gzip.compress(trace, mtime=0)
    payloads = {
        "truncated": compressed[:-4],
        "corrupt-deflate": compressed[:10] + b"\xff\xff\xff\xff" + b"\x00" * 8,
        "bad-header": b"\x1f\x8b" + b"\x00" * 16,
    }
    raw = payloads[kind]
    if decoder == "msprof-tar-v1":
        raw = _tar_bytes({"msprof_0.json.gz": raw})
    with pytest.raises(ValueError, match="invalid compressed profile"):
        decode_bytes(raw, decoder)


def test_torch_npu_ignores_null_process_name_args():
    trace = [
        {"ph": "M", "name": "process_name", "pid": 12, "args": None},
        {"ph": "M", "name": "process_name", "pid": 13, "args": "not-a-dict"},
        {"ph": "X", "cat": "kernel", "name": "MatMul", "pid": 12, "tid": 2, "ts": 10, "dur": 5},
    ]
    summary = decode_bytes(json.dumps(trace).encode(), "torch-npu-trace-v1")
    assert summary["operators"] == [{"kind": "device", "name": "MatMul", "self_us": 5, "calls": 1}]


@pytest.mark.parametrize("decoder", ["msprof-tar-v1", "kineto-dir-tar-v1"])
def test_directory_decoders_reject_non_tar_payload_as_value_error(decoder):
    with pytest.raises(ValueError, match="malformed profile archive"):
        decode_bytes(b"not a tar archive", decoder)


def test_torch_npu_guards_non_scalar_and_bool_pids():
    trace = [
        {"ph": "M", "name": "process_name", "pid": [12], "args": {"name": "Ascend Hardware"}},
        {"ph": "M", "name": "process_name", "pid": True, "args": {"name": "Ascend Hardware"}},
        {"ph": "X", "name": "IgnoredHostEvent", "pid": 1, "tid": 1, "ts": 0, "dur": 2},
        {"ph": "X", "cat": "kernel", "name": "MatMul", "pid": 12, "tid": 2, "ts": 10, "dur": 5},
    ]
    summary = decode_bytes(json.dumps(trace).encode(), "torch-npu-trace-v1")
    assert summary["operators"] == [{"kind": "device", "name": "MatMul", "self_us": 5, "calls": 1}]
    assert [d["pid"] for d in summary["devices"]] == ["12"]


@pytest.mark.parametrize(
    "event",
    [
        pytest.param(
            {"ph": "X", "cat": "cpu_op", "name": "mm", "pid": [12], "tid": 2, "ts": 10, "dur": 5},
            id="cpu-op-list-pid",
        ),
        pytest.param(
            {"ph": "X", "name": "MatMul", "pid": [12], "tid": 2, "ts": 10, "dur": 5},
            id="unclassified-list-pid",
        ),
    ],
)
def test_torch_npu_rejects_unhashable_event_pid_as_value_error(event):
    trace = [
        {"ph": "M", "name": "process_name", "pid": 12, "args": {"name": "Ascend Hardware"}},
        event,
    ]
    with pytest.raises(ValueError):
        decode_bytes(json.dumps(trace).encode(), "torch-npu-trace-v1")


@pytest.fixture
def frozen_profiler_plan(tmp_path):
    base = _captures(tmp_path, "base", 20)
    candidate = _captures(tmp_path, "candidate", 10)
    plan = _frozen_plan(tmp_path)
    plan["manifest"].rename(tmp_path / "profile-evidence" / "diagnostic-bindings.json")
    doc = _paired_manifest(base, candidate)

    def compare():
        return analyzer_profiles.compare_manifest(
            tmp_path, doc, bindings_sha256=plan["manifest_sha256"], include_analysis=True
        )

    return tmp_path / "plan.json", compare


@pytest.mark.parametrize("spec", [
    {}, [], False, [1], {"workload": "load"}, {"scopes": ["stage"]},
    {"scopes": "stage", "workload": "load"},
    {"scopes": ["stage", 1], "workload": "load"},
    {"scopes": [[]], "workload": "load"},
])
def test_frozen_profiler_plan_rejects_malformed_settings(frozen_profiler_plan, spec):
    path, compare = frozen_profiler_plan
    path.write_text(json.dumps({"profiler": spec}), encoding="utf-8")
    result = compare()
    assert result["evidence"]["status"] == "unavailable"
    assert "invalid frozen profiler" in result["evidence"]["reason"]
    assert result["mechanism"]["status"] == "unverifiable"
    assert result["analysis_report"]["status"] == "unavailable"


def test_frozen_profiler_plan_preserves_bindings_and_fingerprint_rules(frozen_profiler_plan):
    path, compare = frozen_profiler_plan
    expected = compare()
    assert expected["evidence"]["status"] == "available"
    valid = {"workload": "load", "scopes": ["stage"]}
    ordinary = {"baseline_sha256": "a" * 64, "frozen_files": []}
    for plan in (ordinary, dict(ordinary, profiler=None), dict(ordinary, profiler=valid)):
        path.write_text(json.dumps(plan), encoding="utf-8")
        assert compare() == expected

    for plan in ({"profiler": dict(valid, workload="other")},
                 {"profiler": dict(valid, scopes=["other"])},
                 dict(ordinary, service_lifetime={"scope": "attempt"})):
        path.write_text(json.dumps(plan), encoding="utf-8")
        assert compare()["evidence"]["status"] == "unavailable"

    path.write_text('{"extra":' + "[" * 3000 + "]" * 3000 + "}", encoding="utf-8")
    assert compare()["evidence"]["status"] == "unavailable"


def test_frozen_profiler_plan_rejects_live_and_dangling_links(frozen_profiler_plan):
    path, compare = frozen_profiler_plan
    target = path.with_name("other.json")
    try:
        path.symlink_to(target)
    except OSError as error:
        if os.name == "nt" and error.winerror == 1314:
            pytest.skip("creating symlinks requires Windows developer mode or privileges")
        raise
    assert compare()["evidence"]["status"] == "unavailable"
    target.write_text("{}", encoding="utf-8")
    assert compare()["evidence"]["status"] == "unavailable"


@pytest.mark.parametrize(
    "family_size",
    [10**15, 10**18, 10**400],
    ids=["1e15", "1e18", "1e400"],
)
def test_compare_manifest_reports_unavailable_for_oversized_family_size(tmp_path, family_size):
    base = _captures(tmp_path, "base", 20)
    candidate = _captures(tmp_path, "candidate", 10)
    plan = _frozen_plan(tmp_path)
    plan["manifest"].rename(tmp_path / "profile-evidence" / "diagnostic-bindings.json")
    doc = _paired_manifest(base, candidate, family_size=family_size)
    result = analyzer_profiles.compare_manifest(
        tmp_path, doc, bindings_sha256=plan["manifest_sha256"], include_analysis=True
    )
    assert result["evidence"] == {
        "status": "unavailable",
        "reason": "family_size exceeds supported confidence precision",
    }
    assert result["mechanism"]["status"] == "unverifiable"
    assert result["analysis_report"]["status"] == "unavailable"
    assert result["analysis_report"]["coverage_gaps"] == [
        "family_size exceeds supported confidence precision"
    ]
    json.dumps(result, allow_nan=False)


def test_profiler_plan_allow_box_search_validation():
    from inferrsi.harness.profiler.plan import ProfilerPlan

    base_settings = {
        "commands": {},
        "scenarios": [{"id": "s1", "workload": "formal-load"}],
    }
    base_spec = {
        "version": 1,
        "driver": "http",
        "backend": "torch-cuda",
        "decoder_version": "kineto-dir-tar-v1",
        "workload": "diag-load",
        "window": {"kind": "requests", "warmup": 0, "active": 1},
        "scopes": ["stage"],
        "timeout_seconds": 30,
        "max_raw_bytes": 1 << 20,
    }
    default_plan = ProfilerPlan.parse(base_spec, base_settings)
    assert default_plan.allow_box_search is False

    enabled_plan = ProfilerPlan.parse({**base_spec, "allow_box_search": True}, base_settings)
    assert enabled_plan.allow_box_search is True

    for invalid in (
        {"allow_box_search": "yes"},
        {"allow_box_search": 1},
        {"allow_box_search": None},
        {"driver": "script", "decoder_version": "kineto-summary-v1", "allow_box_search": True},
        {"window": {"kind": "seconds", "active": 1}, "allow_box_search": True},
        {"window": {"kind": "steps", "active": 1}, "allow_box_search": True},
    ):
        with pytest.raises(ValueError, match="allow_box_search"):
            ProfilerPlan.parse({**base_spec, **invalid}, base_settings)


def test_trace_directory_validation_emptiness_and_drain_guards(tmp_path):
    import os

    from inferrsi.harness.profiler.capture import (
        drain_trace_directory,
        require_empty_trace_directory,
        validate_trace_directory,
    )

    base = tmp_path / "resident"
    base.mkdir()

    for bad in (".", "..", "../outside", "/tmp/abs", ""):
        with pytest.raises(ValueError):
            validate_trace_directory(base, bad, create=True)

    loose = base / "loose-traces"
    loose.mkdir(mode=0o755)
    os.chmod(loose, 0o755)
    if os.name == "posix":
        with pytest.raises(ValueError, match="0700"):
            validate_trace_directory(base, "loose-traces", create=False)

    trace_dir = validate_trace_directory(base, "profile-traces", create=True)
    require_empty_trace_directory(trace_dir)

    nested = trace_dir / "worker0" / "ASCEND_PROFILER_OUTPUT"
    nested.mkdir(parents=True)
    (nested / "trace_view.json").write_text("{}", encoding="utf-8")
    (trace_dir / "leftover.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="not empty"):
        require_empty_trace_directory(trace_dir)

    assert drain_trace_directory(base, "profile-traces") == 0
    require_empty_trace_directory(trace_dir)


@pytest.mark.parametrize("directory", [True, False], ids=["directory", "file"])
def test_trace_directory_rejects_symlinks(tmp_path, directory):
    import os

    from inferrsi.harness.profiler.capture import drain_trace_directory, validate_trace_directory

    base = tmp_path / "resident"
    base.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    trace_dir = validate_trace_directory(base, "profile-traces", create=True)
    link = base / "sym-traces" if directory else trace_dir / "escape.json"
    try:
        link.symlink_to(outside if directory else sentinel, target_is_directory=directory)
    except OSError as error:
        if os.name == "nt" and error.winerror == 1314:
            pytest.skip("creating symlinks requires Windows developer mode or privileges")
        raise

    if directory:
        with pytest.raises(ValueError, match="Symbolic|symbolic"):
            validate_trace_directory(base, "sym-traces", create=True)
    else:
        with pytest.raises(ValueError, match="symbolic"):
            drain_trace_directory(base, "profile-traces")
    assert sentinel.read_text(encoding="utf-8") == "keep"


@pytest.mark.skipif(
    os.name != "posix" or not hasattr(socketserver, "ThreadingUnixStreamServer"),
    reason="UDS profiler tests require POSIX and socketserver.ThreadingUnixStreamServer",
)
def test_uds_profile_capture_multi_round_timeout_and_failure_guards(tmp_path):
    import tempfile
    import time
    from http.server import BaseHTTPRequestHandler
    from threading import Thread
    from types import SimpleNamespace

    from inferrsi.box.protocol import Identity
    from inferrsi.box.repos.vllm_ascend import VllmAscendConfig
    from inferrsi.box.repos.vllm_common.http_lab import NativeHttpVllmLab, _InferenceProxy
    from inferrsi.harness.executor.serving.box_search import BoxSearchError, NativeVllmBoxSearch
    from inferrsi.harness.profiler.capture import UdsProfileCapture, capture_session
    from inferrsi.harness.profiler.plan import ProfilerPlan

    with tempfile.TemporaryDirectory(prefix="bx-p2-", dir="/tmp") as td:
        uds_dir = Path(td)
        os.chmod(uds_dir, 0o700)
        uds_path = uds_dir / "v.sock"
        resident_dir = tmp_path / "resident"
        resident_dir.mkdir()
        trace_dir = resident_dir / "profile-traces"

        server_state = {
            "calls": [],
            "stop_status": 200,
            "inject_symlink": False,
            "trace_index": 0,
        }

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def _send(self, status: int, body: dict) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                server_state["calls"].append(("GET", self.path))
                if self.path == "/is_paused":
                    self._send(200, {"is_paused": False})
                    return
                if self.path == "/metrics":
                    raw = b'vllm:request_success_total{finished_reason="stop"} 0\n'
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self._send(200, {"status": "ok"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                server_state["calls"].append(("POST", self.path))
                if self.path == "/start_profile":
                    self._send(200, {"status": "started"})
                    return
                if self.path == "/stop_profile":
                    if server_state["stop_status"] != 200:
                        self._send(server_state["stop_status"], {"error": "injected"})
                        return
                    server_state["trace_index"] += 1
                    idx = server_state["trace_index"]
                    payload = {
                        "traceEvents": [
                            {
                                "ph": "X",
                                "cat": "user_annotation",
                                "name": "stage",
                                "pid": 1,
                                "tid": 1,
                                "ts": 10,
                                "dur": 10 + idx,
                            }
                        ],
                        "distributedInfo": {"rank": 0},
                    }
                    nested = trace_dir / f"worker-{idx}"
                    nested.mkdir(parents=True, exist_ok=True)
                    (nested / "trace.json").write_text(json.dumps(payload), encoding="utf-8")
                    if server_state["inject_symlink"]:
                        outside_file = tmp_path / "outside.json"
                        outside_file.write_text("{}", encoding="utf-8")
                        os.symlink(str(outside_file), str(trace_dir / "bad-link.json"))
                    self._send(200, {"status": "stopped"})
                    return
                self._send(200, {})

        server = socketserver.ThreadingUnixStreamServer(str(uds_path), Handler)
        os.chmod(uds_path, 0o600)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()

        cfg = VllmAscendConfig(
            model="fixture",
            engine_args={"tensor_parallel_size": 1},
            allowed_modules=("dummy_mod",),
        )
        lab = NativeHttpVllmLab(cfg, "cpu-p2", launch=lambda *a, **kw: None)
        ident = Identity("inst-p2", "lease-p2", "worker-0", 0, "act-p2")
        lab._uds_path = uds_path
        lab._identity = ident
        lab._participants = object()
        proxy = _InferenceProxy(uds_path, 0, lambda: lab._isolated)
        lab._proxy = proxy
        lab._port = proxy.port
        lab.base_url = f"http://127.0.0.1:{proxy.port}"

        search = NativeVllmBoxSearch.__new__(NativeVllmBoxSearch)
        search.directory = resident_dir
        search.formal = True
        search.cancellation = None
        search._lab = lab
        search.box = SimpleNamespace(identity=ident, isolated=False)
        search._stage_identity = ident
        search._active_profile_stage_id = None
        search._profile_trace_rel = None
        search._profile_trace_dir = None
        search.require_owner = lambda: None
        search.profile = SimpleNamespace(warmup_requests=0, is_compound=False)
        search.settings = {
            "scenarios": [{"requests": 1}],
            "quality": {"samples": 1},
        }
        search._timeout = 5.0
        search.end = time.monotonic() + 30.0
        search._current_evidence = {"drain_window_verification": {"verified": False, "stages": []}}

        plan = ProfilerPlan.parse(
            {
                "version": 1,
                "driver": "http",
                "backend": "torch-cuda",
                "decoder_version": "kineto-dir-tar-v1",
                "workload": "diag",
                "window": {"kind": "requests", "warmup": 0, "active": 1},
                "scopes": ["stage"],
                "timeout_seconds": 15,
                "max_raw_bytes": 1 << 20,
            },
            {"commands": {}, "scenarios": [{"id": "a", "workload": "formal"}]},
        )

        try:
            with pytest.raises(BoxSearchError, match="outside authenticated profile-active stage"):
                search.profile_start("unscoped-stage", time.monotonic() + 5.0)
            assert ("POST", "/start_profile") not in server_state["calls"]

            measure_scope = search.begin_stage("measure-001", time.monotonic() + 5.0)
            with pytest.raises(BoxSearchError, match="outside authenticated profile-active stage"):
                search.profile_start(measure_scope[0], time.monotonic() + 5.0)
            search.finish_stage(measure_scope, {"status": "failed"}, time.monotonic() + 5.0, {})
            assert ("POST", "/start_profile") not in server_state["calls"]

            for round_num in (1, 2):
                attempt_dir = tmp_path / f"round-{round_num}"
                (attempt_dir / "execution/profile").mkdir(parents=True)
                binding = {"run_id": f"run-{round_num}", "attempt_id": f"att-{round_num}"}
                scope = search.begin_stage("profile-active", time.monotonic() + 10.0, requests=0)
                driver = UdsProfileCapture(
                    plan,
                    {"profiler": {"trace_directory": "profile-traces"}},
                    search,
                    time.monotonic() + 10.0,
                    stop_budget=5.0,
                )
                driver.bind_stage(scope[0])

                def run_ok(name, extra, *, cur_binding=binding):
                    return {
                        "binding": cur_binding,
                        "status": "completed",
                        "workload": extra["INFERRSI_PROFILE_WORKLOAD"],
                        "window": json.loads(extra["INFERRSI_PROFILE_WINDOW"]),
                    }

                result = capture_session(plan, driver, attempt_dir, binding, run_ok)
                search.finish_stage(scope, {"status": "completed"}, time.monotonic() + 5.0, {})
                assert driver.cleanup_verified is True
                assert result["status"] == "completed"
                assert (attempt_dir / "execution/profile/capture.raw").is_file()
                assert (attempt_dir / "execution/profile/artifact-ready.json").is_file()
                assert list(trace_dir.iterdir()) == []

            leftover_scope = search.begin_stage(
                "profile-active", time.monotonic() + 10.0, requests=0
            )
            (trace_dir / "stale.json").write_text("{}", encoding="utf-8")
            starts_before = server_state["calls"].count(("POST", "/start_profile"))
            with pytest.raises(BoxSearchError, match="not empty"):
                search.profile_start(leftover_scope[0], time.monotonic() + 5.0)
            assert server_state["calls"].count(("POST", "/start_profile")) == starts_before
            search.finish_stage(leftover_scope, {"status": "failed"}, time.monotonic() + 5.0, {})
            (trace_dir / "stale.json").unlink()

            timeout_dir = tmp_path / "timeout-round"
            (timeout_dir / "execution/profile").mkdir(parents=True)
            timeout_binding = {"run_id": "run-timeout", "attempt_id": "att-timeout"}
            active_deadline = time.monotonic() + 0.15
            timeout_scope = search.begin_stage("profile-active", active_deadline, requests=0)
            timeout_driver = UdsProfileCapture(
                plan,
                {"profiler": {"trace_directory": "profile-traces"}},
                search,
                active_deadline,
                stop_budget=5.0,
            )
            timeout_driver.bind_stage(timeout_scope[0])
            stops_before_timeout = server_state["calls"].count(("POST", "/stop_profile"))

            def run_timeout(name, extra):
                time.sleep(0.25)
                raise TimeoutError("Diagnostic workload timed out")

            with pytest.raises(TimeoutError, match="Diagnostic workload timed out"):
                capture_session(plan, timeout_driver, timeout_dir, timeout_binding, run_timeout)
            search.finish_stage(timeout_scope, {"status": "failed"}, time.monotonic() + 5.0, {})
            assert server_state["calls"].count(("POST", "/stop_profile")) == (
                stops_before_timeout + 1
            )
            assert timeout_driver.cleanup_verified is True
            assert list(trace_dir.iterdir()) == []
            assert not (timeout_dir / "execution/profile/capture.raw").exists()
            assert not (timeout_dir / "execution/profile/artifact-ready.json").exists()
            assert not (timeout_dir / "execution/profile/result.json").exists()

            symlink_dir = tmp_path / "symlink-round"
            (symlink_dir / "execution/profile").mkdir(parents=True)
            symlink_scope = search.begin_stage(
                "profile-active", time.monotonic() + 10.0, requests=0
            )
            symlink_driver = UdsProfileCapture(
                plan,
                {"profiler": {"trace_directory": "profile-traces"}},
                search,
                time.monotonic() + 10.0,
                stop_budget=5.0,
            )
            symlink_driver.bind_stage(symlink_scope[0])
            server_state["inject_symlink"] = True
            with pytest.raises(BoxSearchError, match="symbolic"):
                capture_session(
                    plan,
                    symlink_driver,
                    symlink_dir,
                    {"run_id": "run-sym", "attempt_id": "att-sym"},
                    lambda name, extra: {
                        "binding": {"run_id": "run-sym", "attempt_id": "att-sym"},
                        "status": "completed",
                        "workload": extra["INFERRSI_PROFILE_WORKLOAD"],
                        "window": json.loads(extra["INFERRSI_PROFILE_WINDOW"]),
                    },
                )
            assert symlink_driver.cleanup_verified is False
            assert (tmp_path / "outside.json").is_file()
            search.finish_stage(symlink_scope, {"status": "failed"}, time.monotonic() + 5.0, {})
            for entry in list(trace_dir.iterdir()):
                if entry.is_symlink() or entry.is_file():
                    entry.unlink()
                else:
                    for sub in entry.rglob("*"):
                        if sub.is_file():
                            sub.unlink()
                    entry.rmdir()
            server_state["inject_symlink"] = False

            drain_fail_dir = tmp_path / "drain-fail-round"
            (drain_fail_dir / "execution/profile").mkdir(parents=True)
            drain_fail_scope = search.begin_stage(
                "profile-active", time.monotonic() + 10.0, requests=0
            )
            drain_fail_driver = UdsProfileCapture(
                plan,
                {"profiler": {"trace_directory": "profile-traces"}},
                search,
                time.monotonic() + 10.0,
                stop_budget=5.0,
            )
            drain_fail_driver.bind_stage(drain_fail_scope[0])
            orig_drain = search.profile_drain

            def fail_drain(stage_id, deadline):
                raise BoxSearchError("injected post-harvest drain failure")

            search.profile_drain = fail_drain
            try:
                with pytest.raises(BoxSearchError, match="injected post-harvest drain failure"):
                    capture_session(
                        plan,
                        drain_fail_driver,
                        drain_fail_dir,
                        {"run_id": "run-drain-fail", "attempt_id": "att-drain-fail"},
                        lambda name, extra: {
                            "binding": {
                                "run_id": "run-drain-fail",
                                "attempt_id": "att-drain-fail",
                            },
                            "status": "completed",
                            "workload": extra["INFERRSI_PROFILE_WORKLOAD"],
                            "window": json.loads(extra["INFERRSI_PROFILE_WINDOW"]),
                        },
                    )
            finally:
                search.profile_drain = orig_drain
            assert drain_fail_driver.cleanup_verified is False
            assert not (drain_fail_dir / "execution/profile/capture.raw").exists()
            assert not (drain_fail_dir / "execution/profile/artifact-ready.json").exists()
            orig_drain(drain_fail_scope[0], time.monotonic() + 5.0)
            search.finish_stage(drain_fail_scope, {"status": "failed"}, time.monotonic() + 5.0, {})

            fail_stop_dir = tmp_path / "fail-stop-round"
            (fail_stop_dir / "execution/profile").mkdir(parents=True)
            fail_scope = search.begin_stage("profile-active", time.monotonic() + 10.0, requests=0)
            fail_driver = UdsProfileCapture(
                plan,
                {"profiler": {"trace_directory": "profile-traces"}},
                search,
                time.monotonic() + 10.0,
                stop_budget=5.0,
            )
            fail_driver.bind_stage(fail_scope[0])
            server_state["stop_status"] = 500
            with pytest.raises(BoxSearchError, match="/stop_profile failed"):
                capture_session(
                    plan,
                    fail_driver,
                    fail_stop_dir,
                    {"run_id": "run-500", "attempt_id": "att-500"},
                    lambda name, extra: {
                        "binding": {"run_id": "run-500", "attempt_id": "att-500"},
                        "status": "completed",
                        "workload": extra["INFERRSI_PROFILE_WORKLOAD"],
                        "window": json.loads(extra["INFERRSI_PROFILE_WINDOW"]),
                    },
                )
            assert fail_driver.cleanup_verified is False
            assert lab.isolated is True
        finally:
            proxy.close()
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)


def _nsys_bytes(tmp_path, script):
    path = tmp_path / "capture.sqlite"
    if path.exists():
        path.unlink()
    with sqlite3.connect(path) as db:
        db.executescript(script)
    return path.read_bytes()


def test_nsys_v2_correlates_24bit_pid_and_host_tid_while_v1_stays_unchanged(tmp_path):
    global_pid = (0xAB << 48) | (1234 << 24)
    global_tid = global_pid | 5678
    raw = _nsys_bytes(
        tmp_path,
        f"""
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        INSERT INTO StringIds VALUES (1, 'gemm'), (2, 'cudaLaunchKernel');
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
            (start INTEGER, end INTEGER, globalPid INTEGER, streamId INTEGER,
             deviceId INTEGER, shortName INTEGER);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (2000, 6000, {global_pid}, 2, 0, 1);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME
            (start INTEGER, end INTEGER, globalTid INTEGER, nameId INTEGER);
        INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (1000, 2000, {global_tid}, 2);
        CREATE TABLE NVTX_EVENTS
            (start INTEGER, end INTEGER, globalTid INTEGER, text TEXT, textId INTEGER);
        INSERT INTO NVTX_EVENTS VALUES (500, 7000, {global_tid}, 'stage', NULL);
        """,
    )
    summary = decode_bytes(raw, "nsys-sqlite-v2")
    assert summary["decoder_version"] == "nsys-sqlite-v2"
    assert summary["devices"][0]["pid"] == "1234"
    assert summary["host_lanes"] == [
        {"pid": "1234", "tid": "5678", "busy_us": 1.0, "busy_share": 1.0}
    ]
    assert summary["scopes"] == [
        {"domain": "host", "pid": "1234", "tid": "5678", "path": ["stage"], "total_us": 6.5}
    ]
    assert summary["coverage"]["lanes"] == [["1234", "2"], ["1234", "5678"]]

    legacy = decode_bytes(raw, "nsys-sqlite-v1")
    assert legacy["decoder_version"] == "nsys-sqlite-v1"
    assert legacy["devices"][0]["pid"] == str(global_pid)


def test_nsys_v2_degrades_null_host_global_tid_across_runtime_driver_and_nvtx(tmp_path):
    global_pid = 1234 << 24
    raw = _nsys_bytes(
        tmp_path,
        f"""
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        INSERT INTO StringIds VALUES (1, 'gemm');
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
            (start INTEGER, end INTEGER, globalPid INTEGER, streamId INTEGER,
             deviceId INTEGER, shortName INTEGER);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (2000, 6000, {global_pid}, 2, 0, 1);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME
            (start INTEGER, end INTEGER, globalTid INTEGER, nameId INTEGER);
        INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (1000, 2000, NULL, NULL);
        CREATE TABLE CUPTI_ACTIVITY_KIND_DRIVER
            (start INTEGER, end INTEGER, globalTid INTEGER, nameId INTEGER);
        INSERT INTO CUPTI_ACTIVITY_KIND_DRIVER VALUES (1500, 2500, NULL, NULL);
        CREATE TABLE NVTX_EVENTS
            (start INTEGER, end INTEGER, globalTid INTEGER, text TEXT, textId INTEGER);
        INSERT INTO NVTX_EVENTS VALUES (1000, 7000, NULL, 'process_scope', NULL);
        """,
    )
    summary = decode_bytes(raw, "nsys-sqlite-v2")
    assert summary["operators"] == [{"kind": "device", "name": "gemm", "self_us": 4.0, "calls": 1}]
    assert summary["devices"][0]["pid"] == "1234"
    assert summary["coverage"]["incomplete_events"] == 3
    assert summary["coverage"]["scopes_complete"] is False


def test_nsys_v2_null_device_id_falls_back_to_decoded_pid(tmp_path):
    global_pid = 1234 << 24
    raw = _nsys_bytes(
        tmp_path,
        f"""
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
            (start INTEGER, end INTEGER, globalPid INTEGER, streamId INTEGER,
             deviceId INTEGER, shortName INTEGER);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (2000, 6000, {global_pid}, 2, NULL, NULL);
        """,
    )
    summary = decode_bytes(raw, "nsys-sqlite-v2")
    assert summary["devices"][0]["pid"] == "1234"
    assert summary["devices"][0]["device"] == "1234"


@pytest.mark.parametrize(
    "script",
    [
        pytest.param(
            """
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
                (start INTEGER, end INTEGER, globalPid INTEGER, streamId INTEGER,
                 deviceId INTEGER, shortName INTEGER);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (1000, 5000, 16777216, 2, 0, NULL),
                ('bad', 5000, 16777216, 2, 0, NULL);
            """,
            id="mixed-valid-and-text-start",
        ),
        pytest.param(
            """
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
                (start INTEGER, end INTEGER, globalPid INTEGER, streamId INTEGER,
                 deviceId INTEGER, shortName INTEGER);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1000, 'bad', 16777216, 2, 0, NULL);
            """,
            id="text-end",
        ),
        pytest.param(
            """
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
                (start INTEGER, end INTEGER, globalPid INTEGER, streamId INTEGER,
                 deviceId INTEGER, shortName INTEGER);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES ('a', 'b', 16777216, 2, 0, NULL);
            """,
            id="text-start-end",
        ),
        pytest.param(
            """
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
                (start INTEGER, end INTEGER, globalPid INTEGER, streamId INTEGER,
                 deviceId INTEGER, shortName INTEGER);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1000, 5000, NULL, 2, 0, NULL);
            """,
            id="null-global-pid",
        ),
        pytest.param(
            """
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
                (start INTEGER, end INTEGER, globalPid INTEGER, streamId INTEGER,
                 deviceId INTEGER, shortName INTEGER);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1000, 5000, 'bad', 2, 0, NULL);
            """,
            id="text-global-pid",
        ),
        pytest.param(
            """
            CREATE TABLE NVTX_EVENTS
                (start INTEGER, end INTEGER, globalTid INTEGER, text TEXT, textId INTEGER);
            INSERT INTO NVTX_EVENTS VALUES (1000, 5000, 'bad', 'bad_nvtx', NULL);
            """,
            id="text-nvtx-global-tid",
        ),
    ],
)
def test_nsys_v2_rejects_malformed_row_values_as_value_error(tmp_path, script):
    raw = _nsys_bytes(tmp_path, script)
    with pytest.raises(ValueError):
        decode_bytes(raw, "nsys-sqlite-v2")
