"""Private replay of synthetic measurements, including two equal values from different attempts."""

import json
from pathlib import Path

import pytest

from inferrsi.apps.delivery import export_bundle, read_bundle, retrospective
from inferrsi.apps.delivery.schema import encode
from inferrsi.apps.delivery.snapshot import MAX_DOCUMENT_BYTES
from inferrsi.apps.storage import archive
from inferrsi.apps.storage.artifacts import file_lock, sha256
from inferrsi.apps.workflows.retrospective import read_retrospective, save_retrospective
from inferrsi.harness.records.optimization_log import read_latest_log
from tests.apps.test_optimization_story import log_document, write_log
from tests.apps.test_result_delivery import export, make_campaign, rewrite_final, state
from tests.fixtures import service_reuse

service_campaign = service_reuse.campaign


@pytest.fixture
def campaign(tmp_path):
    root = make_campaign(tmp_path, scores=(11, 5), usage=False)
    result, bundle = export(root, tmp_path)
    attempts = [*result["rounds"], result["final"]]
    citations = [
        {
            "metric_index": index,
            "attempt_id": record["attempt_id"],
            "phase": "search" if index < 2 else "final",
            "name": "latency",
            "side": "candidate",
            "value": value,
            "unit": "ms",
        }
        for index, (record, value) in enumerate(zip(attempts, (11, 5, 5)))
    ]
    return root, bundle, citations


def save(campaign, output, **changes):
    root, bundle, citations = campaign
    options = {
        "index_sha256": sha256(bundle / "artifacts.json"),
        "text": "Author note",
        "citations": citations,
        "reviewed_by_caller": True,
    }
    return save_retrospective(root, bundle, output, **{**options, **changes})


def files(directory):
    return {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


def observation(root, bundle, index=1):
    ref = read_bundle(bundle)["metrics"][index]["evidence_refs"][0]
    return root / ref.removeprefix("source:")


def test_versions_are_private_and_rechecked_independently(campaign, tmp_path):
    root, bundle, citations = campaign
    result = read_bundle(bundle)
    assert result["rounds"][0]["verdict"] == "FAIL"
    assert result["usage"]["tokens"]["coverage"] == "unknown"
    log = dict(log_document("1" * 64), campaign_id=result["campaign"]["id"])
    write_log(root, log)
    before = files(root), files(bundle)
    first, second = tmp_path / "first", tmp_path / "second"
    text = "First hypothesis\r\n第二行\n"
    with file_lock(root / ".session.lock"):
        one = save(campaign, first, text=text)
        two = save(campaign, second, citations=[dict(citations[0], side="baseline", value=10)])
        assert one["status"] == two["status"] == "published"
        assert one["version"] != two["version"]
        assert [c["status"] for c in one["checks"]] == ["supported"] * 3
        assert read_retrospective(root, bundle, first, version=one["version"])["commentary"] == text
    assert (files(root), files(bundle)) == before
    assert read_latest_log(root)[0] == log
    assert {p.name for p in first.iterdir()} == {"retrospective.md", "citations.json"}
    manifest = json.loads((first / "citations.json").read_bytes())
    assert manifest["delivery"] == {
        "export_id": "delivery",
        "result_sha256": sha256(bundle / "campaign-result.json"),
        "index_sha256": sha256(bundle / "artifacts.json"),
    }
    removed = observation(root, bundle)
    record = manifest["citations"][1]
    for field, path in (("observation", removed), ("protocol", root / "plan.json")):
        assert record[field] == {
            "id": "source:" + path.relative_to(root).as_posix(),
            "sha256": sha256(path),
            "size_bytes": path.stat().st_size,
        }
    private_files = files(first)
    removed.unlink()
    assert read_bundle(bundle) == result
    checks = read_retrospective(root, bundle, first, version=one["version"])["checks"]
    assert [c["status"] for c in checks] == ["supported", "unavailable", "supported"]
    assert checks[1]["observation"] == "missing"
    assert checks[1]["export_provenance"]["verification"] == "verified"
    assert files(first) == private_files
    replay = read_retrospective(root, bundle, second, version=two["version"])
    assert replay["checks"] == two["checks"]


def test_second_export_cannot_rebind_missing_search_to_equal_final(campaign, tmp_path):
    root, bundle, citations = campaign
    first = tmp_path / "first"
    version = save(campaign, first)["version"]
    observation(root, bundle).unlink()
    new = tmp_path / "different"
    assert export_bundle(root, new, export_id="delivery")["status"] == "published"
    assert read_bundle(new)["metrics"][1]["phase"] == "final"
    with pytest.raises(ValueError, match="Different delivery"):
        read_retrospective(root, new, first, version=version)
    with pytest.raises(ValueError, match="Different delivery"):
        save(campaign, tmp_path / "wrong", index_sha256=sha256(new / "artifacts.json"))
    checks = save((root, new, citations), tmp_path / "second")["checks"]
    assert checks[1]["status"] == "unverified"
    assert checks[1]["export_provenance"]["kind"] == "cached_state"
    assert checks[1]["observation"] == "not_checked"


def test_citation_conflicts_are_local_and_do_not_change_the_author_text(campaign, tmp_path):
    root, bundle, citations = campaign
    search, final = citations[1:]
    wrong = [
        {"unit": "s"},
        {"value": 0},
        {"side": "baseline"},
        {"name": "throughput"},
        {"metric_index": 2},
        {"metric_index": 100},
        {"attempt_id": final["attempt_id"]},
        {"phase": "final"},
    ]
    notes = [dict(search, **change) for change in wrong] + [final]
    checks = save(campaign, tmp_path / "review", citations=notes)["checks"]
    assert [c["status"] for c in checks] == ["conflict"] * 6 + ["unverified"] * 2 + ["supported"]
    note = tmp_path / "uncited"
    version = save(campaign, note, citations=[])["version"]
    assert read_retrospective(root, bundle, note, version=version) == {
        "commentary": "Author note",
        "checks": [],
        "version": version,
    }


@pytest.mark.parametrize(
    "damage,expected",
    [
        ("changed", "mismatch"),
        ("oversized", "unreadable"),
        ("restricted", "restricted"),
        ("symlink", "unreadable"),
        ("directory", "unreadable"),
    ],
)
def test_current_observation_is_checked_in_isolation(
    campaign, tmp_path, monkeypatch, damage, expected
):
    root, bundle, _ = campaign
    output = tmp_path / "private"
    version = save(campaign, output)["version"]
    original = observation(root, bundle)
    if damage == "changed":
        raw = original.read_bytes()
        original.write_bytes(raw.replace(b"5.0", b"7.0"))
        assert original.read_bytes() != raw
    elif damage == "oversized":
        with original.open("wb") as stream:
            stream.truncate(MAX_DOCUMENT_BYTES + 1)
    elif damage == "restricted":
        read = Path.read_bytes

        def restricted(path):
            if path == original:
                raise PermissionError
            return read(path)

        monkeypatch.setattr(Path, "read_bytes", restricted)
    elif damage == "symlink":
        target = original.rename(tmp_path / "outside")
        original.symlink_to(target)
    else:
        original.unlink()
        original.mkdir()
    checks = read_retrospective(root, bundle, output, version=version)["checks"]
    assert [c["observation"] for c in checks] == ["verified", expected, "verified"]
    assert [c["status"] for c in checks] == ["supported", "unavailable", "supported"]


def test_protocol_is_shared_but_cannot_be_replaced_by_current_state(campaign, tmp_path):
    root, bundle, _ = campaign
    output = tmp_path / "private"
    version = save(campaign, output)["version"]
    (root / "plan.json").write_bytes(b"{}")
    checks = read_retrospective(root, bundle, output, version=version)["checks"]
    assert all(c["status"] == "unavailable" and c["protocol"] == "mismatch" for c in checks)
    absent = tmp_path / "absent"
    checks = read_retrospective(absent, bundle, output, version=version)["checks"]
    assert all(c["protocol"] == c["observation"] == "missing" for c in checks)
    assert not absent.exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("metric_index", True),
        ("metric_index", -1),
        ("value", True),
        ("value", object()),
        ("value", float("nan")),
        ("side", "speedup"),
        ("attempt_id", ""),
        ("status", "supported"),
    ],
)
def test_malformed_citation_does_not_publish(campaign, tmp_path, field, value):
    destination = tmp_path / "private"
    with pytest.raises(ValueError):
        save(campaign, destination, citations=[{**campaign[2][0], field: value}])
    assert not destination.exists()


@pytest.mark.parametrize("filename", ["retrospective.md", "citations.json"])
def test_damaged_or_missing_version_is_a_whole_read_failure(campaign, tmp_path, filename):
    root, bundle, _ = campaign
    output = tmp_path / "private"
    version = save(campaign, output)["version"]
    with pytest.raises(ValueError):
        read_retrospective(root, bundle, output, version="0" * 64)
    path = output / filename
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        read_retrospective(root, bundle, output, version=version)
    path.unlink()
    with pytest.raises(ValueError):
        read_retrospective(root, bundle, output, version=version)


def test_private_output_needs_review_and_cannot_modify_inputs(campaign, tmp_path):
    root, bundle, _ = campaign
    for path in (root / "new", bundle / "new", root / "frozen" / ".." / "new"):
        with pytest.raises(ValueError, match="outside"):
            save(campaign, path)
    output = tmp_path / "private"
    with pytest.raises(ValueError, match="reviewed"):
        save(campaign, output, reviewed_by_caller=False)
    save(campaign, output)
    before = files(output)
    with pytest.raises(FileExistsError):
        save(campaign, output, text="Replace the note")
    assert files(output) == before


def test_parent_destination_is_rejected_before_staging(campaign, monkeypatch):
    def unexpected_staging(**kwargs):
        pytest.fail("An existing destination must be rejected before staging")

    monkeypatch.setattr(retrospective, "TemporaryDirectory", unexpected_staging)
    root, bundle, _ = campaign
    for parent in (root, bundle):
        with pytest.raises(FileExistsError):
            save(campaign, parent / "..")


def test_interrupted_write_discards_staging_and_preserves_previous_version(
    campaign,
    tmp_path,
    monkeypatch,
):
    def fail(path, raw):
        if path.name == "citations.json":
            raise OSError("Interrupted")
        write(path, raw)

    write = archive._write_file
    save(campaign, tmp_path / "previous")
    before = files(tmp_path)
    monkeypatch.setattr(archive, "_write_file", fail)
    with pytest.raises(OSError, match="Interrupted"):
        save(campaign, tmp_path / "private")
    assert files(tmp_path) == before
    assert not (tmp_path / "private").exists()


def test_publication_sync_failure_can_be_reconciled(campaign, tmp_path, monkeypatch):
    root, bundle, _ = campaign
    output = tmp_path / "private"
    sync = archive._sync_directory

    def fail_after_rename(path):
        if output.exists():
            raise OSError("Interrupted")
        sync(path)

    monkeypatch.setattr(archive, "_sync_directory", fail_after_rename)
    receipt = save(campaign, output)
    assert receipt["status"] == "uncertain"
    replay = read_retrospective(root, bundle, output, version=receipt["version"])
    assert replay["checks"] == receipt["checks"]


def test_each_document_is_read_once_and_only_when_cited(campaign, tmp_path, monkeypatch):
    root, bundle, citations = campaign
    cited = observation(root, bundle)
    reads = []
    read = Path.read_bytes

    def count(path):
        reads.append(path)
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", count)
    paired = [citations[1], dict(citations[1], side="baseline", value=10)]
    receipt = save(campaign, tmp_path / "private", citations=paired)
    assert [c["status"] for c in receipt["checks"]] == ["supported", "supported"]
    assert reads.count(bundle / "campaign-result.json") == 1
    assert [path for path in reads if root in path.parents] == [cited, root / "plan.json"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("source_root", "other"),
        ("size_bytes", 0),
        ("integrity", "mismatch"),
        ("role", "report"),
        ("location", "state.json"),
    ],
)
def test_only_local_verified_assessment_entries_can_support_a_citation(
    campaign,
    tmp_path,
    field,
    value,
):
    _, bundle, _ = campaign
    ref = read_bundle(bundle)["rounds"][1]["assessment_ref"]
    path = bundle / "artifacts.json"
    index = json.loads(path.read_bytes())
    entry = next(e for e in index["artifacts"] if e["id"] == ref)
    entry[field] = value
    path.write_bytes(encode(index))
    checks = save(campaign, tmp_path / "private")["checks"]
    assert checks[0]["status"] == checks[2]["status"] == "supported"
    assert checks[1]["observation"] == ("mismatch" if field == "size_bytes" else "not_checked")
    assert checks[1]["status"] != "supported"


def test_escaping_reference_is_rejected_before_publication(campaign, tmp_path):
    _, bundle, _ = campaign
    path = bundle / "artifacts.json"
    index = json.loads(path.read_bytes())
    index["artifacts"][0]["location"] = "../another-root/plan.json"
    path.write_bytes(encode(index))
    with pytest.raises(ValueError, match="Unsafe delivery source path"):
        save(campaign, tmp_path / "private")
    assert not (tmp_path / "private").exists()


def replace_result(bundle, result):
    path = bundle / "campaign-result.json"
    path.write_bytes(encode(result))
    catalog = bundle / "artifacts.json"
    index = json.loads(catalog.read_bytes())
    entry = next(e for e in index["artifacts"] if e["location"] == path.name)
    entry.update(sha256=sha256(path), size_bytes=path.stat().st_size)
    catalog.write_bytes(encode(index))
    assert read_bundle(bundle) == result


def test_duplicate_search_attempt_ids_cannot_be_resolved_by_row_or_value(campaign, tmp_path):
    _, bundle, citations = campaign
    result = read_bundle(bundle)
    result["rounds"][0]["attempt_id"] = citations[0]["attempt_id"] = citations[1]["attempt_id"]
    replace_result(bundle, result)
    checks = save(campaign, tmp_path / "private")["checks"]
    assert [c["status"] for c in checks] == ["unverified", "unverified", "supported"]


@pytest.mark.parametrize("damage", ["value", "reference", "attempt", "row"])
def test_self_consistent_bundle_cannot_replace_original_measurement(campaign, tmp_path, damage):
    _, bundle, citations = campaign
    result = read_bundle(bundle)
    if damage == "value":
        result["metrics"][1]["candidate"] = citations[1]["value"] = 7
    elif damage == "reference":
        result["metrics"][1]["evidence_refs"] = result["metrics"][2]["evidence_refs"]
    elif damage == "attempt":
        result["rounds"][1]["attempt_id"] = citations[1]["attempt_id"] = "wrong-attempt"
    else:
        result["rounds"][1]["metric_refs"] = [0]
    replace_result(bundle, result)
    checks = save(campaign, tmp_path / "private")["checks"]
    assert [c["status"] for c in checks] == ["supported", "conflict", "supported"]


def test_equal_case_metrics_stay_at_their_recorded_positions(tmp_path):
    root = make_campaign(tmp_path)
    records = state(root)
    assessment = records["final"]["assessment"]
    del assessment["metrics"]
    assessment["case_metrics"] = [
        {"id": workload, "baseline_median_ms": 10, "candidate_median_ms": 5}
        for workload in ("short", "long")
    ]
    rewrite_final(root, records)
    result, bundle = export(root, tmp_path)
    assert [row["workload_id"] for row in result["metrics"]] == [None, "short", "long"]
    citations = [
        {
            "metric_index": index,
            "attempt_id": result["final"]["attempt_id"],
            "name": "elapsed",
            "phase": "final",
            "side": "candidate",
            "value": 5,
            "unit": "ms",
        }
        for index in (2, 1, 0)
    ]
    checks = save((root, bundle, citations), tmp_path / "private")["checks"]
    assert [c["status"] for c in checks] == ["supported", "supported", "conflict"]


def test_changed_protocol_requires_the_revision_named_in_the_result(campaign, tmp_path):
    root, bundle, _ = campaign
    plan = root / "plan.json"
    plan.write_bytes(plan.read_bytes() + b"\n")
    index = bundle / "artifacts.json"
    data = json.loads(index.read_bytes())
    entry = next(e for e in data["artifacts"] if e["id"] == "source:plan.json")
    entry.update(
        sha256=sha256(plan),
        size_bytes=plan.stat().st_size,
        source_revision=sha256(plan),
        observed_sha256=sha256(plan),
    )
    index.write_bytes(encode(data))
    checks = save(campaign, tmp_path / "private")["checks"]
    assert all(c["protocol"] == "not_checked" and c["status"] == "unverified" for c in checks)


def test_service_assessment_without_metric_rows_is_unverified(service_campaign, tmp_path):
    service_reuse.begin(service_campaign)
    service_reuse.submit(service_campaign, version="tie")
    final = service_reuse.call(service_campaign, "final", "--reason", "Synthetic retest")
    bundle = Path(final["delivery"]["output"])
    result = read_bundle(bundle)
    assert result["metrics"] is None
    assert result["final"]["assessment_provenance"]["verification"] == "verified"
    citation = {
        "metric_index": 0,
        "attempt_id": result["final"]["attempt_id"],
        "phase": "final",
        "name": "latency",
        "side": "candidate",
        "value": 5,
        "unit": "ms",
    }
    root = service_campaign["root"]
    output = tmp_path / "private"
    receipt = save((root, bundle, [citation]), output)
    replay = read_retrospective(root, bundle, output, version=receipt["version"])
    assert replay["checks"] == receipt["checks"]
    assert replay["checks"][0]["status"] == "unverified"
