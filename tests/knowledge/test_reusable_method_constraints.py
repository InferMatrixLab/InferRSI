"""Contract checks for the Issue #2080 reusable-method contribution."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from inferrsi.knowledge.atomic.eligibility import review_reasons
from inferrsi.knowledge.atomic.record_contract import index_records
from inferrsi.knowledge.atomic.source_catalog import decode_record

RECORD = (
    Path(__file__).parents[2]
    / "src/inferrsi/knowledge/data/skill_library/records"
    / "inferrsi.common.optimization.reusable_method_constraints.json"
)


def test_reusable_methods_decode_and_bind_to_claims() -> None:
    record = decode_record(RECORD.name, RECORD.read_bytes())
    index = index_records([record])

    claims = {key[1] for key, item in index.items() if item.is_claim}
    recommendations = {
        key[1]: item for key, item in index.items() if not item.is_claim
    }
    assert claims == {"local-invariant", "bounded-batch", "shared-projection"}
    assert set(recommendations) == {
        "check-local-invariant",
        "check-bounded-batch",
        "check-shared-projection",
    }
    assert all(
        recommendation.requires
        and recommendation.requires[0][0]
        == "package:inferrsi.common.optimization.reusable_method_constraints"
        for recommendation in recommendations.values()
    )


def test_reusable_methods_keep_external_sources_unpinned() -> None:
    record = json.loads(RECORD.read_text())
    assert all("commit" not in source for source in record["sources"])
    dispatch = next(source for source in record["sources"] if source["id"] == "dispatch")
    assert dispatch["url"] == "https://github.com/Dao-AILab/flash-attention/blob/main/README.md"
    assert dispatch["content_sha256"] == (
        "195fa6bf1c72617ec5ec34a52c4488294e3cd2cc318478520a92fc6fcb123bcf"
    )


def test_reusable_methods_keep_source_provenance_and_no_measured_effect() -> None:
    record = json.loads(RECORD.read_text())
    assert all("content_sha256" in source for source in record["sources"])
    assert record["verification"]["evidence_level"] == "source"
    assert "measured performance gains" in " ".join(record["limitations"])


def test_reusable_methods_have_item_scoped_limits_for_delivery() -> None:
    record = decode_record(RECORD.name, RECORD.read_bytes())
    index = index_records([record])
    records = {record["id"]: record, f"package:{record['id']}": record}
    reasons = review_reasons(
        records,
        index,
        datetime(2027, 1, 2, 14, 24, 7, tzinfo=timezone.utc),
    )
    assert all("unscoped_limits" not in values for values in reasons.values())


def _assert_record_source_locators_resolve(record: dict) -> None:
    for source in record["sources"]:
        assert source.get("locator")
        if source.get("type") != "record":
            continue
        source_path = RECORD.parent / source["url"].rsplit("/", 1)[-1]
        source_record = json.loads(source_path.read_text())
        available = {
            "claims": {item["id"] for item in source_record.get("claims", [])},
            "recommendations": {
                item["id"] for item in source_record.get("recommendations", [])
            },
        }
        pointers = re.findall(r"\b(claims|recommendations)/([A-Za-z0-9_-]+)", source["locator"])
        assert pointers
        for collection, item_id in pointers:
            assert item_id in available[collection], (source["id"], collection, item_id)


def test_reusable_methods_reject_a_missing_record_locator() -> None:
    record = json.loads(RECORD.read_text())
    _assert_record_source_locators_resolve(record)

    broken = deepcopy(record)
    broken["sources"][0]["locator"] = "recommendations/missing-id"
    try:
        _assert_record_source_locators_resolve(broken)
    except AssertionError:
        pass
    else:
        raise AssertionError("a missing source item locator was accepted")
