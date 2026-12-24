"""First-screen scope advice is a bounded projection of Find's released warnings."""

import json
import runpy
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from inferrsi.apps import cli
from inferrsi.apps.cli.operation_modes import with_scope_hints
from inferrsi.knowledge.atomic import knowledge_find
from inferrsi.knowledge.atomic.conditions import CONDITION_FIELDS
from inferrsi.knowledge.atomic.eligibility import evaluate
from tests.knowledge.test_eligibility import DEADLINE, NOW, TARGET, authorized, key, report


def test_unknown_never_implies_missing_input():
    row = report()
    claim = row["claims"][0]
    claim.update(use="effect")
    claim["review"]["recheck_by"] = DEADLINE
    access = authorized(row)
    measured = replace(access, measured=access.verified)
    assert evaluate(measured, key(row), TARGET, "effect", NOW).disposition == "deliver"
    for facts, category, field in [
        ({"backend": "ascend", "hardware": "910B1"}, "unverified", "engine_version"),
        (dict(TARGET, engine_version=">=0.28"), "unverified", "engine_version"),
        (dict(TARGET, workload="multimodal"), "unverified", "workload"),
        (dict(TARGET, engine_version="0.30.0"), "outside_scope", "engine_version"),
    ]:
        verdict = evaluate(measured, key(row), facts, "effect", NOW)
        assert verdict.disposition == "warn"
        hints = with_scope_hints({"warnings": [{"reasons": verdict.reasons}]})["scope_hints"]
        assert hints[category] == [field]
        assert set(hints) == {"next", category} and "unchanged" in hints["next"]


def test_no_partial_reason_or_free_text_and_bounded_output():
    reasons = ["unknown.engine_version", "conflict.backend"]
    for other in ("expired", "disputed", "unreviewed", "future", "conflict.private"):
        for causes in ([other], [*reasons, other]):
            notice = {"id": "private", "reasons": causes, "evidence": "private"}
            hints = with_scope_hints({"warnings": [notice]})["scope_hints"]
            assert set(hints) == {"next"} and "private" not in str(hints)
    all_fields = [{"reasons": [f"{code}.{field}"]} for field in CONDITION_FIELDS
                  for code in ("conflict", "unknown")]
    hints = with_scope_hints({"warnings": all_fields})["scope_hints"]
    assert len(json.dumps(hints).encode()) <= 512
    assert with_scope_hints({"warnings": all_fields[::-1] * 3})["scope_hints"] == hints


def document(delivers=False, reasons=()):
    warnings = [{"ref": "filtered", "id": "filtered", "reasons": reasons}] if reasons else []
    return SimpleNamespace(
        requires_decision=True, refresh_decisions=None,
        decision=SimpleNamespace(body=json.dumps({"warnings": warnings}),
                                 receipt={"delivered": delivers}),
    )


def scan(authorized_rows, limit):
    corpus = SimpleNamespace(documents=authorized_rows)
    scored = [(1, 0, index, {}) for index in range(len(authorized_rows))]
    eligible = knowledge_find._eligible_matches(corpus, scored)
    warnings, scanned = knowledge_find._scanned_prefix(corpus, scored, eligible, limit)
    read = ["read", "package:A", "--revision", "sha256:" + "a" * 64]
    items = [{"id": "A", "kind": "case", "read_args": read}]
    result = {"items": items if eligible else [], "corpus_size": len(scored),
              "no_match": not eligible}
    if scanned is not None:
        result["candidates_scanned"] = scanned
    return knowledge_find._complete_find(result, warnings)


def test_only_scanned_released_notices_count():
    a, b = document(True), document(reasons=["conflict.backend"])
    no_decision = SimpleNamespace(requires_decision=True, decision=None)
    for rows, limit, scanned, warned in [
        ([a], 1, 1, False), ([a, b], 1, 1, False), ([no_decision, a], 1, 2, False),
        ([document(), a], 1, 2, False), ([b, a], 1, 2, True), ([a, b], 2, 2, True),
        ([document(), b], 1, 2, True),
    ]:
        result = scan(rows, limit)
        assert result["corpus_size"] == len(rows)
        assert result["candidates_scanned"] == scanned
        assert len(result.get("warnings", [])) == int(warned)
        projected = with_scope_hints(result)
        assert ("scope_hints" in projected) == warned
        assert "filtered" not in str(projected.get("scope_hints"))
        assert projected["items"] == result["items"]
    plain = scan([SimpleNamespace(requires_decision=False, decision=None)], 1)
    assert "candidates_scanned" not in plain and with_scope_hints(plain) is plain


@pytest.mark.parametrize("deliver", [False, True])
@pytest.mark.parametrize("warn", [False, True])
def test_fixed_access_snapshot_and_no_extra_dispatch(deliver, warn, monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    api = SimpleNamespace(Tool=object, ToolCard=object, ToolExposure=object)
    monkeypatch.setitem(sys.modules, "openjiuwen.core.foundation.tool", api)
    root = Path(__file__).resolve().parents[2]
    module = root / "plugins/workswarm/inferrsi/tools/knowledge_tool.py"
    find = runpy.run_path(str(module))["_find"]
    calls = []

    def launcher(argv):
        calls.append(argv)
        assert cli.main(argv) == 0
        return json.loads(capsys.readouterr().out)

    monkeypatch.setitem(find.__globals__, "_run", launcher)
    monkeypatch.setattr(cli, "_session_find", lambda *_: pytest.fail("created a session"))
    access = {"A"}
    responses = []
    for hidden in (False, True):
        records = {"A": document(deliver, ["unknown.hardware"] if warn else [])}
        if hidden:
            records["X"] = document(True, ["conflict.model"])
        snapshot = [row for name, row in records.items() if name in access]
        original = scan(snapshot, 3)
        frozen = json.dumps(original)
        searches = []

        def search(args, **kwargs):
            searches.append(args.query)
            return original

        monkeypatch.setattr(cli, "run_find", search)
        monkeypatch.setenv("INFERRSI_WORKSWARM_OPERATION_MODES", "0")
        legacy = find("q")
        monkeypatch.setenv("INFERRSI_WORKSWARM_OPERATION_MODES", "1")
        current = find("q")
        responses.append(current.copy())
        hints = current.pop("scope_hints", None)
        assert bool(hints) == warn
        assert "warnings" not in current and "filtered" not in str(hints)
        assert current == legacy and current["no_match"] is not deliver
        assert json.dumps(original) == frozen
        assert searches == ["q", "q"]
    assert responses[0] == responses[1]
    assert len(calls) == 4 and calls[1] == calls[3] == ["plugin", "invoke", "standalone_local",
                                                       *calls[0]]
    assert not list(tmp_path.iterdir())
