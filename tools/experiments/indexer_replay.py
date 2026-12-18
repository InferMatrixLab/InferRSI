"""Replay fixed inference queries through local Harness Find, before context packing."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from inferrsi.harness.indexer import resolve_frozen_ranking
from inferrsi.harness.indexer.find import prepare_find
from inferrsi.knowledge.atomic.knowledge_find import installed_skill_root, load_corpus
from inferrsi.knowledge.atomic.knowledge_operations import KnowledgeReader, reuse_resource_digests
from inferrsi.knowledge.atomic.ranking_policy import DEFAULT_RANKING_POLICY, managed_ranking_policy
from inferrsi.knowledge.atomic.ranking_replay import corpus_digest
from inferrsi.knowledge.atomic.source_catalog import packaged_skill_id

FIXTURES = Path(__file__).resolve().parents[2] / "tests/fixtures/indexer/inference"


def load_inputs(root=FIXTURES):
    manifest = json.loads((root / "manifest.json").read_bytes())
    inputs = {}
    for name in ("cases.json", "votes.json", "review.json"):
        data = (root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest["inputs"][name]:
            raise ValueError(f"Changed frozen input: {name}")
        inputs[name] = json.loads(data)
    pilot, votes, review = inputs["cases.json"], inputs["votes.json"], inputs["review.json"]
    cases = pilot + review["additional_cases"]
    ids = {q["id"] for q in cases}
    if len(ids) != len(cases) or ids != review["reviews"].keys():
        raise ValueError("Duplicate or unreviewed query")
    documents = sorted(manifest["revisions"])
    original = {}
    for q in pilot:
        key = q["id"]
        left, right = votes["codex"][key], votes["fable"][key]
        original[key] = {d for d, a, b in zip(documents, left, right, strict=True) if a == b == "P"}
    for row in review["reviews"].values():
        for who in ("codex", "fable"):
            if (row[who].keys() - manifest["revisions"].keys()
                    or set(row[who].values()) - {"D", "R"}):
                raise ValueError("Unknown document or review grade")
    return manifest, cases, original, review["reviews"]


def inventory(root, manifest):
    scopes = {}
    refs = {}
    for name, digest in manifest["corpus_sha256"].items():
        corpus = load_corpus(
            root, store=None, include_package=True, backend=None if name == "all" else name,
            scenario=None,
        )
        if corpus_digest(corpus) != digest:
            raise ValueError(f"Corpus drift for {name}: use the frozen checkout")
        scopes[name] = sorted(d.identity for d in corpus.documents)
        for d in corpus.documents:
            refs[d.identity] = (
                "package:" + packaged_skill_id(d.identity, d.backend)
                if d.kind == "skill" else d.qualified
            )
    if scopes["all"] != sorted(manifest["revisions"]):
        raise ValueError("Mismatched document inventory")
    return scopes, refs


def find(reader, query, backend, limit, plan, policy, *, explain):
    scope = dict(
        kinds="case,skill,record", backend=backend, repo=None, tier=None, scenario=None,
        no_external=True, revisions={}, limit=limit, explain=explain,
    )
    result = prepare_find(
        None, scope, query, reader=reader, campaign_backend=backend, plan=plan, policy=policy,
        prepare_delivery=lambda *, request, items, display: items,
        external_provider_for=None, remaining_time=None, retained_source=None, sealed=None,
    )
    return result.delivery


def slot(hit, ref, revision, *, checkout=("--installed-library",)):
    """Keep the audit identity even when the slot cannot supply a pinned Read."""
    audit = f"{hit['authority']}:{hit['id']}"
    if hit["ref"] not in (ref, audit) or not ref or not revision:
        raise ValueError("Mismatched Find identity or missing pin")
    # These fixtures use only the packaged skills and the installed checkout cases.
    # Check the returned material command, including its source, without invoking it.
    argv = ["read", ref, "--material", "--omit-resources", "--revision", revision]
    if ref.startswith("checkout:"):
        argv.extend(checkout)
    readable = (
        "unreadable" not in hit and hit["ref"] == hit.get("material_ref") == ref
        and hit.get("revision") == revision and hit.get("material_read_args") == argv
    )
    return dict(id=hit["id"], ref=hit["ref"], revision=hit.get("revision"),
                readable=readable, score=hit["score"])


def observe(reader, case, eligible, refs, manifest, plan, policy):
    """The second, wider query explains misses. Never use it to fill the scored window."""
    k = manifest["limit"]

    def run(limit, explain):
        hits = find(reader, case["query"], case["backend"], limit, plan, policy, explain=explain)
        ids = {h["id"] for h in hits}
        if len(hits) > limit or len(ids) != len(hits) or not ids.issubset(eligible):
            raise ValueError("Invalid scoped ranking")
        return hits

    def identity(h):
        return slot(h, refs[h["id"]], manifest["revisions"][h["id"]])

    top = [identity(h) for h in run(k, False)]
    wide = run(len(eligible), True)
    if top != [identity(h) for h in wide[:k]]:
        raise ValueError("Diagnostic ranking changed the scored prefix")
    ordered = top + [identity(h) for h in wide[k:]]
    return [row | {"matched": h["matched"]} for row, h in zip(ordered, wide, strict=True)]


def grade(ranking, expected, eligible, k, *, unresolved="unresolved"):
    """A positive below K or in an unreadable slot cannot earn credit."""
    targets = set(expected).intersection(eligible)
    found = [i for i, h in enumerate(ranking, 1) if h["id"] in targets and h["readable"]]
    first = found[0] if found else None
    if not expected:
        reason = unresolved
    elif not targets:
        reason = "excluded"
    elif first is not None:
        reason = "first" if first == 1 else "lower_rank"
    elif any(h["id"] in targets for h in ranking):
        reason = "unreadable"
    else:
        reason = "not_returned"
    return {
        "expected": sorted(expected), "eligible": sorted(targets),
        "first_readable_rank": first, "reason": reason,
        "rank_at_k": first if first and first <= k else None,
    }


def summary(rows):
    ranks = [r["rank_at_k"] for r in rows if r["eligible"]]
    n = len(ranks)
    return {
        "queries": len(rows), "scored": n, "hit_at_1": ranks.count(1),
        "hit_at_k": sum(bool(r) for r in ranks),
        "mrr_at_k": sum(1 / r for r in ranks if r) / n if n else None,
    }


def judgments(review):
    a, b = review["codex"], review["fable"]
    common = a.keys() & b.keys()
    supported = review["evidence"] in {"both", "merged", "report"}
    direct = {d for d in common if supported and a[d] == b[d] == "D"}
    absent = "possible_gap" if supported else "insufficient_evidence"
    return common, direct, "disputed" if a or b else absent


def load_expanded(root, original, scopes):
    """Read only frozen ballots. The subsequent spot check never supplies labels."""
    data = (root / "cases.jsonl").read_bytes()
    digest = (root / "cases.sha256").read_text().split()[0]
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Changed frozen input: expanded/cases.jsonl")
    cases = [json.loads(line) for line in data.splitlines()]
    for field in ("id", "url", "query", "merge"):
        values = {case[field] for case in cases}
        if len(values) != len(cases) or values.intersection(c.get(field) for c in original):
            raise ValueError(f"Duplicate expanded {field}")
    for case in cases:
        group = case["group"]
        if group not in {"C", "A", "I", "V"} or case["backend"] != (
            "ascend" if group == "A" else "cuda"
        ):
            raise ValueError("Invalid expanded workload")
        eligible = set(scopes[case["backend"]])
        for votes in (case["codex"], case["fable"]):
            if votes is not None and not votes.keys() <= eligible:
                raise ValueError("Out-of-scope nomination")
    return cases, digest


def expanded_targets(case):
    left, right = case["codex"], case["fable"]
    if left is None or right is None:
        return set(), "incomplete"
    return left.keys() & right.keys(), "disputed" if left or right else "no_nomination"


@reuse_resource_digests()
def replay(*, expanded=False):
    manifest, cases, pilot, reviews = load_inputs()
    plan = {"ranking_policy": DEFAULT_RANKING_POLICY.receipt()}
    policy = resolve_frozen_ranking(plan, managed_ranking_policy)
    if plan["ranking_policy"]["config_sha256"] != manifest["policy_sha256"]:
        raise ValueError("Default ranking policy changed")
    root = installed_skill_root()
    scopes, refs = inventory(root, manifest)
    reader = KnowledgeReader(skill_root=root, store=None, include_package=True)
    k = manifest["limit"]
    if expanded:
        cases, digest = load_expanded(FIXTURES / "expanded", cases, scopes)
        manifest["inputs"]["expanded/cases.jsonl"] = digest
    results = {}
    for case in cases:
        key = case["id"]
        eligible = scopes[case["backend"]]
        ranking = observe(reader, case, eligible, refs, manifest, plan, policy)
        if expanded:
            targets, reason = expanded_targets(case)
            grades = {"expanded": grade(ranking, targets, eligible, k, unresolved=reason)}
        else:
            useful, direct, reason = judgments(reviews[key])
            grades = {
                "reviewed": grade(ranking, useful, eligible, k, unresolved=reason),
                "direct": grade(ranking, direct, eligible, k, unresolved="no_direct_match"),
            }
            if key in pilot:
                grades["pilot"] = grade(ranking, pilot[key], eligible, k)
        expected = set().union(*(x["eligible"] for x in grades.values()))
        results[key] = {
            "query": case["query"], "source": case["url"], "backend": case["backend"],
            "grades": grades, "top": ranking[:k],
            "unreadable_at_k": sum(not h["readable"] for h in ranking[:k]),
            "diagnostic": [dict(h, rank=i) for i, h in enumerate(ranking, 1)
                           if i > k and h["id"] in expected],
        }

        if expanded:
            results[key].update(group=case["group"], pr=case["pr"])
        else:
            results[key]["modality"] = case["modality"]

    labels = ("expanded",) if expanded else ("pilot", "reviewed", "direct")
    workloads = {c["id"]: c.get("group", c["id"][0]) for c in cases}
    groups = {}
    for label in labels:
        rows = {i: x["grades"][label] for i, x in results.items() if label in x["grades"]}
        groups[label] = {"all": summary(list(rows.values()))}
        for prefix in ("C", "A", "I", "V"):
            members = [v for i, v in rows.items() if workloads[i] == prefix]
            groups[label][prefix] = summary(members)
    return {"manifest": manifest, "scopes": scopes, "summary": groups, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit the full per-query report")
    parser.add_argument(
        "--expanded", action="store_true", help="run the separate issue-title development set only"
    )
    args = parser.parse_args()
    report = replay(expanded=args.expanded)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return
    k = report["manifest"]["limit"]
    print(f"set       group  scored   Hit@1   Hit@{k}  MRR@{k}")
    for name, groups in report["summary"].items():
        for group, s in groups.items():
            n = s["scored"]
            hits = (f"{s['hit_at_1']}/{n}   {s['hit_at_k']}/{n}   {s['mrr_at_k']:.3f}"
                    if n else "unscored")
            print(f"{name:9} {group:5} {n:2}/{s['queries']:<2}    {hits}")
    print("Use --json for ranked slots, scores, matched terms and miss diagnostics.")


if __name__ == "__main__":
    main()
