"""Retain exact historical files and narrowly scoped protocol references."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LEGACY_MANIFEST = "docs/legacy-knowledge-manifest.json"


def stale_pattern():
    index = (ROOT / "tools/README.md").read_text(encoding="utf-8")
    names = re.findall(r"\| `(\w+)\.(?:py|sh|json)` \|$", index, re.M)
    assert len(names) == 65
    former = "|".join(re.escape(name) for name in names)
    return re.compile(
        r"""\btools(?:[/\\.]+|["']\s*[/,]\s*["']|\s+import\s+(?:\w+,\s*)*)"""
        rf"(?:(?:{former})\b|skill_eval_|build_\$)", re.I
    )


def digest(lines):
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def stale_lines():
    # Let Git skip binaries and unrelated lines before matching flat, dotted,
    # Windows, JSON-escaped, pathlib and from-import forms across tracked text.
    candidates = subprocess.check_output(
        ["git", "grep", "-ziIE", r"""tools([/\\.]|["']|[[:space:]]+import)""", "--", "."],
        cwd=ROOT,
    )
    pattern = stale_pattern()
    found = {}
    for raw in candidates.decode("utf-8", errors="replace").split("\n"):
        if raw:
            name, line = raw.rstrip("\r").split("\0", 1)
            if pattern.search(line):
                found.setdefault(name, []).append(line)
    return found


def assert_frozen(path, blob, expected):
    if path == LEGACY_MANIFEST:
        contents = subprocess.check_output(["git", "cat-file", "blob", blob], cwd=ROOT)
        text = contents.decode("utf-8")
        marker = ',\n    "registry_extension": '
        assert text.count(marker) == 1, path
        before, after = text.split(marker, 1)
        extension, end = json.JSONDecoder().raw_decode(after)
        suffix = after[end:]
        assert suffix.startswith("\n  },\n"), path
        assert extension == json.loads(text)["technical_leaf"]["registry_extension"], path
        assert extension["issue"] == "#1975", path
        assert hashlib.sha256(after[:end].encode("utf-8")).hexdigest() == (
            "a7c80f199687905c3ab6bf130d75bfc1ff539054e95ec09668d3855d40352011"
        ), "approved #1975 registry extension changed"
        blob = subprocess.check_output(
            ["git", "hash-object", "--stdin"], input=(before + suffix).encode("utf-8"), cwd=ROOT,
        ).decode("ascii").strip()
    assert blob == expected, f"historical Git blob changed: {path}"


def test_legacy_references_are_exactly_scoped():
    found = stale_lines()
    assert set(found) == set(FROZEN) | set(FRAGMENTS)
    for path, expected in FRAGMENTS.items():
        assert digest(found[path]) == expected, path
    entries = subprocess.check_output(["git", "ls-files", "-sz", "--", *FROZEN], cwd=ROOT)
    for row in entries.decode().split("\0"):
        if row:
            meta, path = row.split("\t")
            assert_frozen(path, meta.split()[1], FROZEN[path])


def test_history_check_detects_new_consumers_and_changes():
    pattern = stale_pattern()
    for prefix in ("tools/", "tools.", "tools\\", 'root / "tools" / "', "from tools import "):
        assert pattern.search(prefix + "skill_eval_compare.py")
    assert not pattern.search("tools/skill_eval/compare/core.py")
    with pytest.raises(AssertionError):
        assert_frozen("plan", "changed", "retained")


# Pin only changelog entries, retained replay, read-only builder and inventory
# lookups for pre-cutover Git objects, and their offline fixtures.
FRAGMENTS = {
    "CHANGELOG.md": "ac3f38c7d34609d79acaa841ce953aaa33477cfa90ad3b6fae6a46e5d36dca44",
    "tests/skill_eval/test_skill_eval_planned_guidance.py":
        "68706a7990792ebbbdca7deec0ae428596afa2eae4bb74ca161b07354fd72277",
    "tests/skill_eval/test_skill_eval_retained.py":
        "dc6ba6155ff4af6f5f68e1f83154c259b856637566bc9c69f51670c45f456e52",
    "tools/knowledge/lifecycle_inputs.py":
        "7517e3940d6196b0453cc8c85faeb003cc8b0b84a36a2c758b035d97d1c99072",
    "tools/skill_eval/pr/core.py":
        "e751b2d55890e55bb72f81681e14fdaa36aff337d4f32df4d0276045d4423550",
    "tools/skill_eval/pr/retained.py":
        "c1b66d0b0483e0bee394a6e6033fc526fddbf6b837f8dc0aa7d8798b26617725",
}

# Frozen manifests, review receipts, evidence and compatibility fixtures.
# Git object IDs keep these checks independent of checkout line endings.
FROZEN = {
    LEGACY_MANIFEST: "d4a8434301aec65483280663d517b99c2d549b03",
    "docs/reviews/issue91-vllm-rlt-intake.md":
        "38519c6e5865ee83c5fa870f4fa3b21dfaaa16df",
    "docs/reviews/pr437-s01-reproduction/README.md":
        "6684fcc2167539bfabb73af93cd608215e1f55af",
    "docs/reviews/pr437-s01-reproduction/receipts/export-cli-refused/official-export-cli-8b4a0cf.sanitized.log":
        "c1b899db31f3e3ff4f41a700c2fe7df230cb9088",
    "docs/reviews/pr437-s01-reproduction/reproduce.py":
        "b3f33fc824e5f7dc100fdf92b2e9d919ecb38875",
    "docs/reviews/pr437-s01-reproduction/trial_bytes.py":
        "e8a3e15def552abb390b7a0da8fceece5885a77a",
    "trace/evidence/box-vllm-omni-910b1-937/results/artifacts.json":
        "90aa6bbd50d98a3339d5d76552a9d448e005668b",
    "trace/evidence/deepseek-v41-flash-service-reuse-20261124/validator/replay.py":
        "ca554352fbb5523425e697d3c2b95196372a2a7b",
    "trace/evidence/drama3-ascend-20261023/README.md":
        "239fb7e2743206e7b49e5b169e1d0435bec320ac",
    "trace/evidence/h3-image-ascend/README.md":
        "77f608d8d16bb6db409d5fa880728ed285b27332",
    "trace/evidence/h3-image-ascend/results/artifacts.json":
        "5785b5b363a867a0497f2be8aff7dbede19e8b61",
    "trace/evidence/h3-ref2va-910c-4logical-20261101-297/results/artifacts.json":
        "4ae1c186afb68615e72f2122e8fc5334f54464a1",
    "trace/evidence/h3-ref2va-910c-4logical-20261101-297/validator/README.md":
        "b466a1418e0ea1dd8c60ae5207a6ca2c2672f864",
    "trace/evidence/h3-ref2va-ascend-history-20261118/README.md":
        "c6da112a05905af8abe7e08ea4d3fad5014d0a1a",
    "trace/evidence/h3-t2va-r38-inferrsi-history-20261122/README.md":
        "2a3b5e2bd45671390a8075ff12bdb8d06b760989",
    "trace/evidence/indexer-255-20261029/plan/README.md":
        "c9d2291345806d5de7ad07747df9dbade296a0f4",
    "trace/evidence/indexer-255-20261029/plan/confirmation-v2.json":
        "8892beeb1152d9785956daa8d90f2a9a154db054",
    "trace/evidence/indexer-255-20261029/plan/protocol.json":
        "3ccc5084f5e9ec0497bd766d3c7b478826884d1f",
    "trace/evidence/indexer-255-20261029/results/post-manifest-verification.txt":
        "8c63500f7d33e23226ba4b6c1f1e9906095dc77b",
    "trace/evidence/indexer-255-20261029/validator/README.md":
        "cb61338915fa4bb7898e442c89be9e058f67bf81",
    "trace/evidence/indexer-255-20261029/validator/confirm_cli_search.py":
        "6de8dc5ce2d02a8db0b35b580768dcbafc28d0b6",
    "trace/evidence/kv-actor-qualification-20261030/results/hosted-41154288295/qualification.json":
        "68ea0cce834ff85e6adc6b4f8855c07611ca0f2b",
    "trace/evidence/kv-actor-qualification-20261030/results/hosted-41182807900/qualification.json":
        "bf09ffa899f16bbe4bebe3c86a7a9419bc8e514a",
    "trace/evidence/kv-live-pilot-20261031/plan/plan.json":
        "6096c01daba22a18f339d3cb7ab0d41b6e2c28b2",
    "trace/evidence/kv-live-pilot-20261031/plan/second-attempt-1200/plan.json":
        "0032826743506ce9f5c3b4bed81ff6316e24a664",
    "trace/evidence/kv-live-pilot-20261031/plan/second-attempt/plan.json":
        "358af4d12d528366cdaf9a568ed82997b80244cb",
    "trace/evidence/minicpm-vllm-seedtts/results/artifacts.json":
        "57a09000e6e9be5130a098a63fa65182ffcd2876",
    "trace/evidence/qwen38-h20-fp8-single-request-vllm032/results/artifacts.json":
        "829b57516976b9b92ceb127decb966e157190c14",
    "trace/evidence/qwen38-h20-fp8-single-request-vllm032/validator/README.md":
        "f6aa2c323e4ba4dcf229492c20b37d41e8440e9b",
    "trace/evidence/realtime-venus-day0/validator/README.md":
        "12373429bfde9596be01da1e15e7fd048452b513",
    "trace/evidence/skill-eval-v1-20261021/README.md":
        "8e1caeccb19fbb62c87860eaecbd3d90bbb03466",
    "trace/evidence/skill-eval-v1-20261021/plan/README.md":
        "f6e3cc545f835d6bdd16f9dc04f814108eecb561",
    "trace/evidence/skill-eval-v1-20261021/plan/protocol-v1.json":
        "234528112b2ec3cc4b8a7c3891d70de35afdc676",
    "trace/evidence/skill-eval-v1-20261021/plan/protocol-v2.json":
        "c1dd1abc324c76693f2ae4a95221dfd495d426c4",
    "trace/evidence/skill-eval-v1-20261021/validator/README.md":
        "1059b5c165f425c94eccbaac4ce11ebbc9348b96",
    "tests/fixtures/optimization-session/component-freeze/README.md":
        "78309cf35098be695496ef6f7a5fd9439c357fc9",
    "tests/fixtures/optimization-session/component-freeze/inventory.tsv":
        "69d9fe0ec07fc4dbe138a75e2314d82b321a456f",
    "tests/fixtures/optimization-session/rfc-766-freeze/inventory.json":
        "21c4b34799120d76b52dd2da8d6a396e6dbd7dbd",
    "tests/fixtures/skill-comparison/report-example.json":
        "1f4809db9a83fc0043cc1e4222f7526e49c1b7a5",
}
