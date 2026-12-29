"""The second scoring rule is explicit and does not invalidate v1 evidence."""

import json
import math

import pytest

from inferrsi.knowledge.atomic.knowledge_find import (
    _BACKEND_NAME_ALIASES,
    Corpus,
    Document,
    _ranking_cues,
    find,
    load_corpus,
    rank,
)
from inferrsi.knowledge.atomic.ranking_policy import (
    DEFAULT_RANKING_POLICY,
    RANKING_VERSION,
    RankingPolicy,
    RankingSpace,
    managed_ranking_policy,
)
from inferrsi.knowledge.atomic.ranking_replay import replay_binding, replay_find


def _doc(name, *, backend="common", tags="", applicability=""):
    return Document(
        name, "skill", "validated", None, name, "",
        fields={"title": "probe", "tags": tags, "applicability": applicability},
        qualified=f"checkout:{name}", backend=backend,
    )


def _rule(**overrides):
    return RankingPolicy("offline", overrides, version=2)


def test_v2_only_normalizes_above_the_nonempty_applicability_median():
    corpus = Corpus([_doc(str(n), applicability="match " + "x " * (n - 1))
                     for n in (1, 2, 8)] + [_doc("empty")])
    v1 = DEFAULT_RANKING_POLICY
    v2 = _rule()
    assert RANKING_VERSION == 2 and v1.version == 1
    assert v1.receipt()["config_sha256"] == (
        "33d7b4d5913a7b99a638e0bae1ebf78bc85d76d983219084c8268a324ba4ae35"
    )
    for rule, expected in [(v1, [2, 2, 2, 0]), (v2, [2, 2, 1, 0])]:
        scores = [corpus.score(i, ["match"], ranking_policy=rule) for i in range(4)]
        assert [score for score, _ in scores] == pytest.approx(
            [weight * corpus.idf("match") for weight in expected]
        )
        assert scores[2][1]["match"] == round(scores[2][0], 2)


def test_v1_space_and_managed_replays_match_frozen_results():
    # Captured on 82037fef, including an opposite backend and an input-order tie.
    corpus = Corpus([
        _doc("z"), _doc("a"), _doc("sglang", backend="ascend", applicability="probe " * 8),
        _doc("n", applicability="probe"),
    ])
    assert RankingSpace({"body": (0, 2, 1)}).digest() == (
        "55e6f562647a7184f45ec0578e163a3f543e991cfcb44da799bf541afc4b58de"
    )
    for name, scores in [("default", [7.0, 5.33, 5.0, 5.0]),
                         ("applicability", [8.0, 6.74, 5.0, 5.0])]:
        rule = managed_ranking_policy(name)
        assert rule.version == 1
        binding = replay_binding(
            query="cuda vllm probe", limit=5, ranking_policy=rule.receipt(), corpus=corpus,
        )
        assert binding["corpus_sha256"] == (
            "bd7821ea91250f3bf29ca93285fd3be5c804ae47f49ccbc13eb15267be2d0360"
        )
        items = replay_find(binding, corpus)["items"]
        assert [(r["id"], r["score"]) for r in items] == list(
            zip(["n", "sglang", "a", "z"], scores, strict=True)
        )


@pytest.mark.parametrize("weight", [0.0, 1.0])
def test_soft_factor_never_overrides_the_request_backend(tmp_path, weight):
    skills = {}
    for backend in ("cuda", "ascend", "common"):
        name = f"skill-{backend}"
        path = tmp_path / name
        path.mkdir()
        (path / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: probe.\n---\nprobe.\n", encoding="utf-8",
        )
        skills[name] = {"path": name, "backend": backend}
    (tmp_path / "skill-index.json").write_text(
        json.dumps({"schema_version": 1, "skills": skills}), encoding="utf-8",
    )
    corpus = load_corpus(tmp_path, kinds=("skill",), backend="cuda")
    assert {d.backend for d in corpus.documents} == {"common", "cuda"}
    _, _, rows = rank("Ascend probe", corpus, _rule(backend_mismatch_weight=weight))
    results = {corpus.documents[i].backend: value for value, _, i, _ in rows}
    assert set(results) == {"common", "cuda"}
    assert results["cuda"] == pytest.approx(results["common"] / (1 + weight))


def test_mismatches_are_bounded_independent_factors_and_keep_all_matches():
    corpus = Corpus([
        _doc("a-sglang-video-diffusion", backend="ascend"),
        _doc("b-sglang"), _doc("c-video-diffusion"),
        _doc("d", backend="ascend"), _doc("e"),
    ])
    policy = _rule(repo_mismatch_weight=1, scenario_mismatch_weight=0.25,
                   backend_mismatch_weight=0.5)
    _, _, rows = rank("vllm CUDA LLM probe", corpus, policy)
    assert [index for _, _, index, _ in rows] == [4, 2, 3, 1, 0]
    assert [value for value, *_ in rows] == pytest.approx(
        [5, 5 / 1.25, 5 / 1.5, 5 / 2, 5 / (1.25 * 2 * 1.5)]
    )
    assert all(detail == {"probe": round(value, 2)} for value, _, _, detail in rows)
    _, _, zero = rank("vllm CUDA LLM probe", corpus, _rule(backend_mismatch_weight=0))
    assert [row[0] for row in zero] == [5] * 5


@pytest.mark.parametrize("query", ["probe", "vllm sglang CUDA Ascend LLM diffusion probe",
                                   "图模式 probe"])
def test_ambiguous_or_alias_only_query_does_not_invent_a_scope(query):
    corpus = Corpus([_doc("sglang-diffusion", backend="ascend"), _doc("portable")])
    _, _, rows = rank(query, corpus, _rule(repo_mismatch_weight=1, scenario_mismatch_weight=1))
    assert [row[0] for row in rows] == [5, 5]


@pytest.mark.parametrize(("query", "name"), [
    ("Diffusers", "diffusers-invocation-state"),
    ("ComfyUI", "comfy-ui"),
    ("stable-diffusion.cpp", "audit-sd-cpp-residency"),
    ("llama.cpp", "llama-cpp-cache"),
    ("TensorRT-LLM", "tensorrt_llm.cuda.kernel"),
])
def test_named_engines_use_the_same_scope_for_public_and_index_spellings(query, name):
    corpus = Corpus([_doc(name), _doc("vllm-cache"), _doc("guide")])
    policy = _rule(repo_mismatch_weight=1)
    _, _, rows = rank(f"{query} probe", corpus, policy)
    assert {idx: score for score, _, idx, _ in rows} == pytest.approx({0: 5, 1: 2.5, 2: 5})
    _, _, rows = rank(f"{query} vllm probe", corpus, policy)
    assert [s for s, *_ in rows] == [5, 5, 5]


def test_model_name_is_not_a_repository_and_compound_engine_is_not_a_workload():
    corpus = Corpus([_doc("audit-llama-runtime-state"), _doc("sglang-diffusion")])
    policy = _rule(repo_mismatch_weight=1, scenario_mismatch_weight=1)
    _, _, rows = rank("Llama probe", corpus, policy)
    assert [s for s, *_ in rows] == [5, 5]
    _, _, rows = rank("TensorRT-LLM probe", corpus, policy)
    assert {idx: s for s, _, idx, _ in rows} == {0: 5, 1: 2.5}


def test_related_tags_do_not_make_a_portable_guide_engine_or_workload_specific():
    corpus = Corpus([
        _doc("kernel-guide", tags="vllm training"), _doc("portable"),
        _doc("training-pipeline"), _doc("audit-vllm-lifetimes"),
        _doc("vllm-omni.cuda.audio.playbook"),
    ])
    policy = _rule(repo_mismatch_weight=1, scenario_mismatch_weight=0.25)
    _, _, rows = rank("SGLang inference LLM probe", corpus, policy)
    assert {i: s for s, _, i, _ in rows} == pytest.approx({
        0: 5, 1: 5, 2: 4, 3: 2.5, 4: 2,
    })


def test_only_explicit_scoring_inputs_change_scope_and_no_double_backend_penalty():
    docs = [_doc("portable"), _doc("both", tags="sglang vLLM llm diffusion"),
            _doc("vllm_omni.cuda.diffusion.example"), _doc("other", backend="ascend")]
    docs[0].owner = "sglang"
    docs[0].summary = "sglang video diffusion"
    policy = _rule(tags=0, repo_mismatch_weight=1, scenario_mismatch_weight=1)
    _, _, rows = rank("vLLM CUDA LLM probe", Corpus(docs), policy)
    assert {i: s for s, _, i, _ in rows} == pytest.approx({0: 5, 1: 5, 2: 1.25, 3: 2.5})


@pytest.mark.parametrize("field", ["repo_mismatch_weight", "scenario_mismatch_weight",
                                   "backend_mismatch_weight"])
def test_v2_receipts_and_evolver_enforce_versioned_bounds(field):
    base = _rule()
    space = RankingSpace({field: (0, 1, 0.25)}, base=base)
    assert space.document()["version"] == 2
    rule = space.apply("trial", {field: 0.75})
    assert rule.version == 2 and rule.weights[field] == 0.75
    assert managed_ranking_policy(rule.receipt()) == rule
    with pytest.raises(ValueError, match="digest"):
        managed_ranking_policy({**rule.receipt(), "weights": dict(base.weights)})
    with pytest.raises(ValueError, match="version"):
        space.check(DEFAULT_RANKING_POLICY)
    with pytest.raises(ValueError, match="version"):
        RankingSpace({"body": (0, 2, 1)}).check(rule)
    with pytest.raises(ValueError, match="Unknown"):
        RankingPolicy("legacy", {field: 0.5})
    with pytest.raises(ValueError):
        RankingSpace({field: (0, 1.01, 0.25)}, base=base)
    for bad in (-0.1, 1.01, True, math.inf, math.nan):
        with pytest.raises(ValueError):
            _rule(**{field: bad})
    with pytest.raises(ValueError):
        space.apply("trial", {field: 0.2})
    with pytest.raises(ValueError):
        RankingPolicy.from_configuration({**rule.configuration(), "version": 1})


@pytest.mark.parametrize("version", [1, 2])
def test_replay_binds_each_policy_to_its_own_scorer(version):
    corpus = Corpus([])
    rule = RankingPolicy("trial", version=version)
    binding = replay_binding(query="probe", limit=5, ranking_policy=rule.receipt(), corpus=corpus)
    assert binding["scoring_version"] == version
    actual = replay_find(binding, corpus)
    assert actual["scoring_matches"] and actual["corpus_matches"]
    assert actual["ranking_policy"] == rule.receipt()


def _explicit(**overrides):
    return _rule(**{
        "neutral_normalization_weight": 0, "architecture_mismatch_weight": 1, **overrides,
    })


@pytest.mark.parametrize(("vendor", "backend"), sorted(_BACKEND_NAME_ALIASES.items()))
def test_vendor_names_reach_both_backend_preference_and_device_scoring(vendor, backend):
    corpus = Corpus(
        [
            _doc("a", backend="cuda", applicability='{"architectures":["sm100"]}'),
            _doc("b", backend=backend),
            _doc("c"),
        ]
    )
    # A second backend removes the preference and blocks CUDA device discounts.
    for suffix in ("H100 probe", "CUDA H100 probe"):
        query, control = f"{vendor} {suffix}", f"{backend} {suffix}"
        for policy in (DEFAULT_RANKING_POLICY, _explicit(applicability=0)):
            assert _ranking_cues(query, policy) == _ranking_cues(control, policy)
            assert rank(query, corpus, policy)[2] == rank(control, corpus, policy)[2]


@pytest.mark.parametrize(("query", "policy", "before", "after", "changes_score"), [
    ("H100 quartz", _explicit(), "cuda", "common", True),
    ("NVIDIA H100 quartz", _explicit(), "common", "cuda", True),
    ("H100 quartz", _explicit(), "cuda", "rocm", True),
    ("A100 quartz", _explicit(), "cuda", "common", False),
    ("H100 A100 quartz", _explicit(), "cuda", "common", False),
    ("H100 quartz", _explicit(architecture_mismatch_weight=0), "cuda", "common", False),
    ("H100 quartz", _rule(), "cuda", "common", False),
    ("H100 quartz", DEFAULT_RANKING_POLICY, "cuda", "common", False),
])
def test_skill_card_tracks_device_penalty(tmp_path, query, policy, before, after, changes_score):
    skill = tmp_path / "pilot"
    skill.mkdir()
    (skill / "SKILL.md").write_text(
        "---\nname: pilot\ndescription: quartz.\n---\nquartz.\n", encoding="utf-8",
    )
    (skill / "metadata.json").write_text(
        '{"applicability":{"architectures":["sm80"]}}', encoding="utf-8",
    )

    def register(backend):
        entry = {"path": "pilot", "backend": backend}
        (tmp_path / "skill-index.json").write_text(
            json.dumps({"schema_version": 1, "skills": {"pilot": entry}}), encoding="utf-8",
        )

    def search(corpus):
        hit, = find(query, corpus, ranking_policy=policy, decision_cards=True)["items"]
        return hit

    register(before)
    ranked = load_corpus(tmp_path, kinds=("skill",))
    original = search(ranked)
    register(after)
    stale = search(ranked)
    fresh = search(load_corpus(tmp_path, kinds=("skill",)))
    assert stale["score"] == original["score"]
    assert (fresh["score"] != original["score"]) == changes_score
    assert original["decision_card"] == fresh["decision_card"]
    assert "read_args" in fresh["decision_card"]
    if changes_score:
        card = stale["decision_card"]
        assert card["status"] == "unavailable" and "repeat Find" in card["reason"]
        assert "read_args" not in card
    else:
        assert stale == original


def test_v2_conflict_only_leaves_neutral_scores_and_evidence_identical_to_v1():
    docs = [_doc("a", applicability="probe " * 8), _doc("b", applicability="probe"),
            _doc("c", applicability="probe probe")]
    corpus = Corpus(docs)
    control = rank("probe", corpus)
    assert control == rank("probe", corpus, _explicit())
    global_v2 = rank("probe", corpus, _rule())
    assert control != global_v2
    assert global_v2 == rank("probe", corpus, _explicit(neutral_normalization_weight=1))
    value = corpus.score(0, ["probe"], ranking_policy=_explicit(neutral_normalization_weight=0.5))
    assert value[0] == pytest.approx(5 + 2 * math.sqrt(8) / 1.5)
    docs[0].qualified = "checkout:sglang"
    conflict = Corpus(docs)
    policy = _explicit(repo_mismatch_weight=1)
    assert rank("vllm probe", conflict, policy) == rank(
        "vllm probe", conflict, _rule(repo_mismatch_weight=1),
    )
    assert rank("sglang probe", conflict, policy) == rank("sglang probe", conflict)


@pytest.mark.parametrize(("device", "indices"), [
    ("SM_90a", [1, 2, 0]), ("H100", [1, 2, 0]), ("GH200", [1, 2, 0]),
    ("B200", [0, 2, 1]), ("GB300", [2, 0, 1]), ("RTX 4090", [2, 0, 1]),
    ("A100", [2, 0, 1]), ("RTX5090", [2, 0, 1]),
    ("4090", [0, 1, 2]), ("H100 B200", [0, 1, 2]), ("SM80, sm90", [0, 1, 2]),
    ("GPU", [0, 1, 2]), ("H100 SM999", [0, 1, 2]), ("CUDA Ascend H100", [0, 1, 2]),
    ("H1000", [0, 1, 2]), ("virtual-h100x", [0, 1, 2]),
])
def test_cuda_device_cues_only_discount_explicit_disjoint_architectures(device, indices):
    corpus = Corpus([
        _doc("a", backend="cuda", applicability='{"architectures":["sm100","sm100a"]}'),
        _doc("b", backend="cuda", applicability='{"architectures":["sm90a"]}'),
        _doc("c", applicability='{"architectures":["sm80"]}'),
    ])
    query = device + " probe"
    rule = _explicit(applicability=0)
    _, _, rows = rank(query, corpus, rule)
    assert [i for _, _, i, _ in rows] == indices
    assert all(v == (5 if i == 2 or indices.index(i) < indices.index(2) else 2.5)
               for v, _, i, _ in rows)
    assert rank(query, corpus, _rule(applicability=0)) == rank(
        query, corpus, RankingPolicy("control", {"applicability": 0}),
    )


@pytest.mark.parametrize("bad", [
    "sm80", '{"architectures":', '{"architectures":[]}', '{"architectures":"sm80"}',
    '{"architectures":["sm80","any"]}', '{"architectures":["sm80",90]}', '{}',
])
def test_no_penalty_from_partial_lists_prose_or_unbound_metadata(bad):
    doc = _doc("a", backend="cuda", applicability=bad)
    doc.applicability = {"architectures": ["sm80"]}
    corpus = Corpus([doc])
    assert rank("H100 probe", corpus, _explicit()) == rank("H100 probe", corpus)


def test_precomputed_device_scope_cannot_change_a_nine_weight_receipt():
    from inferrsi.knowledge.atomic.ranking_scope import cues

    corpus = Corpus([_doc("cuda", backend="cuda", applicability='{"architectures":["sm80"]}')])
    scope = cues("H100 probe", device=True)
    for policy in (DEFAULT_RANKING_POLICY, _rule(), _explicit(architecture_mismatch_weight=0)):
        value = corpus.score(0, ["probe"], ranking_policy=policy, query_scope=scope)
        assert value == corpus.score(0, ["probe"], ranking_policy=policy)


def test_explicit_penalties_are_soft_and_stable_under_corpus_reordering():
    from itertools import permutations

    docs = [_doc("vllm", backend="cuda", applicability='{"architectures":["sm90"]}'),
            _doc("vllm-text", backend="cuda", applicability='{"architectures":["sm80"]}'),
            _doc("sglang-diffusion", backend="cuda", applicability='{"architectures":["sm80"]}'),
            _doc("common")]
    rule = _explicit(repo_mismatch_weight=1, scenario_mismatch_weight=1)
    query = "probe H100 cuda vllm llm"
    for ordering in permutations(docs):
        corpus = Corpus(list(ordering))
        control = {i: s for s, _, i, _ in rank(query, corpus)[2]}
        rows = rank(query, corpus, rule)[2]
        assert len(control) == len(rows) == len(docs)
        assert [(ordering[i].identity, s / control[i]) for s, _, i, _ in rows] == [
            ("common", 1), ("vllm", 1), ("vllm-text", 0.5), ("sglang-diffusion", 0.125),
        ]


def test_device_evidence_charged_once_and_covered_by_corpus_digest():
    rule = _explicit(backend_mismatch_weight=0.25, architecture_mismatch_weight=0.5)
    doc = _doc("a", backend="cuda", applicability='{"architectures":["sm80"]}')
    corpus = Corpus([doc])
    assert rank("H100 probe", corpus, rule)[2][0][0] == pytest.approx(5 / 1.5)
    assert rank("Ascend H100 probe", corpus, rule)[2][0][0] == pytest.approx(5 / 1.25)
    args = dict(query="H100 probe", limit=5, ranking_policy=rule.receipt())
    binding = replay_binding(corpus=corpus, **args)
    doc.fields["applicability"] = '{"architectures":["sm90"]}'
    assert replay_binding(corpus=Corpus([doc]), **args)["corpus_sha256"] != binding["corpus_sha256"]


@pytest.mark.parametrize("field", ["neutral_normalization_weight", "architecture_mismatch_weight"])
def test_scope_controls_are_a_complete_bounded_extension_of_v2(field):
    rule = _explicit()
    assert RankingPolicy.from_configuration(rule.receipt()) == rule
    partial = rule.configuration()
    del partial["weights"][field]
    with pytest.raises(ValueError):
        RankingPolicy.from_configuration(partial)
    with pytest.raises(ValueError):
        _rule(**{field: 0.5})
    for bad in (True, -1, 1.1, math.nan, math.inf):
        with pytest.raises(ValueError):
            _explicit(**{field: bad})
    with pytest.raises(ValueError):
        RankingSpace({field: (0, 2, 0.5)}, base=rule)
    for left, right in ((_rule(), rule), (rule, _rule())):
        with pytest.raises(ValueError, match="fields"):
            RankingSpace({"title": (0, 6, 1)}, base=left).check(right)
    space = RankingSpace({field: (0, 1, 0.25)}, base=rule)
    assert space.apply("trial", {field: 0.5}).weights[field] == 0.5
