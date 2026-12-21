"""Literal matching is limited to the body fields of the scoped corpus."""

import shutil
import subprocess

import pytest

from inferrsi.knowledge.atomic import _ripgrep
from inferrsi.knowledge.atomic.knowledge_find import Corpus, Document, pinned_find_source
from inferrsi.knowledge.atomic.ranking_policy import DEFAULT_RANKING_POLICY


def document(body, *, decision=False, identity="skill"):
    return Document(identity, "skill", "current", None, "needle", "needle",
                    {"body": body, "title": "needle"}, requires_decision=decision)


@pytest.mark.skipif(not shutil.which("rg"), reason="requires ripgrep")
def test_matches_body_literally_once_per_document(monkeypatch):
    monkeypatch.setenv("RIPGREP_CONFIG_PATH", "missing-ripgrep-config")
    docs = [document("nothing"), document("prefix\n--A.[b]\n--a.[b]"),
            document("--axb"), document("--a.[b]", decision=True), document("汉字 --a.[b]")]
    assert _ripgrep.matching_positions("--a.[b]", docs, lambda: 2) == [(1, 7), (4, 7)]
    assert _ripgrep.matching_positions("汉字", docs, lambda: 2) == [(4, 0)]
    assert _ripgrep.matching_positions("needle", docs, lambda: 2) == []


@pytest.mark.skipif(not shutil.which("rg"), reason="requires ripgrep")
def test_ripgrep_limit_applies_per_literal_in_corpus_order():
    docs = [document("cache entry", identity=f"doc-{i}") for i in range(20)]
    docs.append(document("cache staging_completion", identity="target"))
    corpus = Corpus(docs)

    def search(literal):
        source = pinned_find_source(
            literal, corpus, limit=20, ranking_policy=DEFAULT_RANKING_POLICY, explain=False,
        )
        return source.ripgrep(lambda: 2)

    broad = search("cache")
    assert broad["matched"] == 21 and broad["truncated"]
    assert [hit["id"] for hit in broad["items"]] == [doc.identity for doc in docs[:20]]

    exact_fit = search("entry")
    assert exact_fit["matched"] == 20 and not exact_fit["truncated"]
    assert exact_fit["items"] == broad["items"]

    specific = search("staging_completion")
    assert specific["matched"] == 1 and not specific["truncated"]
    assert [hit["id"] for hit in specific["items"]] == ["target"]


@pytest.mark.skipif(not shutil.which("rg"), reason="requires ripgrep")
def test_first_match_maps_to_a_utf8_aligned_read_without_disclosing_text():
    prefix = "private line\r\n" + "测" * 400
    body = prefix + "Kv.[key] 调用" + "🚀" * 300 + "\nother line KV.[key]"
    corpus = Corpus([document(body), document(body, decision=True)])
    source = pinned_find_source(
        "kv.[key]", corpus, limit=2, ranking_policy=DEFAULT_RANKING_POLICY, explain=False,
        render=lambda doc, *_: {"material_read_args": ["read", "pinned"]},
    )
    result = source.ripgrep(lambda: 2)
    assert result["matched"] == 1
    # A renderer with no pinned material cannot authorize a byte window.
    assert result["items"] == [{"material_read_args": ["read", "pinned"]}]
    positions = _ripgrep.matching_positions("kv.[key]", corpus.documents, lambda: 2)
    assert positions == [(0, len(prefix.encode()))]
    offset = positions[0][1]
    start = _ripgrep.match_read_start(body, body.encode(), offset)
    assert 0 < offset - start <= 256
    assert body.encode()[start:offset].decode() == "测" * 85
    assert _ripgrep.match_read_start(body, body.replace("\r", "").encode(), offset) is None


def test_scoped_input_truncation_and_projection(monkeypatch):
    def run(argv, *, input, timeout, **kwargs):
        assert argv[-3:] == ["-e", "-g", "-"]
        assert "--no-config" in argv and "--fixed-strings" in argv and "--column" in argv
        assert input == b"line\n-g\0-g again\0"
        assert timeout == 0.25
        return subprocess.CompletedProcess(argv, 0, stdout=b"1:6:omitted\x002:1:omitted\x00")

    monkeypatch.setattr(subprocess, "run", run)
    corpus = Corpus([document("line\n-g"), document("private", decision=True),
                     document(""), document("-g again")])
    source = pinned_find_source(
        "-g", corpus, limit=1, ranking_policy=DEFAULT_RANKING_POLICY, explain=False,
        render=lambda doc, *_: {"id": "pinned", "score": 0},
    )
    result = source.ripgrep(lambda: 0.25)
    assert result["matched"] == 2 and result["truncated"]
    assert result["items"] == [{"id": "pinned"}]


@pytest.mark.parametrize("literal", ["", "  ", "a\nb", "a\rb", "a\0b"])
def test_rejects_multiple_patterns(literal):
    with pytest.raises(ValueError, match="single-line"):
        _ripgrep.matching_positions(literal, [], lambda: 10)


def test_invalid_body_or_expired_deadline_skips_search(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("should not run"))
    with pytest.raises(ValueError, match="NUL"):
        _ripgrep.matching_positions("x", [document("x\0y")], lambda: 5)
    with pytest.raises(ValueError, match="No time"):
        _ripgrep.matching_positions("x", [document("x")], lambda: 0)
    monkeypatch.setattr(_ripgrep, "_MAX_INPUT_BYTES", 3)
    with pytest.raises(ValueError, match="input budget"):
        _ripgrep.matching_positions("x", [document("中")], lambda: 10)


@pytest.mark.parametrize("outcome", [FileNotFoundError(), subprocess.TimeoutExpired("rg", 1),
                                     (2, b"1:partial\0"), (0, b"2:x\0"), (0, b"1:1:x\x001:1:x\0"),
                                     (0, b"1:2:x\0"), (0, b"1:0:x\0"), (0, b"1:x\0"),
                                     (0, b"1:truncated"), (1, b"1:x\0")])
def test_errors_never_become_matches_or_misses(monkeypatch, outcome):
    def run(argv, **kwargs):
        if isinstance(outcome, Exception):
            raise outcome
        return subprocess.CompletedProcess(argv, *outcome)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(ValueError, match="ripgrep"):
        _ripgrep.matching_positions("x", [document("x")], lambda: 10)


@pytest.mark.parametrize("marker", [
    {"search_mode": "ripgrep"}, {"relevance_method": "ripgrep-literal-v1"},
])
def test_unranked_search_cannot_be_replayed_as_lexical(marker):
    from inferrsi.knowledge.atomic.ranking_replay import replay_find, verify_replay

    with pytest.raises(ValueError, match="unranked ripgrep"):
        replay_find(marker, Corpus([]))
    with pytest.raises(ValueError, match="unranked ripgrep"):
        verify_replay({}, {"request": marker}, Corpus([]))


@pytest.mark.skipif(not shutil.which("rg"), reason="requires ripgrep")
@pytest.mark.parametrize("failure", ["offset", "material"])
def test_unmappable_match_offset_keeps_the_hit(tmp_path, monkeypatch, failure):
    from inferrsi.knowledge.atomic import knowledge_find
    from inferrsi.knowledge.knowledge_find import load_corpus

    owner = tmp_path / "pilot"
    owner.mkdir()
    (owner / "SKILL.md").write_text(
        "---\nname: pilot\ndescription: Pilot.\n---\n" + "filler line\n" * 40 + "needle here\n"
    )
    corpus = load_corpus(tmp_path, kinds=("skill",))

    def search():
        source = pinned_find_source(
            "needle", corpus, limit=1, ranking_policy=DEFAULT_RANKING_POLICY, explain=False,
        )
        return source.ripgrep(lambda: 2)

    baseline, = search()["items"]
    assert "match_read_start" in baseline

    def broken(*args):
        raise (ValueError("Invalid ripgrep match offset") if failure == "offset"
               else KeyError("body"))

    monkeypatch.setattr(_ripgrep if failure == "offset" else knowledge_find,
                        "match_read_start" if failure == "offset" else "skill_procedure", broken)
    result = search()
    assert result["matched"] == 1
    hit, = result["items"]
    assert "match_read_start" not in hit
    assert hit == {key: value for key, value in baseline.items() if key != "match_read_start"}
