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
    assert _ripgrep.matching_positions("--a.[b]", docs, lambda: 2) == [1, 4]
    assert _ripgrep.matching_positions("汉字", docs, lambda: 2) == [4]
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


def test_scoped_input_truncation_and_projection(monkeypatch):
    def run(argv, *, input, timeout, **kwargs):
        assert argv[-3:] == ["-e", "-g", "-"]
        assert "--no-config" in argv and "--fixed-strings" in argv
        assert input == b"line\n-g\0-g again\0"
        assert timeout == 0.25
        return subprocess.CompletedProcess(argv, 0, stdout=b"1:omitted\x002:omitted\x00")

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
                                     (2, b"1:partial\0"), (0, b"2:x\0"), (0, b"1:x\x001:x\0"),
                                     (0, b"1:truncated"), (1, b"1:x\0")])
def test_errors_never_become_matches_or_misses(monkeypatch, outcome):
    def run(argv, **kwargs):
        if isinstance(outcome, Exception):
            raise outcome
        return subprocess.CompletedProcess(argv, *outcome)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(ValueError, match="ripgrep"):
        _ripgrep.matching_positions("x", [document("x")], lambda: 10)
