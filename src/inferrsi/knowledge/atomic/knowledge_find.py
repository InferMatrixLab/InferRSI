"""One ranked lookup across packaged skills, records and checkout cases.

This is the discovery half of the knowledge interface. It answers "what is
already known about this problem" and returns corpus-relative paths, so the
caller can read, grep around, or stop. Follow the returned ``read_args`` for the pinned
revision. For a file, use ``knowledge read`` with ``--resource``.

Catalog search, model research and Collect reuse these documents and ranking
over the corpus eligible for their operation.

* Standalone Find ranks cases beside skills, including rejected directions
  and the conditions behind them.
* Each distinct matching term contributes to the score. One match is enough
  to be eligible, and ``limit`` caps the ranked results.
* Scoring reads the entries directly. Bundle closures may contain unrelated
  files. The reader checks material only for results offered to the caller.

Ranking is lexical, with query-side aliases. The caller assesses applicability.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from importlib.resources import files
from io import BytesIO
from pathlib import Path, PurePosixPath
from statistics import median
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from .channels import ChannelRegistry
    from .decision_view import DecisionView
    from .knowledge_operations import Bundle
    from .knowledge_store import KnowledgeStore
    from .searchspace_index import SearchspaceCoordinate, SearchspaceEntry, SearchspaceIndex

from ._skill_selection import (
    INLINE_PAGE_BYTES,
    TASK_STOP_WORDS,
    indexed_skill,
    named_backends,
    skill_procedure,
    text_page,
)
from .ranking_policy import DEFAULT_RANKING_POLICY, RankingPolicy
from .read_contract import MissingSkillsExtra
from .source_catalog import BACKENDS, _is_installed_library, _package_files, packaged_skill_id

# Ties break towards stronger evidence rather than alphabetical identity.
STATE_RANK = {
    "validated": 3,
    "author_reported": 2,
    "historical_observation": 2,
    "candidate": 1,
    "imported": 1,
    "unspecified": 0,
}

FINDING_OUTCOMES = (
    "rejected", "no_gain", "inconclusive", "adopted",
    "tradeoff", "caveat", "failure_signal",
)

# How far an observation is being claimed to reach. The distinction a reader
# most needs is whether a result is bound to the cohort it was seen on, and
# that cannot be read off the outcome: a rejection can be local or general.
# Absent means not assessed, which is not the same as `general`.
FINDING_SCOPES = ("local", "regime_bound", "general")

_CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
_CJK_RUN = re.compile(_CJK.pattern + "+")
_WORD = re.compile(r"[a-z0-9]+")
_QUERY_STOP_WORDS = TASK_STOP_WORDS | {
    "how", "what", "why", "which", "where", "who", "can", "could", "should", "would",
    "i", "you", "we", "do", "does", "did", "is", "are", "was", "were",
}
_BACKEND_NAME_ALIASES = {"昇腾": "ascend"}
_MAX_SNIPPET = 400
_MAX_LIMITATION_BYTES = 400
_MAX_SHOWN_LIMITATIONS = 3
# A case can record a dozen directions; listing all of them buries the one the
# caller asked about. The rest stay available through the cited file.
_MAX_SHOWN_FINDINGS = 3


def tokens(text: str) -> list[str]:
    """Split on separators as well as whitespace; cut CJK into overlapping bigrams.

    Underscores, hyphens and dots separate rather than bind. Tags in this corpus
    are written four ways for the same concept -- ``kv_cache``, ``kv-cache``,
    ``KV cache``, ``CUDA-Graph`` -- and treating a separator as a word character
    makes each spelling its own unsplittable token, so a query phrased in plain
    words never reaches the punctuated ones. Splitting normalises all four to the
    same terms. A compound still ranks above its parts because every part has to
    match for the whole to score.

    There is no CJK segmenter here, so a run is cut every two characters. Two
    characters carry a term -- 质量, 调度, 状态 -- while single characters mostly
    carry grammar; this corpus holds so few CJK characters that idf treats every
    one as rare, and a particle such as 和 would otherwise outscore the subject
    of the query. Punctuation isolates such particles into runs of their own
    ("任务、工具和输入"), so a one-character run is kept only when the whole
    query is that character: a lone term the caller typed deliberately still
    reaches the corpus, while a stranded conjunction does not score.
    """
    folded = text.casefold()
    found = _WORD.findall(folded)
    runs = _CJK_RUN.findall(folded)
    for run in runs:
        if len(run) == 1:
            if len(runs) == 1 and not found:
                found.append(run)
            continue
        found.extend(run[index:index + 2] for index in range(len(run) - 1))
    return found


def _term_counts(text: str) -> Counter[str]:
    folded = text.casefold()
    counts = Counter(_WORD.findall(folded))
    for run in _CJK_RUN.findall(folded):
        # Single characters are indexed for callers who deliberately query one.
        counts.update(run)
        counts.update(run[index:index + 2] for index in range(len(run) - 1))
    return counts


def _flatten(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


@dataclass(frozen=True)
class Finding:
    direction: str
    outcome: str
    reason: str
    revisit_when: str = ""
    keywords: tuple[str, ...] = ()
    scope: str = ""
    bounds: str = ""

    def search_text(self) -> str:
        return " ".join((
            *self.keywords, self.direction, self.reason, self.bounds, self.revisit_when,
        ))

    def view(self, *, inherited_bounds: str = "") -> dict:
        """Carry the cohort alongside the result, not only on the parent entry.

        A reader who reaches one finding through search sees it on its own. If
        the bounds stay at entry level, the most consequential qualifier -- the
        hardware and configuration this was observed on -- is exactly what gets
        dropped in transit.
        """
        record = {"direction": self.direction, "outcome": self.outcome, "reason": self.reason}
        if self.scope:
            record["scope"] = self.scope
        bounds = self.bounds or inherited_bounds
        if bounds:
            record["bounds"] = bounds
            # An inherited bound describes the whole entry; saying so keeps a
            # reader from reading it as measured for this direction alone.
            record["bounds_source"] = "finding" if self.bounds else "entry"
        if self.revisit_when:
            record["revisit_when"] = self.revisit_when
        return record


@dataclass
class Document:
    """One retrievable unit with the fields scoring and display both read."""

    identity: str
    kind: str          # case | skill | record
    state: str
    path: str | None   # corpus-relative when an entry has a file
    title: str
    summary: str
    fields: dict[str, str]
    applicability: Any = None
    limitations: tuple[str | dict[str, Any], ...] = ()
    findings: tuple[Finding, ...] = ()
    owner: str = ""
    qualified: str = ""
    root: Path | None = None
    source_url: str = ""    # where the observation was originally recorded
    source_location: str = ""
    locally_verified: bool | None = None
    backend: str | None = None
    ranked_sources: dict[str, bytes | None] = field(default_factory=dict)
    stored_bundle: Bundle | None = None
    store_args: tuple[str, ...] = ()
    package_record: dict | None = None
    backend_locator: str = "backend"
    requires_decision: bool = False
    decision: DecisionView | None = None
    refresh_decisions: Callable[[list[DecisionView]], list[DecisionView]] | None = field(
        default=None, repr=False,
    )

    def current_decision(self) -> DecisionView:
        if self.decision is None:
            raise ValueError("Record v2 requires a scoped decision view")
        if self.refresh_decisions is None:
            return self.decision
        return self.refresh_decisions([self.decision])[0]

    def _decision_hit(self, score: float, decision: DecisionView) -> dict:
        if not decision.receipt["delivered"]:
            raise ValueError("Record v2 requires a scoped decision view")
        # A caller cannot attach a raw material command to this result.
        return {
            "id": self.identity, "kind": self.kind, "authority": "package",
            "score": round(score, 2), "decision_view": json.loads(decision.body),
            "decision_receipt": deepcopy(decision.receipt),
        }

    def unverified(self) -> bool:
        return self.locally_verified is False or any(
            item.get("locally_verified") is False if isinstance(item, dict)
            else isinstance(item, str) and "locally_verified=false" in item
            for item in self.limitations
        )

    def cohort(self) -> str:
        """The hardware and configuration this entry's observations belong to."""
        declared = self.applicability
        if isinstance(declared, list):
            return " · ".join(str(item) for item in declared)
        if isinstance(declared, dict):
            parts = [declared.get(key) for key in ("hardware", "scope")]
            return " · ".join(str(part) for part in parts if part)
        return str(declared) if declared else ""

    def relevant_finding_indices(self, query_tokens: list[str]) -> list[int]:
        """Rank this entry's findings by query overlap, then by recorded order.

        Scoring the whole entry says it is relevant; it does not say which of a
        dozen recorded directions the caller asked about. Ranking per finding
        keeps the answer first and reports how many were withheld.

        Weighting is computed over this entry's own findings, not the corpus. A
        term shared by every direction in the entry cannot separate them however
        rare it is elsewhere -- every direction in a Qwen case says Qwen -- while
        a term in one direction identifies it even if the corpus sees it often.
        Corpus-level idf gets this backwards at both ends, and collapses
        entirely when the library holds a single entry, where it rates every
        term identically and leaves the recorded order untouched.

        Findings that tie, including every finding when the query matches none,
        keep their recorded order. That order is the author's, and for a case it
        follows the sequence the directions were tried in.
        """
        if not self.findings:
            return []
        terms = [_term_counts(finding.search_text()) for finding in self.findings]
        appearances = Counter(token for counts in terms for token in counts)
        total = len(terms)
        ranked = []
        for position, counts in enumerate(terms):
            overlap = 0.0
            for token in query_tokens:
                hits = counts[token]
                if not hits:
                    continue
                carrying = appearances[token]
                # A term in most of the entry's directions cannot pick one out,
                # and in one-line findings its repetition would otherwise
                # outweigh a single hit on the term actually asked about.
                if total > 1 and carrying * 2 > total:
                    continue
                # Rarer within the entry means more distinguishing.
                overlap += math.log(total / carrying + 1.0) * math.sqrt(hits)
            ranked.append((-overlap, position))
        ranked.sort()
        return [position for _, position in ranked[:_MAX_SHOWN_FINDINGS]]

    def relevant_findings(self, query_tokens: list[str]) -> tuple[list[Finding], int]:
        shown = [self.findings[i] for i in self.relevant_finding_indices(query_tokens)]
        return shown, max(0, len(self.findings) - len(shown))

    def view(
        self, *, score: float, query_tokens: list[str] = (),
        read_args: tuple[str, ...] = (), unreadable: str | None = None,
    ) -> dict:
        if self.requires_decision:
            return self._decision_hit(score, self.current_decision())
        record = {
            "id": self.identity,
            "kind": self.kind,
            "state": self.state,
            "score": round(score, 2),
            "title": self.title,
            "path": self.path,
        }
        if self.qualified:
            record["authority"] = self.qualified.partition(":")[0]
            if read_args:
                argv = [*launcher(), *read_args]
                record["read_args"] = list(read_args)
                record["open_argv"] = argv
                record["ref"] = shell_command(argv)
            elif unreadable is not None:
                record["unreadable"] = unreadable
        if self.source_location:
            record["source_location"] = self.source_location
        if self.source_url:
            record["source"] = self.source_url
        if self.summary:
            record["summary"] = self.summary.strip()[:_MAX_SNIPPET]
        if self.findings:
            shown, withheld = self.relevant_findings(list(query_tokens))
            record["findings"] = [
                finding.view(inherited_bounds=self.cohort()) for finding in shown
            ]
            record["findings_total"] = len(self.findings)
            if withheld:
                record["findings_withheld"] = withheld
        record.update(preview_bounds(self.applicability, self.limitations))
        if self.unverified():
            record["locally_verified"] = False
        return record


def preview_bounds(scope, limitations) -> dict:
    """Summarize a hit's applicability and disclose how many limitations need a full read."""
    bounds = {}
    if isinstance(scope, dict):
        scope = scope.get("scope") or _flatten(scope)
    elif isinstance(scope, list):
        scope = " · ".join(str(item) for item in scope)
    if scope:
        bounds["applicability"] = str(scope).strip()[:_MAX_SNIPPET]
    if limitations:
        shown = []
        for limitation in limitations[:_MAX_SHOWN_LIMITATIONS]:
            preview = [*shown, limitation]
            if len(json.dumps(preview, ensure_ascii=False).encode("utf-8")) > _MAX_LIMITATION_BYTES:
                break
            shown = preview
        bounds["limitations"] = shown
        if len(shown) < len(limitations):
            bounds["limitations_withheld"] = len(limitations) - len(shown)
    return bounds


def launcher() -> list[str]:
    """How to start this CLI from where the caller is.

    The plugin records its own launcher. Package invocations use the current
    Python interpreter, including when the caller started with `python -m inferrsi`.
    """
    declared = os.environ.get("INFERRSI_LAUNCHER")
    if declared:
        try:
            argv = json.loads(declared)
        except ValueError:
            argv = None
        if isinstance(argv, list) and argv and all(isinstance(a, str) for a in argv):
            return argv
    return [sys.executable, "-X", "utf8", "-m", "inferrsi"]


def shell_command(argv: list[str]) -> str:
    """Render argv for a POSIX shell or, on Windows, PowerShell."""
    if os.name == "nt":
        return "& " + " ".join("'" + arg.replace("'", "''") + "'" for arg in argv)
    return shlex.join(argv)


def _source_url(record: dict) -> str:
    """The recorded location of the original observation, if the entry cites one.

    A case carries the report it was extracted from. Handing that back lets a
    reader check the finding against its source instead of taking the summary
    on trust.
    """
    for source in record.get("sources", []) or []:
        if isinstance(source, dict):
            for key in ("url", "evidence_url", "entry_url"):
                value = source.get(key)
                if isinstance(value, str) and value.startswith("https://"):
                    return value
    return ""


def _findings(record: dict, identity: str) -> tuple[Finding, ...]:
    declared = record.get("findings", [])
    if not isinstance(declared, list):
        raise ValueError(f"Case findings must be a list: {identity}")
    result = []
    for item in declared:
        if not isinstance(item, dict):
            raise ValueError(f"Case finding must be a mapping: {identity}")
        for key in ("direction", "outcome", "reason"):
            if not isinstance(item.get(key), str) or not item[key].strip():
                raise ValueError(f"Case finding requires {key}: {identity}")
        if item["outcome"] not in FINDING_OUTCOMES:
            raise ValueError(
                f"Unknown finding outcome {item['outcome']!r} in {identity}; "
                f"expected one of {', '.join(FINDING_OUTCOMES)}"
            )
        keywords = item.get("keywords", [])
        if not isinstance(keywords, list) or any(not isinstance(k, str) for k in keywords):
            raise ValueError(f"Case finding keywords must be a string list: {identity}")
        scope = item.get("scope", "")
        if scope and scope not in FINDING_SCOPES:
            raise ValueError(
                f"Unknown finding scope {scope!r} in {identity}; "
                f"expected one of {', '.join(FINDING_SCOPES)}"
            )
        bounds = item.get("bounds", "")
        if not isinstance(bounds, str):
            raise ValueError(f"Case finding bounds must be a string: {identity}")
        revisit_when = item.get("revisit_when", "")
        if not isinstance(revisit_when, str):
            raise ValueError(f"Case finding revisit_when must be a string: {identity}")
        result.append(Finding(
            direction=item["direction"], outcome=item["outcome"], reason=item["reason"],
            revisit_when=revisit_when, keywords=tuple(keywords),
            scope=scope, bounds=bounds,
        ))
    return tuple(result)


def _case_documents(
    root: Path, directories: dict[str, Path], *, source_location: str, capture_sources: bool,
) -> list[Document]:
    """Cases owned by the registered skills of this root.

    Discovery is delegated to the reader that `read` uses, rather than globbing
    for `cases/*.json` at a guessed depth. Two layouts diverged under the glob:
    a flat root, where each skill sits directly under it, put cases one level
    too shallow to be found at all; and a directory nested at the right depth
    but absent from skill-index.json was found here while `read` refused it,
    so a reported reference could not be opened. The owning reader decides
    which skills are registered, so both commands now agree by construction.
    """
    from .knowledge_operations import KnowledgeReader, case_resource_path

    documents = []
    cases = KnowledgeReader(skill_root=root)._cases(directories)
    for identity, path in sorted(cases.items()):
        declaration = path.read_bytes()
        record = json.loads(declaration.decode("utf-8"))
        try:
            body_path = case_resource_path(root, path, record.get("content"))
        except (ValueError, OSError):
            body_path = None
        body, raw_body = _body_source(body_path) if body_path is not None else ("", None)
        ranked_sources = {"case.json": _source_digest(declaration)} if capture_sources else {}
        if capture_sources and body_path is not None:
            ranked_sources[record["content"]] = _source_digest(raw_body)
        findings = _findings(record, identity)
        backend = record.get("backend")
        documents.append(Document(
            identity=identity,
            kind="case",
            state=record.get("state", "unspecified"),
            path=body_path.relative_to(root).as_posix() if body_path is not None else None,
            title=identity.removeprefix("case."),
            summary=_flatten(record.get("attribution")),
            owner=path.parent.parent.name,
            qualified=f"checkout:{identity}",
            root=root,
            source_url=_source_url(record),
            source_location=source_location,
            fields={
                "title": identity.removeprefix("case.").replace("-", " "),
                "summary": _flatten(record.get("attribution")),
                "tags": " ".join(record.get("tags", [])),
                "findings": " ".join(finding.search_text() for finding in findings),
                "applicability": _flatten(record.get("applicability")),
                "body": body,
            },
            applicability=record.get("applicability"),
            limitations=tuple(record.get("limitations", [])),
            findings=findings,
            ranked_sources=ranked_sources,
            backend=backend if backend in (*BACKENDS, "common") else None,
        ))
    return documents


def _source_digest(raw: bytes | None) -> bytes | None:
    return hashlib.sha256(raw).digest() if raw is not None else None


def _body_source(path: Path, *, captured: bytes | None = None) -> tuple[str, bytes | None]:
    try:
        raw = path.read_bytes() if captured is None else captured
        return raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n"), raw
    except (OSError, UnicodeError):
        # Metadata can still match; read reports why the material is unavailable.
        return "", None


def _skill_header(body: str) -> tuple[str, str | None]:
    from .skill_catalog import _frontmatter

    try:
        header = _frontmatter(BytesIO(body.encode("utf-8")))
    except ValueError:
        # Keep simple descriptions searchable in base installs. The reader
        # reports missing PyYAML or invalid frontmatter for a returned hit.
        frontmatter = body.split("\n---", 1)[0] if body.startswith("---\n") else ""
        match = re.search(r"^description:[ \t]*(.+)$", frontmatter, re.MULTILINE)
        return (match.group(1).strip().strip("'\"") if match else ""), None
    description = header.get("description")
    return (description.strip() if isinstance(description, str) else ""), header.get("backend")


def _skill_documents(
    root: Path, registrations: dict[str, tuple[Path, str | None]], *, source_location: str,
    searchspace_index: SearchspaceIndex | None = None, capture_sources: bool,
) -> list[Document]:
    """Skills registered by this root, resolved the way `skills` and `read` do.

    Reading skill-index.json directly assumed every root is a generated library.
    A flat checkout registers its skills by having them directly under the root
    and carries no index, so the default search raised on a library whose cases
    `find` could already rank and `read` could already open.
    """
    from .skill_catalog import _sidecar_source, _skill_search_source

    documents = []
    if searchspace_index is None:
        inputs = (
            (name, directory, backend, None)
            for name, (directory, backend) in sorted(registrations.items())
        )
    else:
        inputs = (
            (name, source.directory, source.backend, source)
            for name, source in searchspace_index.ranking_skills()
        )
    for name, directory, backend, source in inputs:
        core = directory / "SKILL.md"
        body, raw_body = _body_source(core, captured=source.body if source is not None else None)
        try:
            body, metadata = _skill_search_source(body)
        except ValueError:
            # Malformed structured data is neither evidence nor instruction text.
            continue
        embedded = metadata is not None
        has_sidecar = (
            (directory / "metadata.json").exists() if source is None else source.sidecar_present
        )
        if embedded and has_sidecar:
            continue
        raw_sidecar = None
        try:
            if metadata is None:
                if source is None:
                    metadata, raw_sidecar = _sidecar_source(directory)
                else:
                    raw_sidecar = source.sidecar
                    metadata = json.loads(raw_sidecar) if raw_sidecar is not None else None
                metadata = metadata or {}
        except (ValueError, OSError):
            metadata = {}
        # Task entrypoints remain addressable through the registry. Counting
        # an orientation page as evidence also changes IDF for every owner.
        if metadata.get("discovery_role") == "task-entry":
            continue
        description, header_backend = _skill_header(body)
        backend_locator = f"skill-index.json#skills.{name}.backend"
        if backend is None:
            declared = metadata.get("backend", header_backend)
            backend = declared if declared in (*BACKENDS, "common") else None
            if "backend" not in metadata:
                backend_locator = "SKILL.md#backend"
            elif embedded:
                backend_locator = "SKILL.md#metadata.inferrsi.backend"
            else:
                backend_locator = "metadata.json#backend"
        applicability = metadata.get("applicability", {})
        scope = applicability.get("scope") if isinstance(applicability, dict) else applicability
        documents.append(Document(
            identity=name,
            kind="skill",
            state=metadata.get("status", "unspecified"),
            path=core.relative_to(root).as_posix(),
            title=name,
            summary=description or _flatten(scope),
            owner=metadata.get("backend", ""),
            qualified=f"checkout:{name}",
            root=root,
            source_url=_source_url(metadata),
            source_location=source_location,
            backend=backend,
            backend_locator=backend_locator,
            fields={
                "title": name.replace("-", " "),
                "summary": description,
                "tags": " ".join(metadata.get("tags", [])),
                "findings": "",
                "applicability": _flatten(applicability),
                "body": body,
            },
            applicability=applicability,
            limitations=tuple(metadata.get("limitations", [])),
            ranked_sources=({"SKILL.md": _source_digest(raw_body),
                             "metadata.json": _source_digest(raw_sidecar)} if capture_sources
                            else {}),
        ))
    return documents


def _record_search_fields(record: dict) -> dict[str, str]:
    """Index topics and item text. Keep the audit trail out of term counts and IDF."""
    title = record.get("title", "")
    if record.get("schema_version") == 2:
        claims = record.get("claims", ())
        actions = record.get("recommendations", ())
        body = " ".join((
            *(record[field] for field in ("repo", "backend", "component", "scenario")),
            *(item["description"] for item in claims),
            *(item["text"] for item in actions),
        ))
        applicability = " ".join(
            _flatten(value)
            for item in (record, *claims, *actions) for value in item["when"].values()
        )
    else:
        # Preserve the legacy corpus until the reviewed corpus replaces it.
        title = f"{title} {record['id'].replace('.', ' ')}"
        applicability = _flatten(record.get("applicability"))
        body = _flatten({
            key: value for key, value in record.items()
            if key not in (
                "id", "title", "summary", "tags", "applicability",
                "sources", "source_files", "skill_documents",
            )
        })
    return {
        "title": title,
        "summary": record.get("summary", ""),
        "tags": " ".join(record.get("tags", [])),
        "findings": "",
        "applicability": applicability,
        "body": body,
    }


def _record_documents(records: Iterable[dict], *, capture_sources: bool) -> list[Document]:
    """Imported engine records. Skill projections are skipped: the checkout
    documents above already cover them, and counting both double-ranks one
    owner under two identities."""
    from .knowledge_operations import _json

    documents = []
    for record in records:
        if record.get("index_type") == "packaged-skill":
            continue
        identity = record["id"]
        scoped = record.get("schema_version") == 2
        documents.append(Document(
            identity=identity,
            kind="record",
            state=record.get("status", "unspecified"),
            path=None,
            title=identity if scoped else record.get("title", identity),
            summary="" if scoped else record.get("summary", ""),
            owner=record.get("repo", ""),
            qualified=f"package:{identity}",
            source_url="" if scoped else _source_url(record),
            source_location="installed",
            locally_verified=None if scoped else record["verification"]["locally_verified"],
            backend=record["backend"],
            fields=_record_search_fields(record),
            requires_decision=scoped,
            applicability=None if scoped else record.get("applicability"),
            limitations=() if scoped else tuple(record.get("limitations", [])),
            ranked_sources=({"record.json": _source_digest(_json(record))}
                            if capture_sources else {}),
        ))
    return documents


class _Scope(NamedTuple):
    repo: str | None = None
    modality: str | None = None
    regime: str | None = None


def _single(values: set[str]) -> str | None:
    return next(iter(values)) if len(values) == 1 else None


# Consume compound names as a unit so TensorRT-LLM does not imply a workload.
_SCOPE_TOKEN = re.compile(
    r"(?:(?:vllm|sglang)[- _]omni|tensorrt[- _]llm|comfy[- _]?ui|"
    r"(?:llama|sd|stable[- _]diffusion)[._-]cpp)(?![a-z0-9])|[a-z0-9]+"
)
_ENGINES = {
    "vllm", "sglang", "vllmomni", "sglangomni", "tensorrtllm", "lmdeploy",
    "diffusers", "comfyui", "llamacpp", "sdcpp",
}


def _scope(text: str) -> _Scope:
    """Conservative v2 cues. Never use alias expansion, bodies or ambient session state."""
    terms = set(_SCOPE_TOKEN.findall(text.casefold()))
    engines = {re.sub("[._ -]", "", term) for term in terms}
    if "stablediffusioncpp" in engines:
        engines.add("sdcpp")
    repo = _single(engines & _ENGINES)
    modality = _single(terms & {"llm", "diffusion", "audio", "vlm"})
    regimes = terms & {"training", "inference"}
    if "serving" in terms:
        regimes.add("inference")
    return _Scope(repo, modality, _single(regimes))


def _mismatch(left: str | None, right: str | None) -> bool:
    return left is not None and right is not None and left != right


def _v2_weight(
    query: _Scope, document: _Scope, backend_mismatch: bool, weights: Mapping[str, float],
) -> float:
    # A conflict is soft, never a filter. Charge a scenario conflict at most once.
    penalty = 1.0
    if backend_mismatch:
        penalty *= 1 + weights["backend_mismatch_weight"]
    if _mismatch(query.repo, document.repo):
        penalty *= 1 + weights["repo_mismatch_weight"]
    if (_mismatch(query.modality, document.modality)
            or _mismatch(query.regime, document.regime)):
        penalty *= 1 + weights["scenario_mismatch_weight"]
    return 1 / penalty


class Corpus:
    """Documents plus their inverse document frequencies, read once."""

    def __init__(
        self, documents: list[Document], *, _searchspace_index: SearchspaceIndex | None = None,
        sources: tuple[str, ...] = (), include_package: bool = True,
    ):
        self.documents = documents
        self.sources = sources
        self.include_package = include_package
        self._searchspace_index = _searchspace_index
        total = len(documents)
        appearances = Counter()
        self._counts = [
            {name: _term_counts(text) for name, text in document.fields.items()}
            for document in documents
        ]
        self._body_normalizers = self._normalizers("body")
        for fields in self._counts:
            appearances.update({token for counts in fields.values() for token in counts})
        self._idf = {
            token: math.log((total + 1) / (count + 1)) + 1.0
            for token, count in appearances.items()
        }
        self._unseen = math.log(total + 1) + 1.0

    def _normalizers(self, name: str) -> list[float]:
        lengths = [fields[name].total() if name in fields else 0 for fields in self._counts]
        nonempty = [length for length in lengths if length]
        typical = median(nonempty) if nonempty else 1
        return [math.sqrt(max(1, length / typical)) for length in lengths]

    @cached_property
    def _applicability_normalizers(self) -> list[float]:
        return self._normalizers("applicability")

    @cached_property
    def _scopes(self) -> list[_Scope]:
        # Only the ranked identity declares a topic. Tags and prose can describe
        # transferable techniques, related engines or even negative examples.
        return [
            _scope((doc.qualified or doc.identity).split(":", 1)[-1])
            for doc in self.documents
        ]

    def idf(self, token: str) -> float:
        return self._idf.get(token, self._unseen)

    def score(
        self, index: int, query_tokens: list[str], *, query_backend: str | None = None,
        query_scope: _Scope = _Scope(), ranking_policy: RankingPolicy = DEFAULT_RANKING_POLICY,
    ) -> tuple[float, dict]:
        """Sum of idf x field weight x sqrt(occurrences).

        The square root damps repetition. Bodies longer than the corpus median
        get a lower weight so broad manuals compete with much shorter cases
        through their specific matches. V1 halves the score for conflicting
        named backends. V2 normalizes applicability separately and uses
        explicit, bounded penalties for conflicting scope cues.
        """
        total = 0.0
        detail: dict[str, float] = {}
        weights = ranking_policy.weights
        body_weight = weights["body"] / self._body_normalizers[index]
        conflict = _backend_mismatch(self.documents[index].backend, query_backend)
        applicability_weight = weights["applicability"]
        if ranking_policy.version == 2:
            scope_weight = _v2_weight(query_scope, self._scopes[index], conflict, weights)
            applicability_weight /= self._applicability_normalizers[index]
        else:
            scope_weight = 0.5 if conflict else 1.0
        for token in query_tokens:
            weight = self.idf(token) * scope_weight
            for name, counts in self._counts[index].items():
                hits = counts[token]
                if hits:
                    if name == "body":
                        field_weight = body_weight
                    elif name == "applicability":
                        field_weight = applicability_weight
                    else:
                        field_weight = weights[name]
                    gain = weight * field_weight * math.sqrt(hits)
                    total += gain
                    detail[token] = round(detail.get(token, 0.0) + gain, 2)
        if not math.isfinite(total) or not all(map(math.isfinite, detail.values())):
            raise ValueError(f"Ranking score overflow for policy {ranking_policy.policy_id!r}")
        return total, detail


def installed_skill_root() -> Path:
    """Resolve the library from the current installation."""
    return Path(files("inferrsi").joinpath("knowledge", "data", "skill_library")).resolve()


def installed_skill_projection(
    document: Document, records: Mapping[str, dict] | Callable[[str], dict | None],
) -> dict | None:
    """Find the generated record for this registered installed Skill identity."""
    if (
        document.kind != "skill" or document.source_location != "installed"
        or document.backend is None
        or not _is_installed_library(document.root, installed_skill_root())
    ):
        return None
    lookup = records.get if isinstance(records, Mapping) else records
    record = lookup(packaged_skill_id(document.identity, document.backend))
    if record is None or record.get("index_type") != "packaged-skill":
        return None
    return record


def load_documents(
    skill_root: Path | None = None,
    *,
    kinds: tuple[str, ...] = ("case", "skill", "record"),
    records: Iterable[dict] | None = None,
    capture_sources: bool = True,
    _searchspace_index: SearchspaceIndex | None = None,
) -> list[Document]:
    documents: list[Document] = []
    if "case" in kinds or "skill" in kinds:
        from .skill_catalog import skill_registrations

        installed = installed_skill_root()
        root = installed if skill_root is None else Path(skill_root).resolve()
        is_installed = _is_installed_library(root, installed)
        library = _package_files(installed) if is_installed else root
        if not library.is_dir():
            raise ValueError(f"Skill root is not a directory: {root}")
        source_location = "installed" if is_installed else "checkout"
        # Cases and skills share the same validated registrations. A skill-only
        # SearchSpace query already has its sources pinned by the index.
        registrations = {}
        if "case" in kinds or _searchspace_index is None:
            try:
                registrations = skill_registrations(library)
            except (OSError, ValueError) as exc:
                if source_location != "installed":
                    raise
                raise ValueError(
                    f"{exc}. A Git source archive can omit required skill files. "
                    "Use a full checkout or install an official release wheel "
                    "with a knowledge snapshot."
                ) from exc
        if "case" in kinds:
            directories = {name: directory for name, (directory, _) in registrations.items()}
            documents.extend(_case_documents(
                library, directories, source_location=source_location,
                capture_sources=capture_sources,
            ))
        if "skill" in kinds:
            documents.extend(_skill_documents(
                root if _searchspace_index is not None else library, registrations,
                source_location=source_location,
                searchspace_index=_searchspace_index, capture_sources=capture_sources,
            ))
        # The physical path must not change the source identity used by projection and Read.
        if library != root:
            for document in documents:
                document.root = root
    if "record" in kinds:
        from .source_catalog import knowledge_records

        if records is None:
            records = knowledge_records(include_skill_views=False)
        documents.extend(_record_documents(records, capture_sources=capture_sources))
    identities = [document.qualified for document in documents]
    if len(set(identities)) != len(identities):
        duplicate = next(i for i, c in Counter(identities).items() if c > 1)
        raise ValueError(f"Duplicate identity in corpus: {duplicate}")
    return documents


def load_corpus(
    skill_root: Path | None = None, *, kinds: tuple[str, ...] = ("case", "skill", "record"),
    searchspace_index: SearchspaceIndex | None = None,
    backend: str | None = None, repo: str | None = None, tier: str | None = None,
    scenario: str | None = None, store: KnowledgeStore | None = None,
    revisions: Mapping[str, str] | None = None,
    unavailable_store_revisions: list[str] | None = None,
    include_package: bool = True,
    reviewed: Iterable[Document] = (), replaced: frozenset[str] = frozenset(),
) -> Corpus:
    """Apply the caller's source and workload scope before computing ranking weights."""
    from .knowledge_operations import UnavailableRevision, _store_document
    from .source_catalog import SCENARIO_ALIASES, knowledge_records

    if backend is not None and backend not in BACKENDS:
        raise ValueError(f"Unknown knowledge backend {backend!r}. "
                         f"Choose one of {', '.join(BACKENDS)}.")
    if searchspace_index is not None:
        if skill_root is not None and Path(skill_root).resolve() != searchspace_index.skill_root:
            raise ValueError("SearchSpace coordinate and Find corpus require the same Skill root")
        skill_root = searchspace_index.skill_root
    catalog_scope = any(value is not None for value in (repo, tier, scenario))
    if catalog_scope and not include_package:
        raise ValueError("Package catalog filters require the installed legacy catalog")
    custom = skill_root is not None and not _is_installed_library(
        Path(skill_root).resolve(), installed_skill_root()
    )
    supplement = (
        include_package and custom and not catalog_scope and searchspace_index is None
        and "skill" in kinds and "record" in kinds
    )
    if catalog_scope and (custom or store is not None):
        raise ValueError("Package catalog filters (--repo-type, --tier, --scenario) cannot "
                         "select a custom --skill-root or --store")
    records = ({r["id"]: r for r in knowledge_records()}
               if include_package and (catalog_scope or supplement or store) else {})
    local_kinds = kinds if include_package else (
        tuple(kind for kind in kinds if kind != "record") if skill_root is not None else ()
    )
    documents = load_documents(
        None if catalog_scope else skill_root,
        kinds=local_kinds, _searchspace_index=searchspace_index,
        records=records.values() if records else None,
    )
    sources = ["package"] if "record" in local_kinds else []
    if "case" in local_kinds or "skill" in local_kinds:
        sources.append("checkout")
    if supplement:
        # A custom owner wins over its installed mirror. The package still supplies
        # registered Skills missing from a mixed library-and-record search.
        custom_ids = {doc.identity for doc in documents if doc.kind == "skill"}
        for doc in load_documents(kinds=("skill",)):
            if doc.identity in custom_ids:
                continue
            doc.package_record = installed_skill_projection(doc, records)
            if doc.package_record is not None:
                documents.append(doc)
    if catalog_scope or (include_package and store and skill_root is None):
        sources = ["package"]
        scenario = SCENARIO_ALIASES.get(scenario, scenario)
        eligible = []
        for document in documents:
            record = (records.get(document.identity) if document.kind == "record"
                      else installed_skill_projection(document, records))
            if record is None or (repo and record["repo"] != repo):
                continue
            if tier and record.get("tier", "contribution") != tier:
                continue
            declared = record["scenario"]
            if scenario and not (
                declared == scenario
                or declared.endswith(".*") and scenario.startswith(declared[:-1])
                or record.get("index_type") == "packaged-skill" and declared == "skills.discovery"
            ):
                continue
            if document.kind == "skill":
                document.package_record = record
            eligible.append(document)
        documents = eligible
    pins = dict(revisions or {})
    if store is not None and not catalog_scope:
        sources.append("store")
        source_args = ("--skill-root", str(skill_root.resolve())) if skill_root else ()
        for identity in sorted(store.identities()):
            ref = f"store:{identity}"
            revision = pins.pop(ref, None)
            try:
                bundle = store.read(identity, revision=revision)
            except UnavailableRevision:
                if unavailable_store_revisions is None or revision is None:
                    raise
                unavailable_store_revisions.append(ref)
                continue
            document = _store_document(ref, bundle)
            if document.kind in kinds:
                document.stored_bundle = bundle
                document.store_args = (*source_args, "--store", str(store.workspace))
                document.source_location = "store"
                documents.append(document)
    if pins:
        raise ValueError("--revision on find requires a selected store:ID from --store")
    if include_package and "record" in kinds and replaced:
        documents = [doc for doc in documents if doc.qualified not in replaced]
        documents.extend(reviewed)
    if backend:
        documents = [doc for doc in documents if doc.backend in (backend, "common")]
    return Corpus(documents, _searchspace_index=searchspace_index, sources=tuple(sources),
                  include_package=include_package)


@lru_cache(maxsize=1)
def _aliases() -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Query-side term map, longest key first so 前缀缓存 wins over 缓存.

    Two blocks, same rule. `aliases` routes a Chinese term to the English the
    corpus uses; `synonyms` covers English the corpus and its readers spell
    differently -- a caller asking about "startup" should reach a finding that
    says "initialization". Both expand one way, at query time only.
    """
    path = _package_files(files("inferrsi.knowledge")).joinpath(
        "data", "ranking", "query_aliases.json"
    )
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("schema_version") != 1:
        raise ValueError("Query alias map requires schema_version 1")
    entries = []
    for block in ("aliases", "synonyms"):
        declared = record.get(block, {})
        if not isinstance(declared, dict):
            raise ValueError(f"Query alias map requires a {block} mapping")
        for term, expansions in declared.items():
            if not isinstance(expansions, list) or any(
                not isinstance(value, str) or not value.strip() for value in expansions
            ):
                raise ValueError(f"Query alias expansions must be nonempty strings: {term}")
            entries.append((term.casefold(), tuple(expansions)))
    if len({term for term, _ in entries}) != len(entries):
        raise ValueError("A term appears in both alias blocks")
    return tuple(sorted(entries, key=lambda entry: -len(entry[0])))


def expand(query: str) -> tuple[list[str], dict[str, tuple[str, ...]]]:
    """Return query tokens plus the corpus terms its aliased terms stand for.

    Expansion is query-side and one-way. Longest match wins and consumes its
    span, so 前缀缓存 does not also expand as 缓存 and score the narrower
    concept twice. A matched term keeps its own tokens as well: dropping them
    would lose a query that mixes a Chinese term with the English identifier
    beside it, which is how these queries are actually written.
    """
    folded = query.casefold()
    found = tokens(query)
    applied: dict[str, tuple[str, ...]] = {}
    for term, expansions in _aliases():
        # A latin term must match as a word: "nvram" is not "vram" and
        # "startups" is not "startup". CJK has no such boundaries, so a
        # substring is the match there.
        if _CJK.match(term):
            pattern = re.escape(term)
        else:
            pattern = rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])"
        match = re.search(pattern, folded)
        if match is None:
            continue
        applied[term] = expansions
        # Blank every occurrence so a shorter alias cannot match inside one.
        folded = re.sub(pattern, lambda hit: " " * len(hit.group()), folded)
        for expansion in expansions:
            found.extend(tokens(expansion))
    return [token for token in dict.fromkeys(found) if token not in _QUERY_STOP_WORDS], applied


def _query_backend(query: str) -> str | None:
    # A topic alias can add backend terms for matching, as 图模式 adds cuda graph.
    explicit_terms = {_BACKEND_NAME_ALIASES.get(term, term) for term in tokens(query)}
    backends = named_backends(explicit_terms)
    return next(iter(backends)) if len(backends) == 1 else None


def _backend_mismatch(backend: str | None, query_backend: str | None) -> bool:
    return bool(query_backend and backend in BACKENDS and backend != query_backend)


@dataclass
class _ReadPreview:
    args: tuple[str, ...]
    size: int
    bundle: Bundle
    view: dict
    source_args: tuple[str, ...]

    @property
    def body_resource(self) -> str:
        if "--resource" in self.args:
            return self.args[self.args.index("--resource") + 1]
        return self.view["entrypoint"]

    def session_pin(self) -> dict:
        ref = self.args[1]
        revision = self.view["revision"]
        return {"material_ref": ref, "revision": revision, "body_resource": self.body_resource,
                "material_read_args": ["read", ref, "--material", "--omit-resources",
                                       "--revision", revision, *self.source_args]}


def _read_preview(
    document: Document, readers: dict, package_skills: bool = False,
    include_package: bool = True,
) -> _ReadPreview | None:
    """Validate a hit once and keep the exact material used for its preview."""
    from .knowledge_operations import KnowledgeReader

    if not document.qualified:
        return None
    if document.stored_bundle is not None:
        bundle = document.stored_bundle
        view = bundle.view(material=True)
        args = ("read", document.qualified, "--material", "--omit-resources",
                "--revision", view["revision"], *document.store_args)
        size = text_page(view["content"].encode(), 0, INLINE_PAGE_BYTES)[1]
        return _ReadPreview(args, size, bundle, view, document.store_args)
    reader = readers.get(document.root)
    if reader is None:
        reader = readers[document.root] = KnowledgeReader(
            skill_root=document.root, include_package=include_package,
        )
    record = document.package_record if include_package else None
    if include_package and record is None and package_skills:
        record = installed_skill_projection(document, reader.record)
    if record is None:
        try:
            bundle = reader.read(document.qualified)
            material = bundle.view(material=True)
        except MissingSkillsExtra:
            if not include_package:
                raise
            record = installed_skill_projection(document, reader.record)
            if record is None:
                raise
    if record is not None:
        package_reader = readers.get(None)
        if package_reader is None:
            package_reader = readers[None] = KnowledgeReader()
        ref = f"package:{record['id']}"
        bundle = package_reader.read(ref)
        view = bundle.view()
        core, _, _ = indexed_skill(
            record, {**view, "authority": "package"}, bundle.content,
            snapshot=bundle._skill_snapshot,
        )
        data = bundle.content[core]
        if package_skills:
            data, _ = skill_procedure(core, data)
        data.decode("utf-8")
        args = (
            "read", ref, "--omit-resources", "--resource", core, "--revision", view["revision"],
        )
        return _ReadPreview(args, text_page(data, 0, INLINE_PAGE_BYTES)[1], bundle, view, ())

    source_args = ()
    if document.root is not None:
        if document.source_location == "installed":
            source_args = ("--installed-library",)
        else:
            source_args = ("--skill-root", str(document.root))
    args = ("read", document.qualified, "--material", "--omit-resources",
            "--revision", material["revision"], *source_args)
    size = text_page(material["content"].encode("utf-8"), 0, INLINE_PAGE_BYTES)[1]
    return _ReadPreview(args, size, bundle, material, source_args)


_DECISION_SOURCE_UNAVAILABLE = "Source unavailable; repeat Find"


def _ranked_source_mismatch(document: Document, preview: _ReadPreview) -> str | None:
    """Only offer a pinned read of the source that supplied the hit's searchable fields."""
    directory = PurePosixPath()
    if document.kind == "skill":
        body = preview.body_resource
        prefix = "data/skill_library/" if preview.args[1].startswith("package:") else ""
        if body != f"{prefix}{document.path}":
            return "Skill location changed after ranking; repeat Find"
        directory = PurePosixPath(body).parent
    if any(_source_digest(preview.bundle.content.get(str(directory / name))) != expected
           for name, expected in document.ranked_sources.items()):
        return "Source changed after ranking; repeat Find"
    return None


def _decision_links(
    hit: dict, document: Document, preview: _ReadPreview | None, tokens: list[str],
    query_backend: str | None, reader,
) -> str | None:
    """Attach verified links, or return a public reason for withholding them."""
    from .decision_cards import DecisionSource
    from .skill_catalog import skill_registrations

    if preview is None:
        return _DECISION_SOURCE_UNAVAILABLE if document.qualified else "missing qualified reference"
    source = DecisionSource.from_bundle(preview.args[1], preview.bundle, preview.view)
    if not document.ranked_sources and document.stored_bundle is None:
        return "Source changed after ranking; repeat Find"

    if query_backend and source.kind == "skill" and source.ref.startswith("checkout:"):
        root = document.root
        if _is_installed_library(root, installed_skill_root()):
            root = _package_files(root)
        registrations = reader._checkout_registrations if reader else skill_registrations
        registration = registrations(root).get(document.identity)
        if registration is None or registration[0] / "SKILL.md" != root / document.path:
            return "Skill registration changed after ranking; repeat Find"
        backend = registration[1]
        if backend is None:
            # Flat checkouts declare the backend in the verified Skill resources.
            if "backend" in source.record:
                backend = source.record["backend"]
            else:
                _, backend = _skill_header(preview.bundle.content[source.body].decode("utf-8"))
        ranked_conflict = _backend_mismatch(document.backend, query_backend)
        if _backend_mismatch(backend, query_backend) != ranked_conflict:
            return "Skill registration changed after ranking; repeat Find"

    def link(selector: str | None = None) -> dict:
        projection = source.project(finding=selector)
        args = ["read", source.ref, "--revision", source.revision, "--layer", "L1",
                *preview.source_args]
        if selector is not None:
            args += ["--finding", selector]
        return {"ref": source.ref, "revision": source.revision, "status": projection["status"],
                "card_bytes": projection["card_bytes"], "read_args": args,
                "open_argv": [*launcher(), *args]}

    if source.kind != "case":
        hit["decision_card"] = link()
        return None
    if not document.findings:
        return "no_findings"
    for row, index in zip(hit.get("findings", []), document.relevant_finding_indices(tokens)):
        row["decision_card"] = link(source.finding_locator(index))
    return None


RankedMatch = tuple[float, int, int, dict]
RankedMatches = tuple[list[str], dict[str, tuple[str, ...]], list[RankedMatch]]


class FindSource(NamedTuple):
    """Rank a scoped corpus and project only the rows selected by the caller."""

    rank: Callable[[], RankedMatches]
    project: Callable[[list[str], dict[str, tuple[str, ...]], int, list[RankedMatch]], dict]
    ripgrep: Callable[[Callable[[], float]], dict] | None = None


def rank(
    query: str, corpus: Corpus, ranking_policy: RankingPolicy = DEFAULT_RANKING_POLICY,
) -> RankedMatches:
    """Score matches without opening a Bundle or formatting a delivery."""
    query_backend = _query_backend(query)
    query_scope = _scope(query) if ranking_policy.version == 2 else _Scope()
    query_tokens, applied = expand(query)
    scored = []
    for index, document in enumerate(corpus.documents):
        value, detail = corpus.score(
            index, query_tokens, query_backend=query_backend, query_scope=query_scope,
            ranking_policy=ranking_policy,
        )
        if value > 0:
            scored.append((value, STATE_RANK.get(document.state, 0), index, detail))
    scored.sort(key=lambda row: (
        -row[0], -row[1], corpus.documents[row[2]].identity, corpus.documents[row[2]].qualified,
    ))
    return query_tokens, applied, scored


def _searchspace_entry(document: Document, index: SearchspaceIndex) -> SearchspaceEntry | None:
    from .searchspace_index import SearchspaceSourceMismatch

    if document.kind != "skill" or document.root is None or document.path is None:
        return None
    try:
        return index.entry(skill_root=document.root, skill_id=document.identity, path=document.path)
    except SearchspaceSourceMismatch:
        return None


def require_find_kinds(kinds) -> None:
    if not kinds or set(kinds) - {"case", "skill", "record"}:
        raise ValueError("--kinds takes a subset of case,skill,record")


def require_find_limit(limit) -> None:
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive integer")


def _eligible_matches(corpus, scored):
    """Filter before either the CLI or a pinned session slices its mixed ranking."""
    eligible = []
    for row in scored:
        document = corpus.documents[row[2]]
        if document.requires_decision:
            decision = document.decision
            if decision is None or not decision.receipt["delivered"]:
                continue
        eligible.append(row)
    return eligible


def _scanned_prefix(corpus, scored, eligible, slots):
    """Stop at the last filled slot, or include trailing warnings on exhaustion."""
    if not any(d.requires_decision for d in corpus.documents):
        return [], None
    last = eligible[slots - 1][2] if slots <= len(eligible) else None
    warnings = []
    for scanned, (_, _, index, _) in enumerate(scored, 1):
        document = corpus.documents[index]
        decision = document.decision
        if (document.requires_decision and decision is not None and decision.body
                and json.loads(decision.body)["warnings"]):
            warnings.append(document)
        if index == last:
            return warnings, scanned
    return warnings, len(scored)


class _PendingDecision(NamedTuple):
    document: Document
    score: float


def _complete_find(result, warnings):
    """Open current grants after potentially slow previews, channels and staging.

    Keep the original order and refresh a warning and its hit together. A service
    may need to retry publication, so leave the pending inputs intact.
    """
    documents = {id(hit.document): hit.document for hit in result["items"]
                 if isinstance(hit, _PendingDecision)}
    documents.update((id(doc), doc) for doc in warnings)
    if not documents:
        return result
    # Each reader binds one refresh to a particular target, purpose and clock.
    groups, projected = {}, {}
    for key, doc in documents.items():
        groups.setdefault(doc.refresh_decisions, {})[key] = doc.decision
    for refresh, views in groups.items():
        if refresh is None:
            projected.update(views)
        else:
            projected.update(zip(views, refresh(list(views.values())), strict=True))
    items = [
        hit.document._decision_hit(hit.score, projected[id(hit.document)])
        if isinstance(hit, _PendingDecision) else hit for hit in result["items"]
    ]
    notices = [notice for doc in warnings
               for notice in json.loads(projected[id(doc)].body)["warnings"]]
    return {**result, "items": items, **({"warnings": notices} if notices else {})}


def _project_hits(
    corpus, scored, query_tokens, *, explain, pin_material, render,
    decision_cards=False, query_backend=None, unreadable_hits=None, coordinates=None,
    match_offsets=None,
):
    readers: dict = {}
    for value, _, position, detail in scored:
        document = corpus.documents[position]
        if document.requires_decision:
            # Never invoke a legacy material preview, including via --explain.
            yield _PendingDecision(document, value)
            continue
        if render is not None:
            view = render(document, value, query_tokens, decision_cards)
        else:
            mismatch = None
            try:
                preview = _read_preview(document, readers, pin_material, corpus.include_package)
                if preview is not None and document.ranked_sources:
                    mismatch = _ranked_source_mismatch(document, preview)
                    if mismatch:
                        preview = None
                unreadable = mismatch
            except (ValueError, KeyError, OSError, TypeError) as exc:
                preview, unreadable = None, str(exc) or type(exc).__name__
            view = document.view(
                score=value, query_tokens=query_tokens, read_args=preview.args if preview else (),
                unreadable=unreadable,
            )
            if preview is None and unreadable_hits is not None:
                unreadable_hits.append(view)
                continue
            if preview:
                view["next_read_content_bytes"] = preview.size
                if corpus.include_package and document.package_record is not None:
                    view.update(id=document.package_record["id"], authority="package")
                if pin_material:
                    view.update(preview.session_pin())
                    if match_offsets is not None:
                        from ._ripgrep import match_read_start

                        # An unmappable offset only drops the read hint; the hit stays.
                        try:
                            path = preview.body_resource
                            material, _ = skill_procedure(path, preview.bundle.content[path])
                            start = match_read_start(document.fields["body"], material,
                                                     match_offsets[position])
                        except (ValueError, KeyError, OSError, TypeError):
                            start = None
                        if start is not None:
                            view["match_read_start"] = start
            if decision_cards:
                try:
                    reason = mismatch or _decision_links(
                        view, document, preview, query_tokens, query_backend,
                        readers.get(document.root),
                    )
                except (ValueError, KeyError, OSError, TypeError):
                    reason = _DECISION_SOURCE_UNAVAILABLE
                if reason is not None:
                    view["decision_card"] = {"status": "unavailable", "reason": reason}
        if explain:
            view["matched"] = detail
        if coordinates is not None:
            entry = _searchspace_entry(document, coordinates)
            if entry is not None:
                coverage = {
                    "state": entry.state,
                    "coordinates": [list(pair) for pair in sorted(entry.coordinates)],
                }
                if entry.exclusion_reason is not None:
                    coverage["exclusion_reason"] = entry.exclusion_reason
                view["searchspace_coordinates"] = coverage
        yield view


def _find_result(query, corpus, query_tokens, applied, matched, items, *,
                 pin_material, ranking_policy):
    result = {
        "query": query,
        "tokens": query_tokens,
        "corpus_size": len(corpus.documents),
        **({"sources": list(corpus.sources)} if pin_material else {}),
        "ranking_policy": ranking_policy.receipt(),
        "matched": matched,
        "items": items,
        "no_match": not matched,
        "limitations": [
            "Deterministic lexical ranking over titles, summaries, tags, findings "
            "and bodies; not a learned ranking or a claim that material applies.",
            "A match is textual. Read the cited state, applicability and "
            "limitations before relying on an entry.",
            "Paths are corpus-relative. Use read_args as given for pinned reads.",
        ],
    }
    if applied:
        # Report what a query term was taken to mean, so a wrong expansion is
        # visible in the result rather than only in the ranking.
        result["expanded"] = {term: list(values) for term, values in applied.items()}
    return result


def _ranked_find_source(query, corpus, limit, ranking_policy, project) -> FindSource:
    require_find_limit(limit)
    warnings = []
    scanned = None

    def eligible_rank():
        nonlocal warnings, scanned
        query_tokens, applied, scored = rank(query, corpus, ranking_policy)
        eligible = _eligible_matches(corpus, scored)
        warnings, scanned = _scanned_prefix(corpus, scored, eligible, limit)
        return query_tokens, applied, eligible

    def project_matches(query_tokens, applied, matched, selected):
        result = project(query_tokens, applied, matched, selected, warnings)
        if scanned is not None:
            result["candidates_scanned"] = scanned
        return result

    return FindSource(eligible_rank, project_matches)


def pinned_find_source(query, corpus, *, limit, explain, ranking_policy, render=None) -> FindSource:
    def project(query_tokens, applied, matched, selected, warnings, *, match_offsets=None):
        items = list(_project_hits(corpus, selected, query_tokens, explain=explain,
                                   pin_material=True, render=render, match_offsets=match_offsets))
        result = _find_result(query, corpus, query_tokens, applied, matched, items,
                              pin_material=True, ranking_policy=ranking_policy)
        return _complete_find(result, warnings)

    def ripgrep(remaining_time):
        from ._ripgrep import matching_positions

        positions = matching_positions(query, corpus.documents, remaining_time)
        offsets = dict(positions[:limit])
        rows = [(0, 0, index, {}) for index in offsets]
        result = project([], {}, len(positions), rows, [], match_offsets=offsets)
        for item in result["items"]:
            item.pop("score", None)
        result["truncated"] = len(positions) > limit
        result["limitations"][0] = (
            "Case-insensitive literal matches in searchable body fields, in corpus order."
        )
        return result

    source = _ranked_find_source(query, corpus, limit, ranking_policy, project)
    return source._replace(ripgrep=ripgrep)


def find(
    query: str,
    corpus: Corpus,
    *,
    limit: int = 5,
    explain: bool = False,
    decision_cards: bool = False,
    pin_material: bool = False,
    unreadable_hits: list[dict] | None = None,
    ranking_policy: RankingPolicy = DEFAULT_RANKING_POLICY,
    registry: "ChannelRegistry | None" = None,
    backend: str | None = None,
    platform: str | None = None,
    external_limit: int | None = None,
    external_timeout: float = 8.0,
    searchspace_coordinate: SearchspaceCoordinate | None = None,
    show_searchspace_coordinates: bool = False,
    render: Callable[[Document, float, list[str], bool], dict] | None = None,
) -> dict:
    """Find local matches, optionally annotating them from the verified ranking source.

    A caller selecting a bounded delivery can collect unreadable hits separately
    and count only readable material towards its item limit.
    """
    require_find_limit(limit)
    query_tokens, applied, scored = rank(query, corpus, ranking_policy)
    query_backend = _query_backend(query) if decision_cards else None
    index = None
    if searchspace_coordinate is not None:
        index = searchspace_coordinate.index
        if corpus._searchspace_index is None or not index.same_source(corpus._searchspace_index):
            raise ValueError(
                "Load the Find corpus with a SearchSpace index from the same verified source"
            )
    elif show_searchspace_coordinates:
        index = corpus._searchspace_index
        if index is None:
            raise ValueError(
                "Load the Find corpus with a verified SearchSpace index to show coordinates"
            )
    if index is not None:
        index.require_current()
    if searchspace_coordinate is not None:
        resource, stage = searchspace_coordinate.resource, searchspace_coordinate.stage
        scored = [
            row for row in scored
            if (entry := _searchspace_entry(corpus.documents[row[2]], searchspace_coordinate.index))
            is not None and entry.matches(resource, stage)
        ]
    eligible = _eligible_matches(corpus, scored)
    previous = len(unreadable_hits) if unreadable_hits is not None else 0
    items = []
    for view in _project_hits(
        corpus, eligible, query_tokens, explain=explain, pin_material=pin_material, render=render,
        decision_cards=decision_cards, query_backend=query_backend, unreadable_hits=unreadable_hits,
        coordinates=index if show_searchspace_coordinates else None,
    ):
        items.append(view)
        if len(items) == limit:
            break
    # Only material set aside by this call extends the scan. Ordinary Find
    # still displays unreadable entries and counts them towards the limit.
    skipped = len(unreadable_hits) - previous if unreadable_hits is not None else 0
    warnings, scanned = _scanned_prefix(corpus, scored, eligible, limit + skipped)
    result = _find_result(query, corpus, query_tokens, applied, len(eligible), items,
                          pin_material=pin_material, ranking_policy=ranking_policy)
    if scanned is not None:
        result["candidates_scanned"] = scanned
    if index is not None:
        if items:
            index.require_current()
        if show_searchspace_coordinates:
            result["searchspace_source"] = index.source
    if searchspace_coordinate is not None:
        result["searchspace_filter"] = searchspace_coordinate.view()
    result = _with_channels(
        result, query, registry=registry, backend=backend, platform=platform,
        external_limit=external_limit, external_timeout=external_timeout,
    )
    return _complete_find(result, warnings)


def _with_channels(
    result: dict,
    query: str,
    *,
    registry: "ChannelRegistry | None",
    backend: str | None,
    platform: str | None,
    external_limit: int | None,
    external_timeout: float,
) -> dict:
    """Add the external column, or leave the result untouched when there is none.

    External hits stay out of `items`. They were not ranked on this corpus and
    are not locally verified, so putting them in the same list would let any
    caller that only reads `items` treat them as validated knowledge. The list
    is also absent rather than empty when no channel exists, so callers that
    predate channels see the output they always got.
    """
    if registry is None or not registry.channels:
        return result
    from .channels import explain_gate, no_match_across_sources, search_channels

    declared = backend if backend is not None else registry.declared_backend
    results = search_channels(
        registry, query, backend=declared, platform=platform,
        limit=external_limit, timeout=external_timeout,
    )
    if declared is not None:
        result["backend"] = declared
    if results:
        result["external"] = [item.view() for item in results]
    gated = explain_gate(registry, declared)
    if gated:
        result.setdefault("external", []).extend(gated)
    if "external" in result:
        result["no_match"] = no_match_across_sources(result["matched"], result["external"])
    navigation = [getattr(channel, "navigation_only", False) for channel in registry.channels]
    notes = []
    if (results or gated) and not all(navigation):
        notes.extend([
            "External results are not locally verified; scores are not "
            "comparable across channels.",
            "Pin the reported revision when citing an external locator.",
            "Open external cards with their emitted channel read commands.",
        ])
    if (results or gated) and any(navigation):
        notes.append("External navigation follows source order and provides references only.")
    if notes:
        result["external_notes"] = notes
    return result
