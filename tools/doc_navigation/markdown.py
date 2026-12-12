"""The entry pages use ATX headings, inline links and pipe tables."""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

from .snapshot import Unchecked

FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(.+)")
CODE = re.compile(r"(`+)(.+?)\1")
CODE_OR_COMMENT = re.compile(CODE.pattern + r"|<!--.*?-->")
ANCHOR = re.compile(r"""<a\s+(?:id|name)=["']([^"']+)["']\s*>""", re.I)
LINK = re.compile(r"""\[([^\]\n]*)\]\((<[^>]+>|[^\s()]+)(?:\s+["'][^"']*["'])?\)""")


@dataclass(frozen=True)
class Line:
    number: int
    section: str
    text: str


@dataclass(frozen=True)
class Finding:
    rule: str
    page: str
    section: str
    line: int
    target: str
    advice: str

    @property
    def key(self) -> tuple[str, ...]:
        return self.rule, self.page, self.section, self.target


@dataclass
class Document:
    lines: list[Line]
    anchors: set[str]


def parse(path: str, text: str) -> Document:
    lines = []
    headings = set()
    custom = set()
    fence = section = ""
    in_comment = False
    for number, raw in enumerate(text.splitlines(), 1):
        marker = FENCE.match(raw)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
            continue
        if in_comment or re.match(r"^ {0,3}<!--", raw):
            in_comment = "-->" not in raw
            continue
        if marker and (marker[1][0] == "~" or "`" not in marker[2]):
            fence = marker[1]
            continue
        if "<!--" in raw:
            raw = CODE_OR_COMMENT.sub(lambda m: m[0] if m[1] else "", raw)
            if "<!--" in CODE.sub("", raw):
                raise Unchecked(f"{path}:{number}: unsupported multiline inline comment")
        custom.update(ANCHOR.findall(CODE.sub("", raw)))
        if heading := HEADING.match(raw):
            title = LINK.sub(r"\1", heading[1]).strip(" #")
            slug = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
            section = slug
            suffix = 0
            while section in headings:
                suffix += 1
                section = f"{slug}-{suffix}"
            headings.add(section)
        lines.append(Line(number, section, raw))
    if fence:
        raise Unchecked(f"{path}: unclosed code fence")
    if in_comment:
        raise Unchecked(f"{path}: unclosed HTML comment")
    return Document(lines, headings | custom)


def links(page: str, document: Document):
    for line in document.lines:
        text = CODE.sub("code", line.text)
        if re.search(r"\]\[|\]\(|^ {0,3}\[[^\]]+\]:", LINK.sub("", text)):
            raise Unchecked(f"{page}:{line.number}: unsupported link syntax")
        for match in LINK.finditer(text):
            try:
                url = urlsplit(match[2].strip("<>"))
                if url.scheme or url.netloc:
                    continue
                dest = unquote(url.path, errors="strict")
                anchor = unquote(url.fragment, errors="strict")
            except ValueError as error:
                raise Unchecked(f"{page}:{line.number}: malformed link") from error
            target = posixpath.normpath(posixpath.join(posixpath.dirname(page), dest))
            if target == ".." or target.startswith("../"):
                raise Unchecked(f"{page}:{line.number}: path outside the repository")
            yield line, (target.lstrip("/") if dest else page), anchor


def _cells(text: str) -> list[str]:
    parts = re.split(r"(?<!\\)\|", text.strip().replace("\\\\", ""))
    if parts and not parts[0]:
        parts.pop(0)
    if parts and not parts[-1]:
        parts.pop()
    return [part.strip() for part in parts]


def tables(page: str, document: Document):
    headers = []
    previous = []
    last = 0
    for line in document.lines:
        row = _cells(line.text)
        if line.number != last + 1 or "|" not in line.text:
            headers = previous = []
        if previous and row and all(re.fullmatch(r":?-+:?", cell) for cell in row):
            if len(row) != len(previous):
                raise Unchecked(f"{page}:{line.number}: table header and delimiter disagree")
            headers = previous
        elif headers and len(row) != len(headers):
            affected = headers[-abs(len(row) - len(headers)):]
            yield Finding(
                "table-width", page, line.section, line.number, row[0] if row else line.text,
                f"Expected {len(headers)} cells, got {len(row)}. Check "
                f"{', '.join(affected)} and escape literal pipes with \\|.",
            )
        previous = row if "|" in line.text else []
        last = line.number
