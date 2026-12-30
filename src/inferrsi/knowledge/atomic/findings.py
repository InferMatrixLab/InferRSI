"""Expose authorized finding cards and file navigation from an installed generation."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from typing import Any

from .decision_cards import DecisionSource
from .generation import InstalledGeneration
from .knowledge_find import Document, _findings, _flatten, _source_url, launcher
from .read_contract import PinnedRead
from .reader import AtomicReader, GroupDelivery


def _project(
    source: DecisionSource,
    delivery: GroupDelivery,
    *,
    max_bytes: int | None = None,
    compact: bool = False,
) -> dict[str, Any]:
    selector = delivery.receipt["selection"]["canonical_finding"]
    index, _ = source.finding(selector)
    fields: dict[str, Any] = {}
    for body in delivery.bodies:
        if body.lstrip().startswith(b"{"):
            fields["findings"] = [{} for _ in range(index)] + [json.loads(body)]
        else:
            fields.update(json.loads(b"{" + body + b"}"))
    return replace(source, record=fields).project(
        finding=selector, max_bytes=max_bytes, compact=compact
    )


class InstalledFindings:
    def __init__(self, installed: InstalledGeneration, reader: AtomicReader) -> None:
        self.installed = installed
        self.reader = reader

    def _resource(
        self,
        ref: str,
        revision: str,
        resource: str,
        *,
        max_bytes: int | None = None,
    ) -> GroupDelivery:
        return self.reader.read_selection(
            ref,
            revision=revision,
            layer="L3",
            max_bytes=sys.maxsize if max_bytes is None else max_bytes,
            context={},
            resource=resource,
        )

    def _finding(self, ref: str, revision: str, finding: str) -> GroupDelivery:
        return self.reader.read_selection(
            ref, revision=revision, layer="L1", max_bytes=sys.maxsize, context={}, finding=finding
        )

    def _source(self, ref: str, revision: str) -> DecisionSource | None:
        result = self._resource(ref, revision, "case.json")
        if len(result.bodies) != 1:
            return None
        record = json.loads(result.bodies[0])
        if (
            not isinstance(record, dict)
            or record.get("id") != ref.removeprefix("checkout:")
            or not isinstance(record.get("content"), str)
        ):
            return None
        return DecisionSource(ref, revision, "case", "case.json", record["content"], record)

    def document(self, ref: str, revision: str) -> Document | None:
        source = self._source(ref, revision)
        if source is None:
            return None
        record = source.record
        identity = ref.removeprefix("checkout:")
        matches = _findings(record, identity)
        if any(
            not self._finding(ref, revision, source.finding_locator(index)).bodies
            for index in range(len(matches))
        ):
            return None
        guide = self._resource(ref, revision, source.body)
        if len(guide.bodies) != 1:
            return None
        label = ref.removeprefix("checkout:case.")
        summary = _flatten(record.get("attribution"))
        path = guide.receipt["delivered"][0]["source_path"].removeprefix(
            "src/inferrsi/knowledge/data/skill_library/"
        )
        return Document(
            identity=identity,
            qualified=ref,
            kind="case",
            state=record.get("state", "unspecified"),
            path=path,
            title=label,
            summary=summary,
            fields={
                "title": label.replace("-", " "),
                "summary": summary,
                "tags": " ".join(record.get("tags", [])),
                "findings": " ".join(finding.search_text() for finding in matches),
                "applicability": _flatten(record.get("applicability")),
                "body": guide.bodies[0].decode("utf-8").replace("\r\n", "\n"),
            },
            applicability=record.get("applicability", {}),
            limitations=tuple(record.get("limitations", [])),
            source_location="installed",
            locally_verified=True,
            findings=matches,
            source_url=_source_url(record),
            backend=record.get("backend", ""),
        )

    @staticmethod
    def _read_args(ref: str, revision: str, *selection: str) -> list[str]:
        return ["read", ref, "--revision", revision, *selection]

    def session_read_args(
        self, document: Document, revision: str, query_tokens: list[str],
    ) -> list[str]:
        """Bind a scoped negative lead to its evidence, including the limits L0 omits."""
        ref = document.qualified
        indices = document.relevant_finding_indices(query_tokens)
        if indices:
            first = indices[0]
            lead = document.findings[first]
            if (lead.scope in ("local", "regime_bound")
                    and lead.outcome in ("no_gain", "rejected", "inconclusive", "failure_signal")):
                source = self._source(ref, revision)
                if source is not None:
                    return self._read_args(
                        ref, revision, "--layer", "L1", "--finding", source.finding_locator(first)
                    )
        return self._read_args(ref, revision)

    def find_view(
        self,
        document: Document,
        *,
        score: float,
        query_tokens: list[str],
        revision: str,
        decision_cards: bool,
    ) -> dict[str, Any]:
        source = self._source(document.qualified, revision)
        assert source is not None
        read_args = self._read_args(
            source.ref, revision, "--omit-resources", "--resource", source.body
        )
        view = document.view(score=score, query_tokens=query_tokens, read_args=tuple(read_args))
        view["knowledge_generation"] = self.installed.generation
        view["next_read_content_bytes"] = len(
            self._resource(source.ref, revision, source.body).bodies[0]
        )
        if decision_cards:
            for row, index in zip(
                view.get("findings", ()), document.relevant_finding_indices(query_tokens)
            ):
                finding = source.finding_locator(index)
                selection = self._finding(source.ref, revision, finding)
                if not selection.bodies:
                    continue
                card = _project(source, selection)
                read_args = self._read_args(
                    source.ref, revision, "--layer", "L1", "--finding", finding
                )
                row["decision_card"] = {
                    "ref": source.ref,
                    "revision": revision,
                    "status": card["status"],
                    "card_bytes": card["card_bytes"],
                    "read_args": read_args,
                    "open_argv": [*launcher(), *read_args],
                }
        return view

    def read(self, request: PinnedRead) -> dict[str, Any]:
        ref = request.ref
        revision = request.revision
        if request.layer != "L1":
            return self._read_material(request)
        if (
            request.finding is None
            or request.resource is not None
            or request.material
            or request.omit_resources
        ):
            raise ValueError("A finding card requires --layer L1 and --finding")
        selection = self._finding(ref, revision, request.finding)
        if not selection.bodies:
            return self._read_view(selection.receipt)
        source = self._source(ref, revision)
        if source is None:
            return self._read_view(self._refused_projection(selection.receipt))
        projected = _project(
            source, selection, max_bytes=request.max_bytes, compact=request.compact,
        )
        receipt = {
            "selection": selection.receipt["selection"],
            "status": projected["status"],
            "body_bytes": 0,
            "delivered": [],
        }
        if projected["status"] in {"complete", "partial"}:
            receipt["status"] = "delivered"
            receipt["body_bytes"] = projected["card_bytes"]
            receipt["delivered"] = [{
                "ref": ref, "revision": revision, "bytes": projected["card_bytes"],
            }]
            receipt["projection_sources"] = [
                {
                    "ref": item["ref"],
                    "revision": item["revision"],
                    "source": item["source"],
                    "source_path": item["source_path"],
                    "source_byte_range": item["source_byte_range"],
                    "source_sha256": item["source_sha256"],
                    "source_range_verification": item["source_range_verification"],
                }
                for item in selection.receipt["delivered"]
            ]
            projected["next_read_args"] = self._read_args(
                ref, revision, "--omit-resources", "--resource", source.body
            )
            projected["source_read_args"] = self._read_args(
                ref, revision, "--omit-resources", "--resource", source.resource
            )
        elif projected["status"] == "over_budget":
            receipt["required_bytes"] = projected["card_bytes"]
        return {**self._read_view(receipt), **projected}

    def _read_view(self, receipt: dict[str, Any]) -> dict[str, Any]:
        selection = receipt["selection"]
        return {
            "ref": selection["ref"],
            "revision": selection["revision"],
            "layer": selection["layer"],
            "knowledge_generation": self.installed.generation,
            "status": receipt["status"],
            "receipt": receipt,
        }

    @staticmethod
    def _refused_projection(receipt: dict[str, Any]) -> dict[str, Any]:
        return {
            "selection": receipt["selection"],
            "status": "refused",
            "body_bytes": 0,
            "delivered": [],
        }

    def _read_material(self, request: PinnedRead) -> dict[str, Any]:
        if (
            request.finding is not None or request.compact or not request.omit_resources
            or request.resource is None
        ):
            raise ValueError(
                "A finding material read requires --omit-resources and an exact --resource"
            )
        ref = request.ref
        revision = request.revision
        delivery = self._resource(ref, revision, request.resource, max_bytes=request.max_bytes)
        if not delivery.bodies:
            return self._read_view(delivery.receipt)
        source = self._source(ref, revision)
        if source is None or len(delivery.bodies) != 1:
            return self._read_view(self._refused_projection(delivery.receipt))
        return {
            **source.record,
            "entrypoint": source.body,
        "dependencies": {},
            "content": delivery.bodies[0].decode("utf-8"),
            "content_resource": request.resource,
            **self._read_view(delivery.receipt),
        }
