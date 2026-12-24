"""Local, non-retainable Record decisions from one InferRSI source tree."""

from __future__ import annotations

import json
import sys
from hashlib import sha256
from pathlib import Path

from .decision_view import DecisionReader, RecordPin
from .generation import RELEASE_INTAKE_PIN, owned_path
from .json import stable_json
from .knowledge_find import Corpus
from .read_contract import DecisionQuery
from .record_contract import index_records
from .records import ScopedRecords
from .source_catalog import decode_record

_RECORDS = "src/inferrsi/knowledge/data/skill_library/records"


def source_root() -> Path | None:
    """Only infer the code's own source tree, never the caller's working directory."""
    package = Path(__file__).resolve().parents[2]
    if package.parent.name != "src":
        return None
    for marker in (package / "_atomic", package / RELEASE_INTAKE_PIN):
        if marker.exists() or marker.is_symlink():
            return None
    root = package.parent.parent
    return root if (root / "pyproject.toml").is_file() else None


def _inputs(root: Path):
    if sys.version_info >= (3, 11):
        import tomllib
    else:
        import tomli as tomllib

    project = owned_path(root, "pyproject.toml")
    if not project.is_file() or not owned_path(root, "src/inferrsi/__init__.py").is_file():
        raise ValueError("Not an InferRSI source tree")
    with project.open("rb") as stream:
        metadata = tomllib.load(stream).get("project")
    if not isinstance(metadata, dict) or metadata.get("name") != "inferrsi":
        raise ValueError("Not an InferRSI source tree")

    folder = owned_path(root, _RECORDS)
    for entry in sorted(folder.iterdir(), key=lambda p: p.name):
        path = owned_path(folder, entry.name)
        if not path.is_file():
            raise ValueError("Unexpected authored knowledge resource")
        if (path.name in {"README.md", ".DS_Store"}
                or path.name.lower() in {"desktop.ini", "thumbs.db"}):
            continue
        raw = path.read_bytes()
        yield decode_record(path.name, raw), raw


class CheckoutRecords(ScopedRecords):
    """Freeze actual bytes, including dirty and untracked records, once per CLI request.

    Review fields describe local evidence only. A checkout cannot grant access to
    installed material, a historical original, or a managed session receipt.
    """

    knowledge_source = "checkout"

    def _inventory_record(self, ref: str) -> dict | None:
        if self.scoped(ref):
            return self._header(ref, json.loads(self._raw[ref]))
        return None

    def __init__(self, root: Path):
        try:
            self.root = root.resolve(strict=True)
            inputs = list(_inputs(self.root))
            index_records(record for record, _ in inputs)
        except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
            raise ValueError("Invalid InferRSI checkout or Record graph. Repeat Find") from exc

        self._pins = {}
        self._raw = {}
        manifest = []
        for record, raw in inputs:
            ref = "package:" + record["id"]
            digest = sha256(raw).hexdigest()
            manifest.append([ref, digest])
            if record["schema_version"] == 2:
                self._pins[ref] = RecordPin.from_reviewed(ref, "sha256:" + digest, digest, record)
                self._raw[ref] = raw
        identity = stable_json([str(self.root), manifest])
        self.generation = "checkout:sha256:" + sha256(identity).hexdigest()

    def decision_reader(self) -> DecisionReader:
        def reopen(generation, pin):
            if generation == self.generation and self._pins.get(pin.ref) == pin:
                return self._raw[pin.ref]
            return None

        return DecisionReader(self.generation, tuple(self._pins.values()), reopen)

    def corpus(self, kinds, *, decision: DecisionQuery, **filters) -> Corpus:
        if decision is None or "record" not in kinds:
            raise ValueError("Checkout requires a Record decision and record in --kinds")
        return Corpus(list(self.documents(decision, **filters).values()), sources=("checkout",))
