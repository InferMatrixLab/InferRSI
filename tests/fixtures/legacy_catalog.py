"""Offline inputs for tests of the original, whole-Record public APIs."""

import json
import zipfile
from contextlib import contextmanager
from hashlib import sha256

import pytest

from inferrsi.knowledge import catalog
from tests.knowledge.pinned_library_fixtures import FIXTURES


@contextmanager
def released_records():
    archive = FIXTURES / "record-sources-v0.3.4.zip"
    baseline = json.loads((FIXTURES / "record-domain-v0.3.4.json").read_bytes())
    assert sha256(archive.read_bytes()).hexdigest() == baseline["release_record_files_sha256"]
    with zipfile.ZipFile(archive) as source:
        yield zipfile.Path(source).joinpath("records")


@pytest.fixture
def legacy_records(monkeypatch):
    """Use the released Records for legacy reads, leaving Skill metadata checks live."""
    package = catalog.files("inferrsi")
    library = package.joinpath("knowledge", "data", "skill_library")

    class Library:
        def joinpath(self, first, *rest):
            if first == "records":
                return released.joinpath(*rest) if rest else released
            return library.joinpath(first, *rest)

    class Package:
        def joinpath(self, *parts):
            if parts == ("knowledge", "data", "skill_library"):
                return Library()
            return package.joinpath(*parts)

    with released_records() as released:
        monkeypatch.setattr(catalog, "files", lambda _: Package())
        yield released
