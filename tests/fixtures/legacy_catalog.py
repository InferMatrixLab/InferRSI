"""Offline inputs for tests of the original, whole-Record public APIs."""

import json
import shutil
import zipfile
from contextlib import contextmanager
from hashlib import sha256
from importlib.resources import files
from unittest.mock import patch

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


def _package(released):
    """Use the released Records for legacy reads, leaving Skill metadata checks live."""
    package = files("inferrsi")
    library = catalog._package_files(package).joinpath("knowledge", "data", "skill_library")

    # Only records come from the archive. Keep the real checkout path for skill discovery.
    class Library(type(library)):
        def joinpath(self, first, *rest):
            if self == library and first == "records":
                return released.joinpath(*rest) if rest else released
            return super().joinpath(first, *rest)

    class Package:
        def joinpath(self, *parts):
            if parts == ("knowledge", "data", "skill_library"):
                return Library(library)
            return package.joinpath(*parts)

    return Package()


@contextmanager
def released_catalog():
    with released_records() as records, patch.object(catalog, "files", lambda _: _package(records)):
        yield records


@pytest.fixture
def legacy_records(monkeypatch):
    with released_records() as records:
        monkeypatch.setattr(catalog, "files", lambda _: _package(records))
        yield records


def stage_checkout_catalog(source, destination):
    """A copy outside Git needs the same registry and compiled inputs as an installation."""
    from inferrsi.knowledge.atomic._skill_build import checkout_catalog
    from tools.knowledge.build_skill_index import _write

    if outputs := checkout_catalog(source):
        _write(destination, outputs)


@pytest.fixture
def legacy_package(tmp_path, legacy_records):
    """Expose the same verified inputs to child interpreters outside the checkout."""
    package = tmp_path / "src/inferrsi"
    source = files("inferrsi")
    library = "knowledge/data/skill_library"
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")

    def exclude(directory, names):
        return {"records"} if directory == str(source / library) else ignore(directory, names)

    shutil.copytree(source, package, ignore=exclude)
    stage_checkout_catalog(source / library, package / library)
    records = package / library / "records"
    records.mkdir()
    for record in legacy_records.iterdir():
        (records / record.name).write_bytes(record.read_bytes())
    return package
