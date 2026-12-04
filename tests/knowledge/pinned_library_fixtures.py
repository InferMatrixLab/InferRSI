"""Historical library material for offline release-contract tests."""

from pathlib import Path
from zipfile import ZipFile

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/atomic-reader"


def read_v034_library_original(path: str) -> bytes:
    archive_name = (
        "library-root-sources-v0.3.4.zip"
        if path in {"README.md", "skill-index.json"}
        else "task-sources-v0.3.4.zip"
    )
    with ZipFile(FIXTURES / archive_name) as archive:
        return archive.read(path)
