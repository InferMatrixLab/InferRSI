"""Released library inputs for tests of the whole-Record reader."""

import json
import shutil
from pathlib import Path

import pytest

from tests.fixtures.legacy_catalog import legacy_records as legacy_records
from tests.knowledge.skill_inventory import skill_owners


@pytest.fixture(scope="session")
def reviewed_library(tmp_path_factory):
    """Reproduce the checked-in v1 projection even after additions to a checkout."""
    library = Path(__file__).resolve().parents[2] / "src/inferrsi/knowledge/data/skill_library"
    seed = json.loads((library / "skill-index.json").read_bytes())["skills"]
    additions = {library / path for name, path in skill_owners(library).items() if name not in seed}
    if not additions:
        return library

    def omit_additions(parent, names):
        return {name for name in names if Path(parent, name) in additions}

    destination = tmp_path_factory.mktemp("reviewed") / "skill_library"
    return shutil.copytree(library, destination, ignore=omit_additions)
