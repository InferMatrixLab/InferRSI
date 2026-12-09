import hashlib

import pytest
from verify_observations import check


def test_missing_reported_speedup_names_the_cohort(tmp_path):
    observation = tmp_path / "attempt-1" / "observation.json"
    observation.parent.mkdir()
    raw = b'{"assessment":{"verdict":"PASS"}}'
    observation.write_bytes(raw)
    summary = {
        "observation_sha256": hashlib.sha256(raw).hexdigest(),
        "verdict": "PASS",
        "speedup": 1.2,
    }

    with pytest.raises(ValueError, match="packed/round: original assessment is missing speedup"):
        check("packed/round", tmp_path, summary)
