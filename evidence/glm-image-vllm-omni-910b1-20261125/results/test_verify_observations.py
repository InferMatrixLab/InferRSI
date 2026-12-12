import hashlib

import pytest
from verify_observations import check


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (b'{"assessment":{"verdict":"PASS"}}', "original assessment is missing speedup"),
        (b'{"assessment":{"speedup":1.2}}', "original observation is missing assessment.verdict"),
        (b"{}", "original observation is missing assessment.verdict"),
        (b'{"assessment":null}', "original observation is missing assessment.verdict"),
        (b'{"assessment":{"verdict":"FAIL"}}', "verdict differs from the original assessment"),
    ],
)
def test_invalid_assessment_names_the_cohort(tmp_path, raw, message):
    observation = tmp_path / "attempt-1" / "observation.json"
    observation.parent.mkdir()
    observation.write_bytes(raw)
    summary = {
        "observation_sha256": hashlib.sha256(raw).hexdigest(),
        "verdict": "PASS",
        "speedup": 1.2,
    }

    with pytest.raises(ValueError) as error:
        check("packed/round", tmp_path, summary)
    assert str(error.value) == f"packed/round: {message}"
