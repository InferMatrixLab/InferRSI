"""CPU integration of the relocatable external-service walkthrough."""

from pathlib import Path

from tests.repository.check_external_service_example import verify


def test_external_service_walkthrough(tmp_path):
    example = Path(__file__).resolve().parents[2] / "examples/external_service_cpu"
    assert verify(tmp_path, example)["cancelled_owned_cleanup_verified"] is True
