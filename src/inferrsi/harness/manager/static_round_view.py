"""Public read-only projection of one static-round record."""

from . import _static_round


def public_static_round_record(record):
    return _static_round.public(record)
