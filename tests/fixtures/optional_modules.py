"""Skip optional runtime imports, including missing shared libraries, on pytest 7+."""

from importlib import import_module

import pytest


def optional_module(name):
    try:
        return import_module(name)
    except ImportError as error:
        pytest.skip(f"{name} unavailable: {error}")
