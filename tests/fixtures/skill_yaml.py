"""Function-scoped skill frontmatter parsing for repeated checkout scans."""

import sys
from copy import deepcopy
from functools import lru_cache
from types import SimpleNamespace

import pytest

from inferrsi.knowledge.atomic import skill_catalog


def _record_worker_peak(request, when, label):
    if sys.platform == "linux":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        request.node.user_properties.append((f"worker_maxrss_{when}_{label}_kib", peak))


def _reuse_skill_yaml(monkeypatch, request, label):
    """Share only parsing within one test, never discovery or verification."""
    yaml = skill_catalog._yaml()
    parsed = lru_cache(maxsize=128)(yaml.safe_load)

    def load(header):
        # At most 64 KiB per key, 8 MiB across 128 keys before Python overhead.
        if len(header.encode("utf-8")) > 64 * 1024:
            return yaml.safe_load(header)
        # The real frontmatter reader removes embedded metadata from the mapping.
        return deepcopy(parsed(header))

    # Keep this local to skill frontmatter. Other YAML users still see real PyYAML.
    reader = SimpleNamespace(safe_load=load, YAMLError=yaml.YAMLError)
    monkeypatch.setattr(skill_catalog, "_yaml", lambda: reader)
    _record_worker_peak(request, "before", label)
    try:
        yield parsed.cache_info
    finally:
        stats = parsed.cache_info()
        parsed.cache_clear()
        request.node.user_properties.extend([
            ("skill_yaml_hits", stats.hits), ("skill_yaml_misses", stats.misses),
        ])
        _record_worker_peak(request, "after", label)


@pytest.fixture
def reuse_skill_yaml(monkeypatch, request):
    yield from _reuse_skill_yaml(monkeypatch, request, "evolution")


@pytest.fixture
def reuse_navigation_yaml(monkeypatch, request):
    yield from _reuse_skill_yaml(monkeypatch, request, "navigation")


@pytest.fixture
def reuse_comparison_yaml(monkeypatch, request):
    yield from _reuse_skill_yaml(monkeypatch, request, "comparison")
