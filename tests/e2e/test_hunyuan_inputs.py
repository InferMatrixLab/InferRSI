"""Check the frozen IT2I inputs without requiring network access or NPU devices."""

import hashlib
import json
import subprocess
from types import SimpleNamespace

import hunyuan_inputs as inputs
import pytest


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(inputs, "CACHE", tmp_path)
    files = {name: hashlib.sha256(name.encode()).hexdigest() for name in inputs.DIGESTS}
    monkeypatch.setattr(inputs, "DIGESTS", files)
    return tmp_path


def test_build_falls_back_to_verified_api_bytes(cache, monkeypatch):
    requests = []

    def fetch(command):
        url = command[-1]
        requests.append(url)
        if url == inputs.URLS[0]:
            raise subprocess.CalledProcessError(28, command)
        if url == inputs.URLS[1]:
            return b"invalid data"
        assert url.startswith("https://api.github.com/repos/")
        return url.split("?")[0].rsplit("/", 1)[1].encode()

    monkeypatch.setattr(subprocess, "check_output", fetch)
    inputs.prefetch()
    assert requests[::2] == inputs.URLS
    assert len(requests) == 4
    assert inputs._inputs(inputs.URLS) == [name.encode() for name in inputs.DIGESTS]


def test_build_reuses_only_verified_inputs(cache, monkeypatch):
    downloads = cache / "downloads"
    downloads.mkdir()
    first, second = inputs.DIGESTS
    (downloads / first).write_bytes(first.encode())
    (downloads / second).write_bytes(b"corrupt")
    requests = []

    def fetch(command):
        requests.append(command[-1])
        return second.encode()

    monkeypatch.setattr(subprocess, "check_output", fetch)
    inputs.prefetch(downloads)
    assert requests == [inputs.URLS[1]]
    assert inputs._inputs(inputs.URLS) == [first.encode(), second.encode()]
    monkeypatch.setattr(subprocess, "check_output", lambda command: pytest.fail("network"))
    inputs.prefetch(downloads)


def test_build_rejects_corrupt_downloads(cache, monkeypatch):
    monkeypatch.setattr(subprocess, "check_output", lambda command: b"error page")
    with pytest.raises(RuntimeError, match="verified"):
        inputs.prefetch()
    assert not list(cache.iterdir())


def test_cached_inputs_fail_closed(cache, monkeypatch):
    monkeypatch.setattr(subprocess, "check_output", lambda command: pytest.fail("network"))
    manifest = cache / "tests/assets/hunyuan_image3/it2i.jsonl"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"image_files": inputs.URLS}))
    with pytest.raises(FileNotFoundError):
        inputs.check_inputs(cache)
    for name in inputs.DIGESTS:
        (cache / name).write_bytes(name.encode())
    inputs.check_inputs(cache)
    with pytest.raises(ValueError, match="URLs changed"):
        inputs._inputs(inputs.URLS[::-1])
    (cache / name).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        inputs.check_inputs(cache)


def test_only_selected_module_uses_cache():
    module = SimpleNamespace(TEST_IMAGE_URLS=inputs.URLS, download_images=None)
    cleanup = []
    inputs.pytest_collection_modifyitems(
        SimpleNamespace(add_cleanup=cleanup.append), [SimpleNamespace(module=module)],
    )
    assert module.download_images is inputs._cached_images
    cleanup.pop()()
    assert module.download_images is None
