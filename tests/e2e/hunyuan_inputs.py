"""Cache the two upstream HunyuanImage IT2I inputs and serve them to the frozen test."""

import hashlib
import json
import subprocess
from io import BytesIO
from pathlib import Path

CACHE = Path("/opt/inferrsi/hunyuan-inputs")
REPO = "Tencent-Hunyuan/HunyuanImage-3.0"
ASSETS = "assets/demo_instruct_imgs"
DIGESTS = {
    "input_1_0.png": "4cbc1e8e1fc9757e2e96ab2871e77461edfec374a743e0301f829d383395d913",
    "input_1_1.png": "fd1ba82af0f6374c52cfd412f142817a9b1516ab769d7b05eb6774201e8ff3d6",
}
URLS = [f"https://raw.githubusercontent.com/{REPO}/main/{ASSETS}/{name}" for name in DIGESTS]


def _verify(name, data):
    if hashlib.sha256(data).hexdigest() != DIGESTS[name]:
        raise ValueError(f"HunyuanImage input checksum mismatch: {name}")
    return data


def prefetch(download_cache=None):
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, raw in zip(DIGESTS, URLS):
        cached = download_cache / name if download_cache is not None else None
        if cached is not None and cached.is_file():
            data = cached.read_bytes()
            if hashlib.sha256(data).hexdigest() == DIGESTS[name]:
                (CACHE / name).write_bytes(data)
                continue
        api = f"https://api.github.com/repos/{REPO}/contents/{ASSETS}/{name}?ref=main"
        for url in (raw, api):
            try:
                data = subprocess.check_output([
                    "curl", "-q", "-fsSL", "--proto", "=https", "--connect-timeout", "10",
                    "--max-time", "45", "--retry", "1", "--max-filesize", "4194304",
                    "-H", "Accept: application/vnd.github.raw+json", url,
                ])
                _verify(name, data)
            except (subprocess.CalledProcessError, ValueError) as error:
                if url == api:
                    raise RuntimeError(f"Cannot fetch verified input: {name}") from error
                print(f"Retrying {name} via the GitHub Contents API", flush=True)
                continue
            if cached is not None:
                cached.write_bytes(data)
            (CACHE / name).write_bytes(data)
            break


def _inputs(urls):
    if urls != URLS:
        raise ValueError("HunyuanImage input URLs changed; review the cached images")
    return [_verify(name, (CACHE / name).read_bytes()) for name in DIGESTS]


def check_inputs(suite):
    manifest = suite / "tests/assets/hunyuan_image3/it2i.jsonl"
    _inputs(json.loads(manifest.read_bytes())["image_files"])


def _cached_images(urls):
    from PIL import Image

    return [Image.open(BytesIO(data)).convert("RGB") for data in _inputs(urls)]


def pytest_collection_modifyitems(config, items):
    # Only replace transport in the selected test module. Keep its reference and scoring intact.
    import pytest

    item, = items
    module = item.module
    if module.TEST_IMAGE_URLS != URLS:
        raise ValueError("Unexpected HunyuanImage test inputs")
    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)
    patch.setattr(module, "download_images", _cached_images)


if __name__ == "__main__":
    prefetch(Path("/var/cache/hunyuan-inputs"))
