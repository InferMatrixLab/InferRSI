"""Verify each indexed safetensors header and payload extent without reading payload bytes."""

import collections
import hashlib
import json
import struct
import sys
from pathlib import Path

SIDE_FILES = (
    "chat_template.jinja",
    "config.json",
    "configuration.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)

root = Path(sys.argv[1])
index = json.loads((root / "model.safetensors.index.json").read_bytes())
files = collections.defaultdict(set)
for key, name in index["weight_map"].items():
    assert Path(name).name == name and name.endswith(".safetensors")
    files[name].add(key)
summary = collections.Counter()
file_sizes = {}
failures = []
for name, expected in sorted(files.items()):
    try:
        shard = root / name
        assert shard.is_file() and not shard.is_symlink(), "not_regular_file"
        size = shard.stat().st_size
        with shard.open("rb") as fd:
            (header_size,) = struct.unpack("<Q", fd.read(8))
            assert 2 <= header_size <= min(size - 8, 64_000_000), "invalid_header_size"
            header = json.loads(fd.read(header_size))
        header.pop("__metadata__", None)
        assert set(header) == expected, "index_header_key_mismatch"
        ranges = sorted(tensor["data_offsets"] for tensor in header.values())
        right = 0
        for begin, end in ranges:
            assert begin == right and end >= begin, "non_contiguous_offsets"
            right = end
        assert 8 + header_size + right == size, "truncated_or_extra_data"
        summary["files"] += 1
        summary["tensors"] += len(header)
        summary["payload_bytes"] += right
        file_sizes[name] = size
    except Exception as exc:
        failures.append([name, type(exc).__name__, str(exc)])

expected_bytes = index.get("metadata", {}).get("total_size")
sidecars = {}
for name in SIDE_FILES:
    data = (root / name).read_bytes()
    sidecars[name] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
result = {
    "manifest_files": len(files),
    "validated": dict(summary),
    "manifest_payload_bytes": expected_bytes,
    "excluded_parts": len(list(root.glob("*.part"))),
    "failures": failures,
    "sidecars": sidecars,
    "file_sizes": file_sizes,
    "payload_checksum_verified": False,
}
print(json.dumps(result, sort_keys=True, indent=2))
sys.exit(bool(failures or expected_bytes != summary["payload_bytes"]))
