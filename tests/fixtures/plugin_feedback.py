"""Damage one helper or its manifest in an otherwise intact plugin archive."""

import hashlib
import json

from tools.plugins.plugin_bundle import FEEDBACK_SCRIPTS

HELPER_CASES = [
    (damage, name)
    for name in FEEDBACK_SCRIPTS
    for damage in ("missing", "stale", "checksum")
] + [
    ("extra", "obsolete.py"),
    ("missing-digest", "optimization_records.py"),
    ("extra-digest", "obsolete.py"),
]


def damage_feedback_helper(files, scripts, manifest_path, damage, name):
    path = f"{scripts}/{name}"
    manifest = json.loads(files[manifest_path])
    digests = manifest["feedback_files"]
    message = "Unexpected or missing feedback helper"
    if damage == "missing":
        del files[path]
        del digests[name]
    elif damage in ("stale", "extra"):
        files[path] = b"# previous release\n"
        digests[name] = hashlib.sha256(files[path]).hexdigest()
        if damage == "stale":
            message = f"Stale feedback helper: {name}"
    else:
        message = "Plugin feedback helper checksum mismatch"
        if damage == "missing-digest":
            del digests[name]
        elif damage == "extra-digest":
            digests[name] = hashlib.sha256(b"").hexdigest()
        elif damage == "checksum":
            digests[name] = "0" * 64
        else:
            raise ValueError(f"Unknown helper damage: {damage}")
    files[manifest_path] = json.dumps(manifest).encode()
    return message
