"""Prepare an independent KV protocol and initial project from a trusted vLLM archive."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from inferrsi.harness.records.artifact_primitives import sha256

if __package__:
    from . import kv_precheck, kv_scope, task
else:
    import kv_precheck
    import kv_scope
    import task


def prepare(root, archive, revision):
    """Bind the selected baseline once, before the project is given to the optimizer."""
    profile = task.load(task.HERE / "profile.json")
    profile.update(revision=revision, archive=sha256(archive), edits={})
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory)
        task.extract(archive, source, revision, profile["archive"])
        profile["sources"] = {name: sha256(source / name) for name in profile["sources"]}
        original = source / kv_precheck.SOURCE
        data = original.read_bytes()
        kv_scope.validate(data, data)
        root.mkdir(parents=True, exist_ok=False)
        overlay = root / "project" / kv_precheck.OVERLAY
        overlay.parent.mkdir(parents=True)
        shutil.copyfile(original, overlay)
    protocol = root / "protocol"
    for name in ("kv_precheck.py", "kv_scope.py", "task.py", "replay.py", *profile["files"]):
        target = protocol / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(task.HERE / name, target)
    (protocol / "profile.json").write_text(json.dumps(profile, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("revision", help="Suffix of the vllm-<revision> archive root")
    args = parser.parse_args()
    prepare(args.output, args.archive, args.revision)
