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


def prepare(root, archive, revision, *, multi=False, host_modules=None):
    modules = ("kv_precheck.py", "kv_scope.py", "host_effects.py", "task.py", "replay.py")
    sources = [kv_precheck.SOURCE]
    if host_modules is not None and not multi:
        raise ValueError("--host-module requires --multi")
    if multi:
        if __package__:
            from . import host_kv
        else:
            import host_kv
        sources = host_kv.SCOPE if host_modules is None else host_modules
        modules += ("host_kv.py", "pressure.py")
    profile = task.load(task.HERE / "profile.json")
    profile.update(revision=revision, archive=sha256(archive), edits={})
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory)
        task.extract(archive, source, revision, profile["archive"])
        profile["sources"] = {name: sha256(source / name) for name in profile["sources"]}
        if multi:
            profile["host_modules"] = host_kv.host_modules(source, sources)
        else:
            data = (source / kv_precheck.SOURCE).read_bytes()
            kv_scope.validate(data, data)
        root.mkdir(parents=True, exist_ok=False)
        overlay = root / "project" / Path(kv_precheck.OVERLAY).parent
        overlay.mkdir(parents=True)
        for name in sources:
            shutil.copyfile(source / name, overlay / Path(name).name)
    protocol = root / "protocol"
    for name in (*modules, *profile["files"]):
        target = protocol / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(task.HERE / name, target)
    (protocol / "profile.json").write_text(json.dumps(profile, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("revision", help="Suffix of the vllm-<revision> archive root")
    parser.add_argument("--multi", action="store_true")
    parser.add_argument("--host-module", action="append", dest="host_modules",
                        help="Repeat to replace the default --multi modules with archive paths")
    args = parser.parse_args()
    prepare(args.output, args.archive, args.revision,
            multi=args.multi, host_modules=args.host_modules)
