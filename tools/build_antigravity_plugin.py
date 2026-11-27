"""Build a standalone Antigravity plugin archive from the canonical runtime bytes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__:
    from .plugin_bundle import PROJECT, build_bundle
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from plugin_bundle import PROJECT, build_bundle


MAX_SKILL_BODY_BYTES = 24_000


def _skill_body_bytes(skill_md: Path) -> int:
    text = skill_md.read_text(encoding="utf-8")
    parts = text.split("---", 2)
    body = parts[2].lstrip("\r\n") if len(parts) == 3 else text
    return len(body.encode("utf-8"))


def build_plugin(
    output: Path, *, project: Path = PROJECT, release_version: str | None = None,
) -> dict:
    skill_md = project / "plugins/inferrsi/skills/inferrsi/SKILL.md"
    body_bytes = _skill_body_bytes(skill_md)
    if body_bytes > MAX_SKILL_BODY_BYTES:
        raise ValueError(
            f"SKILL.md body is {body_bytes} bytes, exceeding Antigravity's "
            f"{MAX_SKILL_BODY_BYTES}-byte cap"
        )
    return build_bundle(
        output, project=project, release_version=release_version,
        template_path="plugins/inferrsi-antigravity", metadata_file="plugin.json",
        readme="docs/guides/plugins/antigravity-plugin.md",
        shared_content_from="plugins/inferrsi",
        shared_ignore_patterns=("agents",),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=PROJECT / "dist" / "antigravity-plugin",
    )
    parser.add_argument(
        "--release-version",
        help="Require the built runtime version and stamp the ZIP",
    )
    args = parser.parse_args()
    try:
        result = build_plugin(args.output, release_version=args.release_version)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
