"""A retained Find can be deeper than the Windows legacy path limit."""

import json
from pathlib import Path

import pytest

from inferrsi.knowledge.atomic.generation import filesystem_root
from inferrsi.knowledge.atomic.knowledge_operations import KnowledgeReader, service_body

QUERY = "reproducible diffusion baseline correctness fixed seed end to end benchmark design"
LINK = "references/ninfer-state-and-completion-contracts.md"


@pytest.fixture
def retained(tmp_path):
    reader = KnowledgeReader()
    # Exercise long metadata and attachment paths even with a short pytest base.
    destination = tmp_path / ("campaign/" * 20) / "knowledge/sources/find-1"
    hit, = reader.find(QUERY, backend="cuda", limit=1, retained_source=destination)["items"]
    assert hit["id"] == "inferrsi.common.skills.inference_benchmark_design"
    return reader, hit, destination / hit["id"]


def test_deep_retained_source_preserves_identity_bytes_and_scope(retained):
    reader, hit, root = retained
    record = json.loads((filesystem_root(root) / "record.json").read_bytes())
    for resource in (None, LINK):
        path, raw, _ = service_body(record, resource)
        pages = []
        next_range = None
        while True:
            view, _ = reader.read_hit(hit, retained_source=root, resource=resource,
                                      byte_range=next_range)
            assert view["content_resource"] == path
            assert view["revision"] == hit["revision"] == record["sources"][0]["commit"]
            pages.append(view["content"])
            next_range = view.get("next_byte_range")
            if not next_range:
                break
        assert "".join(pages).encode() == raw

    for field in ("id", "revision"):
        with pytest.raises(ValueError, match="does not match this Find"):
            reader.read_hit({**hit, field: "different"}, retained_source=root)
    for resource in ("/outside", "C:/outside", "../../../../../../outside"):
        with pytest.raises(ValueError, match="Unsafe bundle path"):
            reader.read_hit(hit, retained_source=root, resource=resource)


def test_failed_retention_leaves_existing_snapshot_and_no_staging(retained):
    reader, hit, root = retained
    with pytest.raises(OSError):
        reader.find(QUERY, backend="cuda", limit=1, retained_source=root.parent)
    snapshot = filesystem_root(root.parent)
    assert list(snapshot.parent.iterdir()) == [snapshot]
    assert reader.read_hit(hit, retained_source=root)[0]["revision"] == hit["revision"]


@pytest.mark.parametrize("directory", [False, True], ids=["attachment", "parent"])
def test_deep_retained_source_rejects_links(retained, directory):
    reader, hit, root = retained
    attachment = filesystem_root(root) / Path(hit["body_resource"]).parent / LINK
    node = attachment.parent if directory else attachment
    original = node.rename(node.with_name("original"))
    try:
        node.symlink_to(original, target_is_directory=directory)
    except OSError as error:
        if getattr(error, "winerror", None) == 1314:
            pytest.skip("Creating symlinks requires a Windows privilege")
        raise
    with pytest.raises(ValueError, match="Symbolic knowledge resource"):
        reader.read_hit(hit, retained_source=root, resource=LINK)
