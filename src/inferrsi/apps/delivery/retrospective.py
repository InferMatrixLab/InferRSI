"""Private, caller-reviewed notes kept outside the campaign and its fixed delivery."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from ...harness.records.evidence import bounded_record_bytes
from ..storage import archive
from . import _read_bundle, _safe_root
from .schema import decode, encode
from .snapshot import MAX_DOCUMENT_BYTES


def fixed_delivery(directory, index_sha256):
    """The index pins the exact result and both reports, even for a reused export ID."""
    result, index, raw = _read_bundle(directory)
    if sha256(raw).hexdigest() != index_sha256:
        raise ValueError("Different delivery artifact index")
    archive.validate_output_id(index["export_id"])
    if result["campaign"].get("plan_ref") != "source:plan.json":
        raise ValueError("A managed campaign delivery is required")
    entries = {entry["id"]: entry for entry in index["artifacts"]}
    result_entry = entries.get("bundle:campaign-result.json", {})
    if (
        result_entry.get("location_kind") != "bundle"
        or result_entry.get("location") != "campaign-result.json"
    ):
        raise ValueError("Missing delivery result binding")
    return (
        result,
        entries,
        {
            "export_id": index["export_id"],
            "index_sha256": index_sha256,
            "result_sha256": result_entry["sha256"],
        },
    )


def manifest(text, delivery, citations):
    return {
        "schema_id": "inferrsi.private-retrospective",
        "schema_version": 1,
        "reviewed_by_caller": True,
        "text_sha256": sha256(text.encode("utf-8")).hexdigest(),
        "delivery": delivery,
        "citations": citations,
    }


def write_version(output, text, document, *, campaign, bundle):
    """Publish both files together. The returned digest belongs with the caller."""
    output = _safe_root(output).resolve()
    if output.exists():
        raise FileExistsError("Retrospective destination already exists")
    for source in (campaign, bundle):
        if output.is_relative_to(Path(source).resolve()):
            raise ValueError("Retrospective output must be outside both inputs")
    body, raw = text.encode("utf-8"), encode(document)
    if max(len(raw), len(body)) > MAX_DOCUMENT_BYTES:
        raise ValueError("Retrospective exceeds the document limit")
    version = sha256(raw).hexdigest()
    with TemporaryDirectory(prefix=".review-", dir=output.parent) as temporary:
        staging = Path(temporary)
        archive._write_file(staging / "retrospective.md", body)
        archive._write_file(staging / "citations.json", raw)
        archive._sync_directory(staging)
        archive.publish_directory(staging, output)
        try:
            archive._sync_directory(output.parent)
        except OSError:
            return {"version": version, "status": "uncertain"}
    return {"version": version, "status": "published"}


def read_version(directory, version):
    """Require a caller-held version, never trust a checksum beside mutable files."""
    directory = _safe_root(directory)
    raw, _ = bounded_record_bytes(directory, "citations.json", MAX_DOCUMENT_BYTES)
    if raw is None or sha256(raw).hexdigest() != version:
        raise ValueError("Missing or changed retrospective manifest")
    document = decode(raw)
    if (
        not isinstance(document, dict)
        or document.get("schema_id") != "inferrsi.private-retrospective"
        or document.get("schema_version") != 1
        or document.get("reviewed_by_caller") is not True
        or not isinstance(document.get("citations"), list)
        or not isinstance(document.get("delivery"), dict)
    ):
        raise ValueError("Invalid retrospective manifest")
    body, _ = bounded_record_bytes(directory, "retrospective.md", MAX_DOCUMENT_BYTES)
    if body is None or sha256(body).hexdigest() != document.get("text_sha256"):
        raise ValueError("Missing or changed retrospective text")
    return body.decode("utf-8"), document
