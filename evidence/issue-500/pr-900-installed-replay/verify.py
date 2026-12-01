"""Verify the integrity and acceptance semantics of the PR #900 review ZIP."""
import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import subprocess
from zipfile import ZipFile


CALLS = ("find", "group-exact", "group-under")
STREAMS = ("stdout", "stderr")
CASE_BUDGETS = {
    "package:sglang_omni.common.audio.serving_and_streaming_quality": 5778,
    "package:sglang_omni.common.omni.extension_lifecycle_validation": 5678,
    "package:sglang_omni.common.omni.pipeline_state_and_transport": 5762,
    "package:vllm_omni.common.audio.streaming_serving_measurement": 4735,
    "package:vllm_omni.common.diffusion.step_state_and_output_validation": 7320,
    "package:vllm_omni.common.omni.stage_ownership_and_search": 4766,
}
TARGET_PINS = {
    "7346218e8509939735692c0376f9a8adb81df5a2": (
        "e03db46ef0e6b560784355badc114c728adde7d6", "bbc5aca7f620cf3566374329f138de9e3eb708e7", "available"),
    "eb24416a1dec036d3a1ff8110c8fa8c6f715a252": (
        "688bd2b9d3f8c9a10ffb56a6d8a7d825f75061f3", "9fd41068702e657902972641b4648626d73151c1", "complete"),
}
HEAD = "acb7cd755d4176909d774c7214f2518d1c8df466"
REPO = "https://github.com/InferMatrixLab/InferRSI"
FROZEN_SOURCE = "e2f3be102c66c358803ed2186ed67bf627ebcbdf"


def fingerprint(raw):
    return {"bytes": len(raw), "sha256": sha256(raw).hexdigest()}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def git(directory, *args):
    return subprocess.check_output(["git", "-C", str(directory), *args])


def load_checked(archive, receipt):
    raw = archive.read(receipt["path"])
    check(fingerprint(raw) == {key: receipt[key] for key in ("bytes", "sha256")},
          f"stream or manifest fingerprint mismatch: {receipt['path']}")
    return raw


def verify_archive_checksums(archive):
    paths = archive.namelist()
    check(len(set(paths)) == len(paths), "duplicate archive entries")
    for name in paths:
        path = PurePosixPath(name)
        check(not path.is_absolute() and ".." not in path.parts and ":" not in name and "\\" not in name,
              f"nonportable archive entry: {name}")
    entries = {}
    for line in archive.read("SHA256SUMS").decode("ascii").splitlines():
        expected, path = line.split("  ", 1)
        check(path not in entries, f"duplicate checksum entry: {path}")
        entries[path] = expected
    check(set(paths) == set(entries) | {"SHA256SUMS"}, "incomplete or extra checksum entries")
    for path, expected in entries.items():
        check(fingerprint(archive.read(path))["sha256"] == expected, f"archive checksum mismatch: {path}")


def verify_seal(archive, target):
    raw = load_checked(archive, target["installed_manifest"])
    seal = json.loads(raw)
    generation = seal.pop("generation")
    canonical = json.dumps(seal, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    check(generation == target["generation"] == f"sha256:{sha256(canonical).hexdigest()}",
          "installed manifest generation mismatch")
    check(seal["format"] == 2 and len(seal["files"]) + 1 == target["sealed_files"],
          "installed manifest inventory mismatch")
    return seal


def verify_assets(group, row, seal, git_directory):
    expected_assets = [row["attachment"], row["record"]]
    delivered = group["receipt"]["delivered"]
    check(delivered == expected_assets, f"wrong delivery order or provenance: {row['ref']}")
    check(len(group["bodies"]) == 2 and delivered[1]["resource"] == "record.json",
          f"expected exactly attachment and record.json: {row['ref']}")
    for asset, body in zip(delivered, group["bodies"], strict=True):
        raw = body["text"].encode("utf-8")
        check(fingerprint(raw) == {key: asset[key] for key in ("bytes", "sha256")},
              f"bad raw asset bytes: {asset['ref']}")
        origin = asset["source"]
        check(origin == {
            "commit": FROZEN_SOURCE, "path": asset["source_path"], "repo": REPO,
            "sha256": asset["sha256"], "type": "git",
        }, f"unexpected source receipt: {asset['ref']}")
        check(asset["source_range_verification"] == "verified_at_build"
              and asset["source_byte_range"] == [0, len(raw)] and asset["source_sha256"] == asset["sha256"],
              f"unexpected source range: {asset['ref']}")
        entry = seal["entries"][asset["ref"]]
        path = entry["manifest"].removesuffix(".json") + "/" + asset["resource"]
        check(entry["revision"] == asset["revision"] and seal["files"][path] == asset["sha256"],
              f"asset disagrees with installed seal: {asset['ref']}")
        if git_directory is not None:
            check(raw == git(git_directory, "cat-file", "blob", f"{FROZEN_SOURCE}:{origin['path']}"),
                  f"asset differs from its source Git blob: {asset['ref']}")


def verify_case(archive, target, row, seal, git_directory):
    ref = row["ref"]
    pin = row["find_pin"]
    budget = CASE_BUDGETS[ref]
    check(row["budget_exact"] == budget and row["budget_under"] == budget - 1, f"wrong budget: {ref}")
    check(seal["entries"][ref]["revision"] == pin, f"Find pin absent from installed seal: {ref}")
    check(set(row["calls"]) == set(CALLS), f"wrong call inventory: {ref}")
    captured = {}
    for kind in CALLS:
        call = row["calls"][kind]
        check(call["exit"] == 0 and call["argv"][0] == "inferrsi" and call["stdin_required"] is False,
              f"bad execution receipt: {ref} {kind}")
        output = load_checked(archive, call["stdout"])
        check(load_checked(archive, call["stderr"]) == b"", f"unexpected stderr: {ref} {kind}")
        data = json.loads(output)
        check(data["knowledge_generation"] == target["generation"], f"wrong generation: {ref} {kind}")
        captured[kind] = data
    find = captured["find"]
    expected_find = ["inferrsi", "find", find["query"], "--kinds", "record",
                     "--decision-cards", "--no-external", "--limit", "20", "--json"]
    check(row["calls"]["find"]["argv"] == expected_find, f"unexpected Find argv: {ref}")
    top = find["items"][0]
    check(top["id"] == ref.removeprefix("package:") and top["kind"] == "record"
          and top["source_location"] == "installed" and row["find_rank"] == 1
          and top["read_args"][:4] == ["read", ref, "--revision", pin],
          f"wrong rank-one installed Find pin: {ref}")
    card = top["decision_card"]
    check((card["ref"], card["revision"], card["status"]) == (ref, pin, target["expected_find_status"]),
          f"wrong decision card: {ref}")
    for kind, limit in (("group-exact", budget), ("group-under", budget - 1)):
        expected_read = ["inferrsi", "read", ref, "--revision", pin, "--layer", "L3", "--max-bytes", str(limit)]
        check(row["calls"][kind]["argv"] == expected_read, f"unexpected Read argv: {ref} {kind}")
        data = captured[kind]
        selection = data["receipt"]["selection"]
        check((data["ref"], data["revision"], selection["ref"], selection["revision"], selection["layer"])
              == (ref, pin, ref, pin, "L3"), f"wrong pinned Read selection: {ref} {kind}")
        check(data["status"] == data["receipt"]["status"] == row["calls"][kind]["outcome"],
              f"Read outcome differs from execution receipt: {ref} {kind}")
    exact = captured["group-exact"]
    check(exact["status"] == "delivered" and exact["receipt"]["body_bytes"] == budget
          and sum(asset["bytes"] for asset in exact["receipt"]["delivered"]) == budget,
          f"wrong exact-budget delivery: {ref}")
    verify_assets(exact, row, seal, git_directory)
    under = captured["group-under"]
    check(under["status"] == "over_budget" and under["receipt"]["required_bytes"] == budget
          and under["receipt"]["body_bytes"] == 0 and under["receipt"]["delivered"] == under["bodies"] == [],
          f"one-byte-short Read returned unexpected data: {ref}")


def verify(zip_path, git_directory=None):
    with ZipFile(zip_path) as archive:
        verify_archive_checksums(archive)
        receipt = json.loads(archive.read("evidence.json"))
        targets = receipt["targets"]
        check(len(targets) == 2 and {t["base"] for t in targets} == set(TARGET_PINS), "wrong target set")
        for target in targets:
            commit, tree, status = TARGET_PINS[target["base"]]
            check((target["commit"], target["tree"], target["expected_find_status"], target["head"])
                  == (commit, tree, status, HEAD), "target pins disagree with the reviewed replay")
            if git_directory is not None:
                pins = git(git_directory, "show", "-s", "--format=%T %P", commit).decode().split()
                check(pins == [tree, target["base"], HEAD], "checkout has unexpected tree or commit parents")
            seal = verify_seal(archive, target)
            rows = target["rows"]
            check(len(rows) == 6 and {row["ref"] for row in rows} == set(CASE_BUDGETS), "wrong Record set")
            for row in rows:
                verify_case(archive, target, row, seal, git_directory)
            print(f"{tree} {status}: 6/6 Record journeys, 18/18 calls, 36/36 streams")
        print("Verified both installed manifests and 36/36 calls (72 streams).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_path", type=Path)
    parser.add_argument("--git", type=Path, help="local repository containing both target commits and v0.3.4")
    arguments = parser.parse_args()
    verify(arguments.zip_path, arguments.git)
