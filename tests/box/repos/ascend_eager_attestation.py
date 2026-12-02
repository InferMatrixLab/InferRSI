"""Bind external qualification inputs to Docker ownership and measured model files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
from pathlib import Path

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_REVISION = re.compile(r"[0-9a-f]{40}\Z")
_CONTAINER = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*\Z")
_REQUIRED_FILES = {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"}
_SHARD_INDEX = "model.safetensors.index.json"
_SHARDED_REQUIRED_FILES = (_REQUIRED_FILES - {"model.safetensors"}) | {_SHARD_INDEX}
_IGNORED_SIDECARS = {"verified-source.json"}


def eager_config(model, vllm_root, ascend_root, versions, *, max_tokens, engine_overrides=None):
    from inferrsi.box.repos.vllm_ascend import VllmAscendConfig

    base_engine_args = {
        "dtype": "bfloat16",
        "enforce_eager": True,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 1,
        "enable_expert_parallel": False,
        "distributed_executor_backend": "mp",
        "max_model_len": 512,
        "max_num_batched_tokens": 512,
        "max_num_seqs": 2,
        "gpu_memory_utilization": 0.2,
        "enable_prefix_caching": True,
        "enable_lora": False,
        "seed": 1024,
        "disable_log_stats": True,
    }
    if engine_overrides:
        base_engine_args.update(engine_overrides)
    return VllmAscendConfig(
        model=model,
        engine_args=base_engine_args,
        default_sampling_params={
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "ignore_eos": True,
        },
        use_v2_model_runner=True,
        source_roots={"vllm": str(vllm_root), "vllm_ascend": str(ascend_root)},
        expected_versions=versions,
    )

def reject_model_redirect():
    if os.environ.get("VLLM_MODEL_REDIRECT_PATH"):
        raise ValueError("qualification has unsupported local model overrides")


def verify_model_inputs(model, config):
    require(
        config.model == model and config.tokenizer == model
        and config.hf_config_path in (None, model) and config.trust_remote_code is False,
        "live engine input differs from the attested mount",
    )


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _digest(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _image_id(value: object) -> bool:
    return isinstance(value, str) and value.startswith("sha256:") and _digest(value[7:])


def model_content_identity(files: dict) -> str:
    """Identify every measured file by name, SHA-256, and size in canonical JSON."""
    raw = json.dumps(
        files, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def load_inputs(path: Path, expected_sha256: str, *, sharded: bool = False) -> dict:
    raw = path.read_bytes()
    require(_digest(expected_sha256), "input attestation requires a SHA256 pin")
    require(hashlib.sha256(raw).hexdigest() == expected_sha256, "input attestation digest differs")
    value = json.loads(raw)
    require(isinstance(value, dict), "invalid input attestation")
    require(
        set(value) == {"image_id", "oci_manifest", "model_revision", "files"},
        "unexpected input fields",
    )
    manifests = value["oci_manifest"]
    revision = value["model_revision"]
    require(
        _image_id(value["image_id"])
        and (
            _image_id(revision)
            if sharded
            else isinstance(revision, str) and _REVISION.fullmatch(revision) is not None
        )
        and isinstance(manifests, list)
        and bool(manifests)
        and all(
            isinstance(item, str)
            and item.partition("@")[0]
            and _image_id(item.partition("@")[2])
            for item in manifests
        )
        and len(set(manifests)) == len(manifests),
        "input attestation needs an immutable image ID, OCI manifests and model revision",
    )
    files = value["files"]
    require(
        isinstance(files, dict)
        and (_SHARDED_REQUIRED_FILES if sharded else _REQUIRED_FILES) <= files.keys(),
        "missing required model files",
    )
    for name, artifact in files.items():
        require(
            name not in {"", ".", ".."}
            and Path(name).name == name
            and isinstance(artifact, dict)
            and set(artifact) == {"sha256", "size"}
            and _digest(artifact["sha256"])
            and type(artifact["size"]) is int
            and artifact["size"] > 0,
            "invalid model file attestation",
        )
    if sharded:
        require(
            revision == model_content_identity(files),
            "sharded model content identity differs from the attested file map",
        )
    return {"attestation_sha256": expected_sha256, **value}


def verify_model(directory: Path, files: dict, *, sharded: bool = False) -> None:
    require(directory.is_dir(), "missing mounted model directory")
    ignored = frozenset() if sharded else _IGNORED_SIDECARS
    require(
        {path.name for path in directory.iterdir()} - ignored == files.keys(),
        "mounted model contains missing or unpinned files",
    )
    for name, artifact in sorted(files.items()):
        path = directory / name
        require(
            not path.is_symlink() and path.is_file(), "model file must be a direct regular file"
        )
        require(path.stat().st_size == artifact["size"], f"model size mismatch for {name}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b""):
                digest.update(block)
        require(digest.hexdigest() == artifact["sha256"], f"model digest mismatch for {name}")
    if sharded:
        require(_SHARD_INDEX in files, "sharded model requires a pinned index")
        index = json.loads((directory / _SHARD_INDEX).read_bytes())
        indexed = index.get("weight_map") if isinstance(index, dict) else None
        require(isinstance(indexed, dict) and bool(indexed), "missing indexed model shards")
        require(
            all(
                isinstance(name, str) and name.endswith(".safetensors") and name in files
                for name in indexed.values()
            ),
            "model index names an unpinned shard",
        )


def owner_proof(
    inputs: dict,
    container: dict,
    image: dict,
    model_mount: str,
    *,
    sharded: bool = False,
) -> dict:
    """Accept only Docker inspect results for the single owned container."""
    container_id = container["Id"]
    require(_digest(container_id), "invalid owned container ID")
    require(
        container["Config"]["Hostname"] == container_id[:12],
        "owned container needs its default hostname",
    )
    require(
        container["State"]["Status"] == "created", "inspect the owned container before starting it"
    )
    require(
        container["Image"] == image["Id"] == inputs["image_id"], "owned container image ID differs"
    )
    require(
        set(inputs["oci_manifest"]) <= set(image["RepoDigests"] or []),
        "local image has different OCI manifests",
    )
    model_mounts = [mount for mount in container["Mounts"] if mount["Destination"] == model_mount]
    require(len(model_mounts) == 1, "expected exactly one owned model mount")
    mount = model_mounts[0]
    require(
        mount["Type"] == "bind" and mount["RW"] is False,
        "model must be an owned read-only bind mount",
    )
    verify_model(Path(mount["Source"]), inputs["files"], sharded=sharded)
    return {
        "attestation_sha256": inputs["attestation_sha256"],
        "image_id": image["Id"],
        "oci_manifest": inputs["oci_manifest"],
        "container_id": container_id,
        "model_mount": model_mount,
    }


def verify_mounted_inputs(inputs: dict, proof_path: Path, model: Path, *, sharded: bool = False):
    proof = json.loads(proof_path.read_bytes())
    require(
        isinstance(proof, dict)
        and set(proof)
        == {"attestation_sha256", "image_id", "oci_manifest", "container_id", "model_mount"},
        "missing Docker owner proof",
    )
    require(
        proof["attestation_sha256"] == inputs["attestation_sha256"]
        and proof["image_id"] == inputs["image_id"]
        and proof["oci_manifest"] == inputs["oci_manifest"]
        and _digest(proof["container_id"])
        and socket.gethostname() == proof["container_id"][:12]
        and str(model) == proof["model_mount"],
        "mounted inputs do not match the inspected container and input attestation",
    )
    verify_model(model, inputs["files"], sharded=sharded)
    return {
        key: proof[key]
        for key in ("container_id", "image_id", "oci_manifest", "attestation_sha256")
    }


def _inspect(prefix: list[str], *arguments: str) -> dict:
    result = subprocess.run([*prefix, *arguments], check=True, capture_output=True, text=True)
    values = json.loads(result.stdout)
    require(
        isinstance(values, list) and len(values) == 1, "Docker inspect did not return one object"
    )
    return values[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--container", required=True)
    parser.add_argument("--model-mount", required=True)
    parser.add_argument("--sharded-model", action="store_true")
    parser.add_argument("--input-attestation", type=Path, required=True)
    parser.add_argument("--attestation-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sudo", action="store_true")
    args = parser.parse_args()
    require(_CONTAINER.fullmatch(args.container) is not None, "invalid container name or ID")
    require(Path(args.model_mount).is_absolute(), "model mount must be an absolute container path")
    inputs = load_inputs(
        args.input_attestation, args.attestation_sha256, sharded=args.sharded_model
    )
    docker = ["sudo", "-n", "docker"] if args.sudo else ["docker"]
    container = _inspect(docker, "inspect", "--type", "container", args.container)
    require(container["Image"] == inputs["image_id"], "owned container uses an unexpected image")
    image = _inspect(docker, "image", "inspect", container["Image"])
    proof = owner_proof(inputs, container, image, args.model_mount, sharded=args.sharded_model)
    args.output.write_text(json.dumps(proof, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
