"""Freeze scoring on the declared inference device; never select a fallback."""

import re

POLICY = "inference-device-v1"


def canonical(value):
    if not isinstance(value, str) or not re.fullmatch(r"cpu|(?:cuda|npu)(?::[0-9]+)?", value):
        raise ValueError("Inference device must be cpu, cuda[:index] or npu[:index]")
    if value == "cpu":
        return value
    backend, _, index = value.partition(":")
    return backend + ":" + str(int(index or "0"))


def from_profile(profile):
    generation = profile.get("generation")
    if not isinstance(generation, dict) or "device" not in generation:
        raise ValueError("Profile generation.device must declare the actual inference device")
    device = canonical(generation["device"])
    explicit = profile.get("device", "inference")
    if explicit != "inference" and canonical(explicit) != device:
        raise ValueError("Scorer device must match generation.device; remove the legacy device "
                         "override or set it to inference")
    return device


def validate_generation(plan, result):
    if plan.get("scoring_device_policy") == POLICY:
        if canonical(result.get("inference_device")) != plan["device"]:
            raise ValueError("Generated output inference_device differs from the frozen device")


def qualify(plan):
    """Initialize the requested backend in the scoring interpreter before imports."""
    device = canonical(plan["device"])
    if device != from_profile(plan):
        raise ValueError("Frozen scorer and inference devices differ")
    import torch

    backend, _, index = device.partition(":")
    bridge_version = None
    if backend == "npu":
        try:
            import torch_npu
        except ImportError as error:
            raise ValueError("NPU scoring requires torch_npu in --scorer-python") from error
        bridge_version = torch_npu.__version__
    api = None if backend == "cpu" else getattr(torch, backend)
    if api is not None:
        if not api.is_available() or int(index) >= api.device_count():
            raise ValueError("Requested scoring device is unavailable: " + device)
        api.set_device(device)
    # Exercise allocation and execution, not just a driver availability flag.
    probe = torch.ones(1, device=device)
    if str(probe.device) != device or (probe + 1).item() != 2:
        raise ValueError("Scoring device execution probe failed: " + device)
    if api is not None:
        api.synchronize()
    return {"device": device, "backend": backend, "torch": torch.__version__,
            "torch_npu": bridge_version,
            "name": api.get_device_name(int(index)) if api is not None else "cpu"}


# Classic VBench's Swin PatchEmbed forces the convolution onto CPU even when
# the caption model and input are on an accelerator. Audit the original body
# before replacing only that device round trip. Source provenance:
# Vchitect/VBench fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490,
# vbench/third_party/tag2Text/swin_transformer.py (Microsoft, MIT).
SCENE_ADAPTER = "same-device-swin-patch-embed-v1"
SCENE_FORWARD = "d9ed6056fae322a2b10b929293247b00c3d8b3208d8ee9539312fb3dcae59924"


def _patch_embed_forward(self, x):
    _, _, height, width = x.shape
    assert height == self.img_size[0] and width == self.img_size[1], (
        f"Input image size ({height}*{width}) doesn't match model "
        f"({self.img_size[0]}*{self.img_size[1]}).")
    x = self.proj(x).flatten(2).transpose(1, 2)
    return self.norm(x) if self.norm is not None else x


def adapt_scene(patch_embed):
    """Keep the audited Swin projection on its model/input device; idempotent."""
    import ast
    import hashlib
    import inspect
    import textwrap

    if patch_embed.forward is _patch_embed_forward:
        return SCENE_ADAPTER
    source = ast.parse(textwrap.dedent(inspect.getsource(patch_embed.forward)))
    if len(source.body) != 1 or not isinstance(source.body[0], ast.FunctionDef):
        raise ValueError("Unsupported VBench Swin PatchEmbed; audit its source first")
    function = source.body[0]
    # Exclude FunctionDef.type_params, absent on older supported Python versions.
    body = ast.dump(function.args) + ast.dump(ast.Module(body=function.body, type_ignores=[]))
    if hashlib.sha256(body.encode()).hexdigest() != SCENE_FORWARD:
        raise ValueError("Unsupported VBench Swin PatchEmbed; audit its source first")
    patch_embed.forward = _patch_embed_forward
    return SCENE_ADAPTER
