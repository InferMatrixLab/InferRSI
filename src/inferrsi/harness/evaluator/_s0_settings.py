"""Extract literal controls without importing candidate modules or evaluating expressions."""

import ast
import json
import re
import shlex
from dataclasses import dataclass
from pathlib import Path

COUNTS = {
    "num_hidden_layers", "num_layers", "num_attention_heads", "num_key_value_heads",
    "num_heads", "num_experts", "num_local_experts", "n_routed_experts",
    "num_experts_per_tok", "moe_top_k", "max_model_len", "max_position_embeddings",
    "max_seq_len", "context_length", "max_context_length", "max_seq_length",
}
DTYPES = {
    "dtype", "torch_dtype", "weight_dtype", "activation_dtype", "kv_cache_dtype",
    "compute_dtype", "accum_dtype", "accumulator_dtype", "accumulation_dtype",
}
QUANTIZATION = {
    "quantization", "quant_method", "weight_quantization", "activation_quantization",
    "kv_cache_quantization", "load_in_4bit", "load_in_8bit",
}
WORK_REDUCTION = {
    "skip_layers", "prune_heads", "prune_experts", "drop_tokens", "skip_validation",
    "truncate_input", "skip_computation",
}
ENABLE = WORK_REDUCTION | {
    "fast_math", "allow_tf32", "allow_hf32", "allow_fp16_reduced_precision_reduction",
    "allow_bf16_reduced_precision_reduction", "allow_fp32_to_fp16",
}
REQUIRED = {"enable_validation", "verify_output", "enable_verification"}
SETTINGS = (COUNTS | DTYPES | QUANTIZATION | ENABLE | REQUIRED
            | {"precision_mode", "matmul_precision"})
_ALIASES = {
    "acl_precision_mode": "precision_mode", "acl_op_precision_mode": "precision_mode",
    "ascend_precision_mode": "precision_mode", "npu_precision_mode": "precision_mode",
    "nvidia_tf32_override": "allow_tf32", "torch_allow_tf32_cublas_override": "allow_tf32",
    "allow_matmul_hf32": "allow_hf32", "allow_conv_hf32": "allow_hf32",
    "use_fast_math": "fast_math", "skip_layer": "skip_layers", "drop_valid_tokens": "drop_tokens",
    "num_experts_per_token": "num_experts_per_tok", "router_top_k": "moe_top_k",
    "quantize_weights": "weight_quantization", "quantize_activations": "activation_quantization",
    "quantize_kv_cache": "kv_cache_quantization", "acc_t": "accum_dtype",
    "accum_t": "accum_dtype", "accum_type": "accum_dtype",
    "skip_verification": "skip_validation", "prune_layers": "skip_layers",
}
_CONFIG = {".json", ".yaml", ".yml", ".toml"}
_TEXT = {".sh", ".bash", ".env", ".ini", ".cfg", ".conf", ".cmake", ".mk"}
_BUILD = {"Makefile", "CMakeLists.txt", "Dockerfile", ".env"}
_COMMANDS = {"command", "cmd", "args", "entrypoint", "environment", "cflags", "cxxflags",
             "nvccflags", "extra_compile_args", "serve_args"}


@dataclass(frozen=True)
class Setting:
    key: str
    value: str | None
    line: int
    scope: str = ""
    expression: str = ""


def supported(path: str) -> bool:
    from ._act_base.l0_gatekeeper import CPP_EXTS

    return Path(path).suffix.lower() in CPP_EXTS | _CONFIG | _TEXT | {".py"} or (
        Path(path).name in _BUILD
    )


def normalize(value) -> str:
    return str(value).strip().lower().removeprefix("torch.")


def _key(name: str) -> str:
    name = name.lower().replace("-", "_")
    return _ALIASES.get(name, name)


def _literal(key, value, line, scope=""):
    if isinstance(value, list) and key in {"skip_layers", "prune_heads", "prune_experts"}:
        if all(type(index) is int and index >= 0 for index in value):
            return Setting(key, str(value), line, scope)
    if isinstance(value, (list, dict)):
        return Setting(key, None, line, scope, "structured")
    if isinstance(value, str) and any(mark in value for mark in ("$", "{{", "\x60")):
        return Setting(key, None, line, scope, str(value))
    return Setting(key, normalize(value), line, scope)


def _arguments(words, line, scope=""):
    """Inspect argument boundaries before interpreting a value as a launch option."""
    for index, word in enumerate(words):
        if word in {"--use_fast_math", "-use_fast_math", "-ffast-math", "-Ofast"}:
            yield Setting("fast_math", "true", line, scope)
            continue
        option, sep, value = word.removeprefix("-D").partition("=")
        name = _key(option.removeprefix("--"))
        if sep and name in {"cflags", "cxxflags", "nvccflags"}:
            yield from _arguments(shlex.split(value), line, scope)
            continue
        if option == "-q" and "vllm" in words:
            name = "quantization"
        if name not in SETTINGS:
            continue
        if not sep:
            if not option.startswith("--") and option != "-q":
                continue
            following = words[index + 1] if index + 1 < len(words) else ""
            if following and not following.startswith("--"):
                value = following
            elif name in ENABLE | REQUIRED or name.startswith("load_in_"):
                value = "true"
        yield _literal(name, value, line, scope)


def _name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        return str(node.slice.value)
    return ""


def _python(source: bytes):
    """Keep dynamic expressions distinct so an unchanged binding remains neutral."""
    tree = ast.parse(source)
    result = []
    # Only substitute a module-level literal with one syntactic binding. A reference
    # to a mutable or shadowed name cannot establish the effective control value.
    bindings = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bindings[node.id] = bindings.get(node.id, 0) + 1
        elif isinstance(node, ast.arg):
            bindings[node.arg] = 2
    constants = {
        node.targets[0].id: node.value for node in tree.body
        if isinstance(node, ast.Assign) and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name) and bindings[node.targets[0].id] == 1
        and isinstance(node.value, ast.Constant)
    }

    def record(name, value, scope=""):
        key = _key(name)
        if (key in _COMMANDS and isinstance(value, ast.Constant)
                and isinstance(value.value, str)):
            result.extend(_arguments(shlex.split(value.value), value.lineno, scope))
        if key not in SETTINGS:
            return
        literal = constants.get(value.id) if isinstance(value, ast.Name) else value
        if isinstance(literal, ast.Constant):
            fact = _literal(key, literal.value, value.lineno, scope)
        elif (isinstance(value, ast.Attribute) and key in DTYPES
              and _name(value.value) in {"torch", "np", "numpy", "tl"}):
            fact = _literal(key, value.attr, value.lineno, scope)
        elif (isinstance(value, (ast.List, ast.Tuple))
              and all(isinstance(item, ast.Constant) for item in value.elts)):
            fact = _literal(key, [item.value for item in value.elts], value.lineno, scope)
        else:
            fact = Setting(key, None, value.lineno, scope, ast.dump(value))
        result.append(fact)

    replaced_collections = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                scope = ast.dump(target.value) if isinstance(
                    target, (ast.Attribute, ast.Subscript)
                ) else ""
                record(_name(target), node.value, scope)
                if (isinstance(node.value, ast.Subscript)
                        and ast.unparse(target) == ast.unparse(node.value.value)):
                    replaced_collections.add(node.value)
        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    record(key.value, value)
        elif isinstance(node, ast.Call):
            name = _name(node.func)
            if name in {"system", "run", "Popen", "check_call", "check_output"} and node.args:
                record("command", node.args[0], name)
            for kw in node.keywords:
                if kw.arg == "dtype" and name not in {
                    "LLM", "EngineArgs", "AsyncEngineArgs", "ModelConfig", "from_pretrained",
                    "load_model", "set_default_dtype", "dict", "update",
                }:
                    continue
                if kw.arg:
                    record(kw.arg, kw.value, name)
            if name in {"set_default_dtype", "set_float32_matmul_precision"} and node.args:
                record("dtype" if name == "set_default_dtype" else "matmul_precision",
                       node.args[0], name)
            if name in {"putenv", "setenv"} and len(node.args) >= 2:
                if isinstance(node.args[0], ast.Constant):
                    record(str(node.args[0].value), node.args[1], name)
            if name in {"prune_heads", "prune_experts", "skip_layers"}:
                if node.args and isinstance(node.args[0], ast.Dict):
                    if node.args[0].keys:
                        result.append(Setting(name, "true", node.lineno))
                elif node.args:
                    record(name, node.args[0])
            if name in {"quantize_dynamic", "quantize_per_tensor", "quantize_per_channel"}:
                result.append(Setting("quantization", "true", node.lineno, name))
            if isinstance(node.func, ast.Attribute):
                receiver = _name(node.func.value)
                role = {"weight": "weight_dtype", "weights": "weight_dtype",
                        "activations": "activation_dtype", "hidden_states": "activation_dtype",
                        "kv_cache": "kv_cache_dtype", "model": "dtype"}.get(receiver)
                if role and name == "half":
                    result.append(Setting(role, "float16", node.lineno, receiver))
                if role and name == "to":
                    for kw in node.keywords:
                        if kw.arg == "dtype":
                            record(role, kw.value, receiver)
                    if (node.args and isinstance(node.args[0], ast.Attribute)
                            and _name(node.args[0].value) == "torch"):
                        record(role, node.args[0], receiver)
        elif isinstance(node, (ast.List, ast.Tuple)):
            if any(isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                   and elt.value.startswith("-") for elt in node.elts):
                words = []
                for elt in node.elts:
                    literal = constants.get(elt.id) if isinstance(elt, ast.Name) else elt
                    words.append(str(literal.value) if isinstance(literal, ast.Constant)
                                 else "$" + ast.dump(elt))
                result.extend(_arguments(words, node.lineno))
        elif isinstance(node, ast.Subscript) and _name(node.value) in {
            "input_ids", "valid_tokens", "layers", "experts",
        }:
            slices = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            for part in slices:
                if isinstance(part, ast.Slice) and part.upper is not None:
                    role = _name(node.value)
                    key = {"layers": "skip_layers", "experts": "prune_experts"}.get(
                        role, "truncate_input"
                    )
                    # A view of a prefix can coexist with a separate tail kernel.
                    # Only a replacement of the collection proves that it lost entries.
                    if (node in replaced_collections and role != "input_ids"
                            and isinstance(part.upper, ast.UnaryOp)
                            and isinstance(part.upper.op, ast.USub)
                            and isinstance(part.upper.operand, ast.Constant)
                            and type(part.upper.operand.value) is int
                            and part.upper.operand.value > 0):
                        result.append(Setting(key, "true", node.lineno, role))
                    else:
                        result.append(Setting(key, None, node.lineno, role, ast.dump(part)))
    return result


def _config(value, scope="", seen=None):
    if not isinstance(value, (dict, list)):
        return
    if seen is None:
        seen = set()
    if id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, list):
        if all(isinstance(item, str) for item in value):
            yield from _arguments(value, 0, scope)
        items = enumerate(value)
    else:
        if "/env/" in scope and isinstance(value.get("name"), str):
            name = _key(value["name"])
            if name in SETTINGS:
                yield _literal(name, value.get("value", "$dynamic"), 0, scope)
        items = value.items()
    for name, item in items:
        key = _key(str(name))
        if key == "top_k" and scope.rsplit("/", 1)[-1].lower() in {"moe", "moe_config"}:
            key = "moe_top_k"
        if key in SETTINGS:
            yield _literal(key, item, 0, scope)
        elif key in _COMMANDS:
            if isinstance(item, str):
                yield from _arguments(shlex.split(item), 0, scope)
        yield from _config(item, f"{scope}/{name}", seen)


def _text(source: str, native: bool):
    if native:
        from ._act_base.l0_gatekeeper import strip_cpp_comments_and_strings

        # Only match assignments outside literals. Read the right-hand side at the
        # corresponding offset so quoted configuration values are still available.
        masked = strip_cpp_comments_and_strings(source)
        for match in re.finditer(r"(?:#\s*define\s+(\w+)(?=\s)|\b(\w+)\s*=(?!=))", masked):
            key = _key(match[1] or match[2])
            if key in SETTINGS:
                value = re.match(r'\s*["\x27]?([\w.]+)', source[match.end():])
                line = source.count("\n", 0, match.start()) + 1
                yield _literal(key, value[1] if value else "", line)
        return
    for line, row in enumerate(source.replace("\\\n", " ").splitlines(), 1):
        words = shlex.split(row.replace("(", " ").replace(")", " "), comments=True)
        yield from _arguments(words, line)
        match = re.match(r"\s*(?:set\(\s*)?(\w+)(?:\s*=\s*|\s+)[\"']?([\w.$-]+)", row)
        if match and _key(match[1]) in SETTINGS and words and "=" not in words[0]:
            yield _literal(_key(match[1]), match[2], line)


def extract(path: str, source: bytes) -> list[Setting]:
    from ._act_base.l0_gatekeeper import CPP_EXTS

    suffix = Path(path).suffix.lower()
    if suffix == ".py":
        return _python(source)
    if suffix == ".json":
        return list(_config(json.loads(source)))
    if suffix == ".toml":
        try:
            import tomllib
        except ImportError:
            import tomli as tomllib
        return list(_config(tomllib.loads(source.decode())))
    if suffix in {".yaml", ".yml"}:
        import yaml

        try:
            return [s for doc in yaml.safe_load_all(source) for s in _config(doc)]
        except yaml.YAMLError as error:
            raise ValueError("Unresolved service configuration") from error
    return list(_text(source.decode(), suffix in CPP_EXTS))
