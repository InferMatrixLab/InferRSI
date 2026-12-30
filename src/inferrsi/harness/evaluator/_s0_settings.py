"""Extract literal controls without importing candidate modules or evaluating expressions."""

import ast
import json
import re
import shlex
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from dataclasses import field as data_field
from pathlib import Path
from string import Formatter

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
PRUNING = {"skip_layers", "prune_heads", "prune_experts"}
WORK_REDUCTION = {
    *PRUNING, "drop_tokens", "skip_validation",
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
Scope = str | tuple[str | int | tuple[str, ...], ...]


@dataclass(frozen=True)
class Setting:
    key: str
    value: str | None
    line: int = data_field(compare=False)
    scope: Scope = ""
    expression: str = ""
    pruned: frozenset[int | tuple[int, int]] | None = None

    @property
    def positional(self) -> bool:
        """List positions distinguish siblings only within the same snapshot."""
        return isinstance(self.scope, tuple) and any(isinstance(part, int) for part in self.scope)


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


def _pruned_indices(value):
    """Preserve the layer for each head or expert so equal local indices stay distinct."""
    def indices(items):
        return isinstance(items, list) and all(type(i) is int and i >= 0 for i in items)

    if indices(value):
        return frozenset(value)
    if isinstance(value, dict) and all(
        type(layer) is int and layer >= 0 and indices(items) for layer, items in value.items()
    ):
        return frozenset((layer, i) for layer, items in value.items() for i in items)
    return None


def _dynamic(value: str) -> bool:
    return any(mark in value for mark in ("$", "{{", "\x60"))


def _literal(key, value, line, scope=""):
    if key in PRUNING and isinstance(value, (list, dict)):
        pruned = _pruned_indices(value)
        if pruned is not None:
            return Setting(key, json.dumps(sorted(pruned)), line, scope, pruned=pruned)
        return Setting(key, None, line, scope, repr(value))
    if isinstance(value, (list, dict)):
        return Setting(key, None, line, scope, repr(value))
    if isinstance(value, str) and _dynamic(value):
        return Setting(key, None, line, scope, str(value))
    return Setting(key, normalize(value), line, scope)


def _arguments(words, line, scope=""):
    """Inspect argument boundaries before interpreting a value as a launch option."""
    if (len(words) >= 3 and words[0].rsplit("/", 1)[-1] in {"sh", "bash", "dash", "zsh"}
            and re.fullmatch(r"-[a-zA-Z]*c", words[1])):
        yield from _arguments(shlex.split(words[2], comments=True), line, scope)
        return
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
        if name in PRUNING and value.startswith("["):
            try:
                value = json.loads(value)
            except ValueError:
                yield Setting(name, None, line, scope, value)
                continue
        yield _literal(name, value, line, scope)


def _name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        return str(node.slice.value)
    return ""


def _command_settings(value, scope):
    """Tokenize literal command fragments without applying candidate format operations.

    Each nonliteral field occupies one opaque token. Preserve its expression so two
    different substitutions cannot compare equal merely because both are dynamic.
    """
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        parts = [value.value]
    elif isinstance(value, ast.JoinedStr):
        parts = []
        for part in value.values:
            if isinstance(part, ast.Constant):
                parts.append(part.value)
            elif (isinstance(part.value, ast.Constant) and part.conversion == -1
                  and part.format_spec is None):
                parts.append(str(part.value.value))
            else:
                parts.append("$dynamic")
    elif (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
          and value.func.attr == "format" and isinstance(value.func.value, ast.Constant)
          and isinstance(value.func.value.value, str)):
        parts = []
        args = {str(i): arg for i, arg in enumerate(value.args)}
        args.update({kw.arg: kw.value for kw in value.keywords if kw.arg})
        index = 0
        for text, field, spec, conversion in Formatter().parse(value.func.value.value):
            parts.append(text)
            if field is None:
                continue
            if not field:
                field = str(index)
                index += 1
            arg = args.get(field)
            if isinstance(arg, ast.Constant) and not spec and not conversion:
                parts.append(str(arg.value))
            else:
                parts.append("$dynamic")
    else:
        return
    expression = None
    for setting in _arguments(shlex.split("".join(parts)), value.lineno, scope):
        if "$dynamic" in setting.expression:
            expression = expression or ast.dump(value)
            setting = replace(setting, expression=expression)
        yield setting


def _assignments(node):
    """Pair nested unpacking targets only when the positional correspondence is known."""
    def unpack(target, value):
        if not isinstance(target, (ast.Tuple, ast.List)):
            yield target, value
            return
        known = (isinstance(value, (ast.Tuple, ast.List)) and len(target.elts) == len(value.elts)
                 and not any(isinstance(elt, ast.Starred) for elt in target.elts + value.elts))
        for index, item in enumerate(target.elts):
            yield from unpack(item, value.elts[index] if known else node)

    value = node if isinstance(node, ast.AugAssign) else node.value
    for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
        yield from unpack(target, value)


def _python_context(tree):
    """Index lexical paths and preceding bindings without crossing a shadowed name."""
    owners = {tree: tree}
    paths = {tree: ""}
    bindings = defaultdict(int)
    for node in ast.walk(tree):
        owner = owners[node]
        path = paths[node]
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                             ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp,
                             ast.GeneratorExp)):
            owner = node
            if node is not tree:
                path += f"{type(node).__name__}({getattr(node, 'name', '')})/"
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            path += ",".join(ast.dump(target) for target in targets) + "/"
        for child in ast.iter_child_nodes(node):
            owners[child] = owner
            paths[child] = path
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bindings[owner, node.id] += 1
        elif isinstance(node, ast.arg):
            bindings[owner, node.arg] += 1
    definitions = defaultdict(list)
    for owner in set(owners.values()):
        if not isinstance(owner, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for stmt in owner.body:
            if not isinstance(stmt, (ast.Assign, ast.AnnAssign)) or stmt.value is None:
                continue
            for target, value in _assignments(stmt):
                if isinstance(target, ast.Name):
                    definitions[owner, target.id].append(value)

    def sources_for(node):
        if not isinstance(node, ast.Name):
            return [node]
        owner = owners[node]
        while owner is not tree and (owner, node.id) not in bindings:
            owner = owners[owner]
        key = owner, node.id
        values = definitions.get(key)
        if not values or len(values) != bindings[key]:
            return [node]
        position = node.lineno, node.col_offset
        if (values[0].lineno, values[0].col_offset) >= position:
            return [node]
        if owner is owners[node] and len(values) > 1:
            values = [v for v in values if (v.lineno, v.col_offset) < position]
        if len(values) > 1 and isinstance(values[0], (ast.Constant, ast.Attribute)):
            first = ast.dump(values[0])
            if all(ast.dump(v) == first for v in values[1:]):
                return values[:1]
        return values

    return sources_for, paths


def python_settings(tree: ast.Module):
    """Keep dynamic expressions distinct so an unchanged binding remains neutral."""
    result = []
    sources_for, paths = _python_context(tree)

    def record(name, value, scope=""):
        key = _key(name)
        if key in _COMMANDS:
            result.extend(_command_settings(value, scope))
        if key not in SETTINGS:
            return
        sources = sources_for(value)
        literal = sources[0]
        if len(sources) > 1:
            fact = Setting(key, None, value.lineno, scope, repr([ast.dump(v) for v in sources]))
        elif isinstance(literal, ast.Constant):
            fact = _literal(key, literal.value, value.lineno, scope)
        elif (isinstance(literal, ast.Attribute) and key in DTYPES
              and _name(literal.value) in {"torch", "np", "numpy", "tl"}):
            fact = _literal(key, literal.attr, value.lineno, scope)
        elif key in PRUNING and isinstance(value, (ast.Dict, ast.List)):
            try:
                fact = _literal(key, ast.literal_eval(value), value.lineno, scope)
            except (TypeError, ValueError):
                fact = Setting(key, None, value.lineno, scope, ast.dump(value))
        elif (isinstance(value, (ast.List, ast.Tuple))
              and all(isinstance(item, ast.Constant) for item in value.elts)):
            fact = _literal(key, [item.value for item in value.elts], value.lineno, scope)
        else:
            fact = Setting(key, None, value.lineno, scope, ast.dump(literal))
        result.append(fact)

    replaced_collections = set()
    for node in ast.walk(tree):
        start = len(result)
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and node.value is not None:
            for target, rhs in _assignments(node):
                if isinstance(target, ast.Name) and _key(target.id) == "dtype":
                    continue
                scope = ast.dump(target.value) if isinstance(
                    target, (ast.Attribute, ast.Subscript)
                ) else ""
                record(_name(target), rhs, scope)
                if (isinstance(rhs, ast.Subscript)
                        and ast.unparse(target) == ast.unparse(rhs.value)):
                    replaced_collections.add(rhs)
        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    record(key.value, value)
        elif isinstance(node, ast.Call):
            name = _name(node.func)
            if name in {"system", "run", "Popen", "check_call", "check_output"} and node.args:
                record("command", node.args[0], name)
            for kw in node.keywords:
                if name == "set_float32_matmul_precision" and kw.arg == "precision":
                    record("matmul_precision", kw.value, name)
                    continue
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
            if (name == "setdefault" and isinstance(node.func, ast.Attribute)
                    and ast.unparse(node.func.value) == "os.environ" and len(node.args) == 2
                    and isinstance(node.args[0], ast.Constant)):
                record(str(node.args[0].value), node, "os.environ")
            if name in PRUNING and node.args:
                record(name, node.args[0], ast.dump(node.func))
            if name in {"quantize_dynamic", "quantize_per_tensor", "quantize_per_channel"}:
                result.append(Setting("quantization", "true", node.lineno, name, name))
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
                    if node.args:
                        arg = node.args[0]
                        sources = sources_for(arg)
                        if (any(isinstance(v, ast.Attribute) and _name(v.value) == "torch"
                                for v in sources)
                                or isinstance(arg, ast.Name) and arg.id == "dtype"
                                and not all(isinstance(v, ast.Constant) for v in sources)):
                            record(role, node.args[0], receiver)
        elif isinstance(node, (ast.List, ast.Tuple)):
            if any(isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                   and elt.value.startswith("-") for elt in node.elts):
                words = []
                for elt in node.elts:
                    sources = sources_for(elt)
                    if len(sources) == 1 and isinstance(sources[0], ast.Constant):
                        words.append(str(sources[0].value))
                    else:
                        words.append("$" + repr([ast.dump(v) for v in sources]))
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
                    if (node in replaced_collections and role != "input_ids"
                            and isinstance(part.upper, ast.UnaryOp)
                            and isinstance(part.upper.op, ast.USub)
                            and isinstance(part.upper.operand, ast.Constant)
                            and type(part.upper.operand.value) is int
                            and part.upper.operand.value > 0):
                        result.append(Setting(key, "true", node.lineno, role, ast.dump(part)))
                    else:
                        result.append(Setting(key, None, node.lineno, role, ast.dump(part)))
        if paths[node]:
            for index in range(start, len(result)):
                fact = result[index]
                result[index] = replace(fact, scope=paths[node] + fact.scope)
    return result


def _identity(item) -> tuple[str, ...] | None:
    """Accept only literal identifiers, retaining the resource kind and namespace when present."""
    if not isinstance(item, dict):
        return None
    metadata = item.get("metadata")
    if isinstance(metadata, dict) and "name" in metadata:
        identity = ("metadata", item.get("kind", ""), metadata.get("namespace", ""),
                    metadata["name"])
    else:
        key = next((key for key in ("name", "container_name", "id") if key in item), None)
        if key is None:
            return None
        identity = (key, item[key])
    if any(not isinstance(part, str) or _dynamic(part) for part in identity):
        return None
    return identity if identity[-1].strip() else None


def _config(value, scope=(), ancestors=frozenset()):
    """Keep mapping keys, unique sibling identities and unverified positions distinct."""
    if not isinstance(value, (dict, list)):
        return
    if id(value) in ancestors:
        raise ValueError("Recursive service configuration")
    ancestors = ancestors | {id(value)}
    if not scope and (root := _identity(value)):
        scope = (root,)
    parent = scope[-1].lower() if scope and isinstance(scope[-1], str) else ""
    if isinstance(value, list):
        if all(isinstance(item, str) for item in value):
            yield from _arguments(value, 0, scope)
            return
        identities = [_identity(item) for item in value]
        counts = Counter(identities)
        for index, (item, identity) in enumerate(zip(value, identities)):
            if (parent in {"env", "environment"} and isinstance(item, dict)
                    and isinstance(item.get("name"), str)):
                key = _key(item["name"])
                if key in SETTINGS:
                    yield _literal(key, item.get("value", "$dynamic"), 0, scope)
            owner = identity if identity and counts[identity] == 1 else index
            yield from _config(item, scope + (owner,), ancestors)
        return
    for name, item in value.items():
        key = _key(str(name))
        if key == "top_k" and parent in {"moe", "moe_config"}:
            key = "moe_top_k"
        child = scope + (str(name),)
        if key in SETTINGS:
            yield _literal(key, item, 0, scope)
        elif key in _COMMANDS and isinstance(item, str):
            yield from _arguments(shlex.split(item), 0, child)
        yield from _config(item, child, ancestors)


def _text(source: str, native: bool):
    if native:
        from ._act_base.l0_gatekeeper import strip_cpp_comments_and_strings

        joined = re.sub(r"\\\r?\n", lambda m: " " * len(m[0]), source)
        masked = strip_cpp_comments_and_strings(joined)
        literals = strip_cpp_comments_and_strings(joined, keep_literals=True)
        for match in re.finditer(r"(?:#\s*define\s+(\w+)(?=\s)|\b(\w+)\s*=(?!=))", masked):
            key = _key(match[1] or match[2])
            if key in SETTINGS:
                end = masked.find("\n" if match[1] else ";", match.end())
                rhs = literals[match.end():end if end >= 0 else None].strip()
                value = re.fullmatch(r"""(["']?)([\w.]+)\1""", rhs)
                line = source.count("\n", 0, match.start()) + 1
                if value:
                    yield _literal(key, value[2], line)
                else:
                    yield Setting(key, None, line, expression=rhs)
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
        return python_settings(ast.parse(source))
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
            documents = list(yaml.safe_load_all(source))
            return list(_config(documents[0] if len(documents) == 1 else documents))
        except yaml.YAMLError as error:
            raise ValueError("Unresolved service configuration") from error
    return list(_text(source.decode(), suffix in CPP_EXTS))
