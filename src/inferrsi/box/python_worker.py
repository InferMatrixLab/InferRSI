"""Source preparation in a private Python interpreter. Never owns a device or runs trials."""

from __future__ import annotations

import ast
import io
import sys
import tempfile
import time
import tokenize
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from uuid import uuid4

from .endpoint import Endpoint
from .kernel.swap import ManagedModule, discover_targets
from .patch import PatchSpec
from .protocol import BoxError, Command, Identity, decode, source_hash

_MODULE = "_inferrsi_box_target"
_IMPORTS = frozenset({
    "__future__", "base64", "collections", "collections.abc", "concurrent.futures",
    "contextlib", "dataclasses", "functools", "hashlib", "http.server", "importlib.metadata",
    "inspect", "itertools", "json", "math", "operator", "os", "pathlib", "re", "signal",
    "statistics", "struct", "sys", "threading", "time", "typing",
    "torch", "torch.distributed", "torch.nn", "torch.nn.functional",
})


class RestartRequired(ValueError):
    """Source cannot be bound by this worker. Preserve the independent trial boundary."""


def _safe_declarations(body, *, nested=False):
    """Only inert declarations and known dependencies may run during import.

    The prepared functions themselves are *never* invoked in the persistent process.
    Evaluation stays in the original task-owned process domain.
    """
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names = [node.name] if not nested else []
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [item.asname or item.name for item in node.names]
        elif isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        else:
            names = []
        if any(name.startswith("__") or name == "*" for name in names):
            raise RestartRequired("reserved_module_binding")
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        if isinstance(node, ast.Import) and all(item.name in _IMPORTS for item in node.names):
            continue
        if (isinstance(node, ast.ImportFrom) and not node.level and node.module in _IMPORTS
                and all(not item.name.startswith("_") for item in node.names)):
            continue
        if (isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) for t in node.targets)
                and isinstance(node.value, ast.Constant)):
            continue
        if (isinstance(node, ast.ClassDef) and not nested and not node.decorator_list
                and not node.bases and not node.keywords and not getattr(node, "type_params", ())):
            _safe_declarations(node.body, nested=True)
            continue
        if isinstance(node, ast.FunctionDef) and not node.decorator_list:
            params = node.args
            args = [*params.posonlyargs, *params.args, *params.kwonlyargs,
                    params.vararg, params.kwarg]
            hints = [node.returns, *(a.annotation for a in args if a)]
            if (not getattr(node, "type_params", ())
                    and all(v is None or isinstance(v, ast.Constant)
                            for v in (*params.defaults, *params.kw_defaults))
                    and all(v is None or isinstance(v, (ast.Name, ast.Constant)) for v in hints)):
                continue
        raise RestartRequired("unsupported_module_initialization")


def _targets(source):
    if tokenize.detect_encoding(io.BytesIO(source.encode()).readline)[0] != "utf-8":
        raise RestartRequired("unsupported_source_encoding")
    tree = ast.parse(source)
    _safe_declarations(tree.body)
    bodies = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            bodies[node.name] = ast.dump(node)
            node.body = []
        elif isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, ast.FunctionDef):
                    bodies[node.name + "." + method.name] = ast.dump(method)
                    method.body = []
    if not bodies:
        raise RestartRequired("no_bindable_functions")
    return bodies, ast.dump(tree)


class PreparationState:
    reset_items = ("staged_source",)

    def __init__(self):
        self.staged = None

    def snapshot(self):
        return self.staged

    def reset(self):
        self.staged = None
        return self.reset_items

    def restore(self, snapshot):
        self.staged = snapshot


def _operation(endpoint, operation, payload):
    command = Command(operation, uuid4().hex, uuid4().hex, time.monotonic() + 30,
                      endpoint.identity, payload)
    response = decode(endpoint.handle(command.wire()))
    if response["code"] != "ok":
        if response.get("phase") in ("rolled_back", "rejected") and operation == "install":
            raise RestartRequired(response["code"])
        raise RuntimeError("Unverified Box transaction")
    return response["details"]


class Interpreter:
    """Cache one clean module. Uninstall and verify the same live bindings after every edit."""

    def __init__(self, lease_id):
        self.lease_id = lease_id
        self.instance_id = uuid4().hex
        self.base = None
        self.temporary = None
        self.module = None
        self.endpoint = None
        self.state = PreparationState()

    def close(self):
        self.endpoint = self.base = None
        if self.module is not None and sys.modules.get(_MODULE) is self.module:
            del sys.modules[_MODULE]
        self.module = None
        if self.temporary is not None:
            self.temporary.cleanup()
            self.temporary = None
        self.state.reset()

    def _load(self, source):
        self.close()
        _targets(source)
        if _MODULE in sys.modules:
            raise RuntimeError("Source worker module name is already in use")
        # ManagedModule reads files with tokenize.open, which translates CR and
        # CRLF to LF. Keep the sealed bytes for independent evaluation instead.
        if "\r" in source:
            raise RestartRequired("source_newline_translation")
        self.temporary = tempfile.TemporaryDirectory(prefix="box-source-")
        try:
            self._bind(source)
        except BaseException:
            self.close()
            raise

    def _bind(self, source):
        root = Path(self.temporary.name).resolve()
        path = root / (_MODULE + ".py")
        raw = source.encode()
        path.write_bytes(raw)
        if path.is_symlink() or path.read_bytes() != raw:
            raise RuntimeError("Staged Box source mismatch")
        module = self.module = ModuleType(_MODULE)
        module.__file__ = str(path)
        module.__package__ = ""
        module.__spec__ = ModuleSpec(_MODULE, loader=None, origin=str(path))
        sys.modules[_MODULE] = module
        exec(compile(raw, str(path), "exec", dont_inherit=True), vars(module))
        if Path(module.__file__).resolve() != path:
            raise RuntimeError("Source module origin mismatch")
        try:
            targets = discover_targets(root, module)
            managed = ManagedModule(root, module, targets)
        except BoxError as error:
            raise RestartRequired(error.code) from error
        identity = Identity(self.instance_id, self.lease_id, "source", 0, uuid4().hex)
        self.endpoint = Endpoint(identity, {_MODULE: managed}, {}, self.state)
        self.base = self._read(source)

    def _read(self, source, stack=()):
        observed = _operation(self.endpoint, "source", {"module": _MODULE})
        if (observed["source"] != source or observed["source_hash"] != source_hash(source)
                or observed["patch_stack"] != list(stack) or not observed["registered"]):
            raise RuntimeError("Unverified effective Box source")
        return observed

    def _hot(self, before, after):
        (old, old_shape), (new, new_shape) = _targets(before), _targets(after)
        if not self.base or self.base["source"] != before:
            self._load(before)
        endpoint = self.endpoint
        base = self._read(before)
        if base["bindings"] != self.base["bindings"]:
            raise RuntimeError("Stale baseline bindings")
        changed = tuple(k for k in old if k in new and old[k] != new[k])
        if not changed or old_shape != new_shape:
            raise RestartRequired("requires_module_reload")
        patch = PatchSpec(uuid4().hex, _MODULE, self.instance_id, endpoint.identity.generation,
                          base["source_hash"], (), after)
        _operation(endpoint, "install", patch.payload())
        try:
            active = self._read(after, [patch.patch_id])
            self.state.staged = active["source_hash"]
            bindings = {}
            for name in changed:
                previous = base["bindings"][name]
                updated = active["bindings"][name]
                if previous["binding_id"] != updated["binding_id"]:
                    raise RuntimeError("Registered callable was replaced")
                if previous["code_hash"] != updated["code_hash"]:
                    bindings[name] = {
                        "binding_id": updated["binding_id"],
                        "baseline_code": previous["code_hash"], "active_code": updated["code_hash"],
                    }
            if not bindings:
                raise RestartRequired("unchanged_callable_code")
            activation = endpoint.identity.activation_id
        finally:
            _operation(endpoint, "uninstall", {"patch_id": patch.patch_id})
            _operation(endpoint, "reset_state", {})
            if self.state.staged is not None or self._read(before)["bindings"] != base["bindings"]:
                raise RuntimeError("Unverified Box reset")
        return {"mode": "hot_patch", "effective": active["source"],
                "patch_id": patch.patch_id, "activation_id": activation,
                "bindings": bindings, "reset_verified": True,
                "generation": endpoint.identity.generation}

    def prepare(self, before, after):
        """Reload only inert, independently verifiable modules on a clean refusal."""
        try:
            return self._hot(before, after)
        except (RestartRequired, ImportError, NameError, SyntaxError) as exc:
            reason = str(exc) if isinstance(exc, RestartRequired) else type(exc).__name__
            can_reload = self.base is not None and self.base["source"] == before
            self.close()
            if not can_reload:
                return {"mode": "cold", "reason": reason, "reset_verified": True}
        try:
            self._load(after)
            effective = self._read(after)["source"]
            self.state.staged = self.base["source_hash"]
            _operation(self.endpoint, "reset_state", {})
            return {"mode": "warm_restart", "reason": reason, "effective": effective,
                    "activation_id": self.endpoint.identity.activation_id,
                    "reset_verified": self.state.staged is None}
        except (RestartRequired, ImportError, NameError, SyntaxError) as exc:
            if isinstance(exc, RestartRequired):
                reason = str(exc)
            return {"mode": "cold", "reason": reason, "reset_verified": True}
        finally:
            self.close()
