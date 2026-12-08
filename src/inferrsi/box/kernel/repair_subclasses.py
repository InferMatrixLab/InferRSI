"""Prove that live derived instances run the repaired constructor on ordinary storage."""

import ast
from types import FunctionType, ModuleType
from weakref import ref

from ..protocol import BoxError
from . import repair, syntax


def enrolled_classes(module, witnesses):
    """Keep weak enrollment identities and independently attested import-time identities."""
    namespace = syntax.raw_namespace(module)
    if any(type(key) is not str for key in namespace):
        return {}
    module_name = namespace.get("__name__")
    if type(module_name) is not str:
        return {}
    identities = {}
    for name, cls in namespace.items():
        if type(cls) is not type or witnesses.get(name, cls) is not cls:
            continue
        space = syntax.raw_namespace(cls)
        if any(type(key) is not str for key in space):
            continue
        origin = space.get("__module__")
        qualname = type.__dict__["__qualname__"].__get__(cls)
        if (
            type(origin) is str
            and origin == module_name
            and type(qualname) is str
            and qualname == name
        ):
            identities[name] = ref(cls), name in witnesses
    return identities


def _source_method(managed, cls, path, compiled):
    from .swap import _code

    method = path[-1]
    if not isinstance(method, ast.FunctionDef) or method.decorator_list:
        return None
    name = f"{path[0].name}.{method.name}"
    fn = syntax.raw_namespace(cls).get(method.name)
    if (
        type(fn) is not FunctionType
        or fn.__globals__ is not syntax.raw_namespace(managed.module)
        or type(fn.__qualname__) is not str
        or fn.__qualname__ != name
    ):
        return None
    code = fn.__code__
    binding = managed.bindings.get(name)
    if binding is not None:
        if not binding.live_matches(fn, managed.instrumented):
            return None
        code = binding.canonical_code
    if code.co_filename == str(managed.path) and code == _code(compiled, path):
        return fn
    return None


def _method_witness(managed, cls, node, compiled):
    """A source method's lexical class cell distinguishes copied or rebuilt classes."""
    for method in node.body:
        fn = _source_method(managed, cls, [node, method], compiled)
        if fn is None or "__class__" not in fn.__code__.co_freevars:
            continue
        cell = fn.__closure__[fn.__code__.co_freevars.index("__class__")]
        try:
            if cell.cell_contents is cls:
                return True
        except ValueError:
            continue
    return False


def _class_binding(node, name):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name == name
    if isinstance(node, ast.Name):
        return node.id == name and isinstance(node.ctx, (ast.Store, ast.Del))
    if isinstance(node, ast.alias):
        return (node.asname or node.name.split(".")[0]) in (name, "*")
    return any(_class_binding(child, name) for child in ast.iter_child_nodes(node))


def class_source(cls, modules):
    """Resolve a unique class in the original enrolled source and attest its active branch."""
    from .swap import _source_parser

    if type(cls) is not type:
        syntax.reject("constructor repair requires an ordinary source class")
    name = type.__dict__["__name__"].__get__(cls)
    class_space = syntax.raw_namespace(cls)
    if any(type(key) is not str for key in class_space):
        syntax.reject("derived class has a non-string namespace key")
    origin = class_space.get("__module__")
    if type(name) is not str or type(origin) is not str:
        syntax.reject("derived class has no ordinary source identity")
    managed = next(
        (m for m in modules if name in m.repair_classes and m.repair_classes[name][0]() is cls),
        None,
    )
    if managed is None:
        syntax.reject("derived class has no enrolled source identity")
    namespace = syntax.raw_namespace(managed.module)
    if any(type(key) is not str for key in namespace):
        syntax.reject("derived class has a non-string module namespace key")
    module_name = namespace.get("__name__")
    if type(module_name) is not str or module_name != origin or namespace.get(name) is not cls:
        syntax.reject("derived class no longer owns its module binding")
    try:
        managed.verify()
        tree, compiled = _source_parser(managed.base_source)(str(managed.path))
        body = list(tree.body)
        if managed.branch:
            index, block = managed.branch.block(tree)
            if block is not None and _class_binding(block, name):
                managed.branch.verify(managed.module)
                body[index : index + 1] = managed.branch.statements(block)
    except BoxError:
        syntax.reject("derived class source or active branch has changed")
    matches = [stmt for stmt in body if _class_binding(stmt, name)]
    if len(matches) != 1 or not isinstance(matches[0], ast.ClassDef):
        syntax.reject("derived class has no unique direct source definition")
    node = matches[0]
    if node.decorator_list or node.keywords:
        syntax.reject("decorated or dynamically created classes require restart")
    if not managed.repair_classes[name][1] and not _method_witness(managed, cls, node, compiled):
        syntax.reject("class lacks an import-time identity witness or a lexical class cell")
    bases = []
    for base in node.bases:
        path = []
        while isinstance(base, ast.Attribute):
            path.append(base.attr)
            base = base.value
        if not isinstance(base, ast.Name):
            syntax.reject("constructor repair requires statically bound bases")
        value = namespace.get(base.id, object if base.id == "object" else None)
        for part in reversed(path):
            if type(value) is not ModuleType:
                syntax.reject("base class path must traverse enrolled module globals")
            value = vars(value).get(part)
        bases.append(value)
    actual = cls.__bases__
    expected = bases or [object]
    if len(actual) != len(expected) or any(a is not b for a, b in zip(actual, expected)):
        syntax.reject("derived class bases differ from the enrolled source")
    return managed, node, compiled


def constructor_source(managed, cls_node, compiled, cls):
    """Match a declared constructor with its live Python function and canonical bytecode."""
    from .swap import _node

    name = f"{cls_node.name}.__init__"
    path = _node(ast.Module(body=[cls_node], type_ignores=[]), name)
    function = _source_method(managed, cls, path, compiled)
    if function is None:
        syntax.reject("derived constructor differs from its enrolled source")
    return function, path[-1]


def _delegation(stmt, function, node, cls, next_owner):
    if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
        return False
    call = stmt.value
    if not isinstance(call.func, ast.Attribute) or call.func.attr != "__init__":
        return False
    args = node.args
    positional = [*args.posonlyargs, *args.args]
    receiver = positional[0].arg
    base = call.func.value
    forwarded = call.args
    if isinstance(base, ast.Name):
        if (
            function.__globals__.get(base.id) is not next_owner
            or base.id in function.__code__.co_varnames
            or not forwarded
            or not isinstance(forwarded[0], ast.Name)
            or forwarded[0].id != receiver
        ):
            return False
        forwarded = forwarded[1:]
    elif isinstance(base, ast.Call) and isinstance(base.func, ast.Name) and base.func.id == "super":
        code = function.__code__
        if (
            function.__globals__.get("super", function.__builtins__.get("super")) is not super
            or "super" in (*code.co_varnames, *code.co_freevars, *code.co_cellvars)
            or "__class__" not in code.co_freevars
            or base.keywords
        ):
            return False
        cell = function.__closure__[code.co_freevars.index("__class__")]
        try:
            if cell.cell_contents is not cls:
                return False
        except ValueError:
            return False
        if base.args and not (
            len(base.args) == 2
            and isinstance(base.args[0], ast.Name)
            and function.__globals__.get(base.args[0].id) is cls
            and base.args[0].id not in code.co_varnames
            and isinstance(base.args[1], ast.Name)
            and base.args[1].id == receiver
        ):
            return False
    else:
        return False

    parameters = {p.arg for p in positional[1:] + args.kwonlyargs}

    def argument(value):
        return (
            isinstance(value, ast.Constant)
            or isinstance(value, ast.Name)
            and value.id in parameters
        )

    return all(
        argument(value)
        or isinstance(value, ast.Starred)
        and args.vararg is not None
        and isinstance(value.value, ast.Name)
        and value.value.id == args.vararg.arg
        for value in forwarded
    ) and all(
        argument(kw.value)
        if kw.arg is not None
        else args.kwarg is not None
        and isinstance(kw.value, ast.Name)
        and kw.value.id == args.kwarg.arg
        for kw in call.keywords
    )


def verify_subclass(kind, owner, fields, modules, *, inherited_fields, parent_init, adding_init):
    """Return the derived fields stored before and after the repaired initializer."""
    if type(kind) is not type:
        syntax.reject("constructor repair requires an ordinary source class")
    mro = repair._mro(kind)
    stop = next(i for i, base in enumerate(mro) if base is owner)
    base_init, base_function, base_code = parent_init
    if adding_init:
        # A derived MRO can place another initializer before the verified parent.
        inherited = next(
            space["__init__"]
            for cls in mro[stop + 1 :]
            if "__init__" in (space := syntax.raw_namespace(cls))
        )
        if inherited is not base_function:
            syntax.reject("derived class changes the thin constructor's inherited initializer")
    derived = mro[:stop]
    extra = [base for base in mro if all(base is not old for old in repair._mro(owner))]
    if (
        not type.__dict__["__weakrefoffset__"].__get__(kind)
        or not type.__dict__["__dictoffset__"].__get__(kind)
        or repair._dict_descriptor(kind) is not repair._dict_descriptor(owner)
        or repair._setter(kind) is not repair._setter(owner)
        or any(
            "__getattribute__" in syntax.raw_namespace(cls)
            or "__getattr__" in syntax.raw_namespace(cls)
            or "__new__" in syntax.raw_namespace(cls)
            or any(name in syntax.raw_namespace(cls) for name in inherited_fields)
            for cls in extra
        )
        or any(name in syntax.raw_namespace(cls) for cls in mro for name in fields)
    ):
        syntax.reject("derived class does not preserve the repaired instance storage")

    prefix_fields, suffix_fields = [], []
    written = set(inherited_fields) | set(fields)
    for index, cls in enumerate(derived):
        managed, node, compiled = class_source(cls, modules)
        members = syntax.raw_namespace(cls)
        if "__init__" not in members:
            if any(_class_binding(stmt, "__init__") for stmt in node.body):
                syntax.reject("derived constructor binding was removed")
            continue
        function, init = constructor_source(managed, node, compiled, cls)
        positional = init.args.posonlyargs + init.args.args
        if not positional:
            syntax.reject("derived constructor requires an instance argument")
        # A direct call past the owner would skip a newly added thin initializer.
        next_owner = next(
            c for c in mro[index + 1 :] if c is owner or "__init__" in syntax.raw_namespace(c)
        )
        delegates = [
            i
            for i, stmt in enumerate(init.body)
            if _delegation(stmt, function, init, cls, next_owner)
        ]
        if len(delegates) != 1:
            syntax.reject("derived constructor must unconditionally delegate to its parent")
        index = delegates[0]
        body = [*init.body[:index], *init.body[index + 1 :]]
        receiver = positional[0].arg
        repair._check_independent(
            body,
            receiver,
            kind,
            fields,
            function,
            function.__code__,
            (),
        )
        following = []
        for i, stmt in enumerate(body):
            target = repair._field(repair._target(stmt), receiver)
            stores = [
                node
                for node in ast.walk(stmt)
                if repair._field(node, receiver) and isinstance(node.ctx, ast.Store)
            ]
            if len(stores) != int(target is not None) or target in written:
                syntax.reject("derived constructor needs unique unconditional field stores")
            if target:
                written.add(target)
                if i < index:
                    prefix_fields.append(target)
                else:
                    following.append(target)
        suffix_fields[0:0] = following
    if suffix_fields:
        receiver = (base_init.args.posonlyargs + base_init.args.args)[0].arg
        if any("__new__" in syntax.raw_namespace(cls) for cls in mro if cls is not object):
            syntax.reject("derived field order needs ordinary instance allocation")
        # A parent helper could have created a suffix key before control returned.
        repair._check_independent(
            base_init.body, receiver, kind, suffix_fields, base_function, base_code, ()
        )
    return tuple(prefix_fields), tuple(suffix_fields)
