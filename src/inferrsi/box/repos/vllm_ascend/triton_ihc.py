"""Per-rank generation ownership and execution witnesses for HY4 iHC."""

from __future__ import annotations

import gc
import sys
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import AsyncGeneratorType, CoroutineType, FunctionType, GeneratorType, MethodType
from uuid import uuid4

from ...kernel.swap import _code, _compile, _node, _parse, _resolve
from ...protocol import BoxError, encode, source_hash
from .triton_profile import (
    BLOCK,
    CHANNELS,
    HIDDEN,
    IHC_CALL,
    IHC_KERNEL,
    IHC_MODULE,
    IHC_OWNER,
    OPTIONS,
    kernel_source,
)


@dataclass(frozen=True)
class ResidentBinary:
    binding: tuple
    compiled: object
    receipt: object
    handles: tuple
    launcher: object


@dataclass
class Observation:
    command: object
    generation: Generation
    launches: int
    stale_launches: int
    rows: list
    trace: object


class Generation:
    def __init__(self, runtime, artifact, source, jit, module, marker, directory=None):
        self.runtime, self.artifact, self.source = runtime, artifact, source
        self.jit, self.module, self.marker, self.directory = jit, module, marker, directory
        self.function = None
        self.guard = None
        self.launches = 0
        self.stale_launches = 0
        self.generation_id = uuid4().hex
        self.jit_hash = source_hash(jit.src)
        self.cache_owner = jit.device_caches
        self.row = runtime.caches(jit, initialize=True)
        self.resident = {}
        self.monitored = {}

    def populate(self, token_counts):
        runtime = self.runtime
        runtime.verify_compiler()
        kernels, keys, *_ = self.row
        if self.marker is not None and (kernels or keys):
            raise BoxError("in_doubt", "candidate did not receive an empty private JIT cache")
        isolation = (
            runtime.compilation_cache(Path(self.directory.name) / "cache")
            if self.directory is not None
            else nullcontext()
        )
        prepared = {}
        compiled_fresh = False
        with isolation:
            for tokens in token_counts:
                _, args, grid = runtime.arguments(*runtime.example(tokens), self.marker)
                binding = runtime.binding(
                    self.jit, self.row, args, candidate=self.marker is not None
                )
                selector = binding[0]
                if selector in prepared:
                    continue
                compiled = kernels.get(keys.get(selector))
                if compiled is None:
                    compiled = runtime.warmup(self.jit, grid, args)
                    compiled_fresh = True
                if compiled is None or kernels.get(keys.get(selector)) is not compiled:
                    raise BoxError("restart_required", "iHC specialization is not resident")
                receipt = runtime.binary(self.jit, compiled, binding)
                if receipt not in self.artifact.binaries:
                    raise BoxError(
                        "binding_mismatch", "iHC npubin or specialization differs from its receipt"
                    )
                prepared[selector] = (binding, compiled, receipt)
                if self.directory is not None:
                    self._verify_private_files(compiled)
        if {receipt for _, _, receipt in prepared.values()} != set(self.artifact.binaries):
            raise BoxError("restart_required", "not all trusted iHC specializations were prepared")
        for selector, (binding, compiled, receipt) in prepared.items():
            handles = runtime.preload(compiled, candidate=self.marker is not None)
            self.resident[selector] = ResidentBinary(
                binding, compiled, receipt, handles, compiled._run
            )
        self.selectors = dict(keys)
        self.verify()
        if compiled_fresh:
            # Triton code generation can leave unreachable cycles holding its JIT
            # and globals. Clear those before the live alias checks at enrollment.
            gc.collect()

    def retire(self):
        if self.directory is None or self.monitored:
            raise BoxError("in_doubt", "iHC candidate cannot release its native ownership")
        for item in self.resident.values():
            self.runtime.unload(item.compiled, item.handles)
        self.row[0].clear()
        self.row[1].clear()
        self.resident.clear()
        self.directory.cleanup()

    def _verify_private_files(self, compiled):
        isolated = (Path(self.directory.name) / "cache").resolve(strict=True)
        if not compiled.metadata_group or any(
            not Path(file).resolve(strict=True).is_relative_to(isolated)
            for file in compiled.metadata_group.values()
        ):
            raise BoxError("in_doubt", "candidate artifacts did not stay in its generation cache")
        self.runtime.verify_disk_binary(compiled)

    def verify(self):
        runtime, jit = self.runtime, self.jit
        if (
            jit.device_caches is not self.cache_owner
            or runtime.caches(jit) is not self.row
            or source_hash(jit.src) != self.jit_hash
            or self.selectors != self.row[1]
            or set(self.selectors) != set(self.resident)
            or set(self.row[0]) != set(self.selectors.values())
        ):
            raise BoxError("in_doubt", "iHC compile or specialization cache lost its owner")
        for selector, item in self.resident.items():
            compiled = item.compiled
            if (
                self.row[0][self.selectors[selector]] is not compiled
                or runtime.handles(compiled) != item.handles
                or compiled._run is not self.monitored.get(id(compiled), item.launcher)
                or runtime.binary(jit, compiled, item.binding) != item.receipt
            ):
                raise BoxError("in_doubt", "resident iHC binary or loaded launcher changed")
            if self.directory is not None:
                self._verify_private_files(compiled)

    def run(self, hidden, residual, gates, *, capture=False):
        output, args, grid = self.runtime.arguments(hidden, residual, gates, self.marker)
        if capture and grid[0] != 1:
            raise BoxError("restart_required", "iHC launch is outside the fixed decode bucket")
        return output, self.launch_bound(args, grid).receipt

    def launch_bound(self, args, grid):
        self.runtime.verify_context()
        binding = self.runtime.binding(self.jit, self.row, args, candidate=self.marker is not None)
        selector = binding[0]
        item = self.resident.get(selector)
        if (
            item is None
            or self.jit.device_caches is not self.cache_owner
            or self.runtime.caches(self.jit) is not self.row
            or self.row[1].get(selector) != self.selectors.get(selector)
            or self.row[0].get(self.row[1].get(selector)) is not item.compiled
        ):
            self.stale_launches += 1
            raise BoxError("in_doubt", "iHC launch selected a stale or unknown specialization")
        compiled = item.compiled
        if (
            self.runtime.handles(compiled) != item.handles
            or compiled._run is not self.monitored.get(id(compiled), item.launcher)
            or source_hash(self.jit.src) != self.jit_hash
            or self.runtime.binary(self.jit, compiled, binding) != item.receipt
        ):
            self.stale_launches += 1
            raise BoxError(
                "in_doubt", "native iHC launch no longer owns the expected device artifact"
            )
        self.runtime.launch_compiled(compiled, item, grid, args)
        self.launches += 1
        return item

    @contextmanager
    def watch_parent(self, record=None, *, guard=None):
        """Observe only old compiled launchers; put them back by object identity."""
        self.verify()
        if self.monitored:
            raise BoxError("in_doubt", "iHC parent launch monitor is already active")
        with ExitStack() as restore:
            for item in self.resident.values():
                compiled = item.compiled

                def observe(*args, _item=item, **kwargs):
                    if guard is not None:
                        guard()
                    if (
                        len(args) < 5
                        or args[4] != _item.handles[1]
                        or self.runtime.handles(_item.compiled) != _item.handles
                    ):
                        raise BoxError(
                            "in_doubt", "parent iHC launcher used an unexpected function"
                        )
                    result = _item.launcher(*args, **kwargs)
                    if record is not None:
                        record(_item.receipt)
                    return result

                def put_back(item, installed):
                    binary = item.compiled
                    if binary._run is not installed:
                        raise BoxError("in_doubt", "iHC launch monitor lost its binding")
                    binary._run = item.launcher
                    del self.monitored[id(binary)]

                compiled._run = observe
                self.monitored[id(compiled)] = observe
                restore.callback(put_back, item, observe)
            yield
        self.verify()


class _InactiveKernel:
    def __init__(self, generation):
        self.generation = generation

    def __getitem__(self, _grid):
        self.generation.stale_launches += 1
        raise BoxError("in_doubt", "unregistered call attempted to launch the old iHC kernel")


class _Binding:
    def __init__(self, target, generation):
        self.target = target
        self.binding_id = uuid4().hex
        self.code = generation

    @property
    def function(self):
        return self.code.function

    def describe(self):
        generation = self.code
        return {
            "binding_id": self.binding_id,
            "code_hash": source_hash(
                f"{self.target}:{generation.artifact.source_sha256}:{generation.generation_id}"
            ),
            "verified_aliases": 0,
            "artifact": {
                **asdict(generation.artifact),
                "binaries": [asdict(binary) for binary in generation.artifact.binaries],
            },
            "generation_id": generation.generation_id,
        }


class RegisteredIHC:
    """Apply and roll back through the existing GroupEndpoint change stack."""

    def __init__(self, source_root, module, profile, runtime, graph=None, request_guard=None):
        self.module, self.profile, self.runtime, self.graph = module, profile, runtime, graph
        self.request_guard = request_guard
        if (graph is None) == (request_guard is None):
            raise BoxError(
                "restart_required", "iHC target has no exclusive request or graph boundary"
            )
        self.path = Path(module.__file__).resolve(strict=True)
        self.root = Path(source_root).resolve(strict=True)
        if self.path != self.root.joinpath(*IHC_MODULE.split(".")).with_suffix(".py"):
            raise BoxError("binding_mismatch", "iHC module loaded outside the managed source root")
        self.base_source = self.source = self.path.read_bytes().decode("utf-8")
        if source_hash(self.base_source) != profile.parent.source_sha256:
            raise BoxError("binding_mismatch", "live iHC source differs from its pinned bytes")
        tree = _parse(self.base_source, str(self.path))
        compiled = _compile(tree, str(self.path))
        self.code = {
            name: _code(compiled, _node(tree, name)) for name in (IHC_CALL, IHC_KERNEL, IHC_OWNER)
        }
        self.owner = _resolve(module, IHC_OWNER.rsplit(".", 1)[0])
        jit = vars(module)[IHC_KERNEL]
        runtime.verify_jit(jit)
        if not (
            self._native_code(vars(module)[IHC_CALL], IHC_CALL)
            and self._native_code(jit.fn, IHC_KERNEL)
            and self._native_code(_resolve(module, IHC_OWNER), IHC_OWNER)
            and module.tl is runtime.triton.language
            and module.triton is runtime.triton
            and module.torch is runtime.torch
            and module.HAS_TRITON is True
        ):
            raise BoxError(
                "binding_mismatch", "iHC call or kernel owner differs from the pinned source"
            )
        self.parent = Generation(runtime, profile.parent, self.base_source, jit, module, None)
        self.parent.function = vars(module)[IHC_CALL]
        self.parent.populate(profile.token_counts)
        self.bindings = {target: _Binding(target, self.parent) for target in (IHC_CALL, IHC_KERNEL)}
        self.parent_fence = self.parent_run = None
        self.capture_rows = None
        self.graph_capture = None
        self.observation = None
        self.generations = set()
        self.verify()

    @property
    def active(self):
        return self.bindings[IHC_CALL].code

    def _native_code(self, function, target):
        if not (
            type(function) is FunctionType
            and function.__globals__ is vars(self.module)
            and Path(function.__code__.co_filename).resolve() == self.path
            and function.__code__ == self.code[target]
            and function.__defaults__ is None
            and function.__kwdefaults__ is None
        ):
            return False
        closure = function.__closure__
        freevars = self.code[target].co_freevars
        if not freevars:
            return closure is None
        if (
            target != IHC_OWNER
            or freevars != ("__class__",)
            or closure is None
            or len(closure) != 1
        ):
            return False
        # The native fallback's zero-argument super() closes over its declaring class.
        owner = _resolve(self.module, IHC_OWNER.rsplit(".", 1)[0])
        try:
            return (
                isinstance(owner, type)
                and owner is self.owner
                and closure[0].cell_contents is owner
            )
        except ValueError:
            return False

    def _verify_aliases(self, generation):
        for ref in gc.get_referrers(generation.function):
            if (
                (ref is generation or ref is vars(generation))
                or ref is vars(self.module)
                and (
                    generation is self.active
                    and ref.get(IHC_CALL) is generation.function
                    and sum(value is generation.function for value in ref.values()) == 1
                )
            ):
                continue
            raise BoxError("restart_required", "unregistered iHC callable alias")
        for ref in gc.get_referrers(generation.jit):
            if (
                (ref is generation or ref is vars(generation))
                or any(
                    ref is item.compiled.src or ref is vars(item.compiled.src)
                    for item in generation.resident.values()
                )
                or ref is generation.jit.device_caches.default_factory
                and type(ref) is MethodType
                or ref is vars(generation.module)
                and ref.get(IHC_KERNEL) is generation.jit
                and sum(value is generation.jit for value in ref.values()) == 1
            ):
                continue
            raise BoxError("restart_required", "unregistered iHC kernel dependency or alias")

    def _verify_launch_aliases(self):
        # Optimized CPython frames do not always expose their locals to
        # get_referrers(). Include suspended frames, which aren't on a stack.
        owned = self.generations | {self.parent}
        watched = {id(gen.function.__code__) for gen in owned}
        identities = {id(value) for gen in owned for value in (gen.function, gen.jit)}
        launchers = {}
        for generation in owned:
            for item in generation.resident.values():
                identities.update((id(item.compiled), id(item.launcher)))
                if launch := getattr(item.launcher, "launch", None):
                    identities.add(id(launch))
                owners = launchers.setdefault(id(item.launcher), set())
                owners.update(
                    (id(item), id(vars(item)), id(item.compiled), id(vars(item.compiled)))
                )

        def scan(frame):
            if frame is None or frame.f_globals is globals():
                return
            if id(frame.f_code) in watched:
                raise BoxError("in_doubt", "iHC launch still has an active Python frame")
            for value in tuple(frame.f_locals.values()):
                while type(value) is partial:
                    value = value.func
                if type(value) is MethodType:
                    value = value.__self__
                if id(value) in identities:
                    raise BoxError("restart_required", "unregistered iHC launch capability")

        visited = set()
        for frame in sys._current_frames().values():
            while frame is not None and id(frame) not in visited:
                visited.add(id(frame))
                scan(frame)
                frame = frame.f_back

        suspended = {
            AsyncGeneratorType: "ag_frame",
            CoroutineType: "cr_frame",
            GeneratorType: "gi_frame",
        }
        for obj in gc.get_objects():
            if frame_attr := suspended.get(type(obj)):
                frame = getattr(obj, frame_attr)
                if id(frame) not in visited:
                    scan(frame)

        stable_launcher = id(getattr(self.runtime, "launcher", None))
        for generation in owned:
            for item in generation.resident.values():
                allowed = launchers[id(item.launcher)]
                for ref in gc.get_referrers(item.launcher):
                    if id(ref) not in allowed and id(ref) != stable_launcher:
                        raise BoxError("restart_required", "unregistered iHC native launcher alias")

    def verify(self, *, quiescent=False):
        self.runtime.verify_context()
        current = self.active
        original = self.parent
        if (
            sys.modules.get(IHC_MODULE) is not self.module
            or Path(self.module.__file__).resolve(strict=True) != self.path
            or self.path.read_bytes() != self.base_source.encode("utf-8")
            or not self._native_code(_resolve(self.module, IHC_OWNER), IHC_OWNER)
            or not self._native_code(original.function, IHC_CALL)
            or not self._native_code(original.jit.fn, IHC_KERNEL)
            or vars(original.jit).get("run") is not self.parent_run
            or (self.parent_fence is None) != (current is original)
            or vars(self.module).get(IHC_CALL) is not current.function
            or vars(self.module).get(IHC_KERNEL)
            is not (original.jit if current is original else current.guard)
            or self.bindings[IHC_KERNEL].code is not current
            or self.source != current.source
        ):
            raise BoxError("binding_mismatch", "live iHC source or call ownership changed")
        if quiescent:
            self._verify_launch_aliases()
        original.verify()
        self._verify_aliases(original)
        if current is not original:
            current.verify()
            self._verify_aliases(current)

    def describe(self):
        self.verify()
        return {
            "module": IHC_MODULE,
            "source": self.source,
            "source_hash": source_hash(self.source),
            "bindings": {target: binding.describe() for target, binding in self.bindings.items()},
        }

    def prepare(self, patch):
        self.verify(quiescent=True)
        if patch.base_hash != source_hash(self.source):
            raise BoxError("base_mismatch", "iHC patch targets a different effective source")
        artifact = self.profile.artifact_for(patch)
        if artifact == self.active.artifact:
            raise BoxError("no_change", "iHC artifact is already installed")
        source = kernel_source(self.base_source, patch.source, artifact.marker)
        directory = TemporaryDirectory(prefix="inferrsi-ihc-")
        generation = None
        isolated = False
        try:
            module, jit = self.runtime.clone(
                Path(directory.name) / "ihc.py", source, f"_inferrsi_ihc_{uuid4().hex}"
            )
            generation = Generation(
                self.runtime,
                artifact,
                patch.source,
                jit,
                module,
                self.runtime.empty_marker(),
                directory,
            )
            owned = self.generations | {self.parent}
            if any(
                generation.jit is prior.jit
                or generation.module is prior.module
                or generation.cache_owner is prior.cache_owner
                or generation.row[0] is prior.row[0]
                or generation.row[1] is prior.row[1]
                for prior in owned
            ):
                raise BoxError("in_doubt", "candidate reused an iHC in-memory cache owner")
            isolated = True
            generation.populate(self.profile.token_counts)
            generation.guard = _InactiveKernel(generation)
            owner = _resolve(self.module, IHC_OWNER).__code__

            def fused_ihc_post(hidden, residual, gates):
                if generation is not self.active or sys._getframe(1).f_code is not owner:
                    generation.stale_launches += 1
                    raise BoxError("in_doubt", "iHC launch came from an unregistered caller")
                capturing = self.runtime.is_capturing()
                if capturing and (self.graph is None or not self.graph.capture_active):
                    generation.stale_launches += 1
                    raise BoxError("in_doubt", "iHC launch entered an unregistered graph capture")
                if self.graph is not None and not capturing:
                    if self.graph.decode_step:
                        generation.stale_launches += 1
                        raise BoxError("in_doubt", "iHC decode attempted to run outside its graph")
                    try:
                        output, _ = self.parent.run(hidden, residual, gates)
                    except BoxError:
                        generation.stale_launches += 1
                        raise
                    return output
                if self.graph is None and self.observation is not None:
                    self.request_guard(self.observation.command)
                output, receipt = generation.run(hidden, residual, gates, capture=capturing)
                self._note_launch(receipt)
                return output

            generation.function = fused_ihc_post
            self.generations.add(generation)
            return {target: generation for target in self.bindings}
        except Exception:
            if isolated:
                generation.retire()
            else:
                directory.cleanup()
            raise

    def apply(self, codes):
        next_generation = codes.get(IHC_CALL)
        if (
            set(codes) != set(self.bindings)
            or next_generation is not codes[IHC_KERNEL]
            or not isinstance(next_generation, Generation)
            or next_generation.runtime is not self.runtime
            or self.observation is not None
        ):
            raise BoxError("in_doubt", "iHC write has incomplete local generation ownership")
        next_generation.verify()
        if next_generation is self.parent and self.parent_fence is not None:
            self._restore_parent()
        elif next_generation is not self.parent and self.parent_fence is None:
            self._fence_parent()
        vars(self.module)[IHC_CALL] = next_generation.function
        vars(self.module)[IHC_KERNEL] = (
            self.parent.jit if next_generation is self.parent else next_generation.guard
        )
        for binding in self.bindings.values():
            binding.code = next_generation

    def _deny_old_launch(self):
        self.active.stale_launches += 1
        raise BoxError("in_doubt", "stale parent iHC launch bypassed the registered selector")

    def _fence_parent(self):
        tracer = self.parent.watch_parent(guard=self._deny_old_launch)
        tracer.__enter__()

        def run(*_args, **_kwargs):
            self._deny_old_launch()

        self.parent_run = self.parent.jit.run = run
        self.parent_fence = tracer

    @contextmanager
    def _trace_parent(self, *, request=None):
        original = self.parent
        if self.parent_run is not None:
            raise BoxError("in_doubt", "the parent iHC JIT already has a launch fence")
        owner_code = original.function.__code__

        def run(*args, grid, warmup=False, **options):
            frame = sys._getframe(1)
            if frame.f_code is not owner_code:
                frame = frame.f_back
            if (
                frame.f_code is not owner_code
                or frame.f_globals is not vars(self.module)
                or options != OPTIONS
                or warmup is not False
                or len(args) != 7
                or type(grid) is not tuple
                or len(grid) != 3
                or grid[1:] != (CHANNELS, HIDDEN // BLOCK)
                or type(grid[0]) is not int
                or grid[0] <= 0
                or self.runtime.is_capturing()
                and (self.graph is None or not self.graph.capture_active or grid[0] != 1)
            ):
                self._deny_old_launch()
            if request is not None:
                self.request_guard(request)
            item = original.launch_bound(args, grid)
            self._note_launch(item.receipt)
            return item.compiled

        with original.watch_parent(guard=self._deny_old_launch):
            self.parent_run = original.jit.run = run
            try:
                yield
            finally:
                if vars(original.jit).get("run") is not run:
                    raise BoxError("in_doubt", "parent iHC observation lost its JIT fence")
                del original.jit.run
                self.parent_run = None

    def _restore_parent(self):
        if vars(self.parent.jit).get("run") is not self.parent_run:
            raise BoxError("in_doubt", "iHC parent JIT launch fence changed before restoration")
        del self.parent.jit.run
        self.parent_fence.__exit__(None, None, None)
        self.parent_run = self.parent_fence = None

    def retire_unreferenced(self, retained):
        if self.observation is not None or self.capture_rows is not None:
            raise BoxError("in_doubt", "iHC cannot retire a binary during request execution")
        if self.graph_capture is not None:
            retained.add(self.graph_capture[0])
        for generation in self.generations - retained - {self.active}:
            generation.retire()
            self.generations.remove(generation)

    def _note_launch(self, receipt):
        if self.capture_rows is not None and self.graph.api.npu.is_current_stream_capturing():
            self.capture_rows.append(receipt)
        elif self.graph is None and self.observation is not None:
            self.observation.rows.append(receipt)

    def verify_capture(self, graph):
        capture = self.graph_capture
        if capture is None or capture[:3] != (
            self.active,
            graph["graph_id"],
            graph["generation"],
        ):
            raise BoxError("in_doubt", "ACLGraph did not record the active iHC generation")

    @contextmanager
    def trace_capture(self):
        if self.graph is None or self.capture_rows is not None or self.observation is not None:
            raise BoxError("in_doubt", "iHC capture tracing lacks exclusive graph ownership")
        self.capture_rows = []
        generation = self.active
        tracer = self._trace_parent() if generation is self.parent else nullcontext()
        try:
            with tracer:
                yield
            capture = self.graph.inventory()
            if not self.capture_rows:
                raise BoxError("in_doubt", "owned graph did not record an iHC binary launch")
            self.graph_capture = (
                generation,
                capture["graph_id"],
                capture["generation"],
                tuple(self.capture_rows),
            )
        finally:
            self.capture_rows = None

    def arm(self, command):
        if self.observation is not None:
            raise BoxError("in_doubt", "iHC observation is still armed")
        self.verify()
        generation = self.active
        if generation.stale_launches:
            raise BoxError("in_doubt", "the iHC generation has a stale launch")
        if (
            generation.marker is not None
            and self.runtime.nd_marker(generation.marker, clear=True) != 0
        ):
            raise BoxError("in_doubt", "iHC marker could not be reset before the request")
        trace = (
            self._trace_parent(request=command)
            if self.graph is None and generation is self.parent
            else nullcontext()
        )
        trace.__enter__()
        self.observation = Observation(
            command,
            generation,
            generation.launches,
            generation.stale_launches,
            [],
            trace,
        )

    def finish(self, command, graph=None):
        observation = self.observation
        if observation is None:
            raise BoxError("in_doubt", "iHC request has no matching arm")
        generation, rows = observation.generation, observation.rows
        self.observation = None
        observation.trace.__exit__(None, None, None)
        self.runtime.synchronize()
        self.verify()
        launches = generation.launches - observation.launches
        if (
            replace(observation.command, phase=command.phase) != command
            or generation is not self.active
            or generation.stale_launches != observation.stale_launches
        ):
            raise BoxError("in_doubt", "iHC witness was stale or used a different activation")
        marker = 0 if generation.marker is None else self.runtime.nd_marker(generation.marker)
        if marker != generation.artifact.marker:
            raise BoxError("in_doubt", "device did not write the active iHC binary marker")
        mode = "eager"
        if self.graph is not None:
            mode = "aclgraph"
            capture = self.graph_capture
            if (
                graph is None
                or capture is None
                or capture[:3] != (generation, graph["graph_id"], graph["generation"])
                or type(graph.get("native_replays")) is not int
                or graph["native_replays"] <= 0
                or launches != 0
            ):
                raise BoxError("in_doubt", "request did not replay the captured iHC generation")
            rows = capture[3]
        if not rows or any(row not in generation.artifact.binaries for row in rows):
            raise BoxError("in_doubt", "request lacks an actual registered iHC launch")
        return {
            "request_id": command.operation_id,
            "activation_id": command.activation_id,
            "mode": mode,
            "source_sha256": generation.artifact.source_sha256,
            "generation_id": generation.generation_id,
            "marker": marker,
            "python_launches": launches,
            "stale_launches": 0,
            "launches": len(rows),
            "binaries": [
                asdict(row) for row in sorted(set(rows), key=lambda item: item.specialization)
            ],
            "resident_sha256": source_hash(encode(asdict(generation.artifact)).decode("ascii")),
        }
