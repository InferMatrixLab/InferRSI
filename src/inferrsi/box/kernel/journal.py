"""Reversible writes at a Box transaction safe point."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from itertools import chain
from operator import is_
from sys import getrefcount
from types import FunctionType, GetSetDescriptorType, MemberDescriptorType, ModuleType

from ..protocol import BoxError
from .syntax import exact_type, raw_namespace

MISSING = object()


def _put(mapping, name, value):
    if value is MISSING:
        mapping.pop(name, None)
    else:
        mapping[name] = value


def _get(mapping, name):
    return mapping.get(name, MISSING)


def _put_member(members, name, present):
    if present:
        members.add(name)
    else:
        members.discard(name)


def _get_class(owner, name):
    return _get(raw_namespace(owner), name)


def _put_class(owner, name, value):
    if value is MISSING:
        delattr(owner, name)
    else:
        setattr(owner, name, value)


def same_mapping(first, second):
    return first.keys() == second.keys() and all(
        first[key] is value for key, value in second.items()
    )


def instance_dict(value):
    """Return an instance's plain attribute dict without running user descriptors."""
    mro = type.__dict__["__mro__"].__get__(type(value))
    getter = next((s["__dict__"] for s in map(raw_namespace, mro) if "__dict__" in s), None)
    state = getter.__get__(value) if type(getter) is GetSetDescriptorType else None
    return state if type(state) is dict else None


def _has_data_descriptor(obj, name):
    """Check descriptor precedence without calling user attribute hooks."""
    for cls in type.__dict__["__mro__"].__get__(type(obj)):
        namespace = raw_namespace(cls)
        if name in namespace:
            descriptor_type = type(namespace[name])
            return any(
                "__set__" in base or "__delete__" in base
                for base in map(raw_namespace, type.__dict__["__mro__"].__get__(descriptor_type))
            )
    return False


def container_members(value):
    """Enumerate the underlying built-in storage, bypassing subtype overrides."""
    kind = type(value)
    if issubclass(kind, dict):
        return tuple(chain.from_iterable(dict.items(value)))
    for base in (tuple, list, set, frozenset, deque):
        if kind is base:
            return value
        if issubclass(kind, base):
            return tuple(base.__iter__(value))
    return None


def slot_members(value):
    for cls in type.__dict__["__mro__"].__get__(type(value)):
        space = raw_namespace(cls)
        if "__slots__" not in space:
            continue
        for name, descriptor in space.items():
            if type(descriptor) is MemberDescriptorType and name not in ("__dict__", "__weakref__"):
                try:
                    yield descriptor.__get__(value)
                except AttributeError:
                    pass  # An uninitialized slot holds no object.


def walk_containers(roots, *, defaults=None, instances=None):
    pending, seen = list(roots), set()
    while pending:
        value = pending.pop()
        key = id(value)
        if key in seen:
            continue
        seen.add(key)
        kind = type(value)
        if kind is FunctionType and defaults is not None:
            pending.extend(defaults(value))
        if instances is not None and (state := instance_dict(value)) is not None:
            instances.append((value, state, state.copy()))
            pending.extend(state.values())
        children = container_members(value)
        if children is not None:
            yield value, children
            pending.extend(children)
        if instances is None or exact_type(value, dict, tuple, list, set, frozenset, deque):
            continue
        mro = type.__dict__["__mro__"].__get__(kind)
        if any(base is type or base is ModuleType or base is FunctionType for base in mro):
            continue
        pending.extend(slot_members(value))


@dataclass(frozen=True)
class Slot:
    owner: object
    name: str
    get: object
    put: object

    def read(self):
        return self.get(self.owner, self.name)

    def write(self, value):
        self.put(self.owner, self.name, value)


@dataclass(frozen=True)
class Entry:
    read: object
    write: object
    before: object
    after: object
    same: object = is_
    slot: Slot | None = None


class OwnedReferences:
    """Attribute incoming references from journal values and their Python containers."""

    def __init__(self, roots, counts, slots):
        self.counts = counts
        self.containers = {}
        self.parents = defaultdict(set)

        def defaults(function):
            for name in ("__defaults__", "__kwdefaults__"):
                value = getattr(function, name)
                if value is not None:
                    if (id(function), name) not in slots:
                        counts[id(value)] += 1
                    yield value

        for value, items in walk_containers(roots, defaults=defaults):
            key = id(value)
            self.containers[key] = value
            counts[key] += 1  # This index itself retains the container.
            for item in items:
                counts[id(item)] += 1
                self.parents[id(item)].add(key)

    def escaped(self, key, direct_references):
        if direct_references > self.counts[key]:
            return True
        seen = set()
        pending = list(self.parents[key])
        while pending:
            parent = pending.pop()
            if parent in seen:
                continue
            seen.add(parent)
            if getrefcount(self.containers[parent]) > self.counts[parent] + 1:
                return True
            pending.extend(self.parents[parent])
        return False


class Journal:
    """Undo owned writes in reverse and remember the inverse of an uninstall."""

    def __init__(self):
        self._entries = []
        self._checkpoint_only = set()

    def mark(self):
        return len(self._entries)

    def commit_slice(self, mark):
        return tuple(
            entry
            for i, entry in enumerate(self._entries[mark:], mark)
            if i not in self._checkpoint_only
        )

    def checkpoint_only(self, mark):
        # Live-instance writes have owner-scoped undo records once installation settles.
        self._checkpoint_only.update(range(mark, len(self._entries)))

    def change(self, read, write, apply, *, same=is_, slot=None):
        before = read()
        try:
            apply()
        finally:
            self._entries.append(Entry(read, write, before, read(), same, slot))

    def set(self, slot, value):
        self.change(slot.read, slot.write, lambda: slot.write(value), slot=slot)
        if self._entries[-1].after is not value:
            raise BoxError("in_doubt", "journaled write did not settle")

    def mapping(self, mapping, name, value):
        self.set(Slot(mapping, name, _get, _put), value)

    def attach_buffer(self, buffers, non_persistent, name, tensor):
        self.mapping(buffers, name, tensor)
        self.set(Slot(non_persistent, name, set.__contains__, _put_member), True)

    def detach_buffer(self, buffers, non_persistent, name):
        self.set(Slot(non_persistent, name, set.__contains__, _put_member), False)
        self.mapping(buffers, name, MISSING)

    def field_before(self, mapping, name, value, anchor=MISSING):
        """Preserve a field's position across insertion, deletion and reversal."""
        if value is MISSING:
            keys = tuple(mapping)
            following = keys.index(name) + 1
            anchor = keys[following] if following < len(keys) else MISSING
        if anchor is MISSING:
            self.mapping(mapping, name, value)
            return

        def put(state, key, new):
            insert = new is not MISSING and key not in state and anchor in state
            if insert:
                keys = tuple(state)
                tail = keys[keys.index(anchor) :]
            _put(state, key, new)
            if insert:
                for other in tail:
                    state[other] = state.pop(other)

        self.set(Slot(mapping, name, _get, put), value)

    def record_mapping(self, mapping, name, before):
        slot = Slot(mapping, name, _get, _put)
        self._entries.append(Entry(slot.read, slot.write, before, slot.read(), slot=slot))

    def track_mapping(self, mapping, before):
        for name in mapping.keys() | before.keys():
            if mapping.get(name, MISSING) is not before.get(name, MISSING):
                self.record_mapping(mapping, name, before.get(name, MISSING))

    def attr(self, obj, name, value):
        self.set(Slot(obj, name, getattr, setattr), value)

    def member(self, owner, name, value):
        if isinstance(owner, type):
            self.set(Slot(owner, name, _get_class, _put_class), value)
        else:
            self.mapping(vars(owner), name, value)

    @staticmethod
    def _undo(entry):
        if not entry.same(entry.read(), entry.after):
            raise BoxError("in_doubt", "journaled binding was changed outside Box")
        entry.write(entry.before)
        if not entry.same(entry.read(), entry.before):
            raise BoxError("in_doubt", "journal did not restore the original binding")

    def undo_to(self, mark):
        while len(self._entries) > mark:
            self._undo(self._entries[-1])
            self._entries.pop()
            self._checkpoint_only.discard(len(self._entries))

    def revert(self, entries):
        for e in reversed(entries):
            self.change(e.read, e.write, lambda: self._undo(e), same=e.same, slot=e.slot)

    def owned_references(self, retained, snapshots, containers):
        entries = {id(entry): entry for entry in chain(retained, self._entries)}.values()
        roots = [value for entry in entries for value in (entry.before, entry.after)]
        slot_refs = {id(entry.slot): entry.slot for entry in entries if entry.slot is not None}
        slots = {(id(slot.owner), slot.name): slot for slot in slot_refs.values()}
        # Inverse writes share their slots with the original entries.
        counts = Counter(map(id, roots))
        counts.update(id(slot.read()) for slot in slots.values())
        counts.update(id(slot.owner) for slot in slot_refs.values())
        for value, before in snapshots:
            counts[id(value)] += 1
            counts.update(id(item) for pair in before.items() for item in pair)
        for value, before in containers:
            counts[id(value)] += 1
            counts.update(map(id, before))
        return OwnedReferences(roots, counts, slots)

    def verify_live(self, containers, instances, owner):
        """Check sampled containers, then project owned writes onto sampled attribute dicts."""
        member_entries = defaultdict(list)
        for entry in self._entries:
            if entry.slot is not None and entry.slot.put is _put_member:
                member_entries[id(entry.slot.owner)].append(entry)
        for value, before in containers:
            if edits := member_entries.get(id(value)):
                expected = set(before)
                for entry in edits:
                    name = entry.slot.name
                    if (name in expected) is not entry.before:
                        raise BoxError("in_doubt", "registration flag changed before write")
                    _put_member(expected, name, entry.after)
                before = expected
            identities = tuple if type(value) is list else frozenset
            if identities(map(id, value)) != identities(map(id, before)):
                raise BoxError("in_doubt", "native effects changed a live container")
        snapshots = [e.before for e in self._entries if type(e.before) is owner]
        exempt = {id(item) for snapshot in snapshots for item, _ in snapshot.attributes}
        checked = [(obj, state, old) for obj, state, old in instances if id(obj) not in exempt]
        object_states = {id(obj): id(state) for obj, state, _ in checked}
        expected = {id(state): old.copy() for _, state, old in checked}
        for entry in self._entries:
            if (slot := entry.slot) is None:
                continue
            key = id(slot.owner)
            put = slot.put
            if key in object_states:
                # Descriptor-backed writes (e.g. function.__code__) are not dict entries.
                if _has_data_descriptor(slot.owner, slot.name):
                    continue
                key = object_states[key]
                put = _put
            if (values := expected.get(key)) is None:
                continue
            if _get(values, slot.name) is not entry.before:
                raise BoxError(
                    "in_doubt", "live object attributes changed before a journaled write"
                )
            put(values, slot.name, entry.after)
        for obj, state, _ in checked:
            values = expected[id(state)]
            if (
                instance_dict(obj) is not state
                or tuple(state) != tuple(values)
                or not same_mapping(state, values)
            ):
                raise BoxError("in_doubt", "native effects changed live object attributes")

    def verify_mappings(self, snapshots, *, ordered=False):
        """Project owned writes onto checkpoint bindings, including inverse writes."""
        expected = {id(space): before.copy() for space, before in snapshots}
        written = set()
        for entry in self._entries:
            if slot := entry.slot:
                if (values := expected.get(id(slot.owner))) is not None:
                    key = slot.name
                    if values.get(key, MISSING) is not entry.before:
                        raise BoxError("in_doubt", "a binding changed before a journaled write")
                    _put(values, key, entry.after)
                    written.add(id(slot.owner))
        if any(not same_mapping(space, expected[id(space)]) for space, _ in snapshots):
            raise BoxError("in_doubt", "mutation made unjournaled binding changes")
        # Callers observe dict order, so an unjournaled reorder is not a restore either.
        if ordered and any(id(s) not in written and [*s] != [*b] for s, b in snapshots):
            raise BoxError("in_doubt", "mutation reordered a live dict")
