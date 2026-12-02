"""Reversible writes at a Box transaction safe point."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import chain
from operator import is_
from sys import getrefcount
from types import FunctionType

from ..protocol import BoxError
from .syntax import raw_namespace

MISSING = object()


def _put(mapping, name, value):
    if value is MISSING:
        mapping.pop(name, None)
    else:
        mapping[name] = value


def same_mapping(first, second):
    return first.keys() == second.keys() and all(
        first[key] is value for key, value in second.items()
    )


@dataclass(frozen=True)
class Entry:
    read: object
    write: object
    before: object
    after: object
    same: object = is_
    slot: tuple | None = None

    def verify(self):
        if not self.same(self.read(), self.after):
            raise BoxError("in_doubt", "journaled binding was changed outside Box")


class OwnedReferences:
    """Attribute incoming references from journal values and their Python containers."""

    def __init__(self, roots, counts, slots):
        self.counts = counts
        self.containers = {}
        self.parents = defaultdict(set)
        seen = set()
        pending = list(roots)
        while pending:
            value = pending.pop()
            key = id(value)
            if key in seen:
                continue
            seen.add(key)
            kind = type(value)
            if kind is FunctionType:
                for name in ("__defaults__", "__kwdefaults__"):
                    defaults = getattr(value, name)
                    if defaults is not None:
                        if (key, name) not in slots:
                            counts[id(defaults)] += 1
                        pending.append(defaults)
            if kind not in (dict, tuple, list, set, frozenset):
                continue
            self.containers[key] = value
            counts[key] += 1  # This index itself retains the container.
            items = chain.from_iterable(value.items()) if kind is dict else value
            for item in items:
                counts[id(item)] += 1
                self.parents[id(item)].add(key)
                pending.append(item)

    def escaped_container(self, key):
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

    def mark(self):
        return len(self._entries)

    def commit_slice(self, mark):
        return tuple(self._entries[mark:])

    def change(self, read, write, apply, *, same=is_, slot=None):
        before = read()
        try:
            apply()
        finally:
            self._entries.append(Entry(read, write, before, read(), same, slot))

    def set(self, read, write, value, *, slot=None):
        self.change(read, write, lambda: write(value), slot=slot)
        if self._entries[-1].after is not value:
            raise BoxError("in_doubt", "journaled write did not settle")

    def mapping(self, mapping, name, value):
        self.set(
            lambda: mapping.get(name, MISSING),
            lambda item: _put(mapping, name, item),
            value,
            slot=(mapping, name),
        )

    def record_mapping(self, mapping, name, before):
        self._entries.append(
            Entry(
                lambda: mapping.get(name, MISSING),
                lambda item: _put(mapping, name, item),
                before,
                mapping.get(name, MISSING),
                slot=(mapping, name),
            )
        )

    def track_mapping(self, mapping, before):
        for name in mapping.keys() | before.keys():
            if mapping.get(name, MISSING) is not before.get(name, MISSING):
                self.record_mapping(mapping, name, before.get(name, MISSING))

    def attr(self, obj, name, value):
        self.set(
            lambda: getattr(obj, name),
            lambda item: setattr(obj, name, item),
            value,
            slot=(obj, name),
        )

    def class_attr(self, owner, name, value):
        def write(item):
            if item is MISSING:
                delattr(owner, name)
            else:
                setattr(owner, name, item)

        self.set(lambda: raw_namespace(owner).get(name, MISSING), write, value, slot=(owner, name))

    @staticmethod
    def _undo(entry):
        entry.verify()
        entry.write(entry.before)
        if not entry.same(entry.read(), entry.before):
            raise BoxError("in_doubt", "journal did not restore the original binding")

    def undo_to(self, mark):
        while len(self._entries) > mark:
            self._undo(self._entries[-1])
            self._entries.pop()

    def revert(self, entries):
        for entry in reversed(entries):
            self.change(
                entry.read,
                entry.write,
                lambda: self._undo(entry),
                same=entry.same,
                slot=entry.slot,
            )

    def owned_references(self, retained, snapshots, containers):
        entries = {id(entry): entry for entry in chain(retained, self._entries)}.values()
        roots = [value for entry in entries for value in (entry.before, entry.after)]
        slots, cells, slot_refs = {}, {}, {}
        for entry in entries:
            if entry.slot is not None:
                owner, key = entry.slot
                slots[id(owner), key] = entry.read
                slot_refs[id(entry.slot)] = entry.slot
            for operation in (entry.read, entry.write):
                for cell in getattr(operation, "__closure__", None) or ():
                    cells[id(cell)] = cell
        # Reverting an entry retains its original binding and shares its read/write cells.
        counts = Counter(map(id, roots))
        counts.update(id(read()) for read in slots.values())
        counts.update(id(owner) for owner, _ in slot_refs.values())
        counts.update(id(cell.cell_contents) for cell in cells.values())
        for value, before in snapshots:
            counts[id(value)] += 1
            counts.update(id(item) for pair in before.items() for item in pair)
        for value, before in containers:
            counts[id(value)] += 1
            counts.update(map(id, before))
        return OwnedReferences(roots, counts, slots)

    def verify_mappings(self, snapshots):
        """Project owned writes onto checkpoint bindings, including inverse writes."""
        expected = {id(space): before.copy() for space, before in snapshots}
        for entry in self._entries:
            if entry.slot is not None:
                space, key = entry.slot
                if (values := expected.get(id(space))) is not None:
                    if values.get(key, MISSING) is not entry.before:
                        raise BoxError("in_doubt", "a binding changed before a journaled write")
                    _put(values, key, entry.after)
        if any(not same_mapping(space, expected[id(space)]) for space, _ in snapshots):
            raise BoxError("in_doubt", "mutation made unjournaled binding changes")
