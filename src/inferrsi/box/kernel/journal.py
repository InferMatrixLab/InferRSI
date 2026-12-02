"""Reversible writes at a Box transaction safe point."""

from dataclasses import dataclass
from operator import is_

from ..protocol import BoxError

MISSING = object()


def _put(mapping, name, value):
    if value is MISSING:
        mapping.pop(name, None)
    else:
        mapping[name] = value


def same_objects(first, second):
    return all(a is b for a, b in zip(first, second, strict=True))


@dataclass(frozen=True)
class Entry:
    read: object
    write: object
    before: object
    after: object
    same: object = is_

    def verify(self):
        if not self.same(self.read(), self.after):
            raise BoxError("in_doubt", "journaled binding was changed outside Box")


class Journal:
    """Undo owned writes in reverse and remember the inverse of an uninstall."""

    def __init__(self):
        self._entries = []

    def mark(self):
        return len(self._entries)

    def commit_slice(self, mark):
        return tuple(self._entries[mark:])

    def change(self, read, write, apply, *, same=is_):
        before = read()
        try:
            apply()
        finally:
            self._entries.append(Entry(read, write, before, read(), same))

    def set(self, read, write, value, *, same=is_):
        self.change(read, write, lambda: write(value), same=same)
        if not same(self._entries[-1].after, value):
            raise BoxError("in_doubt", "journaled write did not settle")

    def mapping(self, mapping, name, value):
        self.set(lambda: mapping.get(name, MISSING), lambda item: _put(mapping, name, item), value)

    def attr(self, obj, name, value):
        self.set(lambda: getattr(obj, name), lambda item: setattr(obj, name, item), value)

    def class_attr(self, owner, name, value):
        def write(item):
            if item is MISSING:
                delattr(owner, name)
            else:
                setattr(owner, name, item)

        self.set(lambda: vars(owner).get(name, MISSING), write, value)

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
            self.change(entry.read, entry.write, lambda: self._undo(entry), same=entry.same)
