"""Knowledge content and its atomic implementation."""

from os.path import join as _join

# Keep legacy submodule imports lazy and resolve them only within this package.
__path__.append(_join(__path__[0], "atomic", "_compat"))
