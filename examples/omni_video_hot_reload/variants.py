"""Frozen variants for the adjacent-version video experiment."""

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class Variant:
    tile: int
    both_gates: bool = True
    row_grid: bool = False
    inplace_cross: bool = False
    inplace_gelu: bool = False

    def operations(self):
        names = ["self_gate"]
        if self.both_gates:
            names.append("ffn_gate")
        if self.inplace_cross:
            names.append("cross_add")
        if self.inplace_gelu:
            names.append("ffn_gelu")
        return tuple(names)


_B = Variant(tile=128, both_gates=False)
_C = replace(_B, both_gates=True)
_D = replace(_C, tile=512)
_E = replace(_D, row_grid=True)
_F = replace(_E, inplace_cross=True)
_G = replace(_F, inplace_gelu=True)

VARIANTS = {
    "B": Variant(128),
    "C": Variant(256),
    "D": Variant(512),
    "ladder-B": _B,
    "ladder-C": _C,
    "ladder-D": _D,
    "ladder-E": _E,
    "ladder-F": _F,
    "ladder-G": _G,
}

LADDER = {
    "A": ("base", "Native Wan DiT"),
    "B": ("ladder-B", "Fuse the self-attention gated residual"),
    "C": ("ladder-C", "Fuse the FFN gated residual as well"),
    "D": ("ladder-D", "Increase both fused residual tiles from 128 to 512"),
    "E": ("ladder-E", "Use a two-dimensional row and channel launch grid"),
    "F": ("ladder-F", "Add the cross-attention branch in place"),
    "G": ("ladder-G", "Reuse the first FFN projection buffer for GELU"),
    "H": ("ladder-G", "Reactivate the identical G artifact as an order control"),
}


def candidate_digest(candidate):
    source = Path(__file__)
    digest = hashlib.sha256(source.with_name("worker.py").read_bytes())
    digest.update(source.read_bytes())
    digest.update(candidate.encode("ascii"))
    return digest.hexdigest()
