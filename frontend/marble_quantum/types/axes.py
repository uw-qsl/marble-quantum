"""Fixed and parametric axes: an axis, a Range component of a register type, is
fixed when its canonical size mentions no parameter, and parametric when it does. `Range 3`, `Qubits 100` and
`Range (n - n + 3)` are fixed; `Range n` and `Qubits n` are parametric.

Whether an axis is fixed is inferred, never written, and changes no meaning: the denotation does not read it. It says
when a size becomes known, so nothing before parameter values are supplied may change it.
"""
from __future__ import annotations

import re

from marble_quantum import faults
from marble_quantum.types import rtypes as register_types


def is_fixed(t: register_types.Range) -> bool:
    """Whether one Range component is fixed, read off its canonical size."""
    if faults.on('axis-as-written') and t.written is not None:
        return not re.search(r'[A-Za-z_]', t.written_text())
    return not t.size.free_parameters()


def fixed_axes(t) -> tuple[bool, ...]:
    """Whether each of a type's Range components (its leaves) is fixed, in component order."""
    return tuple(map(is_fixed, register_types.axes(t)))


def all_fixed(t) -> bool:
    return all(fixed_axes(t))
