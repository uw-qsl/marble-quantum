"""Which basis state stores each register value.

>>> from marble_quantum import type_from_text
>>> axes = type_from_text('Range 2 * Range 3')
>>> basis_state_for_value(axes, (1, 2))  # 1 followed by 10 in binary
6
>>> basis_states_for_values(axes)
[0, 1, 2, 4, 5, 6]

A Range uses the binary digits of its value. A product concatenates its
components' digits, first component highest. The stored matrix has its entries
on those states in value order and zeros on padding. This embedding preserves
the singular values.
"""
from __future__ import annotations

import numpy

from marble_quantum.syntax.traversal import call, iterative
from marble_quantum.types import rtypes as register_types


def width(register_type, params: dict | None = None) -> int:
    """w_t: ceil(log2 m) for Range m (0 for Range 1); the sum of the components' widths for a product."""
    bits = 0
    for axis in register_types.axes(register_type):
        m = register_types.count(axis, params)
        if m < 1:
            raise ValueError(f'Range {m} has no values')
        bits += (m - 1).bit_length()
    return bits


@iterative
def basis_state_for_value(register_type, value, params: dict | None = None) -> int:
    """The basis state that stores `value`, a value of t (an int for a Range, a tuple for a product)."""
    register_type = register_types.base(register_type)
    if isinstance(register_type, register_types.Range):
        m = register_types.count(register_type, params)
        if not (isinstance(value, int) and 0 <= value < m):
            raise ValueError(f'{value!r} is not a value of Range {m}')
        return value
    if not (isinstance(value, tuple) and len(value) == len(register_type.components)):
        raise ValueError(f'{value!r} is not a value of a {len(register_type.components)}-component product')
    out = 0
    for c, x in zip(register_type.components, value):
        out = (out << width(c, params)) | (yield call(basis_state_for_value, c, x, params))
    return out


def basis_states_for_values(t, params: dict | None = None) -> list[int]:
    """The basis states that store the values of t, in the order of values."""
    return [basis_state_for_value(t, v, params) for v in register_types.values(t, params)]


def padding(t, params: dict | None = None) -> list[int]:
    """The basis states of t's register that store no value, in increasing order."""
    used = set(basis_states_for_values(t, params))
    return [s for s in range(2 ** width(t, params)) if s not in used]


def stored(a: numpy.ndarray, out_type, in_type, params: dict | None = None) -> numpy.ndarray:
    """E_out A E_in^dagger: the 2^w_out x 2^w_in matrix with A on the value states and zeros on padding."""
    rows, cols = basis_states_for_values(out_type, params), basis_states_for_values(in_type, params)
    if a.shape != (len(rows), len(cols)):
        raise ValueError(f'a matrix on these types is {len(rows)} x {len(cols)}, not {a.shape[0]} x {a.shape[1]}')
    out = numpy.zeros((2 ** width(out_type, params), 2 ** width(in_type, params)), dtype=a.dtype)
    out[numpy.ix_(rows, cols)] = a
    return out
