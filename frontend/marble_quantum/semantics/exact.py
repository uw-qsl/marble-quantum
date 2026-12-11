"""The denotation's size limits, the grids of a type's values, and the double of an exact number.

The integers the denotation holds follow integer_arithmetic.py's policy (int64 within 2^62, else Python integers); a
number, an Index value or a part of an exact number, beyond 2^MAX_BITS is refused (error[too-large], fe.bits).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from marble_quantum.diagnostics import refusal
from marble_quantum.limits import MAX_BITS
from marble_quantum.syntax.traversal import Stack, call, gather, iterative, visit_all
from marble_quantum.types import rtypes as R


def check_bits(bits: int, node=None, what: str = 'an index value') -> None:
    """Refused past MAX_BITS bits: an index value, or a numerator or denominator of an exact number."""
    if bits > MAX_BITS:
        raise refusal('fe.bits', 'bits', bits, MAX_BITS, f'{what} here needs more than {MAX_BITS} bits; the '
                      f'denotation is for testing at small sizes', node)


# ---------------------------------------------------------------- the values of a type, as grids

@dataclass(frozen=True)
class Env:
    """The values of the variables in scope, the number of grid axes they span, and the path condition: where on the
    grid the guards on the way to the expression hold (True where there are none), which decides where a convention
    reached is counted."""
    vars: dict
    ndim: int
    guard: object = True

    def bind(self, name, value, extra_axes: int) -> 'Env':
        return Env({**self.vars, name: value}, self.ndim + extra_axes, self.guard)

    def guarded(self, condition) -> 'Env':
        """The environment under one more guard; this one, when the guard is True."""
        if isinstance(condition, (bool, np.bool_)) and condition:
            return self
        return Env(self.vars, self.ndim, np.logical_and(self.guard, condition))

    def shape(self, *masks) -> tuple:
        """The shape of the grid the environment spans, with that of the masks."""
        shapes = [np.shape(leaf) for v in self.vars.values() for leaf in leaves(v)]
        return np.broadcast_shapes(np.shape(self.guard), *shapes, *(np.shape(m) for m in masks))


def stacked(r: np.ndarray, k: int, ndim: int) -> np.ndarray:
    """A body's values with the binder's axis leading: k entries along axis 0, broadcast to the grid's ndim + 1 axes."""
    r = r.reshape((1,) * (ndim + 1 - r.ndim) + r.shape)
    return np.broadcast_to(r, (k,) + r.shape[1:])


def strides(sizes: list[int]) -> list[int]:
    """The stride of each component in the order of values: the first component varies slowest."""
    return [math.prod(sizes[r + 1:]) for r in range(len(sizes))]


def leaves(v):
    pending = Stack([v])
    while pending:
        value = pending.pop()
        if isinstance(value, tuple):
            pending.visit(value)
        else:
            yield value


@iterative
def map_leaves(v, f):
    if isinstance(v, tuple):
        return tuple((yield from visit_all(map_leaves, v, f)))
    return f(v)


@iterative
def decompose(t, flat: np.ndarray, params: dict):
    """The value of t numbered `flat` in its flat order: an array for a Range, a tuple for a product."""
    if isinstance(t, R.Range):
        return flat
    sizes = [R.count(c, params) for c in t.components]
    return tuple((yield from gather((call(decompose, c, (flat // stride) % size, params)
                                      for c, size, stride in zip(t.components, sizes, strides(sizes))))))


@iterative
def flat_index(t, v):
    """(valid, number) of the index value v in the concrete type t: valid when v is a value of t."""
    if isinstance(t, R.Range):
        m = int(t.size)
        if isinstance(v, int):
            return (0 <= v < m), (v if 0 <= v < m else 0)
        valid = np.logical_and(np.greater_equal(v, 0), np.less(v, m)).astype(bool)
        return valid, v
    sizes = [R.count(c) for c in t.components]
    valid, flat = True, 0
    for c, x, stride in zip(t.components, v, strides(sizes)):
        ok, n = yield call(flat_index, c, x)
        valid = np.logical_and(valid, ok)
        flat = flat + np.where(ok, n, 0) * stride if isinstance(ok, np.ndarray) else flat + (n if ok else 0) * stride
    return valid, flat


def finite(v, convert=float):
    """An exact number's double (convert: float or complex), refused where no double holds it: where the denotation
    makes a double (its matrix at the end, or a value an irrational function reads), an inf would turn a later
    difference into nan, or raise an OverflowError."""
    try:
        out = convert(v)
    except OverflowError:
        out = None
    if out is None or not math.isfinite(abs(out)):
        raise float_range_refusal()
    return out


def float_range_refusal():
    """The refusal of a value no double holds (past 2^1024) where the denotation makes a double."""
    return refusal('fe.float-range', 'float-range', None, 1024,
                   'a result or intermediate value is too large for floating-point evaluation')
