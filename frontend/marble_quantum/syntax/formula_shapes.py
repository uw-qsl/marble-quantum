"""Shapes are flat lists of axes: a register type's axes and their extents, and a tuple-valued
expression's component selected through its tuples and projections, as formula text (formula_text) and its size
(formula_size) read them."""
from __future__ import annotations

from marble_quantum.syntax import core as C
from marble_quantum.types import rtypes as R


def select(e: C.Core, k: int) -> tuple[C.Core, list[int]]:
    """The k-th component of tuple-valued e, selected through its tuples and projections before anything is printed:
    the expression reached and the components left to select in it, the next last, which are a variable's axes."""
    left = [k]
    while left:
        match e:
            case C.Proj(operand, index):
                left.append(index)
                e = operand
            case C.Tuple(items):
                e = items[left.pop() - 1]
            case _:  # Every other node is the selected expression.
                return e, left
    return e, left


def extents(t) -> list:
    """The sizes of the axes of a register type, flat, in register order: one for each axis, as they are printed
    (as written, not expanded)."""
    if isinstance(t, R.Range):
        return [R.printed_size(t)]
    return [R.printed_size(axis) for axis in R.axes(t)]
