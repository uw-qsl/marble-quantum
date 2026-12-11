"""bits(x): the qubits needed for the values 0, ..., x - 1, symbolically in the parameters.
A World owns the marble_math contexts for size arithmetic (marble.types.size_world).
"""
from __future__ import annotations

from marble_quantum.types.decide import Decider, Unknown
from marble_quantum.types.size import Size
from marble_quantum.types.sizes import exponent_of_two


def bits(size, decider: Decider | None = None):
    """bits(x): the qubits needed for the values 0, ..., x - 1. Where no rule gives a size, the size
    standing for ceil(log2 x) (marble.types.size_world)."""
    decider = decider or Decider()
    size = decider.size(size)
    v = size.constant()
    if v is not None:
        return Size.from_value(max(int(v) - 1, 0).bit_length(), size.world) if v >= 1 else Unknown
    # split x = 2^a + c, with c the constant term
    constant = _constant_term(size)
    exponent = exponent_of_two(size - constant if constant else size)
    if exponent is not None:
        if constant == 0:
            return exponent
        power = Size.power(2, exponent)
        if constant > 0 and decider.less_equal(constant, power) is True:
            return exponent + 1
        if constant < 0 and decider.less_equal(-constant + 1, Size.power(2, exponent - 1)) is True:
            return exponent
    return Size.bits_atom(size)


def _constant_term(x: Size):
    """The sum of the terms of x that are numbers."""
    for coefficient, factors in x.terms():
        if not factors:
            return int(coefficient) if coefficient.denominator == 1 else coefficient
    return 0
