"""The integer operations of numbers in the denotation: floor(Re x), whether x is an integer, and the order and
equality of numbers. An exact number (complex_rationals) is decided exactly. A number known only as a double
(partly_exact: an irrational value reached it) is not decided by its double: a floor, an integrality test or a
comparison that reads one is refused (fe.undecided-number), since the double may be a rounding of an integer, of the
other side, or of 0; whether one is 0, and its side of a branch cut, the exact layer decides (denotation_value.py).
principal_arg places such a double on a side of a branch cut, as an approximation, only where the exact layer leaves
the side undecided.
"""
from __future__ import annotations

import numpy as np

from marble_quantum.diagnostics import refuse_undecided
from marble_quantum.semantics import partly_exact as P
from marble_quantum.semantics.complex_rationals import ComplexRationals, exact_number

TOLERANCE = 1e-13  # a few hundred roundings of a value near 1
RELATIVE = 1e-12  # about a thousand doubles' spacing of a large value


def within(d, size):
    """|d| is a rounding of a value of this size: TOLERANCE near 0, RELATIVE of it past 0.1."""
    return np.abs(d) <= np.maximum(TOLERANCE, RELATIVE * np.abs(size))


def principal_arg(z):
    """A double z for a principal branch (sqrt, log, a number power), as an approximation where the exact layer leaves
    its side undecided: an imaginary part within a rounding of 0 is +0, so that a negative real made in doubles,
    exp(-i pi) = -1 - 1.2e-16 i, is on the cut's upper side, as its exact value is (sqrt(exp(-i pi)) is i). A side the
    exact layer decides is read from the exact value instead (exact_functions.py)."""
    z = np.asarray(z, dtype=complex)
    out = np.where(within(np.imag(z), z), np.real(z) + 0j, z + 0j)
    return complex(out) if out.ndim == 0 else out


def is_value(x) -> bool:
    return isinstance(x, (ComplexRationals, P.PartlyExact))


def decided(x, node=None):
    """x as an exact number or an integer, refused where an entry is known only as a double."""
    if isinstance(x, P.PartlyExact):
        raise refuse_undecided('fe.undecided-number', 'an integer operation, a comparison or a subscript reads a '
                                                      'number known only as a double here (an irrational value '
                                                      'reached it)', node)
    return x


def floor_of_real(x, node=None):
    """floor(Re x): an int, or an integer array; an integer value stays itself."""
    x = decided(x, node)
    return x.floor_of_real() if isinstance(x, ComplexRationals) else x


def integral(x, node=None):
    """x is an integer: real, and its real part an integer."""
    x = decided(x, node)
    if isinstance(x, ComplexRationals):
        return x.is_integer()
    return True if isinstance(x, (int, np.integer)) else np.ones(np.shape(x), dtype=bool)


def compare(a, b, op: str, node=None):
    """a == b as numbers; a < b and a <= b of their real parts."""
    a, b = exact_number(decided(a, node)), exact_number(decided(b, node))
    out = a.equals(b) if op == '==' else a.real_less(b, or_equal=op == '<=')
    return bool(out) if np.ndim(out) == 0 else out
