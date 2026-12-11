"""sqrt, log, exp, phase and a power to a non-integer exponent, entry by entry: exact where the value is rational, a
marked double (partly_exact.py) where it is not.

Rational values: the square root of a Gaussian rational that is a square (sqrt(3 + 4i) = 2 + i, sqrt(-4) = 2i,
sqrt(9/4) = 3/2), a power s^(p/q) whose q-th root is rational (8^(1/3) = 2, (9/4)^(3/2) = 27/8, (-4)^(1/2) = 2i), exp 0,
log 0 = 0 (a convention) and log 1, and a phase at a quarter turn. Every other value is a double, and its branch is read
from the exact value: the cut of sqrt, log and a power lies along the negative reals, and an imaginary part that is
exactly 0 is on its upper side, one that is negative on its lower side even where its double underflows to 0
(sqrt(-1 - 10^-400 i) is -i, not i). For an argument known only as a double the evaluator asks the exact layer
(denotation_value.py) and passes what it decided: whether the entry is 0 (log 0 = 0 and 0^t, exactly) and the sign of
its imaginary part (`side`), never read from the double (sqrt(-1 - pi i / 10^14) is near -i, though its double's
imaginary part is within a rounding of 0). Where the exact layer leaves a side or a zero undecided (OPEN), the double
decides as an approximation (principal_arg) and the entry stays marked.
"""
from __future__ import annotations

import cmath
import math
from fractions import Fraction

import numpy as np

from marble_quantum.diagnostics import refuse_undecided
from marble_quantum.semantics import integer_arithmetic as I
from marble_quantum.semantics.complex_rationals import ComplexRationals
from marble_quantum.semantics.exact import finite, float_range_refusal
from marble_quantum.semantics.numbers import principal_arg
from marble_quantum.semantics.partly_exact import broadcast_to, made, split

QUARTER_TURNS = ((1, 0), (0, 1), (-1, 0), (0, -1))  # phase(e, m) where e / m mod 1 is k / 4: i^k
OPEN = 2  # an entry's side, or its being 0, that the exact layer left undecided (or that no path reaches)


def _entries(x):
    """Each entry of x: ('exact', (real, imaginary) as Fractions) or ('double', its approximation)."""
    exact, approximations, inexact = split(x)
    shape = exact.shape
    r, i, d = (np.broadcast_to(np.asarray(p, dtype=object), shape) for p in exact.parts())
    inexact = np.broadcast_to(inexact, shape)
    approximations = np.broadcast_to(approximations, shape)
    for index in np.ndindex(shape):
        if inexact[index]:
            yield index, ('double', complex(approximations[index]))
        else:
            yield index, ('exact', (Fraction(int(r[index]), int(d[index])), Fraction(int(i[index]), int(d[index]))))


def _built(shape, results):
    """A Value from results by entry: ('exact', (real, imaginary)) or ('double', complex)."""
    real, imaginary = np.zeros(shape, dtype=object), np.zeros(shape, dtype=object)
    denominator = np.ones(shape, dtype=object)
    approximations, inexact = np.zeros(shape, dtype=complex), np.zeros(shape, dtype=bool)
    for index, (kind, value) in results:
        if kind == 'exact':
            re, im = value
            common = math.lcm(re.denominator, im.denominator)
            real[index] = re.numerator * (common // re.denominator)
            imaginary[index] = im.numerator * (common // im.denominator)
            denominator[index] = common
        else:
            approximations[index], inexact[index] = value, True
    exact = ComplexRationals(I.stored(real), I.stored(imaginary), I.stored(denominator))
    return made(exact._reduced(), approximations, inexact)


def _scaled(n: int, shift: int) -> float:
    """n / 2^shift as a double, the sign of a nonzero n kept where it underflows."""
    if shift <= 0:
        return float(n)
    value = float(abs(n) >> shift)
    return -value if n < 0 else value  # -0.0 where a negative n underflows


def _double(value) -> complex:
    """An exact value's double for a branch: its imaginary part's sign kept where it underflows to 0."""
    re, im = value
    out = complex(finite(re), finite(im))
    return complex(out.real, -0.0) if out.imag == 0 and im < 0 else out


def _decided(facts, shape, fill):
    """An array of `shape` of what the exact layer decided of a marked argument's entries (denotation_value.py), or
    `fill` everywhere where it was asked nothing."""
    return np.full(shape, fill) if facts is None else np.broadcast_to(facts, shape)


def _sided(z: complex, side) -> complex:
    """A marked entry's double on its exact side of the cut along the negative reals: side -1 below it, 0 on the real
    axis (the cut's upper side, +0), 1 above it; principal_arg's approximation where the side is OPEN."""
    if side == OPEN:
        return principal_arg(z)
    return complex(z.real, 0.0 if side == 0 else math.copysign(abs(z.imag), side))


def _log_of_marked(z: complex, exact) -> complex:
    """The principal log of a marked entry decided not 0 and placed on its side (_sided): its double's, or where that
    double underflowed to 0 or overflowed, the double of its exact value's log (its native closed value, decided 0 or
    not by the exact layer), refused where that has no decimal a double holds."""
    if z != 0 and math.isfinite(abs(z)):
        return complex(np.log(z))
    from marble_quantum._native import math as native
    try:
        out = complex(*(float(part.display(17)) for part in exact.log().parts()))
    except (TypeError, ValueError, OverflowError, native.EvaluationError):
        raise float_range_refusal() from None
    if not math.isfinite(abs(out)):
        raise float_range_refusal()
    return out


def _log_of_exact(value) -> complex:
    """The principal log of a nonzero exact value, from its integers (no double of the value itself is made): its
    magnitude by math.log of integers, its argument by atan2 of the parts scaled alike, an imaginary part that is
    exactly 0 on the upper side of the cut and the sign of one that underflows kept."""
    re, im = value
    common = math.lcm(re.denominator, im.denominator)
    r, i = re.numerator * (common // re.denominator), im.numerator * (common // im.denominator)
    shift = max(abs(r).bit_length(), abs(i).bit_length()) - 1000
    return complex(math.log(r * r + i * i) / 2 - math.log(common), math.atan2(_scaled(i, shift), _scaled(r, shift)))


def _square_root(value):
    """The rational principal square root of a Gaussian rational, or None: z = (r + i i) / d is a square when
    r^2 + i^2 = s^2 and 2d (s + r), 2d (s - r) are squares a^2, b^2; then sqrt(z) = (a + sign(i) b i) / (2d), with
    sign(0) = + (the upper side of the cut)."""
    re, im = value
    d = math.lcm(re.denominator, im.denominator)
    r, i = re.numerator * (d // re.denominator), im.numerator * (d // im.denominator)
    s = I.root(r * r + i * i, 2)
    if s is None:
        return None
    a, b = I.root(2 * d * (s + r), 2), I.root(2 * d * (s - r), 2)
    if a is None or b is None:
        return None
    return Fraction(a, 2 * d), Fraction(-b if i < 0 else b, 2 * d)


def _integer_power(value, k: int):
    re, im = value
    result = ComplexRationals.of_parts(re, im).power(k)  # refused past MAX_BITS bits
    r, i, d = (int(p) for p in result.parts())
    return Fraction(r, d), Fraction(i, d)


def _rational_power(value, exponent: Fraction):
    """The rational principal value of value^exponent for a non-integer exponent p/q, or None: 0 for 0; through the
    square root for q = 2; for q > 2 a positive real whose numerator and denominator are q-th powers."""
    re, im = value
    if re == 0 and im == 0:
        return Fraction(0), Fraction(0)
    p, q = exponent.numerator, exponent.denominator
    if q == 2:
        root = _square_root(value)
    elif im == 0 and re > 0:
        numerator, denominator = I.root(re.numerator, q), I.root(re.denominator, q)
        root = None if numerator is None or denominator is None else (Fraction(numerator, denominator), Fraction(0))
    else:
        root = None
    return None if root is None else _integer_power(root, p)


# ---------------------------------------------------------------- the functions, entry by entry

def square_root(x, side=None):
    """The principal square root; a marked entry's on the side of the cut its exact value is on (`side`: -1, 0 or 1 by
    entry, OPEN where undecided)."""
    sides = _decided(side, x.shape, OPEN)

    def one(index, kind, value):
        if kind == 'double':
            return 'double', complex(np.sqrt(_sided(value, sides[index])))
        root = _square_root(value)
        return ('exact', root) if root is not None else ('double', complex(np.sqrt(_double(value))))
    return _built(x.shape, ((index, one(index, *entry)) for index, entry in _entries(x)))


def logarithm(x, zero=None, side=None, exact=None):
    """log 0 = 0 (a convention) and log 1 = 0, exactly; otherwise the principal log. A marked entry the exact layer
    decided is 0 (`zero`) is 0 exactly; one it decided is not has its log on its exact side (`side`), from its exact
    value (`exact`) where its double underflowed; an undecided one is its double's, marked (0 where that is 0)."""
    zeros, sides = _decided(zero, x.shape, False), _decided(side, x.shape, OPEN)
    exacts = _decided(exact, x.shape, None)

    def one(index, kind, value):
        if kind == 'double':
            if zeros[index]:
                return 'exact', (Fraction(0), Fraction(0))
            if sides[index] == OPEN:
                z = principal_arg(value)
                return 'double', 0j if z == 0 else complex(np.log(z))
            return 'double', _log_of_marked(_sided(value, sides[index]), exacts[index])
        if value == (0, 0) or value == (1, 0):
            return 'exact', (Fraction(0), Fraction(0))
        return 'double', _log_of_exact(value)
    return _built(x.shape, ((index, one(index, *entry)) for index, entry in _entries(x)))


def exponential(x):
    def one(kind, value):
        if kind == 'exact' and value == (0, 0):
            return 'exact', (Fraction(1), Fraction(0))
        return 'double', cmath.exp(value if kind == 'double' else _double(value))
    return _built(x.shape, ((index, one(*entry)) for index, entry in _entries(x)))


def principal_power(base, exponent, node=None, zero=None, side=None, exact=None, exponent_zero=None):
    """base^exponent for a number exponent: exp(t log s), 0 at s = 0 but s^0 = 1 (1/0 = 0 where Re t < 0); exact where
    both are and the value is rational. What the exact layer decided of the marked entries (denotation_value.py): a
    base decided 0 (`zero`) is a 0 base; one decided not 0 has its log on its exact side (`side`), from its exact value
    (`exact`) where its double underflowed; at a 0 base, a marked exponent decided 0 or not (`exponent_zero`: 1, 0, or
    OPEN) makes the value 1 or 0 exactly."""
    shape = np.broadcast_shapes(base.shape, exponent.shape)
    exponents = dict(_entries(exponent if exponent.shape == shape else broadcast_to(exponent, shape)))
    zeros, sides = _decided(zero, shape, False), _decided(side, shape, OPEN)
    exponent_zeros, exacts = _decided(exponent_zero, shape, OPEN), _decided(exact, shape, None)

    def one(index, kind, value):
        t_kind, t = exponents[index]
        if (kind == 'exact' and value == (0, 0)) or (kind == 'double' and zeros[index]):  # 0^t = 0 but 0^0 = 1
            if t_kind == 'exact':
                return 'exact', (Fraction(int(t == (0, 0))), Fraction(0))
            if exponent_zeros[index] != OPEN:  # a marked exponent the exact layer decided is 0 or not
                return 'exact', (Fraction(int(exponent_zeros[index])), Fraction(0))
            # undecided: its double decides, and the entry is a double, marked; either way its value is 0 or 1
            return 'double', complex(t == 0)
        if kind == 'exact' and t_kind == 'exact' and t[1] == 0:
            if t[0].denominator == 1:
                return 'exact', _integer_power(value, int(t[0]))
            rational = _rational_power(value, t[0])
            if rational is not None:
                return 'exact', rational
        t = complex(finite(t[0]), finite(t[1])) if t_kind == 'exact' else t
        if kind == 'double':
            if sides[index] != OPEN:  # decided not 0, on its side
                return 'double', cmath.exp(t * _log_of_marked(_sided(value, sides[index]), exacts[index]))
            z = principal_arg(value)
            if z == 0:
                raise refuse_undecided('fe.undecided-number', 'a power of a base known only as a double that is 0 '
                                                              'there: whether the base is 0 is not decided', node)
            return 'double', cmath.exp(t * cmath.log(z))
        return 'double', cmath.exp(t * _log_of_exact(value))
    base = base if base.shape == shape else broadcast_to(base, shape)
    return _built(shape, ((index, one(index, *entry)) for index, entry in _entries(base)))


def turned(turns):
    """exp(2 pi i f) for f = e / m mod 1, exact (in [0, 1)) or a double: exact at a quarter turn."""
    def one(kind, value):
        if kind == 'exact' and value[1] == 0 and (4 * value[0]).denominator == 1:
            re, im = QUARTER_TURNS[int(4 * value[0]) % 4]
            return 'exact', (Fraction(re), Fraction(im))
        f = value if kind == 'double' else complex(finite(value[0]), finite(value[1]))
        return 'double', cmath.exp(2j * math.pi * f)
    return _built(turns.shape, ((index, one(*entry)) for index, entry in _entries(turns)))
