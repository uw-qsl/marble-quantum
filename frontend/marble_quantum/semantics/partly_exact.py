"""Numbers over a grid, each held exactly or, where marked, only as a double: what an irrational value reaches.

sqrt(2), pi, exp(1), log(2), phase(1, 3) and a power to a non-integer exponent are irrational, and the denotation does
not compute them exactly (a bound on their error is a choice still open). An entry they reach is marked `inexact` and
carried as a double; every other entry stays exact (complex_rationals), whatever sits beside it. Example: sqrt(i + 1)
over i in Range 2 is exactly 1 at i = 0 and the double 1.4142135623730951 at i = 1, marked.

An exact zero absorbs: 0 times anything, and 0 divided by anything, is exactly 0, as s / 0 = 0 is; x^0 = 1. A decision
on a marked entry is never its double's (the double may be a rounding of 0): whether a divisor, a log's argument or a
power's base is 0 and which side of a cut an argument is on are decided by the exact layer (denotation_value.py asks
it, and passes what it decided to divided_by, power and exact_functions.py); an integer operation, a comparison or a
subscript that reads a marked entry is refused (fe.undecided-number). Where the exact layer leaves a value's question
undecided, the double decides as before and the entry stays marked; a convention counted there is refused.

A Value of the evaluator is a ComplexRationals where every entry is exact, else a PartlyExact; the functions here take
either.
"""
from __future__ import annotations

import numpy as np

from marble_quantum.diagnostics import refuse_undecided
from marble_quantum.semantics.complex_rationals import ComplexRationals, exact_number
from marble_quantum.semantics.exact import float_range_refusal


class PartlyExact:
    """exact: the exact values (0 where marked); approximations: the doubles of the marked entries (0 elsewhere);
    inexact: the marks. All three of the grid's shape."""
    __array_ufunc__ = None
    __hash__ = None
    __slots__ = ('exact', 'approximations', 'inexact')

    def __init__(self, exact: ComplexRationals, approximations: np.ndarray, inexact: np.ndarray):
        self.exact, self.approximations, self.inexact = exact, approximations, inexact

    def __array__(self, dtype=None, copy=None):
        raise TypeError('a partly exact value met numpy: make its doubles() where the denotation leaves it')

    def __bool__(self):
        raise TypeError('a partly exact value has no truth value')

    @property
    def shape(self) -> tuple:
        return self.inexact.shape

    @property
    def ndim(self) -> int:
        return self.inexact.ndim

    @property
    def size(self) -> int:
        return self.inexact.size

    def doubles(self):
        """The double of each entry: the nearest double of an exact one, the approximation of a marked one."""
        out = np.where(self.inexact, self.approximations, self.exact.doubles_where(~self.inexact))
        return complex(out) if out.ndim == 0 else out

    def __complex__(self) -> complex:
        return complex(np.asarray(self.doubles()).reshape(()))


def made(exact: ComplexRationals, approximations: np.ndarray, inexact) -> ComplexRationals | PartlyExact:
    """The value of these parts: exact where nothing is marked; a marked entry's exact part 0, so that arithmetic on it
    stays small."""
    shape = np.broadcast_shapes(exact.shape, np.shape(approximations), np.shape(inexact))
    inexact = np.broadcast_to(inexact, shape)
    if not inexact.any():
        return exact.broadcast_to(shape) if exact.shape != shape else exact
    exact = ComplexRationals.select(inexact, ComplexRationals.zeros(shape), exact.broadcast_to(shape))
    approximations = np.where(inexact, np.broadcast_to(approximations, shape), 0j)
    return PartlyExact(exact, approximations, np.array(inexact))


def inexactly(approximations) -> PartlyExact:
    """Every entry only a double (pi)."""
    approximations = np.asarray(approximations, dtype=complex)
    return PartlyExact(ComplexRationals.zeros(approximations.shape), approximations,
                       np.ones(approximations.shape, dtype=bool))


def split(x):
    """(exact part, approximations, marks) of a Value or of Index values."""
    if isinstance(x, PartlyExact):
        return x.exact, x.approximations, x.inexact
    x = exact_number(x)
    return x, np.zeros(x.shape, dtype=complex), np.zeros(x.shape, dtype=bool)


def doubles_at(x, where) -> np.ndarray:
    """x's doubles at the entries where `where` holds (its approximation where marked, else its exact value's), 0
    elsewhere: an exact entry is made a double only where a marked entry needs it."""
    exact, approximations, inexact = split(x)
    shape = np.broadcast_shapes(exact.shape, np.shape(where))
    where = np.broadcast_to(where, shape)
    inexact = np.broadcast_to(inexact, shape)
    return np.where(inexact, np.broadcast_to(approximations, shape),
                    exact.broadcast_to(shape).doubles_where(where & ~inexact))


def is_exact_zero(x):
    exact, _, inexact = split(x)
    return np.logical_and(np.logical_not(inexact), exact.is_zero())


def has_inexact(x) -> bool:
    return isinstance(x, PartlyExact)


# ---------------------------------------------------------------- arithmetic, entry by entry

def _binary(a, b, exact_operation, double_operation, absorbed=None):
    """The entrywise operation: exact where both entries are (or where `absorbed` makes the result exact)."""
    (ea, _, ma), (eb, _, mb) = split(a), split(b)
    exact = exact_operation(ea, eb)
    marked = np.logical_or(ma, mb)
    if absorbed is not None:
        marked = np.logical_and(marked, np.logical_not(absorbed))
    if not np.any(marked):
        return exact
    return made(exact, double_operation(doubles_at(a, marked), doubles_at(b, marked)), marked)


def plus(a, b):
    return _binary(a, b, ComplexRationals.plus, np.add)


def minus(a, b):
    return _binary(a, b, lambda x, y: x.plus(-y), np.subtract)


def times(a, b):
    return _binary(a, b, ComplexRationals.times, np.multiply, np.logical_or(is_exact_zero(a), is_exact_zero(b)))


def divided_by(a, b, node=None, zero=False, nonzero=False):
    """a / b, 0 where b is 0. An exact zero on either side gives exactly 0, and so does a marked divisor the exact layer
    decided is 0 (`zero`, by entry). A marked divisor whose double is 0 is refused: decided not 0 (`nonzero`), its
    quotient has no double; undecided, it may be a rounding of a nonzero number, or of 0."""
    _, approximations, mb = split(b)
    absorbed = np.logical_or(np.logical_or(is_exact_zero(a), is_exact_zero(b)), zero)
    at_zero = np.logical_and(np.logical_and(mb, np.equal(approximations, 0)), np.logical_not(absorbed))
    if np.any(np.logical_and(at_zero, nonzero)):
        raise float_range_refusal()
    if np.any(at_zero):
        raise refuse_undecided('fe.undecided-number', 'a divisor known only as a double is 0 there: whether it is 0, '
                                                      'and so whether s / 0 = 0 applies, is not decided', node)

    def quotient(x, y):
        out = np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y)), dtype=complex)
        np.divide(x, y, out=out, where=np.not_equal(y, 0))
        return out
    return _binary(a, b, ComplexRationals.divided_by, quotient, absorbed)


def negated(x):
    if isinstance(x, PartlyExact):
        return PartlyExact(-x.exact, -x.approximations, x.inexact)
    return -x


def conjugated(x):
    if isinstance(x, PartlyExact):
        return PartlyExact(x.exact.conj(), np.conj(x.approximations), x.inexact)
    return x.conj()


def power(x, exponent, double_power, zero=False, nonzero=False):
    """x^k for integer k: exact where x is, and wherever k = 0; `double_power(doubles, k)` for a marked entry. A marked
    entry the exact layer decided is 0 (`zero`) is exactly 0 (0^k, and 1/0 = 0 where k < 0); one decided not 0
    (`nonzero`) whose |k|-th power's double is 0 has no double for 1/s^-k where k < 0 (refused)."""
    if not isinstance(x, PartlyExact):
        return x.power(exponent)
    marked = np.logical_and(np.logical_and(x.inexact, np.not_equal(exponent, 0)), np.logical_not(zero))
    exact = x.exact.power(exponent)  # a marked entry's exact part is 0: exactly 0 where it is decided 0
    if not np.any(marked):
        return exact
    doubles = np.where(marked, x.approximations, 0j)
    inverted = np.logical_and(np.logical_and(marked, nonzero), np.less(exponent, 0))
    if np.any(inverted) and np.any(np.logical_and(inverted, double_power(doubles, -exponent) == 0)):
        raise float_range_refusal()
    return made(exact, double_power(doubles, exponent), marked)


# ---------------------------------------------------------------- the grid

def _each_part(x, structural):
    """`structural` (reshape, index, transpose, ...) applied to an exact value, or to each part of a partly exact
    one."""
    if not isinstance(x, PartlyExact):
        return structural(x)
    return PartlyExact(structural(x.exact), structural(x.approximations), structural(x.inexact))


def reshape(x, shape):
    return _each_part(x, lambda p: p.reshape(shape) if isinstance(p, ComplexRationals) else np.reshape(p, shape))


def broadcast_to(x, shape):
    return _each_part(x, lambda p: p.broadcast_to(shape) if isinstance(p, ComplexRationals) else
                      np.array(np.broadcast_to(p, shape)))


def at(x, index):
    return _each_part(x, lambda p: p[index])


def transposed(x):
    return _each_part(x, lambda p: p.T)


def stacked(x, count: int, ndim: int):
    """exact.stacked of a Value: the binder's axis leading."""
    padded = (1,) * (ndim + 1 - x.ndim) + x.shape
    return broadcast_to(reshape(x, padded), (count,) + padded[1:])


def select(mask, then, otherwise):
    if not isinstance(then, PartlyExact) and not isinstance(otherwise, PartlyExact):
        return ComplexRationals.select(mask, exact_number(then), exact_number(otherwise))
    (et, at_, mt), (eo, ao, mo) = split(then), split(otherwise)
    return made(ComplexRationals.select(mask, et, eo), np.where(mask, at_, ao), np.where(mask, mt, mo))


def concatenate(values: list):
    if not any(isinstance(v, PartlyExact) for v in values):
        return ComplexRationals.concatenate(values)
    parts = [split(v) for v in values]
    return made(ComplexRationals.concatenate([p[0] for p in parts]),
                np.concatenate([np.broadcast_to(p[1], p[0].shape) for p in parts]),
                np.concatenate([np.broadcast_to(p[2], p[0].shape) for p in parts]))


def block_diagonal(blocks: list, rows: int, cols: int):
    exact = ComplexRationals.block_diagonal([split(b)[0] for b in blocks], rows, cols)
    if not any(isinstance(b, PartlyExact) for b in blocks):
        return exact
    approximations, inexact = np.zeros((rows, cols), dtype=complex), np.zeros((rows, cols), dtype=bool)
    r0, c0 = rows // len(blocks), cols // len(blocks)
    for n, b in enumerate(blocks):
        _, a, m = split(b)
        approximations[n * r0:(n + 1) * r0, n * c0:(n + 1) * c0] = a
        inexact[n * r0:(n + 1) * r0, n * c0:(n + 1) * c0] = m
    return made(exact, approximations, inexact)


# ---------------------------------------------------------------- reductions and products of matrices

def sum_along_first_axis(x):
    if not isinstance(x, PartlyExact):
        return x.sum_along_first_axis()
    marked = x.inexact.any(axis=0)
    terms = doubles_at(x, np.broadcast_to(marked, x.shape))
    return made(x.exact.sum_along_first_axis(), terms.sum(axis=0), marked)


def product_along_first_axis(x):
    if not isinstance(x, PartlyExact):
        return x.product_along_first_axis()
    marked = np.logical_and(x.inexact.any(axis=0), np.logical_not(is_exact_zero(x).any(axis=0)))
    factors = doubles_at(x, np.broadcast_to(marked, x.shape))
    with np.errstate(all='ignore'):
        return made(x.exact.product_along_first_axis(), factors.prod(axis=0), marked)


def matrix_product(a, b):
    """a @ b: an entry is exact where every term of its sum is (each marked factor met by an exact zero)."""
    (ea, _, ma), (eb, _, mb) = split(a), split(b)
    exact = ea.matrix_product(eb)
    if not isinstance(a, PartlyExact) and not isinstance(b, PartlyExact):
        return exact
    live_a = np.logical_not(is_exact_zero(a)).astype(np.int64)
    live_b = np.logical_not(is_exact_zero(b)).astype(np.int64)
    marked = np.logical_or((np.broadcast_to(ma, ea.shape).astype(np.int64) @ live_b) > 0,
                           (live_a @ np.broadcast_to(mb, eb.shape).astype(np.int64)) > 0)
    if not marked.any():
        return exact
    rows, cols = marked.any(axis=1), marked.any(axis=0)
    left = doubles_at(a, np.broadcast_to(rows[:, None], ea.shape))
    right = doubles_at(b, np.broadcast_to(cols[None, :], eb.shape))
    return made(exact, left @ right, marked)


def kron(a, b):
    (m, n), (p, q) = a.shape, b.shape
    return reshape(times(reshape(a, (m, 1, n, 1)), reshape(b, (1, p, 1, q))), (m * p, n * q))


zeros = ComplexRationals.zeros
