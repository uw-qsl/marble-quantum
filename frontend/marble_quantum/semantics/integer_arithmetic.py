"""Exact integer arithmetic over the denotation's grids: one policy for every integer the evaluator holds, the Index
values and the numerators and denominators of its exact numbers (complex_rationals.py).

An integer is a Python int or a numpy array: int64 while every value is within SAFE = 2^62, so that a sum or a product
of two of them can be bounded before it is made, else Python integers (dtype object). Each operation here bounds its
result first and computes in Python integers when the bound could pass SAFE; `stored` returns to int64 when the values
fit again. Example: 2^61 * 4 is made in Python integers (its bound 2^63 passes SAFE) and stays one; 2^61 * 4 / 8 = 2^60
is stored as int64 again.
"""
from __future__ import annotations

import math

import numpy as np

SAFE = 2 ** 62  # int64 results are trusted up to this magnitude
# The integers a double holds exactly: below it, integer arithmetic in doubles (a matrix product by BLAS) is exact.
DOUBLE_INTEGERS = 2 ** (np.finfo(np.float64).nmant + 1)


def holds_python_integers(x) -> bool:
    """An array of Python integers (dtype object), as opposed to int64."""
    return isinstance(x, np.ndarray) and x.dtype == object


def magnitude(x) -> int:
    """The largest magnitude of an integer (Python int or array); 0 for an empty array."""
    if isinstance(x, (int, np.integer)):
        return abs(int(x))
    if x.size == 0:
        return 0
    if x.dtype == object:
        return int(np.max(np.abs(x)))  # numpy's loop over the Python integers
    return max(int(x.max()), -int(x.min()))  # without abs, which wraps at -2^63


def int_max(x) -> int:
    """The largest value of an integer (Python int or array); 0 for an empty array."""
    if isinstance(x, (int, np.integer)):
        return int(x)
    if x.size == 0:
        return 0
    return int(max(x.flat)) if x.dtype == object else int(np.max(x))


def int_min(x) -> int:
    """The smallest value of an integer (Python int or array); 0 for an empty array."""
    if isinstance(x, (int, np.integer)):
        return int(x)
    if x.size == 0:
        return 0
    return int(min(x.flat)) if x.dtype == object else int(np.min(x))


def as_python_integers(x):
    """x as Python integers: an object array, or an int."""
    if isinstance(x, np.ndarray):
        return x if x.dtype == object else x.astype(object)
    return int(x)


def too_big(x) -> bool:
    """A Python integer that int64 arithmetic cannot hold safely."""
    return isinstance(x, (int, np.integer)) and not (-SAFE <= int(x) <= SAFE)


def needs_python_integers(*xs, bound: int = 0) -> bool:
    """An operand is held in Python integers or past SAFE, or a result within `bound` could pass SAFE."""
    return bound > SAFE or any(holds_python_integers(x) or too_big(x) for x in xs)


def lift(*xs, bound: int = 0):
    """The operands as Python integers where needs_python_integers holds, else unchanged."""
    if needs_python_integers(*xs, bound=bound):
        return tuple(as_python_integers(x) for x in xs)
    return xs


def stored(x):
    """An integer as the policy holds it: an int for one value, int64 within SAFE, else Python integers."""
    if isinstance(x, (bool, np.bool_, np.integer)):
        return int(x)
    if not isinstance(x, np.ndarray):
        return x
    if x.dtype == bool:
        return x.astype(np.int64)
    if x.dtype == object:
        return x.astype(np.int64) if magnitude(x) <= SAFE else x
    return x.astype(object) if magnitude(x) > SAFE else x


def narrow(x):
    """Back to int64 when an object array fits (an int for a numpy integer)."""
    if holds_python_integers(x) and magnitude(x) <= SAFE:
        return x.astype(np.int64)
    if isinstance(x, np.integer):
        return int(x)
    return x


def safe_divisor(b):
    """(where b is 0, b with those entries replaced by 1), for the conventions of division and reduction by 0."""
    zero = np.equal(b, 0).astype(bool)
    return zero, np.where(zero, 1, b)


def select(c, a, b):
    """np.where of integers, without making arrays of scalars."""
    if isinstance(c, (bool, np.bool_)) and not isinstance(a, np.ndarray) and not isinstance(b, np.ndarray):
        return a if c else b
    if needs_python_integers(a, b):
        return narrow(np.where(c, np.asarray(as_python_integers(a), dtype=object),
                               np.asarray(as_python_integers(b), dtype=object)))
    return np.where(c, a, b)


# ---------------------------------------------------------------- operations, each bounded before it is made

def is_constant_integer(x, k: int) -> bool:
    """x is the plain int k: a part held as one number for the whole grid, which arithmetic can skip."""
    return isinstance(x, int) and x == k


def times(a, b):
    if is_constant_integer(a, 0) or is_constant_integer(b, 0):
        return 0
    if is_constant_integer(a, 1):
        return b
    if is_constant_integer(b, 1):
        return a
    if isinstance(a, int) and isinstance(b, int):
        return a * b
    a, b = lift(a, b, bound=magnitude(a) * magnitude(b))
    return narrow(a * b)


def plus(a, b):
    if is_constant_integer(a, 0):
        return b
    if is_constant_integer(b, 0):
        return a
    if isinstance(a, int) and isinstance(b, int):
        return a + b
    a, b = lift(a, b, bound=magnitude(a) + magnitude(b))
    return narrow(a + b)


def negated(a):
    return -a if isinstance(a, int) else narrow(np.negative(as_python_integers(a) if magnitude(a) > SAFE else a))


def absolute(a):
    return abs(a) if isinstance(a, int) else narrow(np.abs(a))


def sign(a):
    if isinstance(a, int):
        return (a > 0) - (a < 0)
    return (a > 0).astype(np.int64) - (a < 0).astype(np.int64)


def divided_exactly(a, divisor):
    """a / divisor, where the divisor divides a."""
    if is_constant_integer(divisor, 1):
        return a
    if isinstance(a, int) and isinstance(divisor, int):
        return a // divisor
    a, divisor = lift(a, divisor)
    return narrow(np.floor_divide(a, divisor))


def remainder(a, divisor):
    """a mod divisor, for a positive divisor."""
    if isinstance(a, int) and isinstance(divisor, int):
        return a % divisor
    a, divisor = lift(a, divisor)
    return narrow(np.mod(a, divisor))


def gcd(a, b):
    if isinstance(a, int) and isinstance(b, int):
        return math.gcd(a, b)
    a, b = lift(a, b)
    return narrow(np.gcd(a, b))


def gcd_of_all(a) -> int:
    if isinstance(a, int):
        return abs(a)
    return int(np.gcd.reduce(a.ravel())) if a.size else 0


def compared(relation, a, b):
    """relation(a, b) of two integers (np.equal, np.less, ...)."""
    a, b = lift(a, b)
    return relation(a, b)


def matrix_product(a, b):
    """a @ b exactly: by BLAS in doubles while every partial sum is an integer a double holds, else in int64, else in
    Python integers; 0 (the int) for a factor that is 0."""
    if is_constant_integer(a, 0) or is_constant_integer(b, 0):
        return 0
    bound = a.shape[-1] * magnitude(a) * magnitude(b)
    if bound <= DOUBLE_INTEGERS:
        if bound == 0:  # a factor of zeros: its partner may be past what a double holds
            return np.zeros((a.shape[0], b.shape[1]), dtype=np.int64)
        return np.rint(np.asarray(a, dtype=float) @ np.asarray(b, dtype=float)).astype(np.int64)
    if bound <= SAFE:
        return np.asarray(a, dtype=np.int64) @ np.asarray(b, dtype=np.int64)
    return narrow(as_python_integers(a) @ as_python_integers(b))


def sum_along_first_axis(a, count: int):
    """The sum of `count` copies of a's leading axis, a constant part counted `count` times."""
    if isinstance(a, int):
        return a * count
    (a,) = lift(a, bound=count * magnitude(a))
    return narrow(a.sum(axis=0))


def root(n: int, degree: int) -> int | None:
    """The integer whose `degree`-th power is n (n >= 0), or None where there is none, decided in integers: the root's
    floor by isqrt or by Newton's iteration from above, then its power compared with n (a double's guess would miss
    the root of (2^53 + 1)^3). No integer past twice n's size is made: a root of n >= 2 is at least 2, and 2^degree
    passes n once the degree reaches n's bit length, so there is none to look for; below that degree, every guess is
    at most twice the root and its powers within twice n's bits."""
    if n < 2:
        return n
    if degree >= n.bit_length():
        return None
    if degree == 2:
        floor = math.isqrt(n)
    else:  # from 2^ceil(bits / degree), at least the root, down to the root's floor
        floor = 1 << -(-n.bit_length() // degree)
        while True:
            better = ((degree - 1) * floor + n // floor ** (degree - 1)) // degree
            if better >= floor:
                break
            floor = better
    return floor if floor ** degree == n else None
