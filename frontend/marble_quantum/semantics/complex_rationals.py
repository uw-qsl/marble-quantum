"""Complex numbers with rational real and imaginary parts, held exactly over the grids the denotation evaluates on.

Every scalar of the language is an exact complex number. Where a program's values are rational (its literals, its
integers, i, and their sums, differences, products, quotients and integer powers), the denotation holds them as a
ComplexRationals: at each point of a grid, (real_numerator + imaginary_numerator * i) / denominator, with integer
numerators and a positive integer denominator. Example: the two values 1/2 and 1/3 + i are the numerators (1, 1) and
(0, 3) over the denominators (2, 3).

Each part is an integer of integer_arithmetic.py's policy, broadcast against the others; the real numerator has the
grid's shape, an imaginary numerator that is 0 everywhere is the int 0 and a denominator the same everywhere is an int,
so that real values and common denominators cost no more than the integers they are. The public constructor checks
its parts (a positive denominator, integers stored by the policy); the arithmetic builds its results unchecked.

A part past MAX_BITS bits is refused where it is made (fe.bits): never a double in its place. Doubles are made only by
doubles(), the nearest double of each value, refused where no double holds it (fe.float-range); an exact zero is +0 in
both parts. numpy cannot take a ComplexRationals as an array or as a ufunc's operand, and it has no truth value or ==:
a place that would silently compute in doubles fails instead.
"""
from __future__ import annotations

import math
import operator
from fractions import Fraction

import numpy as np

from marble_quantum.semantics import integer_arithmetic as I
from marble_quantum.semantics.exact import check_bits, finite


def _array(x) -> np.ndarray:
    return x if isinstance(x, np.ndarray) else np.array(x, dtype=object if I.too_big(x) else np.int64)


def _nearest(numerator, denominator):
    """numerator / denominator, each value the double nearest it: the division of two doubles that hold their integers
    exactly, else Python's division of integers (correctly rounded too); refused past a double's range."""
    if I.magnitude(numerator) <= I.DOUBLE_INTEGERS and I.magnitude(denominator) <= I.DOUBLE_INTEGERS:
        return np.true_divide(np.asarray(numerator, dtype=float), np.asarray(denominator, dtype=float))
    try:
        quotients = np.frompyfunc(operator.truediv, 2, 1)(I.as_python_integers(numerator),
                                                           I.as_python_integers(denominator))
    except OverflowError:
        finite(math.inf)  # refused: no double holds the value
    return np.asarray(quotients, dtype=float)


class ComplexRationals:
    __array_ufunc__ = None  # numpy's operators defer to this class's, and no ufunc takes it as an object
    __hash__ = None
    __slots__ = ('real_numerator', 'imaginary_numerator', 'denominator')

    def __init__(self, real_numerator, imaginary_numerator=0, denominator=1):
        """Checked: the denominator positive, each part stored by the integer policy (an int64 grid past 2^62 in
        Python integers)."""
        parts = [I.stored(p) for p in (real_numerator, imaginary_numerator, denominator)]
        if not np.all(I.compared(np.greater, parts[2], 0)):
            raise ValueError('the denominator of an exact number is positive')
        self._set(*parts)

    @classmethod
    def _unchecked(cls, real_numerator, imaginary_numerator=0, denominator=1) -> ComplexRationals:
        """The arithmetic's results: parts already of the policy, the denominator positive."""
        out = object.__new__(cls)
        out._set(*(int(p) if isinstance(p, np.integer) else p
                   for p in (real_numerator, imaginary_numerator, denominator)))
        return out

    def _set(self, real_numerator, imaginary_numerator, denominator) -> None:
        shape = np.broadcast_shapes(np.shape(real_numerator), np.shape(imaginary_numerator), np.shape(denominator))
        if np.shape(real_numerator) != shape:
            real_numerator = np.broadcast_to(_array(real_numerator), shape)
        self.real_numerator = real_numerator
        self.imaginary_numerator = imaginary_numerator
        self.denominator = denominator

    @classmethod
    def of_integers(cls, value) -> ComplexRationals:
        """Index values (an int, or an int64, object or bool array) as numbers."""
        return cls(value)

    @classmethod
    def of_number(cls, value) -> ComplexRationals | None:
        """One number: an int, a Fraction, a finite float or complex (the rational its double is), or an exact number
        itself. None for a double that is no number (inf, nan); refused past MAX_BITS bits."""
        if isinstance(value, ComplexRationals):
            return value
        if isinstance(value, np.integer):
            value = int(value)
        real, imaginary = (value.real, value.imag) if isinstance(value, (complex, np.complexfloating)) else (value, 0)
        try:
            real, imaginary = Fraction(real), Fraction(imaginary)
        except (ValueError, OverflowError):
            return None
        return cls.of_parts(real, imaginary)

    @classmethod
    def of_parts(cls, real: Fraction, imaginary: Fraction) -> ComplexRationals:
        """real + imaginary * i, refused past MAX_BITS bits."""
        common = math.lcm(real.denominator, imaginary.denominator)
        out = cls(real.numerator * (common // real.denominator),
                  imaginary.numerator * (common // imaginary.denominator), common)
        check_bits(out.bits(), what='an exact number')
        return out

    @classmethod
    def zeros(cls, shape) -> ComplexRationals:
        return cls._unchecked(np.zeros(shape, dtype=np.int64))

    @classmethod
    def ones(cls, shape) -> ComplexRationals:
        return cls._unchecked(np.ones(shape, dtype=np.int64))

    # ------------------------------------------------------------ what numpy must not do with it

    def __array__(self, dtype=None, copy=None):
        raise TypeError('an exact value met numpy: make its doubles() where the denotation leaves exact arithmetic')

    def __bool__(self):
        raise TypeError('an exact value has no truth value: ask is_zero() or equals()')

    def __eq__(self, other):
        raise TypeError('exact values are compared by equals()')

    __ne__ = __eq__

    # ------------------------------------------------------------ the grid

    def parts(self) -> tuple:
        return self.real_numerator, self.imaginary_numerator, self.denominator

    @property
    def shape(self) -> tuple:
        return np.shape(self.real_numerator)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    def bits(self) -> int:
        """The bits of the largest numerator or denominator."""
        return max(I.magnitude(part).bit_length() for part in self.parts())

    def full(self, part):
        """A part as an array of the grid's shape (a plain int part stays an int)."""
        if isinstance(part, np.ndarray) and part.shape != self.shape:
            return np.broadcast_to(part, self.shape)
        return part

    def reshape(self, shape) -> ComplexRationals:
        r, i, d = self.parts()
        return ComplexRationals._unchecked(np.reshape(self.full(_array(r)), shape), *(
            np.reshape(self.full(p), shape) if isinstance(p, np.ndarray) else p for p in (i, d)))

    def broadcast_to(self, shape) -> ComplexRationals:
        r, i, d = self.parts()
        return ComplexRationals._unchecked(np.broadcast_to(_array(r), shape), i, d)

    def __getitem__(self, index) -> ComplexRationals:
        return ComplexRationals._unchecked(*(self.full(p)[index] if isinstance(p, np.ndarray) else p
                                             for p in self.parts()))

    @property
    def T(self) -> ComplexRationals:
        return ComplexRationals._unchecked(*(self.full(p).T if isinstance(p, np.ndarray) else p for p in self.parts()))

    def stacked(self, count: int, ndim: int) -> ComplexRationals:
        """A body's values with the binder's axis leading (exact.stacked): `count` entries along axis 0, the grid's
        ndim axes after it."""
        padded = (1,) * (ndim + 1 - self.ndim) + self.shape
        return self.reshape(padded).broadcast_to((count,) + padded[1:])

    @staticmethod
    def concatenate(values: list) -> ComplexRationals:
        """The values one after another along the first axis."""
        def joined(k):
            arrays = [np.broadcast_to(_array(v.parts()[k]), v.shape) for v in values]
            big = any(I.holds_python_integers(a) for a in arrays)
            return I.narrow(np.concatenate([a.astype(object) if big else a for a in arrays]))
        return ComplexRationals._unchecked(joined(0), joined(1), joined(2)).with_constant_parts_as_ints()

    @staticmethod
    def select(mask, then: ComplexRationals, otherwise: ComplexRationals) -> ComplexRationals:
        """`then` where the mask holds, else `otherwise` (np.where)."""
        return ComplexRationals._unchecked(*(I.select(mask, a, b) for a, b in zip(then.parts(), otherwise.parts()))
                                           ).with_constant_parts_as_ints()

    @staticmethod
    def block_diagonal(blocks: list, rows: int, cols: int) -> ComplexRationals:
        """The blocks along the diagonal of a rows x cols matrix, 0 elsewhere."""
        r0, c0 = rows // len(blocks), cols // len(blocks)
        out = []
        for k, fill in enumerate((0, 0, 1)):
            big = any(I.holds_python_integers(b.parts()[k]) or I.too_big(b.parts()[k]) for b in blocks)
            part = np.full((rows, cols), fill, dtype=object if big else np.int64)
            for n, b in enumerate(blocks):
                part[n * r0:(n + 1) * r0, n * c0:(n + 1) * c0] = b.parts()[k]
            out.append(I.narrow(part))
        return ComplexRationals._unchecked(*out).with_constant_parts_as_ints()

    # ------------------------------------------------------------ keeping the parts small

    def with_constant_parts_as_ints(self) -> ComplexRationals:
        """The same values, an imaginary numerator that is 0 everywhere as the int 0 and a denominator the same
        everywhere as an int."""
        r, i, d = self.parts()
        if isinstance(i, np.ndarray) and not i.any():
            i = 0
        if isinstance(d, np.ndarray) and d.size and d.min() == d.max():
            d = int(d.flat[0])
        return ComplexRationals._unchecked(r, i, d)

    def _reduced(self) -> ComplexRationals:
        """The same values, each numerator and denominator divided by their common factor (by the factor common to
        the whole grid where the denominator is one int), refused where a part passes MAX_BITS bits."""
        out = self.with_constant_parts_as_ints()
        r, i, d = out.parts()
        if not I.is_constant_integer(d, 1):
            g = math.gcd(d, I.gcd_of_all(r), I.gcd_of_all(i)) if isinstance(d, int) else I.gcd(I.gcd(r, i), d)
            if not I.is_constant_integer(g, 1):
                out = ComplexRationals._unchecked(I.divided_exactly(r, g), I.divided_exactly(i, g),
                                                  I.divided_exactly(d, g)).with_constant_parts_as_ints()
        if any(I.holds_python_integers(p) or I.too_big(p) for p in out.parts()):  # int64 parts are far within
            check_bits(out.bits(), what='an exact number')
        return out

    def each_reduced(self) -> ComplexRationals:
        """The same values, each entry's numerators and denominator divided by their own common factor."""
        r, i, d = self.parts()
        g = I.gcd(I.gcd(r, i), self.full(_array(d)) if self.shape else d)
        return ComplexRationals._unchecked(I.divided_exactly(r, g), I.divided_exactly(i, g),
                                           I.divided_exactly(d, g)).with_constant_parts_as_ints()

    # ------------------------------------------------------------ arithmetic

    def __add__(self, other):
        return self.plus(exact_number(other))

    __radd__ = __add__

    def __sub__(self, other):
        return self.plus(-exact_number(other))

    def __rsub__(self, other):
        return exact_number(other).plus(-self)

    def __mul__(self, other):
        return self.times(exact_number(other))

    __rmul__ = __mul__

    def __matmul__(self, other):
        return self.matrix_product(exact_number(other))

    def __neg__(self) -> ComplexRationals:
        r, i, d = self.parts()
        return ComplexRationals._unchecked(I.negated(r), I.negated(i), d)

    def conj(self) -> ComplexRationals:
        r, i, d = self.parts()
        return ComplexRationals._unchecked(r, I.negated(i), d)

    def plus(self, other: ComplexRationals) -> ComplexRationals:
        (ra, ia, da), (rb, ib, db) = self.parts(), other.parts()
        if isinstance(da, int) and isinstance(db, int):
            d = math.lcm(da, db)
            sa, sb = d // da, d // db
            return ComplexRationals._unchecked(I.plus(I.times(ra, sa), I.times(rb, sb)),
                                               I.plus(I.times(ia, sa), I.times(ib, sb)), d)._reduced()
        return ComplexRationals._unchecked(I.plus(I.times(ra, db), I.times(rb, da)),
                                           I.plus(I.times(ia, db), I.times(ib, da)), I.times(da, db))._reduced()

    def times(self, other: ComplexRationals) -> ComplexRationals:
        (ra, ia, da), (rb, ib, db) = self.parts(), other.parts()
        return ComplexRationals._unchecked(I.plus(I.times(ra, rb), I.negated(I.times(ia, ib))),
                                           I.plus(I.times(ra, ib), I.times(ia, rb)), I.times(da, db))._reduced()

    def matrix_product(self, other: ComplexRationals) -> ComplexRationals:
        """self @ other: exactly zero for a factor of zeros (whatever its partner holds); else each row of self over
        the least common multiple of its own denominators and each column of other over its own, so that an entry's
        denominator never takes another row's, and each entry reduced after. Where the other factor has no zero,
        every term is present and the entries take those common denominators anyway. Where it has zeros and a line's
        common denominator would pass the square of the line's largest one (many coprime denominators in one line),
        the terms the zeros remove would leave the line's numerators grown by denominators no entry takes (A @ I):
        the product is summed along the inner axis instead, each entry over its own denominator."""
        rows = (self.shape[0], other.shape[1])
        if np.all(self.is_zero()) or np.all(other.is_zero()):
            return ComplexRationals.zeros(rows)
        over_rows = self._over_line_denominators(0, bounded=bool(np.any(other.is_zero())))
        over_columns = other._over_line_denominators(1, bounded=bool(np.any(self.is_zero())))
        if over_rows is None or over_columns is None:
            return self._summed_product(other)
        (ra, ia, a_scale), (rb, ib, b_scale) = over_rows, over_columns
        ia, ib = (0 if I.is_constant_integer(x, 0) else np.broadcast_to(_array(x), v.shape)
                  for x, v in ((ia, self), (ib, other)))
        largest_a, largest_b = max(I.magnitude(ra), I.magnitude(ia)), max(I.magnitude(rb), I.magnitude(ib))
        if not (I.is_constant_integer(ia, 0) and I.is_constant_integer(ib, 0)) and \
                2 * self.shape[1] * largest_a * largest_b <= I.DOUBLE_INTEGERS:
            # one complex product by BLAS, exact: every partial sum of a part is an integer a double holds
            product = (np.asarray(ra, dtype=float) + 1j * np.asarray(ia, dtype=float)) @ (
                np.asarray(rb, dtype=float) + 1j * np.asarray(ib, dtype=float))
            real, imaginary = np.rint(product.real).astype(np.int64), np.rint(product.imag).astype(np.int64)
        else:
            real = I.plus(I.matrix_product(ra, rb), I.negated(I.matrix_product(ia, ib)))
            imaginary = I.plus(I.matrix_product(ra, ib), I.matrix_product(ia, rb))
        return ComplexRationals._unchecked(np.broadcast_to(_array(real), rows), imaginary,
                                           I.times(a_scale, b_scale))._reduced()

    def _over_line_denominators(self, axis: int, bounded: bool):
        """(real numerators, imaginary numerators, denominators) over one denominator for each row (axis 0: the
        denominators a column) or each column (axis 1: a row), the least common multiple of that line's own. Where
        `bounded`, None once that multiple would pass the square of the line's largest denominator, the size of one
        product of two entries' denominators."""
        r, i, d = self.parts()
        if isinstance(d, int):
            return r, i, d
        d = np.broadcast_to(d, self.shape)
        lines = []
        for line in (d if axis == 0 else d.T):
            own = [int(v) for v in np.unique(line)]
            common, bound = 1, own[-1] ** 2
            for v in own:
                common = math.lcm(common, v)
                if bounded and common > bound:
                    return None
            lines.append(common)
        common = I.stored(np.array(lines, dtype=object).reshape((-1, 1) if axis == 0 else (1, -1)))
        scale = I.divided_exactly(common, d)
        return I.times(r, scale), I.times(i, scale), common

    def _summed_product(self, other: ComplexRationals) -> ComplexRationals:
        """self @ other as the sum of the products of self's columns and other's rows, each entry over its own
        denominator: no entry's numerators grow by another's denominators."""
        total = ComplexRationals.zeros((self.shape[0], other.shape[1]))
        for k in range(self.shape[1]):
            total = total.plus(self[:, k:k + 1].times(other[k:k + 1, :]))
        return total

    def kron(self, other: ComplexRationals) -> ComplexRationals:
        """The Kronecker product of two matrices."""
        (m, n), (p, q) = self.shape, other.shape
        return self.reshape((m, 1, n, 1)).times(other.reshape((1, p, 1, q))).reshape((m * p, n * q))

    def reciprocal(self) -> ComplexRationals:
        """1 / x at each point, 0 where x is 0 (the convention s / 0 = 0)."""
        r, i, d = self.parts()
        if I.is_constant_integer(i, 0):
            return ComplexRationals._unchecked(I.times(I.sign(r), d), 0, I.select(I.compared(np.equal, r, 0), 1,
                                                                                   I.absolute(r)))._reduced()
        norm = I.plus(I.times(r, r), I.times(i, i))
        return ComplexRationals._unchecked(I.times(r, d), I.negated(I.times(i, d)),
                                           I.select(I.compared(np.equal, norm, 0), 1, norm))._reduced()

    def divided_by(self, other: ComplexRationals) -> ComplexRationals:
        """self / other at each point, 0 where other is 0 (s / 0 = 0)."""
        return self.times(other.reciprocal())

    def power(self, exponent) -> ComplexRationals:
        """x^k for an integer k (an int or an integer array): 1 / x^-k for k < 0 with 1/0 = 0, and x^0 = 1; refused
        where a part passes MAX_BITS bits on the way. A value whose parts are 0 and ±1 (0, ±1, ±i) only cycles, by
        4. Over a grid of exponents, an entry whose exponent is used up takes no further part: its base is squared no
        more (1 in its place), so neither the work nor the limit reads it."""
        r, i, d = self.parts()
        exponent = I.stored(exponent)
        if I.magnitude(I.plus(I.absolute(r), I.absolute(i))) <= 1 and I.magnitude(d) == 1:
            # x^4 = 1 for x = ±1, ±i, and 0^k = 0 for every k but 0: x^k = x^((k - 1) mod 4 + 1)
            exponent = I.narrow(I.select(np.equal(exponent, 0), 0, I.plus(I.remainder(I.plus(exponent, -1), 4), 1)))
        count = I.absolute(exponent)
        result = ComplexRationals.ones(np.broadcast_shapes(self.shape, np.shape(exponent)))
        base = self
        while np.any(np.greater(count, 0)):
            odd = np.equal(I.remainder(count, 2), 1)
            result = ComplexRationals.select(odd, result.times(base), result)
            count = count // 2 if isinstance(count, int) else I.narrow(np.floor_divide(count, 2))
            if np.any(np.greater(count, 0)):
                if isinstance(count, np.ndarray):
                    base = ComplexRationals.select(np.greater(count, 0), base, ComplexRationals.ones(()))
                base = base.times(base)
        negative = np.less(exponent, 0)
        return ComplexRationals.select(negative, result.reciprocal(), result) if np.any(negative) else result

    def sum_along_first_axis(self) -> ComplexRationals:
        r, i, d = self.parts()
        count = self.shape[0]
        if isinstance(d, int):
            return ComplexRationals._unchecked(I.sum_along_first_axis(self.full(r), count),
                                               I.sum_along_first_axis(self.full(i), count), d)._reduced()
        return self._pairwise(ComplexRationals.plus, 0)

    def product_along_first_axis(self) -> ComplexRationals:
        """The product along the first axis, in halves; refused where a part passes MAX_BITS bits on the way."""
        return self._pairwise(ComplexRationals.times, 1)

    def _pairwise(self, combine, empty: int) -> ComplexRationals:
        """The first axis folded by `combine` in halves: log2 of its length steps; `empty` where it has no entries."""
        if self.shape[0] == 0:
            return ComplexRationals._unchecked(np.full(self.shape[1:], empty, dtype=np.int64))
        values = self
        while values.shape[0] > 1:
            half = values.shape[0] // 2
            folded = combine(values[:half], values[half:2 * half])
            values = folded if values.shape[0] % 2 == 0 else ComplexRationals.concatenate([folded, values[2 * half:]])
        return values[0]

    # ------------------------------------------------------------ questions

    def is_zero(self):
        r, i, _ = self.parts()
        return np.logical_and(np.equal(r, 0), np.equal(i, 0))

    def equals(self, other: ComplexRationals):
        (ra, ia, da), (rb, ib, db) = self.parts(), other.parts()
        return np.logical_and(I.compared(np.equal, I.times(ra, db), I.times(rb, da)),
                              I.compared(np.equal, I.times(ia, db), I.times(ib, da)))

    def real_less(self, other: ComplexRationals, or_equal: bool = False):
        """Re self < Re other (<= with or_equal)."""
        (ra, _, da), (rb, _, db) = self.parts(), other.parts()
        return I.compared(np.less_equal if or_equal else np.less, I.times(ra, db), I.times(rb, da))

    def floor_of_real(self):
        """floor(Re x): an int, or an integer array."""
        r, _, d = self.parts()
        if isinstance(r, int) and isinstance(d, int):
            return r // d
        r, d = I.lift(r, d)
        return I.narrow(np.floor_divide(r, d))

    def is_integer(self):
        r, i, d = self.parts()
        if isinstance(r, int) and isinstance(d, int):
            return I.is_constant_integer(i, 0) and r % d == 0
        return np.logical_and(np.equal(i, 0), np.equal(I.remainder(r, d), 0))

    # ------------------------------------------------------------ doubles

    def doubles(self):
        """The double nearest each value: a complex128 array of the grid's shape, a complex for one value; refused
        (error[too-large], float-range) where no double holds a value. A zero part is +0."""
        r, i, d = self.parts()
        out = np.zeros(self.shape, dtype=complex)
        out.real = _nearest(r, d)
        if not I.is_constant_integer(i, 0):
            out.imag = _nearest(i, d)
        return complex(out) if out.ndim == 0 else out

    def doubles_where(self, mask) -> np.ndarray:
        """The doubles of the entries where `mask` holds (refused only where one of them has none), 0 elsewhere."""
        out = np.zeros(self.shape, dtype=complex)
        mask = np.broadcast_to(mask, self.shape)
        if mask.any():
            r, i, d = (np.broadcast_to(_array(p), self.shape)[mask] for p in self.parts())
            out.real[mask] = _nearest(r, d)
            out.imag[mask] = _nearest(i, d)
        return out

    def __complex__(self) -> complex:
        return complex(self.reshape(()).doubles())


def exact_number(x) -> ComplexRationals:
    """x as exact numbers: a ComplexRationals, or Index values (an int, an integer array)."""
    if isinstance(x, ComplexRationals):
        return x
    if isinstance(x, (int, np.integer)) or (isinstance(x, np.ndarray) and (x.dtype.kind in 'iub' or x.dtype == object)):
        return ComplexRationals.of_integers(x)
    raise TypeError(f'not an exact number: {type(x).__name__}')
