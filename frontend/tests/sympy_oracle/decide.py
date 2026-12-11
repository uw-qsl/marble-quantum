"""Deciding the sign of a size-like expression over a program's domain.

The expressions are sympy polynomials in the parameters, possibly with powers c^q. `Decider.nonneg(e)` shifts each
parameter by its minimum (p = p' + k); then a polynomial is nonnegative if its coefficients are. Otherwise e is
nonnegative if sympy can prove it, or if replacing every power c^q (c >= 2, q >= 0) by 1 + q + E, with E >= 0, leaves
a polynomial with nonnegative coefficients in nonnegative symbols (c^q >= 1 + q). Otherwise the answer is unknown.

Range analysis (marble.analysis.ranges) and the domain (marble.types.sizes) both use it.
"""
from __future__ import annotations

import functools

import sympy

from sympy_oracle.sizes import canonical


class _Unknown:
    """The answer when a question cannot be decided."""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return 'Unknown'

    __str__ = __repr__


Unknown = _Unknown()


def number(x) -> sympy.Expr:
    """x as a canonical sympy expression."""
    return canonical(sympy.sympify(x))


class Decider:
    def __init__(self, domain=None):
        self.minima = dict(domain.minima) if domain is not None else {}

    @classmethod
    def with_minima(cls, minima: dict) -> 'Decider':
        d = cls()
        d.minima = dict(minima)
        return d

    def nonneg(self, e) -> bool | None:
        """True if e >= 0 for every parameter value in the domain, False if e < 0 for all of them, else None."""
        return _verdict(tuple(sorted(self.minima.items())), number(e))

    def le(self, a, b) -> bool | None:
        return self.nonneg(number(b) - number(a))

    def min(self, xs):
        return self._extreme(xs, lambda a, b: self.le(a, b))

    def max(self, xs):
        return self._extreme(xs, lambda a, b: self.le(b, a))

    def _extreme(self, xs, better_or_equal):
        xs = [number(x) for x in xs]
        for x in xs:
            if all(better_or_equal(x, y) for y in xs):
                return x
        return Unknown


@functools.lru_cache(maxsize=1 << 16)
def _verdict(minima: tuple, e: sympy.Expr) -> bool | None:
    """Decider.nonneg for the minima ((parameter, k), ...): a pure function of its arguments, so it is cached."""
    if e.is_number:
        return bool(e >= 0)
    if _proves(dict(minima), e):
        return True
    if _proves(dict(minima), -e - 1):  # index values are integers, so e < 0 exactly when -e - 1 >= 0
        return False
    return None


def _proves(minima: dict, e) -> bool:
    """e >= 0 is proved at every parameter value at or above the minima."""
    e = number(e)
    subs = {s: s + minima[s.name] for s in e.free_symbols if minima.get(s.name, 0)}
    if subs:
        e = canonical(e.subs(subs))
    if e.is_number:
        return bool(e >= 0)
    syms = sorted(e.free_symbols, key=lambda s: s.name)
    if e.is_polynomial(*syms):
        return poly_nonneg(e)      # by its coefficients: sympy's sign search differentiates recursively, (i + 1)^200
    if e.is_nonnegative:
        return True
    # replace b^q by 1 + q + E when b >= 2, or by 1 + E when b >= 1 (q a nonnegative polynomial, E >= 0):
    # lower bounds, since b^q >= 1 + q for b >= 2. A parameter base b has been shifted to p' + k, so its least
    # value is its constant term.
    k = 0
    subs = {}
    for p in sorted(e.atoms(sympy.Pow), key=sympy.default_sort_key):  # check_names: allow (sympy's Expr.atoms)
        if p.exp.is_number:
            continue
        q = canonical(p.exp)
        least = least_value(p.base)
        if least is None or least < 1 or not poly_nonneg(q):
            return False
        k += 1
        extra = q if least >= 2 else 0
        subs[p] = 1 + extra + sympy.Symbol(f'_E{k}', nonnegative=True)
    if not subs:
        return poly_nonneg(e)
    return poly_nonneg(canonical(e.xreplace(subs)))


def least_value(b):
    """The least value of a base that is a number, or a polynomial with nonnegative coefficients in nonnegative
    symbols (its constant term), else None."""
    b = canonical(b)
    if b.is_number:
        return b
    if not poly_nonneg(b):
        return None
    return b.subs({s: 0 for s in b.free_symbols})


def poly_nonneg(e) -> bool:
    """e is a polynomial with nonnegative coefficients in nonnegative symbols."""
    e = canonical(e)
    if e.is_number:
        return bool(e >= 0)
    syms = sorted(e.free_symbols, key=lambda s: s.name)
    if not all(s.is_nonnegative for s in syms):
        return False
    try:
        poly = sympy.Poly(e, *syms)
    except sympy.PolynomialError:
        return False
    return all(c >= 0 for c in poly.coeffs())
