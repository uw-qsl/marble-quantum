"""Sizes and their canonical forms, and sizes as text.

A size is built from integer literals and parameters with +, -, * and c^m, where c is a positive integer literal or a
parameter, and the exponent m is a polynomial (it has no ^); and s^k, a size to a whole-number literal power
(for example (n - 1)^3 + 1). Its canonical form rewrites each c^m with a literal
c = prod p_k^a_k as prod p_k^(a_k m), and expands with sympy (power_exp=True), parameters being nonnegative integer
symbols. Two sizes are equal when the expansion of their difference is 0.

The domain the sizes imply is in marble.types.domain.
"""
from __future__ import annotations

import functools
import math as pymath
from dataclasses import dataclass

import sympy

from marble_quantum._native import math
from marble_quantum.diagnostics import error_at, refusal
from marble_quantum.syntax import ast as A


@functools.lru_cache(maxsize=None)
def param_symbol(name: str) -> sympy.Symbol:
    return sympy.Symbol(name, integer=True, nonnegative=True)


@functools.lru_cache(maxsize=1 << 12)
def canonical(e: sympy.Expr) -> sympy.Expr:
    """e expanded. A pure function, cached: a size is checked many times, and the expansion of (n - 3)^1000 has 1001 terms."""
    return sympy.expand(e, power_exp=True)


def _comb_capped(n: int, r: int, cap: int) -> int:
    """C(n, r), or cap + 1 as soon as it passes cap (no bignum of C(10^6, 5 * 10^5))."""
    r = min(r, n - r)
    out = 1
    for i in range(1, r + 1):
        out = out * (n - r + i) // i
        if out > cap:
            return cap + 1
    return out


def expansion_terms(e: sympy.Expr, cap: int) -> int:
    """An upper bound on the terms of e expanded, or cap + 1 once it is past cap, without expanding it: the sum of a sum's
    parts, the product of a product's, and for a power s^k of a size of t terms and degree D in v symbols, the least of the
    C(t + k - 1, k) products of k of its terms (marble_math's count of a power, Powers.cpp) and the C(D + v, v)
    monomials of that degree. A c^m (m symbolic) is one term, a generator."""
    symbols = len(e.free_symbols) or 1

    def go(x: sympy.Expr) -> tuple[int, int]:  # (terms, degree)
        if x.is_Add:
            parts = [go(a) for a in x.args]
            return min(sum(t for t, _ in parts), cap + 1), max(d for _, d in parts)
        if x.is_Mul:
            terms, degree = 1, 0
            for a in x.args:
                t, d = go(a)
                terms, degree = min(terms * t, cap + 1), degree + d
            return min(terms, _comb_capped(degree + symbols, symbols, cap)), degree
        if x.is_Pow and x.exp.is_Integer and x.exp > 1:
            t, d = go(x.base)
            k = int(x.exp)
            return min(_comb_capped(t + k - 1, k, cap), _comb_capped(d * k + symbols, symbols, cap)), d * k
        return 1, 1

    return go(e)[0]


def _number_within_bits(c: int, m: sympy.Expr, node) -> None:
    """c^m's canonical form multiplies out p^(a C) for each prime power p^a of c and the constant term C of m: refused,
    as marble_math refuses it, where that number would pass Budget::number_bits bits, before sympy builds it:
    2^((n - 3)^20) is 2^3486784401 times a power; the compiler refuses the same size."""
    constant, _ = m.as_coeff_Add()
    if not constant.is_Rational or constant == 0:
        return
    limit = math.Budget().number_bits
    for p, a in sympy.factorint(c).items():
        e = abs(constant) * a
        used = int(e * pymath.log2(p)) + 1
        if used > limit:
            raise refusal('fe.size-bits', 'bits', used, limit,
                          f'{p}^{e} would have more than {limit} bits (the budget): a size\'s c^m multiplies out the '
                          f'constant part of m, as marble_math does', node)


def sizes_equal(a: sympy.Expr, b: sympy.Expr) -> bool:
    return canonical(a - b) == 0


def prime_power(c: int, m: sympy.Expr) -> sympy.Expr:
    """c^m with c factored into primes: prod p^(a m)."""
    out = sympy.Integer(1)
    for p, a in sorted(sympy.factorint(c).items()):
        out = out * sympy.Pow(sympy.Integer(p), a * m)
    return out


@dataclass(frozen=True)
class SizeResult:
    expr: sympy.Expr                       # canonical
    exponents: tuple                       # the exponents m of every c^m written, each needing m >= 0: (canonical, its
    #                                        node, as written)
    # as written, unexpanded: the form a constraint on the size is solved in, where the canonical form of (n - 1)^500 + 1
    # has 501 terms and sympy's inequality solver does not end on it
    written: sympy.Expr = sympy.Integer(0)


def to_size(e: A.Expr, kind_of, polynomial: bool = False) -> SizeResult:
    """Convert a surface expression to a size. `kind_of(name)` says what a name is ('param', 'const', 'var', 'table',
    or None). Anything that is not a size is error[type]."""
    exps: list = []
    done: dict = {}  # a node used twice is one node: converted once, for the polynomial flag

    def go(x: A.Expr, poly: bool) -> sympy.Expr:
        hit = done.get((id(x), poly))
        if hit is None:
            hit = done[id(x), poly] = (x, convert(x, poly))  # x kept, so its id is not reused
        return hit[1]

    def convert(x: A.Expr, poly: bool) -> sympy.Expr:
        if isinstance(x, A.Num):
            return sympy.Integer(x.value)
        if isinstance(x, A.Name):
            kind = kind_of(x.name)
            if kind == 'param':
                return param_symbol(x.name)
            what = {'const': 'a const', 'var': 'an index variable', 'table': 'a table'}.get(kind, 'not a parameter')
            raise error_at('type', f'`{x.name}` is {what}, and cannot appear in a size; sizes are built from integer '
                                   f'literals and parameters with +, -, * and c^m', x)
        if isinstance(x, A.BinOp) and x.op in ('+', '-', '*'):
            a, b = go(x.left, poly), go(x.right, poly)
            return a + b if x.op == '+' else a - b if x.op == '-' else a * b
        if isinstance(x, A.BinOp) and x.op == '^':
            if poly:  # m a polynomial (types-and-semantics, sizes): a power in it has a whole-number exponent
                if not (isinstance(x.right, A.Num) and int(x.right.value) == x.right.value and x.right.value >= 0):
                    raise error_at('type', 'the exponent of c^m in a size must be a polynomial in the parameters: a '
                                           'power in it takes a whole-number exponent, as L^2', x)
                return go(x.left, poly) ** int(x.right.value)
            literal = isinstance(x.left, A.Num) and x.left.value >= 1
            if not literal and not (isinstance(x.left, A.Name) and kind_of(x.left.name) == 'param'):
                if isinstance(x.right, A.Num) and int(x.right.value) == x.right.value and x.right.value >= 0:
                    return go(x.left, poly) ** int(x.right.value)  # s^k: a size to a whole-number literal power
                raise error_at('type', 'in a size, the base of `^` is a positive integer literal or a parameter, as '
                                       'in 2^n or d^L, or its exponent a whole-number literal, as in (n - 1)^3', x)
            written_m = go(x.right, True)  # as written: its constraint m >= 0 is solved so (2^((n - 3)^20))
            m = canonical(written_m)
            if literal:
                _number_within_bits(x.left.value, m, x)
            exps.append((m, x, written_m))
            return prime_power(x.left.value, written_m) if literal else sympy.Pow(param_symbol(x.left.name), written_m)
        raise error_at('type', f'{_describe(x)} cannot appear in a size; sizes are built from integer literals and '
                               f'parameters with +, -, * and c^m', x)

    written = go(e, polynomial)
    limit = math.Budget().value_size
    terms = expansion_terms(written, limit)
    if terms > limit:  # the line marble_math draws at a power (Powers.cpp), so that the front end and the compiler agree
        raise refusal('fe.size-power', 'nodes', None, limit,
                      f'a power in this size has more than {limit} terms expanded, as marble_math counts a power: C(t + k - 1, k) '
                      f'for a base of t terms to the k, "more than {limit} nodes (the budget)"', e)
    return SizeResult(canonical(written), tuple(exps), written)


def _describe(x: A.Expr) -> str:
    if isinstance(x, A.BinOp):
        return f'`{x.op}`'
    if isinstance(x, A.Neg):
        return 'unary `-`'
    if isinstance(x, A.Dec):
        return 'a decimal literal'
    return 'this expression'


# ---------------------------------------------------------------- printing

def size_text(e: sympy.Expr) -> str:
    """A size (or any polynomial-exponential index expression in the parameters) as MARBLE text."""
    e = sympy.sympify(e)
    if e.is_Integer:
        return str(int(e)) if e >= 0 else f'0 - {-int(e)}'
    if e.is_Add:
        terms = e.as_ordered_terms()
        out = _term(terms[0])
        for t in terms[1:]:
            c, rest = t.as_coeff_Mul()
            if c < 0:
                out += ' - ' + _term(-t)
            else:
                out += ' + ' + _term(t)
        return out
    return _term(e)


def _term(t: sympy.Expr) -> str:
    if t.is_Integer:
        return size_text(t)
    if t.is_Rational:
        return f'{t.p} / {t.q}'
    c, rest = t.as_coeff_Mul()
    if c < 0:
        return '0 - ' + _term(-t)
    # Powers of one base are printed combined: the coefficient's prime factors join a power of the
    # same base, so 2^n / 2 is printed 2^(n - 1), and a printed size always re-parses.
    args = list(sympy.Mul.make_args(rest))
    powers = _symbolic_powers(args)
    for k, f in enumerate(args):  # d * d^L is printed d^(L + 1)
        b, ex = f.as_base_exp()
        if b.is_Symbol and ex.is_Integer and b in powers and powers[b] != k:
            j = powers[b]
            pb, pex = args[j].as_base_exp()
            args[j] = sympy.Pow(pb, canonical(pex + ex), evaluate=False)
            args[k] = None
    args = [f for f in args if f is not None]
    powers = _symbolic_powers(args)
    num, den = int(c.p), int(c.q)
    for p, a in sorted(sympy.factorint(num).items()) + [(p, -a) for p, a in sorted(sympy.factorint(den).items())]:
        k = powers.get(sympy.Integer(p))
        if k is None:
            continue
        b, ex = args[k].as_base_exp()
        args[k] = sympy.Pow(b, canonical(ex + a), evaluate=False)
        if a > 0:
            num //= p ** a
        else:
            den //= p ** (-a)
    factors = [str(num)] if num != 1 else []
    for f in args:
        factors.append(_factor(f))
    out = ' * '.join(factors) if factors else '1'
    if den != 1:
        out = f'{out} / {den}'
    return out


def _symbolic_powers(args) -> dict:
    """base -> position of the first factor that is a power of a literal or a parameter with a symbolic exponent."""
    powers = {}
    for k, f in enumerate(args):
        b, ex = f.as_base_exp()
        if (b.is_Integer or b.is_Symbol) and not ex.is_number:
            powers.setdefault(b, k)
    return powers


def _factor(f: sympy.Expr) -> str:
    if f.is_Symbol:
        return f.name
    if f.is_Integer:
        return size_text(f)
    if f.is_Pow:
        b, ex = f.base, f.exp
        if b.is_Symbol and ex.is_Integer and ex > 0:
            return ' * '.join([b.name] * int(ex))
        bt = str(b) if (b.is_Symbol or (b.is_Integer and b >= 0)) else f'({size_text(b)})'
        et = size_text(ex)
        return f'{bt}^{et}' if (ex.is_Symbol or (ex.is_Integer and ex >= 0)) else f'{bt}^({et})'
    if f.is_Add or f.is_Mul:
        return f'({size_text(f)})'
    if isinstance(f, sympy.ceiling):
        arg = f.args[0]
        x = _log2_argument(arg)
        if x is not None:
            return f'ceil(log2({size_text(x)}))'
        return f'ceil({size_text(arg)})'
    if isinstance(f, sympy.floor):
        return f'floor({size_text(f.args[0])})'
    return '(' + sympy.sstr(f).replace('**', '^') + ')'


def _log2_argument(e):
    """x when e is log(x)/log(2), else None."""
    c, rest = e.as_coeff_Mul()
    if c != 1:
        return None
    args = sympy.Mul.make_args(rest)
    logs = [a for a in args if isinstance(a, sympy.log)]
    inv = [a for a in args if a == 1 / sympy.log(2)]
    if len(logs) == 1 and len(inv) == 1 and len(args) == 2:
        return logs[0].args[0]
    return None


def display(e) -> str:
    """A size or range endpoint for people: like size_text, with a leading minus instead of `0 - `."""
    s = size_text(e)
    return '-' + s[4:] if s.startswith('0 - ') else s


def as_pow2_exponent(e: sympy.Expr):
    """q when e is exactly 2^q (q may be symbolic), else None."""
    e = sympy.sympify(e)
    if e.is_Integer:
        v = int(e)
        return sympy.Integer(v.bit_length() - 1) if v > 0 and v & (v - 1) == 0 else None
    if e.is_Pow and e.base == 2:
        return canonical(e.exp)
    if e.is_Mul:
        c, rest = e.as_coeff_Mul()
        if not (rest.is_Pow and rest.base == 2) or not c.is_Rational or c <= 0:
            return None
        p, q = int(c.p), int(c.q)
        if p & (p - 1) == 0 and q & (q - 1) == 0:
            return canonical(rest.exp + (p.bit_length() - 1) - (q.bit_length() - 1))
    return None
