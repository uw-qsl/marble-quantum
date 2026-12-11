"""The domain of a program and its parameters' inferred minima.

Range m needs m >= 1, c^m needs m >= 0, and `param p >= k` adds p >= k. For each parameter whose constraints reduce to
p >= k over the natural numbers, that k is its inferred minimum; a constraint e >= 1 or more on a positive literal
times parameters, each to a positive power, gives each of them the minimum 1, since parameters are naturals (Range
(m * n): m, n >= 1). Other constraints are reported as written, except those that
hold for every parameter value at or above the minima.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass, field

import sympy
from sympy.solvers.inequalities import solve_univariate_inequality

from marble_quantum.diagnostics import MarbleError, Span
from sympy_oracle.decide import Decider
from sympy_oracle.sizes import param_symbol, size_text


@dataclass(frozen=True)
class Constraint:
    """expr >= bound, needed by the type or declaration `source`, written at `span`."""
    expr: sympy.Expr
    bound: int
    source: str
    span: Span | None = field(default=None, compare=False)
    origin: tuple = field(default=(), compare=False)       # the chain of definition uses that brought it in
    node: object = field(default=None, compare=False, repr=False)  # its type, until the checker finds the chain

    def text(self) -> str:
        return f'{size_text(self.expr)} >= {self.bound}'

    def holds(self, params: dict) -> bool:
        v = self.expr.subs({param_symbol(k): sympy.Integer(v) for k, v in params.items()})
        return bool(v >= self.bound)


@dataclass(frozen=True)
class Domain:
    params: tuple[str, ...]
    constraints: tuple[Constraint, ...]
    minima: dict                 # param -> least value, when its constraints reduce to p >= k; else absent
    irregular: tuple             # constraints reported as written
    empty: bool = False

    def positive_minima(self) -> dict:
        return {p: k for p, k in self.minima.items() if k > 0}

    def describe(self) -> str:
        if self.empty:
            return 'empty: no parameter values satisfy ' + ', '.join(c.text() for c in self.irregular)
        parts = [f'{p} >= {self.minima[p]}' for p in self.params if self.minima.get(p, 0) > 0]
        parts += [c.text() for c in self.irregular]
        return ', '.join(parts) if parts else 'no constraint'

    def empty_error(self) -> MarbleError:
        """error[domain] at `check` for a program whose domain is empty: the constraints that leave no
        parameter value, the first where it is written and the definition chain that brought it in."""
        named = ', '.join(f'{c.source} needs {c.text()}' for c in self.irregular)
        where = next((c for c in self.irregular if c.span is not None), None)
        return MarbleError('domain', f"the program's domain is empty: no parameter value satisfies every constraint, "
                                     f"{named}", where.span if where else None, (), where.origin if where else ())

    def check(self, values: dict) -> None:
        """error[domain] unless the parameter values lie in the domain. A constraint the decider proves for every value
        at or above the minima holds at such values without being evaluated: `Qubits (2 * L * L)` needs 2^(2L²) >= 1,
        which at L = 2^100 is a number of 2^201 bits that no substitution can compute, so the decider proves it
        instead (the compiler decides it exactly)."""
        for p in self.params:
            v = values[p]
            if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                raise MarbleError('domain', f'parameter `{p}` = {v!r}: parameters are natural numbers')
        decider = Decider.with_minima(self.minima)
        at_minima = all(values[p] >= self.minima.get(p, 0) for p in self.params)
        for c in self.constraints:
            if at_minima and decider.nonneg(c.expr - c.bound) is True:
                continue  # proved for the whole domain above the minima, the value never formed
            if not c.holds(values):
                named = [p for p in self.params if param_symbol(p) in c.expr.free_symbols]
                at = ', '.join(f'{p} = {values[p]}' for p in named)
                verb = 'is' if len(named) == 1 else 'are'
                raise MarbleError('domain', f'{at} {verb} outside the program\'s domain: {c.source} needs '
                                            f'{c.text()}', c.span, (), c.origin)


def _iroot_floor(n: int, k: int) -> int:
    """The largest r >= 0 with r^k <= n, for n >= 0: by Newton on integers (the root of a power in a size is not expanded)."""
    if n < 2:
        return n
    r = 1 << ((n.bit_length() + k - 1) // k)  # at least the root
    while True:
        nxt = ((k - 1) * r + n // r ** (k - 1)) // k
        if nxt >= r:
            return r
        r = nxt


def _iroot_ceil(n: int, k: int) -> int:
    """The least r >= 0 with r^k >= n, for n >= 0."""
    r = _iroot_floor(n, k)
    return r if r ** k >= n else r + 1


def _power_solutions(expr: sympy.Expr, bound: int):
    """The naturals x (as a set of reals meeting the naturals in them) with c (a x + d)^k + b >= bound, for integers c, a,
    d, b and k >= 1, without expanding the power: sympy's solver is far slower at k = 300. None for any
    other expr."""
    (s,) = expr.free_symbols
    terms = sympy.Add.make_args(expr)
    consts = [t for t in terms if t.is_Integer]
    rest = [t for t in terms if not t.is_Integer]
    if len(rest) != 1:
        return None
    c, power = rest[0].as_coeff_Mul()
    base, k = power.as_base_exp()
    if not (c.is_Integer and k.is_Integer and k >= 1 and c != 0):
        return None
    try:
        poly = sympy.Poly(base, s) if base.free_symbols == {s} else None
    except sympy.PolynomialError:  # 2^n in the base
        return None
    if poly is None or poly.degree() != 1 or not all(co.is_Integer for co in poly.all_coeffs()):
        return None
    a, d = (int(co) for co in poly.all_coeffs())
    k, c = int(k), int(c)
    target = bound - sum((int(t) for t in consts), 0)  # c u^k >= target, u = a x + d, over the integers u
    odd = k % 2 == 1
    # the integer u with c u^k >= target, as a union of rays and an interval: (lo, hi) bounds, None for unbounded
    if c > 0:
        need = -((-target) // c)  # u^k >= need
        if need <= 0:
            parts = [(None, None)] if not odd else [(-_iroot_floor(-need, k), None)]
        else:
            r = _iroot_ceil(need, k)
            parts = [(r, None)] if odd else [(r, None), (None, -r)]
    else:
        room = (-target) // (-c)  # u^k <= room
        if room < 0:
            parts = [(None, -_iroot_ceil(-room, k))] if odd else []
        else:
            r = _iroot_floor(room, k)
            parts = [(None, r)] if odd else [(-r, r)]
    out = sympy.S.EmptySet
    for lo, hi in parts:
        # u in [lo, hi] -> x = (u - d) / a, a ray or an interval whose integers are the naturals wanted
        xs = [None if v is None else sympy.Rational(v - d, a) for v in (lo, hi)]
        if a < 0:
            xs = xs[::-1]
        low = -sympy.oo if xs[0] is None else sympy.ceiling(xs[0])
        high = sympy.oo if xs[1] is None else sympy.floor(xs[1])
        out = sympy.Union(out, sympy.Interval(low, high))
    return out


def _exponent_of_powers(expr: sympy.Expr):
    """m where expr is a product of powers p^(a m), p an integer >= 2 and a a positive rational, as a size's c^m is
    written (prime_power): there expr >= 1 exactly when m >= 0. None for any other expr."""
    factors = sympy.Mul.make_args(expr)
    if not all(f.is_Pow and f.base.is_Integer and f.base >= 2 for f in factors):
        return None
    first = factors[0].exp
    for f in factors[1:]:
        ratio = sympy.cancel(f.exp / first)
        if not (ratio.is_Rational and ratio > 0):
            return None
    return first


@functools.lru_cache(maxsize=1 << 12)
def _solutions(expr: sympy.Expr, bound: int):
    """The real x with expr(x) >= bound, for an expr in one parameter, as a sympy set; None when sympy cannot solve
    it. A pure function, cached because programs repeat the same constraints."""
    (s,) = expr.free_symbols
    exponent = _exponent_of_powers(expr)
    if exponent is not None and bound == 1:  # c^m >= 1, c >= 2: m >= 0 (sympy's solver is far too slow on 2^((x - 3)^20))
        return _solutions(exponent, 0) if exponent.free_symbols else (sympy.S.Reals if exponent >= 0 else sympy.S.EmptySet)
    fast = _power_solutions(expr, bound)
    if fast is not None:
        return fast
    x = sympy.Symbol('x', real=True)
    try:
        return solve_univariate_inequality(expr.subs(s, x) >= bound, x, relational=False)
    except (NotImplementedError, ValueError, TypeError):
        return None


def _factors_nonzero(c: Constraint) -> tuple[str, ...]:
    """The parameters of c where c is e >= k, k >= 1, for e a positive literal times parameters each to a positive
    power: e >= 1 makes each of them nonzero, so at least 1; else none."""
    if c.bound < 1:
        return ()
    coefficient, factors = c.expr.as_coeff_mul()
    names = []
    for f in factors:
        base, exponent = f.as_base_exp()
        if not (base.is_Symbol and exponent.is_Integer and exponent > 0):
            return ()
        names.append(base.name)
    return tuple(names) if coefficient.is_Number and coefficient > 0 else ()


def compute_domain(params: tuple[str, ...], constraints: tuple[Constraint, ...]) -> Domain:
    sets: dict[str, sympy.Set] = {p: sympy.S.Naturals0 for p in params}
    irregular: list[Constraint] = []
    empty = False
    for c in constraints:
        for p in _factors_nonzero(c):
            sets[p] = sympy.Intersection(sets[p], sympy.S.Naturals)
        syms = c.expr.free_symbols
        if not syms:
            if not c.holds({}):
                empty = True
                irregular.append(c)
            continue
        if len(syms) > 1:
            irregular.append(c)
            continue
        (s,) = syms
        sol = _solutions(c.expr, c.bound)
        if sol is None:
            irregular.append(c)
            continue
        try:
            sets[s.name] = sympy.Intersection(sets[s.name], sol, sympy.S.Naturals0)
        except (NotImplementedError, ValueError, TypeError):
            irregular.append(c)
    minima: dict[str, int] = {}
    for p in params:
        k = _least(sets[p])
        if k is None:
            if sets[p] is sympy.S.EmptySet:
                empty = True
            irregular.extend(c for c in constraints if c.expr.free_symbols == {param_symbol(p)} and c not in irregular)
        else:
            minima[p] = k
    if not empty and irregular:
        # a constraint that holds for every parameter value at or above the minima says nothing more
        d = Decider.with_minima(minima)
        irregular = [c for c in irregular if not _implied(c, minima, d)]
    return Domain(params, constraints, minima, tuple(irregular), empty)


def _implied(c: Constraint, minima: dict, d: Decider) -> bool:
    """c holds for every parameter value at or above the minima. A constraint on one parameter that was solved is decided
    on its solution (a ray from the minimum inside it), without the decider, which expands the constraint's polynomial:
    (n - 3)^1000 has 1001 terms and the decider expands it several times."""
    syms = c.expr.free_symbols
    if len(syms) == 1:
        sol = _solutions(c.expr, c.bound)
        if sol is not None:
            (s,) = syms
            try:
                return bool(sympy.Interval(minima.get(s.name, 0), sympy.oo).is_subset(sol))
            except (NotImplementedError, ValueError, TypeError):
                pass
    return d.nonneg(c.expr - c.bound) is True


def _least(s: sympy.Set):
    """k when s is {k, k+1, ...} within the naturals, else None."""
    if s == sympy.S.Naturals0:
        return 0
    if isinstance(s, sympy.Range) and s.step == 1 and s.sup is sympy.oo:
        return int(s.inf)
    if s == sympy.S.Naturals:
        return 1
    return None
