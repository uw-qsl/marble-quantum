"""The denotation of Value expressions, over the grids of the variables they read. A Value is exact
(complex_rationals) at every entry where it is rational; an entry an irrational value reaches (sqrt, exp, log, phase,
pi or a power to a non-integer exponent where its value is not rational) is a double, marked (partly_exact), and the
entries beside it stay exact. The rational values of those functions are exact (exact_functions: sqrt(3 + 4i) = 2 + i,
8^(1/3) = 2, exp 0 = 1, log 1 = 0, phase(e, m) at a quarter turn). A rational number past MAX_BITS bits is refused,
never made a double. The conventions of denotation.py: s/0 = 0, log 0 = 0, number powers with negative exponents
1/s^-e with 1/0 = 0 and with exponents that are no integers the principal power exp(e log s), 0 at s = 0, the
principal sqrt, a mod m of numbers a - m floor(Re(a / m)), and phase(e, m) reducing e / m mod 1 exactly first,
phase(e, 0) = 1.

A discrete decision on a marked entry is the exact layer's, never its double's: whether a divisor, a modulus, a log's
argument or a power's base or exponent is 0 (a convention reached, and counted), whether Re t < 0, and which side of
the cut an argument of sqrt, log or a power is on. The operand is evaluated again by marble.evaluate's evaluator
(exact_evaluation.py) at the marked entries a path reaches, and its native closed values decide; the double then
carries only the continuous value (0^(log(1 + 2^-100)) is 0, log(exp(-1000)) is -1000 and reaches no convention). Where
the exact layer leaves a value's question undecided the double decides as before and the entry stays marked; where it
leaves a counted convention undecided, the evaluation is refused as marble.evaluate refuses it.
"""
from __future__ import annotations

import numpy as np

from marble_quantum.diagnostics import MarbleError
from marble_quantum.semantics import exact_functions as F
from marble_quantum.semantics import numbers as N
from marble_quantum.semantics import partly_exact as P
from marble_quantum.semantics.complex_rationals import ComplexRationals
from marble_quantum.limits import VECTOR_LIMIT
from marble_quantum.semantics.exact import Env, finite
from marble_quantum.semantics.integer_arithmetic import lift, select as integer_select
from marble_quantum.syntax import core as C
from marble_quantum.syntax.traversal import call, iterative
from marble_quantum.types import rtypes as R


def power_in_doubles(s, k):
    """s^k for an integer k, in doubles: by squaring, 1/s^-k for k < 0 with 1/0 = 0 (a marked entry's)."""
    (kk,) = lift(k)
    kk = np.asarray(kk)
    n = np.abs(kk)
    result = np.ones(np.broadcast_shapes(np.shape(s), np.shape(n)), dtype=complex)
    base = np.asarray(s, dtype=complex) * np.ones_like(result)
    with np.errstate(all='ignore'):
        while np.any(n > 0):
            result = np.where(n % 2 == 1, result * base, result)
            base = base * base
            n = n // 2
        inverse = np.zeros_like(result)
        np.divide(1, result, out=inverse, where=(result != 0))
    return np.where(kk < 0, inverse, result)


def _onto(mask, shape) -> np.ndarray:
    """A mask over a grid, reduced to an array of `shape` that broadcasts to it: where some point it stands for
    holds."""
    mask = np.asarray(mask, dtype=bool)
    full = np.broadcast_shapes(mask.shape, shape)
    mask = np.broadcast_to(mask, full)
    mask = mask.any(axis=tuple(range(len(full) - len(shape)))) if len(full) > len(shape) else mask
    axes = tuple(k for k, n in enumerate(shape) if n == 1 and mask.shape[k] != 1)
    return np.array(mask.any(axis=axes, keepdims=True) if axes else mask)


def _picked(value, reached, shape) -> np.ndarray:
    """A value over the grid `reached` spans, at one reached point for each entry of an array of `shape` that
    broadcasts to it (the value is the same along the axes the entry broadcasts over)."""
    value = np.asarray(value, dtype=object)
    full = np.broadcast_shapes(value.shape, np.shape(reached), shape)
    value, reached = np.broadcast_to(value, full), np.broadcast_to(reached, full)
    lead = len(full) - len(shape)
    axes = tuple(range(lead)) + tuple(lead + k for k, n in enumerate(shape) if n == 1 and full[lead + k] != 1)
    if not axes:
        return value.reshape(shape)
    kept = tuple(a for a in range(len(full)) if a not in axes)
    sizes = tuple(full[a] for a in kept)
    value = np.transpose(value, axes + kept).reshape((-1,) + sizes)
    first = np.transpose(reached, axes + kept).reshape((-1,) + sizes).argmax(axis=0)
    return np.take_along_axis(value, first[None], axis=0).reshape(shape)


class ValueEvaluation:
    """The Value cases of the evaluator. Uses self.evaluate_node, self.count, self.consts, self.params, self.lookup,
    self.silent and self.exact (denotation.py, denotation_index.py)."""

    @staticmethod
    def vector_limit():
        return VECTOR_LIMIT

    # ------------------------------------------------------------ decisions on marked entries, by the exact layer

    def _facts(self, node, x, env, where=True, sides=False):
        """What the exact layer decides of the marked entries of x (node's value under env) that a path reaches where
        `where` holds: a dict of arrays of x's shape, `zero`, `nonzero` and `open` (undecided, or the exact layer
        refused), `side` (where `sides`: the sign of the imaginary part of each entry decided not 0, -1, 0 or 1,
        F.OPEN elsewhere), `exact` (the native closed values) and `error` (the refusal, where the exact layer refused
        the operand)."""
        facts = {'zero': False, 'nonzero': False, 'open': False, 'side': None, 'exact': None, 'error': None}
        if not P.has_inexact(x):
            return facts
        reached = np.logical_and(np.logical_and(x.inexact, where), env.guard)
        asked = _onto(reached, x.shape)
        if not asked.any():
            return facts
        exact = self._exact_evaluation()
        try:
            values = exact.as_numbers(exact.formula(node, Env(env.vars, env.ndim, reached)))
        except MarbleError as error:
            return {**facts, 'open': asked, 'error': error}
        from marble_quantum._native import math as native
        values = _picked(values, reached, x.shape)
        zero, nonzero, undecided = (np.zeros(x.shape, dtype=bool) for _ in range(3))
        side = np.full(x.shape, F.OPEN, dtype=np.int8)
        known = {}  # equal operands (one value broadcast over the grid) are decided once
        for index in map(tuple, np.argwhere(asked)):
            value = values[index]
            if id(value) not in known:
                known[id(value)] = self._decide(value, sides, native)
            answer, sign = known[id(value)]
            zero[index], nonzero[index], undecided[index] = answer == 1, answer == 0, answer == F.OPEN
            side[index] = sign
        return {**facts, 'zero': zero, 'nonzero': nonzero, 'open': undecided, 'side': side if sides else None,
                'exact': values}

    def _decide(self, value, sides, native):
        """(1 if value is 0, 0 if not, F.OPEN if undecided; and where `sides` and it is not 0, the sign of its imaginary
        part, F.OPEN if undecided)."""
        def tri(answer):
            return F.OPEN if answer == native.Tri.unknown else int(answer == native.Tri.true_)
        try:
            answer = tri(value.is_zero())
            if answer != 0 or not sides:
                return answer, F.OPEN
            parts = value.parts()
            if parts is None:
                return answer, F.OPEN
            if tri(parts[1].is_zero()) == 1:
                return answer, 0
            below = tri(parts[1].real_less(self._exact_evaluation().zero))
            return answer, F.OPEN if below == F.OPEN else -1 if below else 1
        except native.EvaluationError:
            return F.OPEN, F.OPEN

    def _below(self, node, t, env, where):
        """Where Re t < 0 for t (node's value under env), where `where` holds: (below, undecided) masks, exactly for an
        exact entry, by the exact layer for a marked one."""
        if not P.has_inexact(t):
            return t.real_less(ComplexRationals(0)), False
        below = np.logical_and(np.logical_not(t.inexact), t.exact.real_less(ComplexRationals(0)))
        reached = np.logical_and(np.logical_and(t.inexact, where), env.guard)
        asked = _onto(reached, t.shape)
        if not asked.any():
            return below, False
        exact = self._exact_evaluation()
        try:
            values = _picked(exact.as_numbers(exact.formula(node, Env(env.vars, env.ndim, reached))), reached, t.shape)
        except MarbleError:
            return below, asked
        from marble_quantum._native import math as native
        below, undecided = np.array(np.broadcast_to(below, t.shape)), np.zeros(t.shape, dtype=bool)
        for index in map(tuple, np.argwhere(asked)):
            try:
                answer = values[index].real_less(exact.zero)
            except native.EvaluationError:
                answer = native.Tri.unknown
            below[index], undecided[index] = answer == native.Tri.true_, answer == native.Tri.unknown
        return below, undecided

    def _exact_evaluation(self):
        """marble.evaluate's evaluator over this program, made once: the exact layer that decides for marked entries.
        Silent: the conventions are counted here."""
        if self.exact is None:
            from marble_quantum.semantics.exact_evaluation import ExactEvaluation
            self.exact = ExactEvaluation(self.program, self.params, self.consts)
            self.exact.silent = 1
        return self.exact

    def _count(self, e, convention, reached, undecided, env, error=None):
        """hit(e, convention, reached, env), refused where the exact layer leaves the convention undecided at a point
        counted (as marble.evaluate refuses the same question): a count is never a double's guess."""
        if not self.silent and getattr(e, 'span', None) is not None and np.any(np.logical_and(undecided, env.guard)):
            if error is not None:
                raise error
            from marble_quantum._native import math as native
            from marble_quantum.semantics.exact_evaluation import raise_evaluation_error
            try:
                native.require_decision(native.Tri.unknown)
            except native.EvaluationError as failure:
                raise_evaluation_error(failure, e)
        self.hit(e, convention, reached, env)

    def counted_quotient(self, e, convention, a, b, env):
        """a / b as numbers for an Index operation of numbers (div), the convention s / 0 = 0 counted where b is 0: a
        marked b's being 0 decided by the exact layer (denotation_index.py)."""
        facts = self._facts(e.right, b, env)
        self._count(e, convention, np.logical_or(P.is_exact_zero(b), facts['zero']), facts['open'], env,
                    facts['error'])
        return P.divided_by(a, b, e, facts['zero'], facts['nonzero'])

    def e_DecLit(self, e, env):
        return ComplexRationals.of_number(e.value)  # refused past MAX_BITS bits

    def e_Im(self, e, env):
        return ComplexRationals(0, 1)

    def e_Pi(self, e, env):
        return P.inexactly(np.pi)

    def e_Const(self, e, env):
        exact = ComplexRationals.of_number(self.consts[e.name])
        return finite(complex(self.consts[e.name]), complex) if exact is None else exact  # refused: no number

    @iterative
    def e_Conv(self, e, env):
        return ComplexRationals.of_integers((yield call(self.evaluate_node, e.operand, env)))

    @iterative
    def e_Bracket(self, e, env):
        b = yield call(self.evaluate_node, e.cond, env)
        if isinstance(e.ty, C.IndexT):  # an Index: the integers a position's exact arithmetic reads
            return int(b) if isinstance(b, (bool, np.bool_)) else np.where(b, 1, 0)
        return ComplexRationals.of_integers(b)

    @iterative
    def e_VBin(self, e, env):
        if e.op == '*':
            a = yield call(self.evaluate_node, e.left, (yield call(self._guarded_by, self._product_guards(e.right), env)))
            b = yield call(self.evaluate_node, e.right, (yield call(self._guarded_by, self._product_guards(e.left), env)))
        elif e.op == '/':  # s / d is s * d^-1: the brackets of s guard d
            a, den = (yield call(self.evaluate_node, e.left, env)), (yield call(self._guarded_by, self._product_guards(e.left), env))
            b = yield call(self.evaluate_node, e.right, den)
        else:
            a, b = (yield call(self.evaluate_node, e.left, env)), (yield call(self.evaluate_node, e.right, env))
        if e.op == '+':
            return P.plus(a, b)
        if e.op == '-':
            return P.minus(a, b)
        if e.op == '*':
            return P.times(a, b)
        if e.op == 'mod':  # of numbers: a - m (a div m), a mod 0 = a
            facts = self._facts(e.right, b, env)
            self._count(e, 'mod-zero', np.logical_or(P.is_exact_zero(b), facts['zero']), facts['open'], env,
                        facts['error'])
            quotient = P.divided_by(a, b, e, facts['zero'], facts['nonzero'])
            return P.minus(a, P.times(b, N.floor_of_real(quotient, e)))
        facts = self._facts(e.right, b, den)
        self._count(e, 'zero-denominator', np.logical_or(P.is_exact_zero(b), facts['zero']), facts['open'], den,
                    facts['error'])
        return P.divided_by(a, b, e, facts['zero'], facts['nonzero'])

    @iterative
    def e_VPow(self, e, env):
        s, k = (yield call(self.evaluate_node, e.base, env)), (yield call(self.evaluate_node, e.exp, env))
        if N.is_value(k):  # a number exponent: the principal power, an integer's where it is one
            return self._principal(e, s, k, env)
        return self._integer_power(e, s, k, env)  # refused past MAX_BITS bits

    def _integer_power(self, e, s, k, env):
        """s^k for an integer k: 1/s^-k for k < 0 with 1/0 = 0, a marked s's being 0 there decided by the exact
        layer."""
        negative = np.less(k, 0)
        facts = self._facts(e.base, s, env, where=negative)
        self._count(e, 'zero-base-negative-power',
                    np.logical_and(negative, np.logical_or(P.is_exact_zero(s), facts['zero'])), facts['open'], env,
                    facts['error'])
        return P.power(s, k, power_in_doubles, facts['zero'], facts['nonzero'])

    def _principal(self, e, s, t, env):
        """s^t for a number t: exp(t log s), 0 at s = 0 but s^0 = 1 (1/0 = 0 where Re t < 0), exact where the value is
        rational. A marked base's being 0 and its side of the cut, and at a 0 base a marked exponent's being 0 and
        Re t < 0, are decided by the exact layer."""
        if isinstance(t, ComplexRationals) and bool(np.all(t.is_integer())):
            return self._integer_power(e, s, t.floor_of_real(), env)
        base = self._facts(e.base, s, env, sides=True)
        zero = np.logical_or(P.is_exact_zero(s), base['zero'])
        at_zero = np.logical_or(zero, base['open'])
        exponent = self._facts(e.exp, t, env, where=at_zero)
        below, below_open = self._below(e.exp, t, env, at_zero)
        if np.any(at_zero):
            undecided = np.logical_or(np.logical_and(zero, below_open),
                                      np.logical_and(base['open'], np.logical_or(below, below_open)))
            self._count(e, 'zero-base-negative-power', np.logical_and(zero, below), undecided, env,
                        base['error'] or exponent['error'])
        exponent_zero = None
        if P.has_inexact(t):
            exponent_zero = np.where(exponent['zero'], 1, np.where(exponent['nonzero'], 0, F.OPEN))
        return F.principal_power(s, t, e, base['zero'], base['side'], base['exact'], exponent_zero)

    @iterative
    def e_Log(self, e, env):
        s = yield call(self.evaluate_node, e.operand, env)
        facts = self._facts(e.operand, s, env, sides=True)
        self._count(e, 'log-zero', np.logical_or(P.is_exact_zero(s), facts['zero']), facts['open'], env,
                    facts['error'])
        return F.logarithm(s, facts['zero'], facts['side'], facts['exact'])

    @iterative
    def e_Conj(self, e, env):
        return P.conjugated((yield call(self.evaluate_node, e.operand, env)))

    @iterative
    def e_VNeg(self, e, env):
        return P.negated((yield call(self.evaluate_node, e.operand, env)))

    @iterative
    def e_Sqrt(self, e, env):
        s = yield call(self.evaluate_node, e.operand, env)
        return F.square_root(s, self._facts(e.operand, s, env, sides=True)['side'])

    @iterative
    def e_Exp(self, e, env):
        return F.exponential((yield call(self.evaluate_node, e.operand, env)))

    @iterative
    def e_Phase(self, e, env):
        a, m = (yield call(self.evaluate_node, e.e, env)), (yield call(self.evaluate_node, e.m, env))
        facts = self._facts(e.m, m, env)
        self._count(e, 'phase-zero', np.logical_or(P.is_exact_zero(m), facts['zero']), facts['open'], env,
                    facts['error'])
        turns = P.divided_by(a, m, e, facts['zero'], facts['nonzero'])  # 0 at m = 0, whose phase is 1
        if isinstance(turns, ComplexRationals) and bool(np.all(np.equal(turns.imaginary_numerator, 0))):
            turns = turns - turns.floor_of_real()  # e / m mod 1, in [0, 1), exactly
        return F.turned(turns)

    @iterative
    def e_If(self, e, env):
        c = yield call(self.evaluate_node, e.cond, env)
        then, otherwise = (yield call(self.evaluate_node, e.then, env.guarded(c))), (yield call(self.evaluate_node, e.else_, env.guarded(np.logical_not(c))))
        if N.is_value(then) or N.is_value(otherwise):
            return P.select(c, then, otherwise)
        return integer_select(c, then, otherwise)

    @iterative
    def e_VLookup(self, e, env):
        return self.lookup(e.table, (yield call(self.evaluate_node, e.index, env)), ComplexRationals(0), e, env)

    @iterative
    def _reduce(self, e, env, kind):
        """A Value sum or product: vectorized along the binder's axis, or a loop over its values; exact in both, and
        refused past MAX_BITS bits in both."""
        t, k, inner = self._over(e, env, kind)
        if inner is not None:
            terms = P.stacked((yield call(self.evaluate_node, e.body, inner)), k, env.ndim)
            return P.sum_along_first_axis(terms) if kind == 'sum' else P.product_along_first_axis(terms)
        total = ComplexRationals(0 if kind == 'sum' else 1)
        for v in R.values(t, self.params):
            term = yield call(self.evaluate_node, e.body, env.bind(e.var, v, 0))
            total = P.plus(total, term) if kind == 'sum' else P.times(total, term)
        return total

    @iterative
    def e_VSum(self, e, env):
        return (yield call(self._reduce, e, env, 'sum'))

    @iterative
    def e_VProd(self, e, env):
        return (yield call(self._reduce, e, env, 'prod'))
