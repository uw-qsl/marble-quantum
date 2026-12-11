"""The denotation of Index and Bool expressions: exact integer arithmetic, vectorized over the grid of the
enclosing comprehension's row and column values.

Conventions: mod has the sign of the divisor and e mod 0 = e; e div 0 = 0; >> floors and a negative shift shifts the
other way; parity is that of |e|; a lookup outside the table's index type gives 0; = on tuples compares componentwise.
On numbers, which only core text can write: a div m is floor(Re(a / m)), the bitwise operations, the shifts and parity
take floors, a lookup at a number that is no integer is 0, and comparisons compare numbers (marble.semantics.numbers).
An integer power at a negative exponent is 0, the bases 1 and -1 keeping their values: a convention.
"""
from __future__ import annotations

import numpy as np

from marble_quantum.semantics.denotation_hits import IndexHits
from marble_quantum.syntax import core as C
from marble_quantum.syntax.traversal import call, iterative, visit_all
from marble_quantum.types import rtypes as R
from marble_quantum.semantics.exact import check_bits, flat_index, stacked
from marble_quantum.semantics.integer_arithmetic import (SAFE, as_python_integers, holds_python_integers, int_max, lift,
                                                 magnitude, narrow, needs_python_integers, safe_divisor, select, times)


def index_power(a: int, k: int, node=None) -> int:
    """a^k of integers, refused (fe.bits) only where its value passes MAX_BITS bits, by its own size: one whose least
    size, k (bits(|a|) - 1) + 1, passes is refused before it is made; any other is made (at most twice MAX_BITS bits
    for |a| >= 2) and its size checked. 10^19000 has 63,117 bits and is made. At a negative k: 0, the bases 1 and -1
    keeping their values (a convention)."""
    if k < 0:
        return 1 if a == 1 else ((-1) ** (-k) if a == -1 else 0)
    if abs(a) > 1:
        check_bits(k * (abs(a).bit_length() - 1) + 1, node)
    out = a ** k
    check_bits(out.bit_length(), node)
    return out


def product_in_halves(factors: np.ndarray, node=None):
    """The product of integers along the first axis, in halves (log2 of its length steps), refused (fe.bits) where a
    product it makes passes MAX_BITS bits: by that product's own size, never by an estimate; a product of two within
    the limit has at most twice its bits. 65,536 factors, one 2 and the rest 1, are 2. The empty product is 1."""
    if factors.shape[0] == 0:
        return np.ones(factors.shape[1:], dtype=np.int64) if factors.ndim > 1 else 1
    values = factors
    while values.shape[0] > 1:
        half = values.shape[0] // 2
        folded = times(values[:half], values[half:2 * half])
        check_bits(magnitude(folded).bit_length(), node)
        values = folded if values.shape[0] % 2 == 0 else np.concatenate([folded, values[2 * half:]])
    out = values[0]
    return narrow(out) if isinstance(out, np.ndarray) else int(out)


class IndexEvaluation(IndexHits):
    """The Index and Bool cases of the evaluator. Uses self.evaluate_node, self.params, self.tables and self._over
    (denotation.py)."""

    def e_Var(self, e, env):
        return env.vars[e.name]

    def e_IntLit(self, e, env):
        return e.value

    def e_Param(self, e, env):
        return self.params[e.name]

    @iterative
    def e_IBin(self, e, env):
        if e.op == '*':  # as a Value's product: the brackets of one factor guard the other
            a = yield call(self.evaluate_node, e.left, (yield call(self._guarded_by, self._product_guards(e.right), env)))
            b = yield call(self.evaluate_node, e.right, (yield call(self._guarded_by, self._product_guards(e.left), env)))
        else:
            a, b = (yield call(self.evaluate_node, e.left, env)), (yield call(self.evaluate_node, e.right, env))
        op = e.op
        if self.numbers.is_value(a) or self.numbers.is_value(b):  # of numbers: div is floor(Re(a / b)), the others take floors
            if op == 'div':  # s / 0 = 0 counted (counted_quotient: each denotation's own decision of b = 0)
                return self.numbers.floor_of_real(self.counted_quotient(e, 'div-zero', a, b, env), e)
            a, b = self.numbers.floor_of_real(a, e), self.numbers.floor_of_real(b, e)
        yield call(self._ibin_hits, e, a, b, env)
        if isinstance(a, int) and isinstance(b, int):
            return self._py_ibin(op, a, b, e)
        if op in ('+', '-', '*'):
            ma, mb = magnitude(a), magnitude(b)
            bound = ma * mb if op == '*' else ma + mb
            if needs_python_integers(a, b, bound=bound):  # a big operand, even times 0
                check_bits(bound.bit_length(), e)
                a, b = as_python_integers(a), as_python_integers(b)
            r = a + b if op == '+' else a - b if op == '-' else a * b
            return narrow(r)
        if op == 'div':
            a, b = lift(a, b)
            if not isinstance(b, np.ndarray):
                if b == 0:  # 0 for every value of a, with a's axes
                    return np.zeros(np.shape(a), dtype=np.int64) if isinstance(a, np.ndarray) else 0
                return narrow(np.floor_divide(a, b))
            zero, safe_b = safe_divisor(b)
            return narrow(np.where(zero, 0, np.floor_divide(a, safe_b)))
        if op == 'mod':
            a, b = lift(a, b)
            if not isinstance(b, np.ndarray):
                return a if b == 0 else narrow(np.mod(a, b))
            zero, safe_b = safe_divisor(b)
            return narrow(np.where(zero, a, np.mod(a, safe_b)))
        if op in ('xor', '&'):
            a, b = lift(a, b)
            return narrow(np.bitwise_xor(a, b) if op == 'xor' else np.bitwise_and(a, b))
        if op in ('<<', '>>'):
            return self._shift(a, b if op == '<<' else -b if isinstance(b, int) else np.negative(b), e)
        raise AssertionError(op)  # pragma: no cover

    def _py_ibin(self, op, a: int, b: int, e) -> int:
        if op == '+':
            return a + b
        if op == '-':
            return a - b
        if op == '*':
            check_bits(a.bit_length() + b.bit_length(), e)
            return a * b
        if op == 'mod':
            return a if b == 0 else a % b
        if op == 'div':
            return 0 if b == 0 else a // b
        if op == 'xor':
            return a ^ b
        if op == '&':
            return a & b
        if op == '<<':
            return self._shift(a, b, e)
        if op == '>>':
            return self._shift(a, -b, e)
        raise AssertionError(op)  # pragma: no cover

    def _shift(self, a, s, e):
        """a shifted left by s (right by -s when s < 0): floor(a * 2^s)."""
        if isinstance(a, int) and isinstance(s, int):
            if s >= 0:
                check_bits(a.bit_length() + s, e)
                return a << s
            return a >> -s
        smax = max(0, int_max(s))
        check_bits(magnitude(a).bit_length() + smax, e)
        if needs_python_integers(a, s, bound=magnitude(a) * (2 ** smax)):
            f = np.frompyfunc(lambda x, y: int(x) << int(y) if y >= 0 else int(x) >> -int(y), 2, 1)
            return narrow(np.asarray(f(as_python_integers(a), as_python_integers(s)), dtype=object))
        s_arr = np.asarray(s, dtype=np.int64)
        a_arr = np.asarray(a, dtype=np.int64)
        left = np.left_shift(a_arr, np.clip(s_arr, 0, 62))
        right = np.right_shift(a_arr, np.clip(-s_arr, 0, 63))
        return np.where(s_arr >= 0, left, right)

    @iterative
    def e_IPow(self, e, env):
        a, k = (yield call(self.evaluate_node, e.base, env)), (yield call(self.evaluate_node, e.exp, env))
        self.hit(e, 'negative-index-power',
                 np.logical_and(np.less(k, 0), np.logical_not(np.isin(as_python_integers(a), (1, -1)))), env)
        if isinstance(a, int) and isinstance(k, int):
            return index_power(a, k, e)
        kmax, ma = max(0, int_max(k)), magnitude(a)
        if needs_python_integers(a, k, bound=SAFE + 1 if ma > 1 and kmax * ma.bit_length() > 62 else 0):
            power = np.frompyfunc(lambda x, y: index_power(int(x), int(y), e), 2, 1)  # each entry by its own size
            return narrow(np.asarray(power(as_python_integers(a), as_python_integers(k)), dtype=object))
        a_arr, k_arr = np.asarray(a, dtype=np.int64), np.asarray(k, dtype=np.int64)
        pos = np.power(a_arr, np.where(k_arr >= 0, k_arr, 0))
        neg = np.where(a_arr == 1, 1, np.where(a_arr == -1, np.where(k_arr % 2 == 0, 1, -1), 0))
        return np.where(k_arr >= 0, pos, neg)

    @iterative
    def e_INeg(self, e, env):
        a = yield call(self.evaluate_node, e.operand, env)
        return -a if isinstance(a, int) else narrow(np.negative(a))

    @iterative
    def e_Parity(self, e, env):
        a = self.numbers.floor_of_real((yield call(self.evaluate_node, e.operand, env)), e)
        self.hit(e, 'negative-parity', np.less(a, 0), env)
        if isinstance(a, int):
            return bin(abs(a)).count('1') % 2
        if holds_python_integers(a):
            f = np.frompyfunc(lambda x: bin(abs(int(x))).count('1') % 2, 1, 1)
            return np.asarray(f(a), dtype=np.int64)
        return (np.bitwise_count(np.abs(a)) % 2).astype(np.int64)

    @iterative
    def e_Tuple(self, e, env):
        return tuple((yield from visit_all(self.evaluate_node, e.items, env)))

    @iterative
    def e_Proj(self, e, env):
        return (yield call(self.evaluate_node, e.operand, env))[e.index - 1]

    def lookup(self, table: str, index, kind_default, node, env):
        from marble_quantum.semantics import partly_exact as P
        from marble_quantum.semantics.complex_rationals import ComplexRationals
        t, kind, arr = self.tables[table]
        if self.numbers.is_value(index):  # at a number: its integer, or no value of the index type (-1) where it is none
            index = select(self.numbers.integral(index, node), self.numbers.floor_of_real(index, node), -1)
            index = int(index) if np.ndim(index) == 0 else index
        valid, flat = flat_index(t, index)
        self.hit(node, 'lookup-outside', np.logical_not(valid), env)
        value_table = self.numbers.is_value(arr)  # a Value table: exact entries, or some known only as doubles
        default = ComplexRationals(0) if value_table else kind_default
        if isinstance(valid, (bool, np.bool_)) and not isinstance(flat, np.ndarray):
            if not valid:
                return default
            got = P.at(arr, int(flat)) if value_table else arr[int(flat)]  # an int past 64 bits stays exact
            return got.item() if isinstance(got, np.generic) else got
        flat = np.where(valid, flat, 0)
        flat = np.asarray(flat.astype(np.int64) if holds_python_integers(flat) else flat, dtype=np.int64)
        if value_table:
            return P.select(valid, P.at(arr, flat), default)
        return narrow(np.where(valid, arr[flat], kind_default))

    @iterative
    def e_ILookup(self, e, env):
        v = self.lookup(e.table, (yield call(self.evaluate_node, e.index, env)), 0, e, env)
        v = int(v) if isinstance(v, (np.integer, int)) else v
        if isinstance(e.ty, C.ValueT):  # at a number: a Value
            return self.as_numbers(v)
        return v

    # ------------------------------------------------------------ Bool

    @iterative
    def _cmp(self, a, b, op, node=None):
        if self.numbers.is_value(a) or self.numbers.is_value(b):  # of numbers
            return self.numbers.compare(a, b, op, node)
        if isinstance(a, tuple):
            out = True
            for x, y in zip(a, b):
                out = np.logical_and(out, (yield call(self._cmp, x, y, op, node)))
            return out
        if isinstance(a, int) and isinstance(b, int):
            return a == b if op == '==' else a < b if op == '<' else a <= b
        a, b = lift(a, b)
        f = np.equal if op == '==' else np.less if op == '<' else np.less_equal
        r = f(a, b)
        return r.astype(bool) if isinstance(r, np.ndarray) else bool(r)

    @iterative
    def e_Eq(self, e, env):
        return (yield call(self._cmp, (yield call(self.evaluate_node, e.left, env)), (yield call(self.evaluate_node, e.right, env)), '==', e))

    @iterative
    def e_Lt(self, e, env):
        return (yield call(self._cmp, (yield call(self.evaluate_node, e.left, env)), (yield call(self.evaluate_node, e.right, env)), '<', e))

    @iterative
    def e_Le(self, e, env):
        return (yield call(self._cmp, (yield call(self.evaluate_node, e.left, env)), (yield call(self.evaluate_node, e.right, env)), '<=', e))

    @iterative
    def _beside(self, condition, env, holds: bool):
        """env under an operand of `and` (`holds`) or the negation of one of `or`: where it is decided, the other
        operand does not decide the value, so a convention there is not reached."""
        if self.silent:
            return env
        with self.silenced():
            value = yield call(self.evaluate_node, condition, env)
        return env.guarded(value if holds else np.logical_not(value))

    @iterative
    def e_And(self, e, env):
        return np.logical_and((yield call(self.evaluate_node, e.left, (yield call(self._beside, e.right, env, True)))),
                              (yield call(self.evaluate_node, e.right, (yield call(self._beside, e.left, env, True)))))

    @iterative
    def e_Or(self, e, env):
        return np.logical_or((yield call(self.evaluate_node, e.left, (yield call(self._beside, e.right, env, False)))),
                             (yield call(self.evaluate_node, e.right, (yield call(self._beside, e.left, env, False)))))

    @iterative
    def e_Not(self, e, env):
        return np.logical_not((yield call(self.evaluate_node, e.operand, env)))

    # ------------------------------------------------------------ Index sums and products

    @iterative
    def _ireduce(self, e, env, kind):
        """An Index sum or product, exact: Python integers whenever int64 could overflow; a product refused by the
        size of what it makes (product_in_halves)."""
        t, k, inner = self._over(e, env, kind)
        if inner is not None:
            r = yield call(self.evaluate_node, e.body, inner)
            big = needs_python_integers(r, bound=k * magnitude(r) if kind == 'sum' else 0)
            r = stacked(np.asarray(as_python_integers(r) if big else r, dtype=object if big else np.int64), k, env.ndim)
            if kind == 'prod':
                return product_in_halves(r, e)
            out = r.sum(axis=0)
            return narrow(out) if isinstance(out, np.ndarray) else int(out)
        acc = 0 if kind == 'sum' else 1
        for v in R.values(t, self.params):
            r = yield call(self.evaluate_node, e.body, env.bind(e.var, v, 0))
            if isinstance(r, np.ndarray) or isinstance(acc, np.ndarray):  # Python integers where int64 could wrap
                bound = magnitude(acc) + magnitude(r) if kind == 'sum' else magnitude(acc) * magnitude(r)
                acc, r = lift(acc, r, bound=bound)
            acc = acc + r if kind == 'sum' else acc * r
            if kind == 'prod':
                check_bits(magnitude(acc).bit_length(), e)
        return narrow(acc) if isinstance(acc, np.ndarray) else acc

    @iterative
    def e_ISum(self, e, env):
        return (yield call(self._ireduce, e, env, 'sum'))

    @iterative
    def e_IProd(self, e, env):
        return (yield call(self._ireduce, e, env, 'prod'))
