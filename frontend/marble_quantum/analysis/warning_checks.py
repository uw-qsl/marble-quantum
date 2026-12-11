""">>> from marble_quantum import check_source
>>> from marble_quantum.analysis.warnings import find_warnings
>>> [w.code for w in find_warnings(check_source('[| 1 / i | i, j : Range 2 |]'))]
['zero']

The warning walk supplies the domain, its decider and the tables. Each check
uses them to decide whether an index range reaches a totality convention.
"""
from __future__ import annotations

import itertools

from marble_quantum.analysis.guards import through_powers
from marble_quantum.analysis.ranges import Interval, range_of, width
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import core
from marble_quantum.syntax.traversal import call, iterative
from marble_quantum.types import rtypes as register_types
from marble_quantum.types.decide import Unknown
from marble_quantum.types.size import Size

CODES = ('shift', 'position', 'never', 'zero', 'modulus')


class MarbleWarning(MarbleError):
    """A warning: rendered like an error, with `warning[code]`. It does not stop anything unless --strict."""
    severity = 'warning'
    codes = CODES


def warn_at(code: str, message: str, node, notes=()) -> MarbleWarning:
    # node: the expression it is about, whose chain of uses find_warnings finds, and against whose denotation
    # warning[never] can be checked
    return MarbleWarning(code, message, node.span, notes, node=node)


class Checks:
    # ------------------------------------------------------------ deciding "may" and "always"

    def points(self, names):
        """Parameter values to try as witnesses where the decider is undecided: each parameter from its minimum to its
        minimum + 4, within the domain."""
        names = sorted(names)
        ranges = [range(self.domain.minima.get(n, 0), self.domain.minima.get(n, 0) + 5) for n in names]
        for combo in itertools.product(*ranges):
            values = dict(zip(names, combo))
            full = {p: values.get(p, self.domain.minima.get(p, 0)) for p in self.domain.parameters}
            if all(c.holds(full) for c in self.domain.constraints):
                yield values

    def may_be_negative(self, size) -> bool:
        size = Size.from_value(size)
        verdict = self.decider.nonnegative(size)
        if verdict is True:
            return False
        if verdict is False:
            return True
        for values in self.points(size.free_parameters()):
            if size.value_at(values) < 0:
                return True
        return False

    def always_less(self, a, b) -> bool:
        """a < b for every parameter value in the domain (index values are integers)."""
        return self.decider.nonnegative(Size.from_value(b) - Size.from_value(a) - 1) is True

    def contains_zero(self, interval) -> bool:
        if not isinstance(interval, Interval):
            return False
        if self.decider.nonnegative(-interval.lower) is True and self.decider.nonnegative(interval.upper) is True:
            return True
        names = Size.from_value(interval.lower).free_parameters() | Size.from_value(interval.upper).free_parameters()
        lo, hi = interval.lower.constant(), interval.upper.constant()
        if not names and lo is not None and hi is not None:
            return bool(lo <= 0 <= hi)
        if not names:  # an end too large to evaluate is an atom (4^(2^100)): 0 is excluded only where decided
            return not (self.decider.nonnegative(interval.lower - 1) is True
                        or self.decider.nonnegative(-interval.upper - 1) is True)
        for values in self.points(names):
            if interval.lower.value_at(values) <= 0 <= interval.upper.value_at(values):
                return True
        return False

    def range(self, e, env):
        return range_of(e, env, self.domain, self.tables, self.decider)

    def zero_range(self, expression, env) -> tuple:
        """e's range and whether it contains 0, memoized on e and the types of the variables it reads, so that m
        divisions sharing a denominator of k factors ask k times, not m k times."""
        key = (id(expression), tuple(sorted((v, env[v]) for v in core.free_vars(expression) & env.keys())))
        hit = self.zero_ranges.get(key)
        if hit is None:
            r = self.range(expression, env)
            hit = self.zero_ranges[key] = (expression, r, self.contains_zero(r))  # e kept, so its id is not reused
        return hit[1], hit[2]

    def wants(self, code: str) -> bool:
        return self.codes is None or code in self.codes

    def check(self, node: core.Core, env: dict) -> None:
        """Every warning asked for at n except zero, which depends on the guards along the path to a division or a log
        and is decided in warning_flow."""
        if self.wants('shift') and isinstance(node, core.IBin) and node.op in ('<<', '>>'):
            r = self.range(node.right, env)
            if isinstance(r, Interval) and self.may_be_negative(r.lower):
                self.add(warn_at('shift', f'the shift amount may be negative (its range is {r}), and a negative '
                                          f'amount shifts the other way', node))
        if self.wants('position') and isinstance(node, core.IBin) and node.op == '&' and self.bit_shift(node) is not None:
            self.position(node.left.right, node.left.left, node, env, 'bit')
        if self.wants('position') and isinstance(node, core.IBin) and node.op in ('xor', '&'):
            for e, m in ((node.left, node.right), (node.right, node.left)):
                if isinstance(m, core.IBin) and m.op == '<<' and isinstance(m.left, core.IntLit) and m.left.value == 1:
                    self.position(m.right, e, node, env, 'mask')
        if self.wants('modulus') and isinstance(node, core.IBin) and node.op in ('mod', 'div'):
            self.modulus(node.right, node, env, f'`{node.op}`', '0 (e mod 0 = e)' if node.op == 'mod' else '0 (e div 0 = 0)')
        if self.wants('modulus') and isinstance(node, core.Phase):
            self.modulus(node.m, node, env, '`phase`', '0 (phase(e, 0) = 1)')
        if isinstance(node, core.Bracket) and isinstance(node.cond, core.Eq):
            if self.disjoint(self.range(node.cond.left, env), self.range(node.cond.right, env)):
                self.add(warn_at('never', 'the two sides of this equality never meet: their ranges are disjoint for '
                                          'every parameter value, so this factor is 0 everywhere', node))
        if isinstance(node, (core.ILookup, core.VLookup)):
            t = self.tables.get(node.table)
            if t is not None and self.outside(self.range(node.index, env), t.index_type):
                self.add(warn_at('never', f'the index never lies in `{register_types.show_in_message(t.index_type)}`, the type of table '
                                          f'`{node.table}`, so this lookup is 0 everywhere', node))

    def position(self, k: core.Core, e: core.Core, node: core.Core, env: dict, kind: str) -> None:
        rk, re_ = self.range(k, env), self.range(e, env)
        if not isinstance(rk, Interval):
            return
        what = 'bit position' if kind == 'bit' else 'position of the mask 1 << k'
        if self.may_be_negative(rk.lower):
            self.add(warn_at('position', f'the {what} may be negative (its range is {rk})', node))
            return
        if not isinstance(re_, Interval):
            return
        w = width(re_, self.decider)
        if w is Unknown:
            return
        # k reaches the width w when k.upper - w >= 0 for some parameter value
        if self.may_be_negative(w - rk.upper - 1):
            self.add(warn_at('position', f'the {what} may reach {w}, the width of the value it reads (whose range '
                                         f'is {re_}): that bit is always 0, and flipping it moves the index out of '
                                         f'its register', node))

    def modulus(self, m: core.Core, node: core.Core, env: dict, what: str, convention: str) -> None:
        r = self.range(m, env)
        if self.contains_zero(r):
            self.add(warn_at('modulus', f'the modulus of {what} may be {convention}; its range is {r}', node))

    def negative_exponent(self, n: core.VPow, env: dict) -> bool:
        """A number power's Index exponent may be negative, by its range: its base is then a denominator."""
        if not isinstance(n.exp.ty, core.IndexT):
            return False
        r = self.range(n.exp, env)
        return isinstance(r, Interval) and self.may_be_negative(r.lower)

    def zero(self, operand: core.Core, node: core.Core, env: dict) -> None:
        """The zero warning at a division, a log or a number power, for a converted Index factor of its denominator
        that a path reaches unguarded and whose range contains 0 (warning_flow: its may-be-zero bit, zero_bits)."""
        e = through_powers(operand)
        r, _ = self.zero_range(e, env)
        op = 'log' if isinstance(node, core.Log) else 'power' if isinstance(node, core.VPow) else 'division'
        conv = {'log': 'log 0 = 0', 'power': 'a negative power of 0 is 1/0 = 0'}.get(op, 's / 0 = 0')
        what = 'converted Index' if e is operand else "base of the converted Index's power"
        arg = 'base' if op == 'power' else 'argument'
        self.add(warn_at('zero', f'this {op} is not guarded, and its {arg} may be 0 (the range of the {what} is '
                                 f'{r}); {conv}. Guard it, as in [i != j] / (i - j)', node))

    @iterative
    def disjoint(self, a, b) -> bool:
        if isinstance(a, tuple) and isinstance(b, tuple):
            for first, second in zip(a, b):
                if (yield call(self.disjoint, first, second)):
                    return True
            return False
        if not (isinstance(a, Interval) and isinstance(b, Interval)):
            return False
        return self.always_less(a.upper, b.lower) or self.always_less(b.upper, a.lower)

    @iterative
    def outside(self, interval, register_type) -> bool:
        register_type = register_types.base(register_type)
        if isinstance(register_type, register_types.Range):
            if not isinstance(interval, Interval):
                return False
            return self.always_less(interval.upper, 0) or self.always_less(Size.from_value(register_type.size) - 1, interval.lower)
        if not (isinstance(interval, tuple) and len(interval) == len(register_type.components)):
            return False
        for part, component in zip(interval, register_type.components):
            if (yield call(self.outside, part, component)):
                return True
        return False
