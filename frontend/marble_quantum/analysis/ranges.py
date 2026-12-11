r""">>> from functools import partial
>>> from marble_quantum.analysis.scoped import range_in_program
>>> program = 'param N >= 1\ntable step : Range 2 -> Index = (2, 5)\n[| 1 | i, j : Range 8 |]'
>>> query = partial(range_in_program, program, '<example>')
>>> print(query('i + 1').range)
[1, 8]
>>> print(query('(i + 3) mod N').range)
[0, N - 1]
>>> print(query('i >> 1').range)
[0, 3]
>>> print(query('step[i mod 2]').range)
[2, 5]
>>> query('i mod j').range  # j varies with the column, so there is no fixed positive modulus
Unknown

An index range has inclusive endpoints expressed in the program's parameters.
The decider compares them on the program's domain. Its World owns the
marble_math context used for those sizes (marble.types.size_world).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache

from marble_quantum.analysis.widths import bits
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import core
from marble_quantum.syntax.traversal import call, iterative, visit_all
from marble_quantum.types import rtypes as register_types
from marble_quantum.types.decide import Decider, Unknown, coefficients_nonnegative
from marble_quantum.types.domain import Domain
from marble_quantum.types.size import Size
from marble_quantum.types.sizes import display


@dataclass(frozen=True)
class Interval:
    lower: Size
    upper: Size

    def __str__(self) -> str:
        return f"[{display(self.lower)}, {display(self.upper)}]"

    def at_parameters(self, params: dict) -> 'Interval':
        """The interval at parameter values: its ends are ints."""
        return Interval(int(self.lower.value_at(params)), int(self.upper.value_at(params)))


# ---------------------------------------------------------------- parameter-only index expressions

@iterative
def parameter_value(expression: core.Core, world):
    """The value of an index expression that mentions only literals and parameters, as a size of `world`, or None."""
    if isinstance(expression, core.IntLit):
        return Size.from_value(expression.value, world)
    if isinstance(expression, core.Param):
        return Size.parameter(expression.name, world)
    if isinstance(expression, core.INeg):
        x = yield call(parameter_value, expression.operand, world)
        return None if x is None else -x
    if isinstance(expression, core.IBin) and expression.op in ('+', '-', '*'):
        left, right = (yield call(parameter_value, expression.left, world)), (yield call(parameter_value, expression.right, world))
        if left is None or right is None:
            return None
        return left + right if expression.op == '+' else left - right if expression.op == '-' else left * right
    if isinstance(expression, core.IPow):
        left, right = (yield call(parameter_value, expression.base, world)), (yield call(parameter_value, expression.exp, world))
        if left is None or right is None or not coefficients_nonnegative(right):
            return None          # a negative exponent gives 0 in the denotation, not a real power
        value = left.constant()
        if isinstance(value, int) and value >= 1:
            return Size.power(value, right)
        if isinstance(expression.base, core.Param):
            return Size.power(left, right)
        return None
    if isinstance(expression, core.IBin) and expression.op == '<<':
        left, right = (yield call(parameter_value, expression.left, world)), (yield call(parameter_value, expression.right, world))
        if left is None or right is None or not coefficients_nonnegative(right):
            return None  # a negative amount shifts the other way (a floor), not a·2^b
        return left * Size.power(2, right)
    return None


# ---------------------------------------------------------------- the analysis

def right_shift(value: Size, amount: Size) -> Size:
    """Arithmetic right shift by a nonnegative amount, rounding down."""
    return Size.floor_quotient(value, Size.power(2, amount))


def left_shift(value: Size, amount: Size) -> Size:
    """Left shift by a nonnegative amount."""
    return value * Size.power(2, amount)


class Analysis:
    def __init__(self, variable_types: dict, domain: Domain | None = None, tables: dict | None = None, decider=None):
        self.variable_types = variable_types
        self.decider = decider if decider is not None else Decider(domain)
        self.world = self.decider.world       # the sizes of this analysis are read on its domain
        self.tables = tables or {}
        self.ranges_by_node: dict = {}

    def size(self, v) -> Size:
        return Size.from_value(v, self.world)

    @iterative
    def range_of(self, expression: core.Core):
        """e's range, memoized per node: the variables' types are fixed for the instance, and a binder's body gets an
        instance of its own."""
        hit = self.ranges_by_node.get(id(expression))
        if hit is None:
            try:
                handler = getattr(self, 'range_of_' + type(expression).__name__, self.range_of_other)
                result = yield call(handler, expression)
            except MarbleError as error:
                if error.span is None:
                    error.span, error.node = expression.span, expression
                raise
            hit = self.ranges_by_node[id(expression)] = (expression, result)
        return hit[1]

    def range_of_other(self, e):
        return Unknown

    @iterative
    def type_range(self, t):
        t = register_types.base(t)
        if isinstance(t, register_types.Range):
            return Interval(self.size(0), self.size(t.size) - 1)
        return tuple((yield from visit_all(self.type_range, t.components)))

    @iterative
    def range_of_Var(self, e):
        t = self.variable_types.get(e.name)
        return Unknown if t is None else (yield call(self.type_range, t))

    def range_of_IntLit(self, e):
        return Interval(self.size(e.value), self.size(e.value))

    def range_of_Param(self, e):
        p = Size.parameter(e.name, self.world)
        return Interval(p, p)

    @iterative
    def range_of_Tuple(self, e):
        return tuple((yield from visit_all(self.range_of, e.items)))

    @iterative
    def range_of_Proj(self, e):
        r = yield call(self.range_of, e.operand)
        return r[e.index - 1] if isinstance(r, tuple) else Unknown

    @iterative
    def range_of_INeg(self, e):
        r = yield call(self.range_of, e.operand)
        return Interval(-r.upper, -r.lower) if isinstance(r, Interval) else Unknown

    def range_of_Parity(self, e):
        return Interval(self.size(0), self.size(1))

    @iterative
    def range_of_IBin(self, expression):
        operator = expression.op
        if operator == 'mod':
            return (yield call(self.remainder_range, expression))
        if operator == 'div':
            return (yield call(self.quotient_range, expression))
        left, right = (yield call(self.range_of, expression.left)), (yield call(self.range_of, expression.right))
        if operator == '&':
            return self.bitwise_and_range(expression, left, right)
        if not (isinstance(left, Interval) and isinstance(right, Interval)):
            return Unknown
        if operator == '+':
            return Interval(left.lower + right.lower, left.upper + right.upper)
        if operator == '-':
            return Interval(left.lower - right.upper, left.upper - right.lower)
        if operator == '*':
            return self.product_range(left, right)
        if operator == 'xor':
            return self.bitwise_xor_range(left, right)
        if operator in ('<<', '>>'):
            return self.shift(left, right, operator)
        return Unknown  # pragma: no cover

    def product_range(self, a: Interval, b: Interval):
        decider = self.decider
        if decider.nonnegative(a.lower) and decider.nonnegative(b.lower):
            return Interval(a.lower * b.lower, a.upper * b.upper)
        products = [a.lower * b.lower, a.lower * b.upper, a.upper * b.lower, a.upper * b.upper]
        lo, hi = decider.minimum(products), decider.maximum(products)
        if lo is Unknown or hi is Unknown:
            return Unknown
        return Interval(lo, hi)

    @iterative
    def range_of_IPow(self, expression):
        base = expression.base
        if isinstance(base, core.INeg) and isinstance(base.operand, core.IntLit) and base.operand.value == 1:
            return Interval(self.size(-1), self.size(1))
        positive_base = None
        if isinstance(base, core.IntLit) and base.value >= 1:
            positive_base = base.value
        elif isinstance(base, core.Param) and self.decider.minima.get(base.name, 0) >= 1:
            positive_base = Size.parameter(base.name, self.world)  # a parameter base whose domain minimum is at least 1
        if positive_base is not None:
            exponent_range = yield call(self.range_of, expression.exp)
            if isinstance(exponent_range, Interval) and self.decider.nonnegative(exponent_range.lower):
                return Interval(Size.power(positive_base, exponent_range.lower), Size.power(positive_base, exponent_range.upper))
        if isinstance(expression.exp, core.IntLit) and expression.exp.value >= 1:
            return self.literal_power((yield call(self.range_of, base)), expression.exp.value)
        return Unknown

    def literal_power(self, interval, exponent: int):
        """e^k for a positive integer literal k: [lo^k, hi^k] when k is odd or lo >= 0, [hi^k, lo^k]
        when k is even and hi <= 0, and [0, max(lo^k, hi^k)] when k is even and lo <= 0 <= hi. Unknown when none of
        these cases is proved."""
        if not isinstance(interval, Interval):
            return Unknown
        if exponent % 2:
            return Interval(interval.lower ** exponent, interval.upper ** exponent)
        # Equal or opposite endpoints can ask the same sign question twice.
        nonnegative = cache(self.decider.nonnegative)
        lower_nonnegative = nonnegative(interval.lower)
        if lower_nonnegative is True:
            return Interval(interval.lower ** exponent, interval.upper ** exponent)
        upper_nonpositive = nonnegative(-interval.upper)
        if upper_nonpositive is True:
            return Interval(interval.upper ** exponent, interval.lower ** exponent)

        # False proves the opposite strict sign everywhere. None leaves the
        # opposite weak inequality open (an endpoint may touch zero).
        if lower_nonnegative is None and nonnegative(-interval.lower) is not True:
            return Unknown
        if upper_nonpositive is None and nonnegative(interval.upper) is not True:
            return Unknown
        magnitude_difference = interval.upper + interval.lower
        upper_is_farther = nonnegative(magnitude_difference)
        if upper_is_farther is True:
            top = interval.upper ** exponent
        elif upper_is_farther is False or nonnegative(-magnitude_difference) is True:
            top = interval.lower ** exponent
        else:
            # The polynomial decider can sometimes order the expanded powers
            # even when it cannot order the magnitudes.
            top = self.decider.maximum([interval.lower ** exponent, interval.upper ** exponent])
        return Unknown if top is Unknown else Interval(self.size(0), top)

    @iterative
    def remainder_range(self, e):
        m = yield call(parameter_value, e.right, self.world)
        if m is None or self.decider.nonnegative(m - 1) is not True:
            return Unknown
        r = yield call(self.range_of, e.left)
        if isinstance(r, Interval) and self.decider.nonnegative(r.lower) and self.decider.less_equal(r.upper, m - 1):
            return r
        return Interval(self.size(0), m - 1)

    @iterative
    def quotient_range(self, e):
        d = yield call(parameter_value, e.right, self.world)
        if d is None or self.decider.nonnegative(d - 1) is not True:
            return Unknown
        r = yield call(self.range_of, e.left)
        if not isinstance(r, Interval):
            return Unknown
        return Interval(Size.floor_quotient(r.lower, d), Size.floor_quotient(r.upper, d))

    @iterative
    def range_of_ISum(self, e):
        inner = Analysis({**self.variable_types, e.var: e.rtype}, None, self.tables, self.decider)
        r = yield call(inner.range_of, e.body)
        if not isinstance(r, Interval):
            return Unknown
        k = self.size(register_types.cardinality(e.rtype))
        return Interval(k * r.lower, k * r.upper)

    def bitwise_and_range(self, expression, left, right):
        masks = []
        for node, interval in ((expression.right, right), (expression.left, left)):
            if isinstance(interval, Interval) and self.decider.nonnegative(interval.lower):
                masks.append((node, interval))
        if not masks:
            return Unknown
        if len(masks) == 2:
            lo_hi = self.decider.minimum([masks[0][1].upper, masks[1][1].upper])
            if lo_hi is not Unknown:
                return Interval(self.size(0), lo_hi)
            param_only = [interval for node, interval in masks if parameter_value(node, self.world) is not None]
            if param_only:
                return Interval(self.size(0), param_only[0].upper)
        return Interval(self.size(0), masks[0][1].upper)

    def bitwise_xor_range(self, left: Interval, right: Interval):
        """[0, hi_a + hi_b] for nonnegative operands (a xor b = a + b - 2 (a and b) <= a + b), and
        [0, 2^max(w1, w2) - 1] where both widths are known, the smaller where decided (marble_math's
        Ranges::bitwise_xor takes the same two)."""
        if not (self.decider.nonnegative(left.lower) and self.decider.nonnegative(right.lower)):
            return Unknown
        added = left.upper + right.upper
        width = self.decider.maximum([bits(left.upper + 1, self.decider), bits(right.upper + 1, self.decider)])
        if width is Unknown:
            return Interval(self.size(0), added)
        masked = Size.power(2, width) - 1
        least = self.decider.minimum([masked, added])
        return Interval(self.size(0), masked if least is Unknown else least)

    def shift(self, operand: Interval, amount: Interval, operator: str):
        if not self.decider.nonnegative(amount.lower):
            return Unknown
        shift_end = right_shift if operator == '>>' else left_shift
        if amount.lower == amount.upper:
            return Interval(shift_end(operand.lower, amount.lower), shift_end(operand.upper, amount.lower))

        # Each shift increases with the operand. For an amount in [1, 2],
        # the amount giving the least / greatest value at an endpoint is:
        #               nonnegative endpoint         negative endpoint
        # left shift    low / high (4 -> 8, 16)      high / low (-4 -> -16, -8)
        # right shift   high / low (4 -> 1, 2)       low / high (-4 -> -2, -1)
        if operator == '>>':
            lower_increases = self.decider.nonnegative(-operand.lower - 1)
            upper_increases = self.decider.nonnegative(-operand.upper - 1)
        else:
            lower_increases = self.decider.nonnegative(operand.lower)
            upper_increases = self.decider.nonnegative(operand.upper)
        if lower_increases is None or upper_increases is None:
            return Unknown
        return Interval(shift_end(operand.lower, amount.lower if lower_increases else amount.upper),
                        shift_end(operand.upper, amount.upper if upper_increases else amount.lower))

    @iterative
    def range_of_ILookup(self, lookup):
        table = self.tables.get(lookup.table)
        if table is None:
            return Unknown
        values = yield from visit_all(parameter_value, table.entries, self.world)
        if any(v is None for v in values):
            return Unknown
        lo, hi = self.decider.minimum(values), self.decider.maximum(values)
        if lo is Unknown or hi is Unknown:
            return Unknown
        if not (yield call(self.inside, (yield call(self.range_of, lookup.index)), table.index_type)):
            lo = self.decider.minimum([lo, 0])
            hi = self.decider.maximum([hi, 0])
            if lo is Unknown or hi is Unknown:
                return Unknown
        return Interval(lo, hi)

    @iterative
    def inside(self, r, t) -> bool:
        """The range r decidably lies within the values of t."""
        t = register_types.base(t)
        if isinstance(t, register_types.Range):
            return (isinstance(r, Interval) and self.decider.nonnegative(r.lower) is True
                    and self.decider.less_equal(r.upper, self.size(t.size) - 1) is True)
        if not isinstance(r, tuple) or len(r) != len(t.components):
            return False
        for interval, component in zip(r, t.components):
            if not (yield call(self.inside, interval, component)):
                return False
        return True


def range_of(expression: core.Core, variable_types: dict, domain: Domain | None = None, tables=None, decider=None):
    """The range of the index expression e: an Interval, Unknown, or a tuple of those for a tuple shape.
    `variable_types` gives the register type of each free variable; `tables` maps names to checked tables; `decider` is the
    domain's, where the caller has one (a decider keeps what it has proved)."""
    if tables is not None and not isinstance(tables, dict):
        tables = {t.name: t for t in tables}
    return Analysis(variable_types, domain, tables, decider).range_of(expression)


# ---------------------------------------------------------------- widths

def width(interval, decider: Decider | None = None):
    """The register width of a range: bits(hi - lo + 1), after shifting a range with lo < 0 by -lo."""
    if not isinstance(interval, Interval):
        return Unknown
    decider = decider or Decider()
    if decider.nonnegative(interval.lower):
        return bits(interval.upper + 1, decider)
    return bits(interval.upper - interval.lower + 1, decider)
