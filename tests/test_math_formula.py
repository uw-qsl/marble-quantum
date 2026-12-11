"""Formulas through the bindings: formula equality is sound and holds the laws,
the totality traps are not equal, reads come from canonical forms, and every value lies in its interval. The oracle is
the front end's evaluator of the denotation (formula_oracle.py)."""
import cmath

from hypothesis import given, strategies as st

from formula_oracle import evaluate
from marble_quantum._native import math

class Program:
    """The tests' program: an arena of formulas, and the Context that answers about them, on N >= 1 with the const
    @c; $x and $y range over Range N."""

    def __init__(self, domain='N >= 1'):
        self.ctx = math.Context(math.Domain(domain))
        math.declare_const(self.ctx, 'c')
        self.formulas = math.Formulas()
        n = self.ctx.param('N')
        self.scope = {'x': [n], 'y': [n]}

    def read(self, text):
        f = math.parse_formula(self.formulas, text)
        assert isinstance(f, math.Formula), (text, f)
        return f

    def equal(self, a, b):
        return math.formula_equal(self.ctx, a, b, self.scope)

    def canonical(self, f):
        return str(math.canonical(self.ctx, f, self.scope))


# ------------------------------------------------------------------------------------------- pairs equal by a law

_LEAVES = st.sampled_from(['$x', '$y', 'N', '0', '1', '2', '3', '-1', '-2'])
# A formula folds xor's group identities as it is made (Formula.h: a xor a is 0, a xor 0 is a, (a xor b) xor b is a),
# which its unfolding's canonical form cannot follow through & (x & (x xor y) is x - (x & y), a bitwise identity): the
# xor law is drawn only where the formula, as read, keeps every xor it writes.
_ARENA = math.Formulas()


def _folds(text: str) -> bool:
    return str(math.parse_formula(_ARENA, text)).count('xor') < text.count('xor')


@st.composite
def index_pairs(draw, depth=3):
    """Two index formulas equal by the laws: the ring laws and the definitions, folded or unfolded; and
    & commuting, which the polynomial store holds."""
    if depth == 0 or draw(st.integers(0, 3)) == 0:
        leaf = draw(_LEAVES)
        return leaf, leaf
    a, a2 = draw(index_pairs(depth - 1))
    b, b2 = draw(index_pairs(depth - 1))
    k = draw(st.sampled_from(['1', '2', '3', 'N']))
    s = draw(st.integers(0, 2))
    law = draw(st.integers(0, 10))
    if law == 0:
        return f'({a} + {b})', f'({b2} + {a2})'
    if law == 1:
        return f'({a} * {b})', f'({b2} * {a2})'
    if law == 2:
        c, c2 = draw(index_pairs(depth - 1))
        return f'({a} * ({b} + {c}))', f'({a2} * {b2} + {a2} * {c2})'
    if law == 3:
        return f'({a} mod {k})', f'({a2} - {k} * ({a2} div {k}))'
    if law == 4 and not _folds(f'({a} xor {b})'):
        return f'({a} xor {b})', f'({a2} + {b2} - 2 * ({a2} & {b2}))'
    if law == 5:
        return f'(-{a})', f'(-1 * {a2})'
    if law == 6:
        return f'({a} - {b})', f'({a2} + -1 * {b2})'
    if law == 7:
        return f'({a} div {k})', f'({a2} div {k})'
    if law == 8:
        return f'({a} >> {s})', f'({a2} >> {s})'
    if law == 9:
        return f'({a}) ^ 2', f'({a2} * {a2})'
    return f'({a} & {b})', f'({b2} & {a2})'


@st.composite
def scalar_pairs(draw):
    """Brackets and their definitions, the tuple law, scalar ring laws over them, and the identities
    (powers of -1, exp and sums as products and sums); and whether formula equality must
    see the pair equal. It must where both sides write the same operands. Where they write operands equal by an index
    law it need not: range analysis proves a bracket from the operands as written, so [x mod 2 < 2] is 1 while
    [x - 2 * (x div 2) < 2] stays a bracket (sound and incomplete)."""
    a, a2 = draw(index_pairs(2))
    b, b2 = draw(index_pairs(2))
    complete = draw(st.booleans())
    if complete:
        a2, b2 = a, b
    law = draw(st.integers(0, 8))
    if law >= 6:  # the identities added later: no bracket, so always held
        return (*[(f'(-1) ^ ({a} + {b})', f'(-1) ^ ({a2}) * (-1) ^ ({b2})'),
                  (f'exp({a} + {b})', f'exp({a2}) * exp({b2})'),
                  (f'(sum $k : Range N. ({a}) * $k)', f'({a2}) * (sum $k : Range N. $k)')][law - 6], True)
    if law == 0:
        pair = f'[{a} == {b}]', f'[{b2} == {a2}]'
    elif law == 1:
        pair = f'[{a} <= {b}]', f'(1 - [{b2} < {a2}])'
    elif law == 2:
        pair = f'[({a}, {b}) == ($x, $y)]', f'[{a2} == $x and {b2} == $y]'
    elif law == 3:
        pair = f'[{a} != {b}]', f'(1 - [{a2} == {b2}])'
    elif law == 4:
        pair = f'(if {a} < {b} then @c else 0.5)', f'([{a2} < {b2}] * @c + (1 - [{a2} < {b2}]) * 0.5)'
    else:
        pair = f'@c * ({a} + 0.25)', f'(0.25 * @c + @c * {a2})'
    return *pair, complete


def points(draw):
    n = draw(st.integers(1, 6))
    return {'N': n}, {'x': draw(st.integers(0, n - 1)), 'y': draw(st.integers(0, n - 1))}


def same_value(u, v):
    return u == v if isinstance(u, int) else cmath.isclose(u, v, rel_tol=1e-9, abs_tol=1e-9)


CONSTS = ({'c': 0.5 - 1.5j}, {'c': 0})


def assert_sound(a, b, data, pair):
    """a and b have the same value at random points, with c nonzero and c = 0 (both past a double, no evidence)."""
    for _ in range(3):
        params, values = points(data.draw)
        for consts in CONSTS:
            u, v = evaluate(a, params, values, consts), evaluate(b, params, values, consts)
            if not isinstance(u, int) and not cmath.isfinite(u) and not cmath.isfinite(v):
                continue
            assert same_value(u, v), (pair, params, values, consts, u, v)


@given(st.one_of(index_pairs().map(lambda p: (*p, True)), scalar_pairs()), st.data())
def test_formula_equality_holds_the_laws_and_is_sound(pair, data):
    program = Program()
    a, b = program.read(pair[0]), program.read(pair[1])
    claimed = program.equal(a, b)
    if pair[2]:
        assert claimed is True, (pair, program.canonical(a), program.canonical(b))
    if claimed is True:
        assert_sound(a, b, data, pair)


# --------------------------------------------------------------------------------- the totality traps

@given(index_pairs(2), st.data())
def test_the_totality_traps_are_sound(pair, data):
    """x / c * c = x only where x is 0 (c may be 0); the number power 2.0^(s + x) is 2.0^s * 2.0^x at every point,
    s = y - 1 too: 2^(-1) is the fraction 1/2 (the numbers convention), so 2^(y - 1 + x) is 2^(y - 1) * 2^x at y = 0, x = 1 too."""
    program = Program()
    s = pair[0]
    trap = program.read(f'({s}) / @c * @c')
    plain = program.read(s)
    if program.equal(trap, plain):
        assert program.canonical(plain) == '0', s
    for t in (s, '$y - 1'):
        split = program.read(f'2.0 ^ (({t}) + $x)')
        product = program.read(f'2.0 ^ ({t}) * 2.0 ^ $x')
        assert_sound(split, product, data, t)


# ------------------------------------------------------------------------------------------- reads

@given(index_pairs(3))
def test_reads_come_from_canonical_forms(pair):
    program = Program()
    f = program.read(f'({pair[0]}) - ({pair[1]}) + 2')
    assert math.reads(program.ctx, f, program.scope) == []
    assert math.reading(program.ctx, f, 'x', 'y', program.scope) == 'closed'


def test_reads_of_a_product_of_brackets_do_not_expand_its_polynomial():
    program = Program()
    program.ctx = math.Context(math.Domain("N >= 65536"), budget=math.Budget(value_size=128))
    n = program.ctx.param("N")
    program.scope = {"x": [n], "y": [n]}
    brackets = [f"[($x & {1 << bit}) != ($y & {1 << bit})]" for bit in range(16)]
    product = " * ".join(brackets)
    row_comparisons = " * ".join(f"[($x & {1 << bit}) != 0]" for bit in range(16))
    for source, reading in (
        (product, "mixed"),
        (f"(-1) ^ $y * (-1) ^ $y * ({row_comparisons})", "row_only"),
        (f"(-1) ^ ($x + $y) * (1 / 2) * ({product})", "mixed"),
        (f"(1 + (-1) ^ ($x + $y)) / 2 * ({product})", "mixed"),
        (f"(1 / 2) * ({row_comparisons}) + (1 / 2) * (-1) ^ $y * ({row_comparisons})", "mixed"),
        (f"(1 / 2) * ({product}) - (1 / 2) * ({product})", "closed"),
        (f"$x * ({product}) * [($y & 1) == ($x & 1)]", "closed"),
        (f"({product}) * {brackets[0]}", "mixed"),
        (f"({product}) * [($y & 1) == ($x & 1)]", "closed"),
        (f"({product}) * [0 == 1]", "closed"),
    ):
        assert math.reading(program.ctx, program.read(source), "x", "y", program.scope) == reading


def test_equality_of_comparison_products_does_not_expand_their_polynomials():
    program = Program()
    program.ctx = math.Context(math.Domain("N >= 65536"), budget=math.Budget(value_size=128))
    n = program.ctx.param("N")
    program.scope = {"x": [n], "y": [n]}
    parts = [f"[($x & {1 << bit}) != ($y & {1 << bit})]" for bit in range(16)]
    product = " * ".join(parts)
    reorder = " * ".join(reversed(parts))
    shifted = product.replace("$x &", "($x + 1) &")
    assert program.equal(program.read(product), program.read(reorder)) is True
    assert program.equal(program.read(product), program.read(shifted)) is False
    assert program.equal(program.read(f"(1 / 2) * 4 * ({product})"), program.read(f"2 * ({reorder})")) is True
    assert program.equal(program.read(f"(1 / 2) * ({product})"), program.read(f"2 * ({reorder})")) is False


# ----------------------------------------------------------------------------------- interval soundness

@given(index_pairs(3), st.data())
def test_every_value_lies_in_its_interval(pair, data):
    program = Program()
    f = program.read(pair[0])
    r = math.interval(program.ctx, f, program.scope)
    if r is None:
        return
    lo, hi = r
    n_symbol = program.ctx.param('N')
    for _ in range(4):
        params, values = points(data.draw)
        low = program.ctx.evaluate(lo, {n_symbol: params['N']})
        high = program.ctx.evaluate(hi, {n_symbol: params['N']})
        assert low <= evaluate(f, params, values) <= high, (pair[0], params, values, str(lo), str(hi))


# A guard on the bound variable that one binder's extent decides and another does not: [$k < 1] is 1 on all of
# Range 1 and reads $k on Range 2.
_GUARDS = ('[$k < {t}]', '[$k == 0]', '[2 * $k < {t}]', '[{t} <= $k]')


@st.composite
def under_two_binders(draw):
    """One subformula f under two binders of different extents, as the two sums (sum $k : Range a. f) and
    (sum $k : Range b. f): f divides by, or takes the modulus of, a formula d that reads $k only through a guard, so
    d's value is a number under one binder and reads $k under the other; the dividend is an index formula of the
    laws. The division is div, mod, or the floor of a quotient, (x / d) div 1."""
    guard = draw(st.sampled_from(_GUARDS)).format(t=draw(st.integers(1, 2)))
    divisor = f'(({draw(st.integers(1, 3))} + {guard}) div 1)'
    dividend = draw(index_pairs(2))[0]
    body = draw(st.sampled_from([f'({dividend}) div {divisor}', f'({dividend}) mod {divisor}',
                                 f'(({dividend}) / {divisor}) div 1']))
    extents = draw(st.lists(st.sampled_from(['1', '2', '3', 'N']), min_size=2, max_size=2, unique=True))
    return tuple(f'(sum $k : Range {e}. {body})' for e in extents)


@given(under_two_binders(), st.data())
def test_a_subformula_under_two_binders_lies_in_its_interval_in_either_order(sums, data):
    """The two sums added in either order have one interval, and every value lies in it: an answer about f under one
    binder is never reused under the other (a divisor's value memoized by the formula alone was)."""
    program = Program()
    both = [program.read(f'{a} + {b}') for a, b in (sums, sums[::-1])]
    ranges = [math.interval(program.ctx, f, program.scope) for f in both]
    assert [None if r is None else tuple(map(str, r)) for r in ranges].count(
        None if ranges[0] is None else tuple(map(str, ranges[0]))) == 2, (sums, ranges)
    if ranges[0] is None:
        return
    lo, hi = ranges[0]
    n_symbol = program.ctx.param('N')
    for _ in range(3):
        params, values = points(data.draw)
        low = program.ctx.evaluate(lo, {n_symbol: params['N']})
        high = program.ctx.evaluate(hi, {n_symbol: params['N']})
        for f in both:
            assert low <= evaluate(f, params, values) <= high, (sums, params, values, str(lo), str(hi))


@given(under_two_binders(), st.integers(-2, 12), st.data())
def test_a_bracket_on_a_subformula_under_two_binders_is_decided_alike_in_either_order(sums, bound, data):
    """[the two sums < bound] has one canonical form in either order, and where formula equality says it is 0 or 1,
    that is its value at every point."""
    program = Program()
    both = [program.read(f'[{a} + {b} < {bound}]') for a, b in (sums, sums[::-1])]
    assert program.equal(both[0], both[1]) is True, (sums, bound, *map(program.canonical, both))
    for constant in ('0', '1'):
        if program.equal(both[0], program.read(constant)):
            for _ in range(3):
                params, values = points(data.draw)
                assert evaluate(both[0], params, values) == int(constant), (sums, bound, params, values)
