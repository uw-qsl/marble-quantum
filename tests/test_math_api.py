"""The Python API of marble_math."""
import gc
from fractions import Fraction
from math import log2

import pytest

from marble_quantum._native import math


def test_tri_has_no_truth_value():
    for value in (math.Tri.unknown, math.Tri.true_, math.Tri.false_):
        with pytest.raises(TypeError):
            bool(value)
    with pytest.raises(TypeError):
        if math.Tri.unknown:
            pass


def test_answers_are_values():
    ctx = math.Context()
    n = ctx.param('N')
    assert math.nonneg(n * n - 3 * n + 2) == math.Tri.true_
    assert math.nonneg(n - ctx.param('M')) == math.Tri.unknown
    answer = math.sign(4 * n * n - 4 * n - 1)
    assert answer.kind == math.SignKind.mixed and answer.witness in ({'N': 0}, {'N': 1})
    small = math.Context(budget=math.Budget(value_size=100))  # one budget a compilation, the Context's
    refused = small.pow(small.param('N') + small.param('M') + 1, 400)
    assert isinstance(refused, math.Error) and refused.code == math.ErrorCode.budget_exceeded
    assert small.budget.value_size == 100 and small.work_spent > 0
    assert str(ctx.parse('2^(n - 1)')) == '2^(n - 1)'  # a prime's power is a Laurent power, on every domain
    rejected = ctx.parse('d^(L - 1)')                   # a parameter's needs its exponent >= 0 on the domain
    assert isinstance(rejected, math.Error) and rejected.code == math.ErrorCode.domain
    positive = math.Context(math.Domain('L >= 1'))  # one domain per Context
    assert positive.domain == math.Domain('L >= 1')
    assert positive.parse('d^(L - 1)') == positive.power(positive.param('d'), positive.param('L') - 1)


def test_a_refused_product_is_a_value():
    ctx = math.Context(budget=math.Budget(number_bits=1000))
    n = ctx.param('n')
    big = ctx.power(2, n + 600) * ctx.power(2, 600 - n)  # 2^1200: over the bits budget, a value
    assert isinstance(big, math.Error) and big.code == math.ErrorCode.budget_exceeded
    after = n + 1  # a refusal ends the compilation: every later operation returns it
    assert isinstance(after, math.Error) and after.message == big.message
    fresh = math.Context()
    assert str(fresh.param('n') + 1) == 'n + 1'


def test_misuse_raises():
    first, second = math.Context(), math.Context()
    with pytest.raises(ValueError):
        first.param('N') + second.param('N')
    with pytest.raises(ValueError):
        first.param('2x')
    with pytest.raises(ValueError):
        first.opaque('mod', [first.param('N')])
    with pytest.raises(ValueError):
        first.opaque('ceil', [first.param('N')])  # no operation (floor is one)
    with pytest.raises(ValueError):
        first.evaluate(first.param('N'), {})  # no value for N
    with pytest.raises(TypeError):  # a scope maps a variable's name, a str, to its extents
        math.sign(first.param('N'), {3: [4]})
    with pytest.raises(TypeError):
        math.sign(first.param('N'), [('i', [4])])


def test_a_poly_keeps_its_context_alive():
    ctx = math.Context()
    p = (ctx.param('N') + 1) * (ctx.param('N') + 1)
    del ctx
    gc.collect()
    assert str(p) == 'N^2 + 2 * N + 1'
    assert str(p.context.parse('N^2 + 2*N + 1')) == str(p)


def test_numbers_convert_exactly():
    big = 3 ** 200
    assert int(math.Integer(big)) == big and int(math.Integer(-big)) == -big
    assert math.Rational(Fraction(-big, 7)).as_fraction() == Fraction(-big, 7)
    ctx = math.Context()
    p = ctx.constant(Fraction(big, 2)) * ctx.param('N')
    assert p.terms()[0][0] == Fraction(big, 2)
    assert ctx.evaluate(p, {ctx.param('N'): big}) == Fraction(big * big, 2)
    assert math.denotation.mod(-7, 3) == 2 and math.denotation.div(-7, 2) == -4 and math.denotation.pow(-1, -3) == -1


def test_a_lookup_exception_propagates():
    ctx = math.Context()
    p = ctx.parse('lookup[t]($i)')

    def table(name, index):
        raise KeyError(index)

    with pytest.raises(KeyError):
        ctx.evaluate(p, {ctx.var('i'): 2}, table)
    assert ctx.evaluate(p, {ctx.var('i'): 2}, lambda name, index: index[0] * 10) == 20


@pytest.mark.parametrize(("text", "names"), [
    ("0", set()),
    ("17/3", set()),
    ("2 * n^4 + n * m - m", {"m", "n"}),
    ("n - n + $i", set()),
    ("2^(n - 1)", {"n"}),
    ("d^(n + m)", {"d", "m", "n"}),
    ("div(pow(d, n - 1), m)", {"d", "m", "n"}),
    ("lookup[t](div(n, m), $i + k)", {"k", "m", "n"}),
])
def test_polynomial_parameter_names(text, names):
    ctx = math.Context()
    poly = ctx.parse(text)
    assert not isinstance(poly, math.Error), poly
    same = ctx.parse(text)
    assert same.id == poly.id
    before = ctx.work_spent
    assert poly.parameter_names() == frozenset(names)
    assert same.parameter_names() == frozenset(names)
    assert ctx.work_spent == before


def test_polynomial_parameter_names_visit_shared_arguments():
    ctx = math.Context()
    poly = ctx.param("n")
    for _ in range(70):
        poly = ctx.opaque("div", [poly, poly + ctx.param("m")])
        assert not isinstance(poly, math.Error), poly
    before = ctx.work_spent
    assert poly.parameter_names() == frozenset({"m", "n"})
    assert ctx.work_spent == before


@pytest.mark.parametrize("width", [8, 16, 32, 64])
def test_sparse_quadratic_forms_spend_the_decision_allowance(width):
    # A sum of squares on a path needs the semidefinite proof and has a known exact sign.
    source = ' + '.join(f'(v{i} - v{i + 1})^2' for i in range(width))
    for steps, expected in [(0, math.Tri.unknown), (math.Budget().decision_steps, math.Tri.true_)]:
        context = math.Context(math.Domain(''), math.Budget(decision_steps=steps))
        form = context.parse(source)
        assert math.nonneg(form) == expected


@pytest.mark.parametrize("shifted", [False, True])
def test_sparse_quadratic_paths_have_linear_preparation(shifted):
    sizes = (32, 64, 128, 256, 512, 1024)
    steps = []
    for size in sizes:
        minima = ", ".join(f"v{k} >= {k % 3 + 1}" for k in range(size + 1)) if shifted else ""
        context = math.Context(math.Domain(minima))
        expression = context.parse(" + ".join(f"(v{k} - v{k + 1})^2" for k in range(size)))
        before = context.work_spent
        assert math.nonneg(expression) == math.Tri.true_
        steps.append(context.work_spent - before)
    slope = log2(steps[-1] / steps[-3]) / log2(sizes[-1] / sizes[-3])
    assert slope < 1.4, steps
