"""Sizes against brute force (hypothesis): the domain a program has is right at every natural number checked, and two
types are the same type only where their sizes are the same numbers. Generators are random, with small budgets (each example is ten sizes)."""
import ast
import random
from fractions import Fraction

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import marble_quantum as marble

BOUND = 30
SETTINGS = settings(max_examples=40, deadline=None, suppress_health_check=list(HealthCheck), database=None)


def poly(rng, depth):
    if depth == 0 or rng.random() < 0.35:
        return rng.choice(['n', 'n', str(rng.randint(0, 12))])
    r = rng.random()
    a, b = poly(rng, depth - 1), poly(rng, depth - 1)
    return f'({a} + {b})' if r < 0.35 else f'({a} - {b})' if r < 0.7 else f'({a} * {b})' if r < 0.9 else f'({a})^{rng.randint(2, 3)}'


def size(rng, depth):
    if depth == 0 or rng.random() < 0.25:
        return rng.choice(['n', 'n', str(rng.randint(1, 40))])
    r = rng.random()
    a, b = size(rng, depth - 1), size(rng, depth - 1)
    if r < 0.25:
        return f'({a} + {b})'
    if r < 0.5:
        return f'({a} - {b})'
    if r < 0.65:
        return f'({a} * {b})'
    if r < 0.85:
        return f'({rng.choice(["2", "3", "4", "6"])}^({poly(rng, 2)}))'
    if r < 0.92:
        return f'(n^({poly(rng, 1)}))'
    return f'({a})^{rng.randint(2, 3)}'


def evaluate(node, x, ok):
    """The exact value of a size at n = x; ok[0] turns False where a power has a negative exponent (a size needs none)."""
    if isinstance(node, ast.Expression):
        return evaluate(node.body, x, ok)
    if isinstance(node, ast.Constant):
        return Fraction(node.value)
    if isinstance(node, ast.Name):
        return Fraction(x)
    if isinstance(node, ast.UnaryOp):
        return -evaluate(node.operand, x, ok)
    a, b = evaluate(node.left, x, ok), evaluate(node.right, x, ok)
    if isinstance(node.op, ast.Add):
        return a + b
    if isinstance(node.op, ast.Sub):
        return a - b
    if isinstance(node.op, ast.Mult):
        return a * b
    if b < 0:
        ok[0] = False
        return Fraction(0)
    if abs(b) > 4000:
        raise OverflowError
    return Fraction(1) if a == 0 and b == 0 else a ** int(b)


def value(expr, x):
    ok = [True]
    v = evaluate(ast.parse(expr.replace('^', '**'), mode='eval'), x, ok)
    return v, ok[0]


def holds(expr, x):
    v, ok = value(expr, x)
    return ok and v >= 1


@SETTINGS
@given(st.integers(0, 2 ** 32))
def test_the_domain_of_a_size_is_right_at_every_natural_number_checked(seed):
    rng = random.Random(seed)
    for _ in range(10):
        expr = size(rng, rng.randint(1, 4))
        truth = []
        for x in range(BOUND + 1):
            try:
                truth.append(holds(expr, x))
            except OverflowError:
                truth.append(None)
        try:
            domain = marble.check_source(f'param n\n[| 1 | i, j : Range ({expr}) |]\n').domain()
        except marble.MarbleError as e:
            # an empty domain or a negative exponent of a number: the size has no value that is a size at any n
            assert not any(t is True for t in truth), (expr, str(e)[:150])
            continue
        k = domain.minima.get('n', 0)
        assert not any(truth[x] is True for x in range(min(k, BOUND + 1))), ('minimum too high', expr, domain.describe())
        if not domain.irregular:
            assert not any(truth[x] is False for x in range(k, BOUND + 1)), ('regular but wrong', expr, domain.describe())


def rewrite(rng, a):
    r = rng.random()
    if r < 0.15:
        return f'({a}) + (n - n)'
    if r < 0.3:
        k = rng.randint(1, 5)
        return f'2^(n - {k}) * {2 ** k} - 2^n + ({a})'
    if r < 0.45:
        k = rng.randint(1, 4)
        return f'({a}) * n^({k}) - n^({k}) * ({a}) + ({a})'
    if r < 0.6:
        return f'4^(n) - 2^(2 * n) + ({a})'
    if r < 0.7:
        k = rng.randint(1, 4)
        return f'n * n^(n - {k}) - n^(n - {k} + 1) + ({a})'
    if r < 0.8:
        k = rng.randint(1, 3)
        return f'({a}) + 3^(n - {k}) * {3 ** k} - 3^n + 1 - 1'
    if r < 0.9:
        return size(rng, 3)
    k = rng.randint(0, 3)
    return f'({a}) + {k} - {k}'


@SETTINGS
@given(st.integers(0, 2 ** 32))
def test_two_types_are_the_same_only_where_their_sizes_are_the_same_numbers(seed):
    rng = random.Random(seed)
    for _ in range(10):
        a = size(rng, rng.randint(1, 3))
        b = rewrite(rng, a)
        bound = rng.choice([None, 1, 3, 5])
        extra = f' * Range (n - {bound})' if bound is not None else ''
        source = f'param n\n[| 1 | i, j : Range ({a}){extra} |] + [| 1 | i, j : Range ({b}){extra} |]\n'
        try:
            marble.check_source(source)
        except marble.MarbleError:
            continue
        for x in range(BOUND + 1):
            try:
                va, oka = value(a, x)
                vb, okb = value(b, x)
            except OverflowError:
                continue
            if oka and okb and va >= 1 and vb >= 1 and (bound is None or x - bound >= 1):
                assert va == vb, ('accepted as one type', a, b, bound, x, va, vb)
