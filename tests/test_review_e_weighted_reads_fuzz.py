"""The compact reader of weighted comparison products (Reads.cpp's FactoredComparisonProduct) against the
canonical form and a pointwise oracle, on the shapes of weighted partitions: a + b·[p] factors with non-boolean
weights, the same predicate written several times, sums of products over the same predicates, and closed weights.
An earlier fuzz draws only boolean brackets and (1 - bracket); this draws weighted partitions."""
import random
import re

import pytest

from simulated import marble  # noqa: F401  (loads the extension MARBLE_NATIVE names)
from marble_quantum._native import math
from formula_oracle import evaluate, evaluate_on_grid


@pytest.mark.parametrize('seed', [1, 2, 3, 4])
def test_weighted_partition_products_read_and_compare_as_the_canonical_form(seed):
    rng = random.Random(seed)
    ctx = math.Context(math.Domain('N >= 1'))
    F = math.Formulas()
    n = ctx.param('N')
    scope = {'x': [n], 'y': [n]}
    CUTS = ['0', '1', '2', '3', 'N - 1', 'N - 2', 'N']
    WEIGHTS = ['0', '1', '-1', '2', '3', '(1 / 2)', '(-2 / 3)', '5']
    CLOSED = ['2', '(-1)', '(1 / 3)', 'N', '(N + 1)']

    def comparison(var):
        cut = rng.choice(CUTS)
        return rng.choice([f'[${var} < {cut}]', f'[{cut} <= ${var}]', f'[${var} <= {cut}]', f'[{cut} < ${var}]'])

    def partition(var):
        a, b = rng.choice(WEIGHTS), rng.choice(WEIGHTS)
        cut = rng.choice(CUTS)
        r = rng.random()
        if r < 0.5:
            return f'({a} * [${var} < {cut}] + {b} * [{cut} <= ${var}])'
        if r < 0.8:
            return f'({a} + {b} * {comparison(var)})'
        return f'({a} - {b} * {comparison(var)})'

    def product():
        parts = [partition(rng.choice('xy')) for _ in range(rng.randrange(1, 5))]
        if rng.random() < 0.4:
            parts.append(rng.choice(CLOSED))
        if rng.random() < 0.3:
            parts.append(comparison(rng.choice('xy')))
        if rng.random() < 0.3:
            parts.append(rng.choice(parts))  # the same factor twice
        rng.shuffle(parts)
        return ' * '.join(parts)

    def formula():
        if rng.random() < 0.6:
            return product()
        base = [partition(rng.choice('xy')) for _ in range(rng.randrange(1, 3))]
        terms = [' * '.join(base + [rng.choice(WEIGHTS + CLOSED)]) for _ in range(rng.randrange(2, 4))]
        return ' + '.join(f'({t})' for t in terms)

    def canonical(f):
        try:
            return str(math.canonical(ctx, f, scope))
        except Exception:  # noqa: BLE001
            return None

    SIZES = (3, 4, 6)
    POINTS = [(N, x, y) for N in SIZES for x in range(N) for y in range(N)]

    def at_point(f, N, x, y):
        try:
            return complex(evaluate(f, {'N': N}, {'x': x, 'y': y}))
        except Exception:  # noqa: BLE001
            return None

    def values(f):
        """f's value at every point: one evaluation over each N's grid (the evaluator's vectorized reading, the same
        doubles as point by point), point by point only where the grid's evaluation fails."""
        out = {}
        for N in SIZES:
            try:
                grid = evaluate_on_grid(f, {'N': N}, 'x', 'y', N)
            except Exception:  # noqa: BLE001
                grid = None
            for x in range(N):
                for y in range(N):
                    out[(N, x, y)] = at_point(f, N, x, y) if grid is None else complex(grid[x, y])
        return out

    problems = []
    checked = 0
    for _ in range(400):
        text = formula()
        try:
            f = math.parse_formula(F, text)
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(f, math.Formula):
            continue
        canon = canonical(f)
        if canon is None:
            continue
        xs = bool(re.search(r'\$x\b', canon))
        ys = bool(re.search(r'\$y\b', canon))
        expected = 'mixed' if xs and ys else 'row_only' if xs else 'column_only' if ys else 'closed'
        got = math.reading(ctx, f, 'x', 'y', scope)
        checked += 1
        if got != expected:
            problems.append(('READ', text, got, expected, canon))
        # an equal formula written differently: factors permuted, a closed factor moved, the product doubled and halved
        parts = text.split(' * ')
        rng.shuffle(parts)
        variants = [' * '.join(parts), f'2 * ({text}) - ({text})', f'({text}) * (1 / 2) * 2']
        if rng.random() < 0.5:
            variants.append(formula())
        vf = values(f)
        for other in variants:
            try:
                g = math.parse_formula(F, other)
            except Exception:  # noqa: BLE001
                continue
            if not isinstance(g, math.Formula):
                continue
            canon_g = canonical(g)
            if canon_g is None:
                continue
            eq = math.formula_equal(ctx, f, g, scope)
            if eq != (canon == canon_g):
                problems.append(('EQUAL', text, other, eq, canon, canon_g))
            if eq:
                vg = values(g)
                bad = [p for p in POINTS if vf[p] is not None and vg[p] is not None and abs(vf[p] - vg[p]) > 1e-9]
                if bad:
                    problems.append(('UNSOUND EQUAL', text, other, bad[:3]))
    assert checked > 200 and not problems, (checked, problems[:5])
