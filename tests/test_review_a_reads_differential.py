"""Compare compact comparison products with canonical forms and a pointwise oracle."""
import random
import re

import pytest

from simulated import marble
from marble_quantum._native import math
from formula_oracle import evaluate


@pytest.mark.parametrize('seed', [11, 12])
def test_compact_reads_and_equality_are_the_canonical_answers(seed):
    rng = random.Random(seed)
    ctx = math.Context(math.Domain('N >= 1'))
    F = math.Formulas()
    n = ctx.param('N')
    scope = {'x': [n], 'y': [n]}
    SIDES = ['$x', '$y', '$x + 1', '$y - 1', 'N - 1', '0', '1', '2', '3', '$x + $y', '($x & 1)', '($y & 1)', '($x & 2)',
             '($y & 2)', '$x - $y', '2 * $x', 'N - $y']
    OPS = ['<', '<=', '==', '!=', '>', '>=']
    WEIGHTS = ['2', '-1', '(1 / 2)', '3', '(-1) ^ $x', '(-1) ^ ($x + $y)', '(-1) ^ $y', '($x + 1)', '$y', '(N - $x)',
               '(1 - (-1) ^ $x)', '(-1) ^ $x * (-1) ^ $x', '(2 - 1 - 1)', '($x - $x + 1)']


    def bracket():
        a, b = rng.sample(SIDES, 2)
        op = rng.choice(OPS)
        if rng.random() < 0.15:
            c, d = rng.sample(SIDES, 2)
            return f'[{a} {op} {b} and {c} {rng.choice(OPS)} {d}]'
        return f'[{a} {op} {b}]'


    def leaf(pool):
        r = rng.random()
        if r < 0.6:
            return rng.choice(pool) if pool and rng.random() < 0.4 else bracket()
        if r < 0.7:
            return f'(1 - {rng.choice(pool) if pool else bracket()})'
        return rng.choice(WEIGHTS)


    def product(pool, size):
        parts = [leaf(pool) for _ in range(size)]
        if size >= 3 and rng.random() < 0.3:  # a nested product
            k = rng.randrange(2, size)
            parts = parts[:k] + [f'({" * ".join(parts[k:])})']
        if not any(p.startswith('[') for p in parts):
            parts.append(bracket())
        rng.shuffle(parts)
        return ' * '.join(parts)


    def formula():
        pool = [bracket() for _ in range(3)]
        if rng.random() < 0.5:
            return product(pool, rng.randrange(1, 6))
        # a sum of products over the same brackets, the weights changed: read_comparison_form's sum path
        base = [rng.choice(pool) for _ in range(rng.randrange(1, 4))]
        terms = []
        for _ in range(rng.randrange(2, 4)):
            extra = [rng.choice(WEIGHTS)] if rng.random() < 0.8 else []
            if rng.random() < 0.2:
                extra.append(f'(1 - {base[0]})')
            terms.append(' * '.join(base + extra))
        op = rng.choice([' + ', ' - '])
        return f'({terms[0]}){op}({")" + op + "(".join(terms[1:])})' if len(terms) > 2 and op == ' + ' else \
            f'({terms[0]}){op}({terms[1]})'


    def mutate(text):
        r = rng.random()
        if r < 0.3:
            return text  # identical text, re-parsed
        if r < 0.5:
            parts = text.split(' * ')
            rng.shuffle(parts)
            return ' * '.join(parts)
        if r < 0.7:
            return f'{text} * {rng.choice(["1", "(2 / 2)", "(-1) ^ $x * (-1) ^ $x", "(1 - 0)"])}'
        if r < 0.85:
            return f'2 * ({text}) - ({text})'
        return formula()


    def canonical_reads(f):
        try:
            c = str(math.canonical(ctx, f, scope))
        except Exception:  # a refusal of the expansion path
            return None, None
        xs = bool(re.search(r'\$x\b', c))
        ys = bool(re.search(r'\$y\b', c))
        return c, ('mixed' if xs and ys else 'row_only' if xs else 'column_only' if ys else 'closed')


    POINTS = [(N, x, y) for N in (4, 5) for x in range(N) for y in range(N)]


    def values(f):
        out = {}
        for N, x, y in POINTS:
            try:
                out[(N, x, y)] = complex(evaluate(f, {'N': N}, {'x': x, 'y': y}))
            except Exception:
                out[(N, x, y)] = None
        return out


    problems = []
    checked = 0
    for _ in range(600):
        text = formula()
        try:
            f = math.parse_formula(F, text)
        except Exception:
            continue
        if not isinstance(f, math.Formula):
            continue
        canon, expected = canonical_reads(f)
        if canon is None:
            continue
        got = math.reading(ctx, f, 'x', 'y', scope)
        checked += 1
        if got != expected:
            problems.append(('READ MISMATCH', repr(text), 'compact', got, 'canonical', expected, canon))
        vals = values(f)
        for var in ('x', 'y'):
            reads_var = got == 'mixed' or (got == 'row_only' and var == 'x') or (got == 'column_only' and var == 'y')
            if not reads_var:
                for (N, x, y), v in vals.items():
                    for w in range(N):
                        q = (N, w, y) if var == 'x' else (N, x, w)
                        if vals.get(q) is not None and v is not None and abs(vals[q] - v) > 1e-9:
                            problems.append(('UNSOUND READ', repr(text), got, 'differs at', (N, x, y), q, v, vals[q]))
                            break
                    else:
                        continue
                    break
        other_text = mutate(text)
        try:
            g = math.parse_formula(F, other_text)
        except Exception:
            continue
        if not isinstance(g, math.Formula):
            continue
        canon_g, _ = canonical_reads(g)
        if canon_g is None:
            continue
        eq = math.formula_equal(ctx, f, g, scope)
        if eq != (canon == canon_g):
            problems.append(('EQUAL MISMATCH', repr(text), '|', repr(other_text), 'equal', eq, 'canonical', canon, '|', canon_g))
        if eq:
            vg = values(g)
            bad = [p for p in POINTS if vals[p] is not None and vg[p] is not None and abs(vals[p] - vg[p]) > 1e-9]
            if bad:
                problems.append(('UNSOUND EQUAL', repr(text), '|', repr(other_text), bad[:3]))
    assert checked > 300 and not problems, (checked, problems[:5])


@pytest.mark.parametrize('left,right', [
    ('(2 + [$x < 3]) * (5 - 2 * [$x < 3])', '10 - [$x < 3]'),
    ('(2 + [$x < 3]) * (4 - 2 * [$x < 3])', '8 - 2 * [$x < 3]'),
    ('(2 + 2 * [$x < 3]) * (4 - 2 * [$x < 3])', '8'),
    ('(2 - 2 * [$x < 3]) * (3 * [$x < 3])', '0'),
    ('(2 + [$x < 3]) * (3 + [$y < 3])', '(3 + [$y < 3]) * (2 + [$x < 3])'),
    ('(2 + [$x < 3]) * (3 + [$y < 3])', '(2 + [$y < 3]) * (3 + [$x < 3])'),
])
def test_weighted_comparisons_give_the_canonical_reads_and_equality(left, right):
    context = math.Context(math.Domain('N >= 5'))
    formulas = math.Formulas()
    scope = {name: [context.param('N')] for name in ('x', 'y')}
    a, b = (math.parse_formula(formulas, expression) for expression in (left, right))
    canonical_a, canonical_b = (str(math.canonical(context, expr, scope)) for expr in (a, b))
    axes = {name for name in ('x', 'y') if re.search(r'\$' + name + r'\b', canonical_a)}
    expected = {frozenset(): 'closed', frozenset({'x'}): 'row_only',
                frozenset({'y'}): 'column_only', frozenset({'x', 'y'}): 'mixed'}
    assert math.reading(context, a, 'x', 'y', scope) == expected[frozenset(axes)]
    assert math.formula_equal(context, a, b, scope) == (canonical_a == canonical_b)
