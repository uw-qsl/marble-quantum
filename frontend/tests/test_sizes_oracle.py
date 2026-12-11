"""Check size printing against the old SymPy front end and domain minima against exact SymPy evaluation."""
import glob
import random
from pathlib import Path

import pytest
import sympy

import marble_quantum as marble
from marble_quantum.types import rtypes as R
from marble_quantum.types import sizes as new
from sympy_oracle import sizes as old

ROOT = Path(__file__).resolve().parent.parent.parent
PROGRAMS = sorted(glob.glob(str(ROOT / 'tests' / 'programs' / '**' / '*.mb'), recursive=True) +
                  glob.glob(str(ROOT / 'eval' / 'programs' / '*.mb')))


def _ranges(t):
    t = R.base(t)
    return [t] if isinstance(t, R.Range) else [r for c in t.components for r in _ranges(c)]


def test_the_corpus_prints_every_size_as_sympy_did():
    """Every Range of every program of the corpus that checks prints as it did when sympy made the sizes."""
    seen = 0
    for path in PROGRAMS:
        try:
            prog = marble.check_file(path)
        except marble.MarbleError:
            continue
        for t in _ranges(prog.result_type.out) + _ranges(prog.result_type.inp):
            if t.written is None:
                continue
            seen += 1
            expected = old.size_text(old.to_size(t.written, lambda name: 'param').written)
            assert new.size_text(R.printed_size(t)) == expected, (path, expected)
    assert seen > 1000


CASES_PER_SEED = 150
N = sympy.Symbol('n')


def _sizes(rng):
    """Expressions with a ray of valid sizes, and a bound that reaches that ray.

    Nonnegative shifts and positive coefficients make the linear and quadratic sizes increasing.
    A positive slope and a base of at least two make the powers increasing once their exponents
    are nonnegative. At offset + bit_length(subtract), the exponent is at least bit_length(subtract).
    """
    for _ in range(CASES_PER_SEED // 5):
        subtract = rng.randint(1, 9)
        scale = rng.randint(1, 4)
        left, right = rng.randint(0, 4), rng.randint(0, 4)
        offset = rng.randint(1, 4)
        base = rng.choice([2, 3, 4])
        slope = rng.randint(2, 3)
        yield f'n + {scale}', 0
        yield f'{scale} * n - {subtract}', subtract + 1
        yield f'(n + {left}) * (n + {right}) - {subtract}', subtract + 1
        yield f'{base}^(n - {offset}) - {subtract}', offset + subtract.bit_length()
        yield f'{base}^({slope} * n - {offset}) - {subtract}', offset + subtract.bit_length()


def _compare_minimum(expr, upper):
    """Find the first valid natural by exact substitution, without a symbolic inequality solver."""
    written = sympy.sympify(expr, locals={'n': N}, evaluate=False)
    exponents = [part.exp for part in sympy.preorder_traversal(written) if isinstance(part, sympy.Pow)]
    accepted = [n for n in range(upper + 1)
                if all(e.subs(N, n) >= 0 for e in exponents) and written.subs(N, n) >= 1]
    assert accepted and accepted == list(range(accepted[0], upper + 1)), (expr, accepted, upper)
    got = marble.check_source(f'param n\n[| 1 | i, j : Range ({expr}) |]\n').domain()
    assert got.minima == {'n': accepted[0]} and not got.irregular, (expr, accepted[0], got.describe())


@pytest.mark.parametrize('seed', range(4))
def test_random_sizes_have_the_domain_sympy_found(seed):
    compared = 0
    for expr, upper in _sizes(random.Random(seed)):
        _compare_minimum(expr, upper)
        compared += 1
    assert compared == CASES_PER_SEED


# Each upper point is on the increasing part of the size and has a positive size.
# n * n - 3 * n increases from n = 3. Before that, n = 0 has size 1 - 3 and the other exponents are negative.
@pytest.mark.parametrize(('expr', 'upper'), [
    ('2^(n - 3) - 5', 6),
    ('2^(n - 1) - 1', 2),
    ('2^(n - 1) - 3', 3),
    ('2^(2 * n - 1) - 7', 3),
    ('4^(n - 2) - 3', 4),
    ('2^(n * n - 3 * n) - 3', 5),
    ('3^(n - 2) - 1', 4),
    ('2^(n - 4) - 100', 11),
])
def test_a_power_with_an_offset_exponent_has_the_minimum_sympy_found(expr, upper):
    _compare_minimum(expr, upper)
