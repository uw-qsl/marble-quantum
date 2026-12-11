"""Generated diagonals on several axes, with several parts that invert and reads of an axis outside them: each side alone,
as exploration takes it, and each circuit the frontier holds, against a matrix computed here from the program's meaning,
by no code of the compiler's. A conjugation that read a row outside its part (Images.cpp) is the failure these programs catch: the
corpus had no second read of an inverted axis to show it. Deterministic: a failure names its seed and its source."""
import cmath
import itertools
import json
import random

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir, core_mlir_read
from simulated import stored_dense

HEAD = 'param n >= 1\ntype D = Range 3\ntype W = Qubits n * D\ntable c : D -> Index = (1, -1, 0)\n'
TABLE = (1, -1, 0)
SIDES = ('side cut', 'bitwise brackets', 'scale extraction', 'diagonal factors', 'scale split', 'Kronecker split',
         'image extraction', 'index-map extraction', 'exponential split')
PROGRAMS_PER_SEED = 40


def parts(x, at):
    """(text, value at (row, column, n)): those that invert at an axis, bare ones, and those with fibres."""
    one, two = f'{x}.1', f'{x}.2'
    return [
        (f'({one} + 1) mod 2^n', lambda v: (v[at][0] + 1) % 2 ** v[2]),
        (f'({one} - c[{two}]) mod 2^n', lambda v: (v[at][0] - TABLE[v[at][1]]) % 2 ** v[2]),
        (f'({one} + {two}) mod 2^n', lambda v: (v[at][0] + v[at][1]) % 2 ** v[2]),
        (f'({one} + 1) mod 2^(n + 1)', lambda v: (v[at][0] + 1) % 2 ** (v[2] + 1)),
        (f'({two} + 1) mod 3', lambda v: (v[at][1] + 1) % 3),
        (f'({two} + {one}) mod 3', lambda v: (v[at][1] + v[at][0]) % 3),
        (f'({two} + bit({one}, 0)) mod 3', lambda v: (v[at][1] + (v[at][0] & 1)) % 3),
        (f'{one} - {two}', lambda v: v[at][0] - v[at][1]),
        (f'{one} xor 1', lambda v: v[at][0] ^ 1),
        (f'{one} xor {two}', lambda v: v[at][0] ^ v[at][1]),
        (f'{one} + {two} - {two}', lambda v: v[at][0]),
        (f'({one} + {two} - {two} + 1) mod 2^n', lambda v: (v[at][0] + 1) % 2 ** v[2]),
        (one, lambda v: v[at][0]),
        (two, lambda v: v[at][1]),
        (f'2 * {one} + 1', lambda v: 2 * v[at][0] + 1),
        (f'3 - {one}', lambda v: 3 - v[at][0]),
        (f'c[{two}]', lambda v: TABLE[v[at][1]]),
        (f'bit({one}, 0)', lambda v: v[at][0] & 1),
        (f'{one} * {one}', lambda v: v[at][0] * v[at][0]),
    ]


COMPARISONS = [('<', lambda x, y: x < y), ('<=', lambda x, y: x <= y), ('>', lambda x, y: x > y),
               ('>=', lambda x, y: x >= y), ('==', lambda x, y: x == y), ('!=', lambda x, y: x != y)]


def comparison(rng):
    """A comparison of a part with a bound or with another part."""
    x, at = ('a', 0) if rng.random() < 0.8 else ('b', 1)
    left, f = rng.choice(parts(x, at))
    op, compare = rng.choice(COMPARISONS)
    if rng.random() < 0.55:
        right, g = rng.choice([('0', lambda v: 0), ('1', lambda v: 1), ('2^(n - 1)', lambda v: 2 ** (v[2] - 1))])
    else:
        right, g = rng.choice(parts(x, at))
    return f'{left} {op} {right}', lambda v: bool(compare(f(v), g(v)))


def weight(rng):
    """A factor of the diagonal: a test, a value, a sign, a phase, or a sum or a difference of tests."""
    kind = rng.random()
    if kind < 0.35:
        text, f = comparison(rng)
        return f'[{text}]', lambda v: complex(f(v))
    if kind < 0.65:
        text, f = rng.choice(parts('a', 0))
        return {0: (f'({text})', lambda v: complex(f(v))),
                1: (f'(-1)^({text})', lambda v: complex((-1) ** f(v))),
                2: (f'phase({text}, 2^n)', lambda v: cmath.exp(2j * cmath.pi * f(v) / 2 ** v[2]))}[rng.randrange(3)]
    (s, f), (t, g) = comparison(rng), comparison(rng)
    if kind < 0.85:
        return f'(1 - [{s}] * [{t}])', lambda v: complex(1 - (f(v) and g(v)))
    return f'([{s}] + 2 * [{t}])', lambda v: complex(f(v)) + 2 * complex(g(v))


def program(rng):
    """The body and its entry at (row, column, n): a diagonal, or a shift of a.1, or a diagonal of a.2 alone."""
    factors = [weight(rng) for _ in range(rng.choice((1, 2, 2, 3)))]
    text = ' * '.join(f[0] for f in factors)
    value = lambda v: complex(np.prod([f[1](v) for f in factors]))
    kind = rng.random()
    if kind < 0.7:
        return f'[a == b] * {text}', lambda v: (v[0] == v[1]) * value(v)
    if kind < 0.85:
        return (f'[a.1 == (b.1 + 1) mod 2^n] * [a.2 == b.2] * {text}',
                lambda v: (v[0][0] == (v[1][0] + 1) % 2 ** v[2] and v[0][1] == v[1][1]) * value(v))
    return f'[a.2 == b.2] * {text}', lambda v: (v[0][1] == v[1][1]) * value(v)


def compare(got, want, what):
    assert got.shape == want.shape and np.allclose(got, want, rtol=1e-8, atol=1e-8), what


@pytest.mark.parametrize('seed', range(4))
def test_each_side_and_each_circuit_are_the_matrix(seed):
    rng = random.Random(seed)
    for _ in range(PROGRAMS_PER_SEED):
        body, entry = program(rng)
        source = f'{HEAD}[| {body} | a, b : W |]\n'
        prog = marble.check_source(source)
        text = core_mlir.program(prog)
        for n in (1, 2):
            at = lambda a, b, n=n: complex(entry((a, b, n)))
            extents = [2 ** n, 3]
            indices = list(itertools.product(range(2 ** n), range(3)))
            want = np.array([[at(a, b) for b in indices] for a in indices], dtype=complex)
            denoted = np.array(marble.evaluate_with_doubles(prog, {'n': n}, {}).matrix, dtype=complex)
            compare(denoted, want, ('denotation', source, n))
            for side in SIDES:
                for which in itertools.count():
                    written, count = compiler.apply_rule(text, side, occurrence=which)
                    if count == 0:
                        break
                    try:
                        got = marble.evaluate_with_doubles(core_mlir_read.read(written, 'p'), {'n': n}, {}).matrix
                    except MarbleError as err:  # a right side wider than the denotation holds: not compared
                        assert err.code == 'too-large', (side, which, source, n, err)
                        continue
                    compare(np.array(got, dtype=complex), want, (side, which, source, n))
            stored = stored_dense(at, extents)
            columns = list(range(stored.shape[1]))
            report, runs, _ = compiler.simulate_columns(text, {'n': [str(n)]}, {}, columns, frontier='⟨')
            parsed = json.loads(report)
            sigma = np.linalg.norm(want, 2)
            for circuit, run in zip(parsed['circuits'], runs):
                assert not circuit.get('refusal') and not run[3], (source, n, circuit, run[3])
                mark = circuit['headline']
                place = int(mark.split()[1]) if mark.startswith('frontier') else (1 if mark == 'least α·(T + R)' else 0)
                result = parsed['frontier'][place]
                alpha = float(result['alpha']['decimal'][circuit['target']])
                assert alpha >= sigma * (1 - 1e-7) - 1e-7, (source, n, result['realization'], alpha, sigma)
                got = np.zeros_like(stored)
                for col, nonzeros in zip(columns, run[2]):
                    for row, amplitude in nonzeros:
                        got[row, col] = alpha * amplitude
                compare(got, stored, (source, n, result['realization']))
