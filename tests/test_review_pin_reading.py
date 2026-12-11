"""Factors read at a pin: under a pin [x = r] of a
row or column axis, a factor naming x is read at x = r and written closed where it then reads no index. That is sound
wherever the pin stays a factor of the product: the product is 0 off the pin, and on it x = r.

The property, at every small size of every program of each family: every member of the frontier writes a circuit
that is alpha times the matrix the oracle (review_oracle.ev, exact Python) computes, alpha >= sigma1, lo <= sigma1,
and the front end's matrix is the oracle's (frontier_soundness.check_at against the oracle's matrix).

The families:
  generated  w·pin·factor, and with a second factor, two pins on one axis, a pin under `not`, inside a conditional's
             branch, a pin in one summand beside a factor in another (review_oracle.case('pin')). Pins: a shift mod
             the size, out of range (j + c, j - c, N), a constant, a reflection, a doubling, a half, the column's pin,
             a sum pinned ([i + j = c]), a pin whose right side reads its own variable ([i = i + j]). Factors: brackets
             that close to 0 or 1 at the pin, quotients that divide by 0 there (s / 0 = 0), sums binding a variable of
             the pinned axis's name (capture), powers with negative exponents, conditionals. On Range N, Range 2^n and
             unequal extents (N x N+1, N+1 x N, N x M, N x 2N), least sizes 1 to 3.
  by hand    the named attacks, one program each.
  tuples     the same on Range N * Range B: pins on components and on whole tuples, factors naming one component
             or the whole variable.
No soundness fault was found in any family (generated: 6,000 programs, 26,146 sizes compiled,
48,707 members compared; 800 more with written counts checked; by hand: 24 here, 54 in all; tuples: 1,500 programs).
The tuple family found the exploration blow-up (2 of its 1,500 programs past 2.5 GB),
whose property is in steps in test_review_pin_closing_work.py; the tuple test here cuts exploration at 8,000 nodes,
which keeps a sound result and bounds the work.
"""
import random

import numpy as np
import pytest

import review_oracle as O

SEEDS = range(8)        # 8 x 150 generated programs: the full run is 6,000 (seeds 101, 102 x 3,000)
PER_SEED = 150


@pytest.mark.parametrize('seed', SEEDS)
def test_a_factor_read_at_a_pin_keeps_the_matrix(seed):
    r = random.Random(1000 + seed)
    found, compiled = [], 0
    for _ in range(PER_SEED):
        e, rows, cols, minima, points = O.case('pin', r)
        f, c = O.entry_case_findings(e, rows, cols, minima, points)
        found += f
        compiled += c
    assert compiled > 0
    assert not found, found[:3]


N = O.P('N')
BY_HAND = [
    ('[i == j] * (sum j : Range 2. i + j)', lambda i, j, n: (i == j) * sum(i + jj for jj in range(2))),
    ('[i == j] * (sum i : Range 2. i + j)', lambda i, j, n: (i == j) * sum(ii + j for ii in range(2))),
    ('[i == (sum k : Range 2. j + k) mod N] * (sum k : Range 3. i * k)',
     lambda i, j, n: (i == sum(j + k for k in range(2)) % n) * sum(i * k for k in range(3))),
    ('[i == (j + 1) mod N] * (sum j : Range N. [j < i] * (j + 1))',
     lambda i, j, n: (i == (j + 1) % n) * sum((jj < i) * (jj + 1) for jj in range(n))),
    ('[i == j] * (1 / (i - j))', lambda i, j, n: 0),
    ('[i == j] * ((i - j) / (i - j))', lambda i, j, n: 0),
    ('[i == j] * (1 / (i - j)) + [i != j] * (1 / (i - j))', lambda i, j, n: 0 if i == j else 1 / (i - j)),
    ('[i == (j + 1) mod N] * (1 / (i - j - 1))',
     lambda i, j, n: (i == (j + 1) % n) * (0 if i - j - 1 == 0 else 1 / (i - j - 1))),
    ('[i == j] * (i - j)^0', lambda i, j, n: (i == j) * 1),
    ('[i == j + 1] * (1/2)^(j - i)', lambda i, j, n: (i == j + 1) * 2),
    ('[i == i + j] * (i + 1)', lambda i, j, n: (j == 0) * (i + 1)),
    ('[i == (i + j) mod N] * (j + 1) * [i == 0]', lambda i, j, n: (i == (i + j) % n) * (j + 1) * (i == 0)),
    ('[i == j + 2] * (i - j)', lambda i, j, n: (i == j + 2) * 2),
    ('[i == j - 1] * (i - j + 5)', lambda i, j, n: (i == j - 1) * 4),
    ('[i == N] * 7', lambda i, j, n: 0),
    ('[j == i + 3] * (j - i)', lambda i, j, n: (j == i + 3) * 3),
    ('[i == j] * [i == (j + 1) mod N] * 5', lambda i, j, n: 5 * (i == j and i == (j + 1) % n)),
    ('[i == (j + 1) mod N] * [j == (i + 1) mod N] * 3', lambda i, j, n: 3 * (i == (j + 1) % n and j == (i + 1) % n)),
    ('[i == 0] * [i == j] * (j + 2)', lambda i, j, n: (i == 0 and j == 0) * 2),
    ('[j == 0] * [i == j] * (i - j + 3)', lambda i, j, n: (i == 0 and j == 0) * 3),
    ('[not i == j] * (i - j)', lambda i, j, n: (i != j) * (i - j)),
    ('(if i == j then 2 * (i - j + 1) else 3 * (i - j))', lambda i, j, n: 2 if i == j else 3 * (i - j)),
    ('(if i < j then [i == j] * 4 else (i - j))', lambda i, j, n: 0 if i < j else (i - j)),
    ('[i == j] * (i - j + 2) + (i - j) * [i < j]', lambda i, j, n: 2 * (i == j) + (i - j) * (i < j)),
]


@pytest.mark.parametrize('entry, value', BY_HAND, ids=[t for t, _ in BY_HAND])
def test_a_named_pin_attack_keeps_the_matrix(entry, value):
    def hand(point):
        n = point['N']
        return np.array([[complex(value(a, b, n)) for b in range(n)] for a in range(n)])
    # a quotient that divides by 0 at the pin is declined ("zero: `1 / (i - j)` ..."), a refusal and no fault
    found, compiled = O.soundness_findings(f'param N >= 1\n[| {entry} | i, j : Range N |]\n',
                                           [{'N': v} for v in range(1, 7)], hand)
    assert not found, found[:3]


# ---------------------------------------------------------------- tuple axes (gen_tuple.py)
i1, i2, j1, j2 = O.V('i.1'), O.V('i.2'), O.V('j.1'), O.V('j.2')
iw, jw = O.V('i'), O.V('j')


def ev_t(t, env):
    """the oracle on tuples: ('tup', a, b); a bracket of tuples compares componentwise."""
    if t[0] == 'tup':
        return tuple(ev_t(u, env) for u in t[1:])
    if t[0] == 'eq' and (t[1][0] == 'tup' or t[1] in (iw, jw) or t[2][0] == 'tup' or t[2] in (iw, jw)):
        return int(ev_t(t[1], env) == ev_t(t[2], env))
    if t[0] == 'var' and t[1] in ('i', 'j'):
        return (env[t[1] + '.1'], env[t[1] + '.2'])
    if t[0] in ('var', 'par', 'int', 'num', 'raw'):
        return O.ev(t, env)
    if t[0] == 'fn':
        return O.ev(('fn', t[1]) + tuple(('raw', '', (lambda v: (lambda e: v))(ev_t(u, env))) for u in t[2:]), env)
    if t[0] == 'if':
        return ev_t(t[2], env) if ev_t(t[1], env) else ev_t(t[3], env)
    if t[0] == 'not':
        return 1 - ev_t(t[1], env)
    a, b = ev_t(t[1], env), ev_t(t[2], env)
    return O.ev((t[0], ('raw', '', lambda e: a), ('raw', '', lambda e: b)), env)


def ttext(t):
    if t[0] == 'tup':
        return '(' + ', '.join(ttext(u) for u in t[1:]) + ')'
    if t[0] in ('var', 'par', 'int', 'num', 'raw'):
        return O.text(t, False)
    if t[0] in ('eq', 'lt', 'le', 'ne'):
        return f'[{ttext(t[1])} {dict(eq="==", lt="<", le="<=", ne="!=")[t[0]]} {ttext(t[2])}]'
    if t[0] == 'not':
        return f'[not {ttext(t[1])[1:-1]}]'
    if t[0] == 'if':
        return f'(if {ttext(t[1])[1:-1]} then {ttext(t[2])} else {ttext(t[3])})'
    if t[0] == 'fn':
        return f'{t[1]}({", ".join(ttext(u) for u in t[2:])})'
    return f'({ttext(t[1])} {t[0]} {ttext(t[2])})'


def tuple_case(r):
    B, least = r.choice([2, 3]), r.choice([1, 2, 3])
    c, c2 = r.randint(-2, 2), r.randint(0, 2)
    pins = [O.eq(i1, j1), O.eq(i1, O.md(O.add(j1, O.I(c)), N)), O.eq(i2, j2), O.eq(i2, O.I(c2 % B)), O.eq(iw, jw),
            O.eq(iw, ('tup', j1, O.I(0))), O.eq(i1, j2), O.eq(j1, O.md(O.add(i1, O.I(1)), N)),
            O.eq(iw, ('tup', O.md(O.add(j1, O.I(1)), N), j2)), O.eq(i2, O.md(O.add(j2, O.I(1)), O.I(B)))]
    factors = [('ne', i2, j2), ('lt', i1, j2), O.add(i1, i2), O.eq(iw, jw), ('ne', i1, O.md(O.add(j1, O.I(c)), N)),
               ('/', O.I(1), O.sub(i1, j1)), O.mul(O.eq(i2, j2), ('ne', i1, O.md(O.add(j1, O.I(1)), N))),
               O.eq(iw, ('tup', j1, O.I(0))), O.add(O.sub(i1, j1), O.I(3)), ('if', O.eq(i1, j1), O.I(2), O.add(i2, O.I(1))),
               ('not', O.eq(iw, jw)), ('lt', i1, O.I(c2)), ('/', O.add(i2, O.I(1)), O.add(j2, O.I(1))),
               ('fn', 'sqrt', O.add(i1, O.I(1)))]
    e = O.mul(O.weight(r), O.mul(r.choice(pins), r.choice(factors)))
    if r.random() < 0.4:
        e = O.mul(e, r.choice(factors + pins))
    if r.random() < 0.2:
        e = O.add(e, O.mul(O.weight(r), r.choice(factors)))
    return e, B, least


@pytest.mark.parametrize('seed', range(4))
def test_a_factor_read_at_a_pin_on_tuple_axes_keeps_the_matrix(seed):
    r = random.Random(2000 + seed)
    found, compiled = [], 0
    for _ in range(100):
        e, B, least = tuple_case(r)
        src = f'param N >= {least}\n[| {ttext(e)} | i, j : Range N * Range {B} |]\n'

        def hand(point, e=e, B=B):
            idx = [(a, b) for a in range(point['N']) for b in range(B)]
            return np.array([[complex(ev_t(e, {'N': point['N'], 'i.1': a, 'i.2': b, 'j.1': cc, 'j.2': d}))
                              for (cc, d) in idx] for (a, b) in idx])
        # an exploration cut at 8,000 nodes is still sound and keeps the blow-up of pin_closing_work bounded
        f, c = O.soundness_findings(src, [{'N': v} for v in range(least, 5)], hand,
                                    budget=O.budget(exploration_nodes=8000))
        found += f
        compiled += c
    assert compiled > 0
    assert not found, found[:3]
