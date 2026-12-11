"""A conditional with no branch 0 read as the sum of its branches: `if c then a else b` is
(if c then a else 0) + (if c then 0 else b) to the summands view, reads_as_sum and the termination order's sum view.
That is an identity at every point for any condition, so what can break is a reader that takes the two new summands
for subformulas, or a sort the new zero does not have.

The property, at every small size of every program: every member's circuit is alpha times the oracle's matrix,
alpha >= sigma1, lo <= sigma1, the front end's matrix is the oracle's (frontier_soundness.check_at).

The families:
  generated   review_oracle.case('cond'): conditions decided, undecided, true or false at some sizes only
              ([N < 3], [N <= c]), reading a wrap-around shift, a sum, `and`, `or`, `not`; branches constants,
              rational, complex and irrational (im, sqrt(2), phase(1, 3)), index values, brackets, and conditionals
              nested with overlapping conditions; wrapped in conj, a square, mod and div (index conditionals), a
              quotient, an inverse, a pin, a sum with a bound variable in the condition, a negation, a pin's right side
              and an index under mod.
  enumerated  13 conditions x 10 branch values x 10 branch values x 9 wrappers (gen_cond_deep.py), strided.
  mixed       review_oracle.case('mix'): a pin times a conditional, beside a factor; a pin times a conditional of
              factors.
  by hand     the named cases.
No soundness fault was found (cond 6,000 programs, 27,434 sizes; mix 6,000, 24,909 sizes; enumerated
10,530; 30 by hand). Two classes of fault outside this property showed up in these families and have their own tests in
test_review_preexisting.py (the exact angle that is 0 and is not proved 0; [i = (if ...) mod N] refused by the
compiler's verifier)."""
import itertools
import random

import numpy as np
import pytest

import review_oracle as O


@pytest.mark.parametrize('family', ['cond', 'mix'])
@pytest.mark.parametrize('seed', range(6))
def test_a_conditional_read_as_the_sum_of_its_branches_keeps_the_matrix(family, seed):
    r = random.Random(3000 + seed + (100 if family == 'mix' else 0))
    found, compiled = [], 0
    for _ in range(150):
        e, rows, cols, minima, points = O.case(family, r)
        f, c = O.entry_case_findings(e, rows, cols, minima, points)
        found += f
        compiled += c
    assert compiled > 0
    assert not found, found[:3]


N, i, j, k = O.P('N'), O.V('i'), O.V('j'), O.V('k')
CONDS = [('lt', i, j), O.eq(i, j), O.eq(i, O.md(O.add(j, O.I(1)), N)), ('lt', j, O.I(2)), ('lt', i, N),
         ('lt', N, O.I(3)), ('and', ('lt', i, j), ('lt', j, O.I(2))),
         ('or', O.eq(i, j), O.eq(i, O.md(O.add(j, O.I(1)), N))), ('not', O.eq(i, j)), O.eq(O.add(i, j), O.sub(N, O.I(1))),
         O.eq(i, O.add(j, O.I(1))), ('le', N, O.I(1)), O.eq(O.md(O.add(j, O.I(1)), N), j)]
VALUES = [O.I(2), O.num('1/2'), O.IM, ('fn', 'sqrt', O.I(2)), ('fn', 'phase', O.I(1), O.I(3)), O.I(-1),
          O.add(j, O.I(1)), O.mul(O.I(3), ('lt', i, j)), ('if', ('lt', i, j), O.I(1), O.I(3)),
          ('if', O.eq(i, j), O.num('1/3'), O.IM)]


def wrap(w, base):
    if w == 'conj':
        return ('fn', 'conj', base)
    if w == 'square':
        return ('^', base, O.I(2))
    if w == 'quot':
        return ('/', base, O.add(i, O.I(1)))
    if w == 'inv':
        return ('/', O.I(1), base)
    if w == 'pinned':
        return O.mul(base, O.eq(i, O.md(O.add(j, O.I(1)), N)))
    if w == 'neg':
        return ('neg', base)
    if w == 'sumk':
        def sub(t):
            if t == i:
                return k
            if not isinstance(t, tuple) or t[0] in ('var', 'par', 'int', 'num', 'raw'):
                return t
            return (t[0],) + tuple(sub(u) if isinstance(u, tuple) else u for u in t[1:])
        return ('sum', 'k', N, O.mul(sub(base), O.eq(k, i)))
    if w == 'times':
        return O.mul(base, ('if', ('lt', j, i), O.I(2), O.num('1/2')))
    return base


ENUMERATED = [(c, a, b, w) for c, a, b, w in itertools.product(range(len(CONDS)), range(len(VALUES)),
                                                               range(len(VALUES)),
                                                               ['none', 'conj', 'square', 'quot', 'inv', 'pinned',
                                                                'neg', 'sumk', 'times']) if a != b]
STRIDE = 7  # every 7th of the 10,530: about 1,500 programs (a full run does all)


@pytest.mark.parametrize('part', range(6))
def test_an_enumerated_conditional_keeps_the_matrix(part):
    found, compiled = [], 0
    for idx in range(part, len(ENUMERATED), 6 * STRIDE):
        c, a, b, w = ENUMERATED[idx]
        e = wrap(w, ('if', CONDS[c], VALUES[a], VALUES[b]))
        f, n = O.entry_case_findings(e, N, N, {'N': 1}, [{'N': v} for v in range(1, 5)])
        found += f
        compiled += n
    assert compiled > 0
    assert not found, found[:3]


BY_HAND = [
    ('(if i < N then 2 else 3)', lambda i, j, n: 2),
    ('(if N < 3 then 2 else 3) * [i == j]', lambda i, j, n: (2 if n < 3 else 3) * (i == j)),
    ('(if i == (j + 1) mod N then 1/2 else (if i == j then 2 else 1))',
     lambda i, j, n: 0.5 if i == (j + 1) % n else (2 if i == j else 1)),
    ('(if i <= j then (if i < j + 1 then 1 else 7) else (if i < j then 9 else 2))', lambda i, j, n: 1 if i <= j else 2),
    ('(if i == j then im else sqrt(2))', lambda i, j, n: 1j if i == j else 2 ** 0.5),
    ('conj(if i < j then im else 1 + im)', lambda i, j, n: -1j if i < j else 1 - 1j),
    ('(if i < j then 2 else 3)^2', lambda i, j, n: 4 if i < j else 9),
    ('1 / (if i < j then 2 else 4)', lambda i, j, n: 0.5 if i < j else 0.25),
    ('(if i < j then j else i) mod 2', lambda i, j, n: (j if i < j else i) % 2),
    ('(if i < j then j else i) div 2', lambda i, j, n: (j if i < j else i) // 2),
    ('(if i < j then 1 else 2) * (if j < i then 3 else 5)', lambda i, j, n: (1 if i < j else 2) * (3 if j < i else 5)),
    ('(sum k : Range N. (if k < i then 1 else 2) * [k == j])', lambda i, j, n: (1 if j < i else 2)),
    ('(sum k : Range N. (if k < i then k else 2))', lambda i, j, n: sum(k if k < i else 2 for k in range(n))),
    ('[i == (if j < 2 then (j + 1) mod N else j)]', lambda i, j, n: int(i == ((j + 1) % n if j < 2 else j))),
    ('(if i == j then 2 else 3) - 3 + [i == j]', lambda i, j, n: 0),
    ('(if i < j then 0 - 0 else 3)', lambda i, j, n: 0 if i < j else 3),
    ('(if i < j then -1 else 1) * (if i < j then -1 else 1)', lambda i, j, n: 1),
    ('(if i < j then 2 else 1) / (if i < j then 2 else 1)', lambda i, j, n: 1),
    ('(if i < j then phase(1, 3) else phase(2, 3)) * (if i < j then phase(2, 3) else phase(1, 3))', lambda i, j, n: 1),
]


@pytest.mark.parametrize('entry, value', BY_HAND, ids=[t for t, _ in BY_HAND])
def test_a_named_conditional_keeps_the_matrix(entry, value):
    def hand(point):
        n = point['N']
        return np.array([[complex(value(a, b, n)) for b in range(n)] for a in range(n)])
    found, compiled = O.soundness_findings(f'param N >= 1\n[| {entry} | i, j : Range N |]\n',
                                           [{'N': v} for v in range(1, 7)], hand)
    assert compiled > 0
    assert not found, found[:3]
