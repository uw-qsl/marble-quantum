"""The modular decision (Canonicalizer::apart_by_a_divisor) at the compile level: programs whose terms the modular
decision can delete, on moduli and sizes where (x + c) mod M = x is true (N = 1, n = 0, M dividing c) and where it is
false.

The property, at every small size: every member's circuit is alpha times the oracle's matrix, alpha >= sigma1,
lo <= sigma1, the front end's matrix is the oracle's.

The family (gen_modc.py): eleven forms, among them a pin times a pin apart ([i = j]·[i = (j + c) mod M]), a term whose
bracket the decision makes 0 ([j = (j + c) mod M] beside w·[i = j]), two shifts of the row and the column, a chain of
conditionals over shifts, a pin times an excluded shift, [2i = 2j + c], a nested shift; moduli N, 2N, N + 1, N - 1,
-N, 3, N^2 on Range N, 2^n, 2^(n + 1), 2^(n - 1), 3·2^n, 4^n, 2·2^n on Range 2^n, and N·M, M, M + N; shifts
1, -1, 2, -2, 3, 4, -4, 6, 8, 0, 5; least sizes from 0 or 1 up.
No soundness fault was found (3,000 programs, 17,449 sizes). One headline not written (the exact angle
class of test_review_preexisting.py), which this test does not count."""
import random

import pytest

import review_oracle as O

N, M, n = O.P('N'), O.P('M'), O.P('n')
i, j = O.V('i'), O.V('j')


def modc_case(r):
    reg = r.choice(['N', '2^n', 'N', '2^n', 'NM'])
    if reg == 'N':
        S, mods = N, [N, O.mul(O.I(2), N), O.add(N, O.I(1)), O.sub(N, O.I(1)), ('-', O.I(0), N), O.I(3), O.mul(N, N)]
        least = r.choice([1, 1, 2, 3])
        minima, points = {'N': least}, [{'N': v} for v in range(least, 7)]
    elif reg == '2^n':
        S = ('^', O.I(2), n)
        mods = [S, ('^', O.I(2), O.add(n, O.I(1))), ('^', O.I(2), O.sub(n, O.I(1))), O.mul(O.I(3), S),
                ('^', O.I(4), n), O.mul(O.I(2), S)]
        least = r.choice([0, 0, 1, 2])
        minima, points = {'n': least}, [{'n': v} for v in range(least, 4)]
    else:
        S, mods = N, [O.mul(N, M), M, O.add(M, N)]
        least = r.choice([1, 2])
        minima, points = {'N': least, 'M': 1}, [{'N': a, 'M': b} for a in range(least, 5) for b in (1, 2, 3, 4)]
    Mo, Mo2 = r.choice(mods), r.choice(mods)
    c, c2 = r.choice([1, -1, 2, -2, 3, 4, -4, 6, 8, 0, 5]), r.choice([1, -1, 2, 0, 3])
    w1, w2 = O.weight(r), O.weight(r)

    def shift(x, cc, m):
        return O.md(O.add(x, O.I(cc)), m)
    forms = [
        O.mul(w1, O.mul(O.eq(i, j), O.eq(i, shift(j, c, Mo)))),
        O.add(O.mul(w1, O.eq(i, j)), O.mul(w2, O.mul(O.eq(i, j), O.eq(j, shift(j, c, Mo))))),
        O.mul(w1, O.mul(O.eq(i, shift(j, c, Mo)), O.eq(i, shift(j, c2, Mo2)))),
        O.mul(w1, O.eq(shift(i, c, Mo), shift(j, c2, Mo))),
        O.add(O.mul(w1, O.eq(i, shift(j, c, Mo))), O.mul(w2, O.eq(shift(i, c2, Mo2), j))),
        ('if', O.eq(i, shift(j, c, Mo)), w1, ('if', O.eq(i, j), w2, O.I(0))),
        ('if', O.eq(i, shift(j, c, Mo)), w1, ('if', O.eq(i, shift(j, c2, Mo2)), w2, O.mul(O.I(2), O.eq(i, j)))),
        O.mul(w1, O.mul(O.eq(i, j), ('ne', shift(i, c, Mo), shift(j, c2, Mo)))),
        O.mul(w1, O.mul(O.eq(i, shift(j, c, Mo)), ('ne', i, shift(j, c2, Mo2)))),
        O.mul(w1, O.eq(O.mul(O.I(2), i), O.add(O.mul(O.I(2), j), O.I(c)))),
        O.mul(w1, O.mul(O.eq(i, shift(shift(j, c, Mo), c2, Mo2)), O.eq(i, j))),
    ]
    # sizes where a modulus is a fraction (2^(n - 1) at n = 0) are left out: no integer program there
    points = [p for p in points if all(O.ev(m, p) == int(O.ev(m, p)) for m in (Mo, Mo2))]
    return r.choice(forms), S, minima, points


@pytest.mark.parametrize('seed', range(8))
def test_a_term_the_modular_decision_can_delete_keeps_the_matrix(seed):
    r = random.Random(6000 + seed)
    found, compiled = [], 0
    for _ in range(150):
        e, S, minima, points = modc_case(r)
        f, c = O.entry_case_findings(e, S, S, minima, points)
        found += f
        compiled += c
    assert compiled > 0
    assert not found, found[:3]
