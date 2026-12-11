"""Scale split counts a product not proved zero as a term: the rule's fit asks only whether a product is
proved 0, so a product that is 0 by number theory or by range but not proved so counts as a term. That decides only
whether the rule applies; the property is that the result is still the program's matrix, and that the work stays
the meter's steps under the default budget.

The property, at every small size: every member's circuit is alpha times the oracle's matrix, alpha >= sigma1,
lo <= sigma1, the front end's matrix is the oracle's; and no compile is refused for work.

The family (gen_scale.py): products of two or three sums of one to three brackets each ([i = j], wrap-around and
plain shifts, [i < j], [j < c], [i + j = N - 1], [i = 2j mod N], weighted shifts, i + 1), whose cross products are
often 0 without a proof (two shifts apart, a shift and the anti-diagonal), times a weight; least sizes 1 to 3.
No soundness fault was found in the 600 programs here (seeds 7000 to
7005) nor in the part of gen_scale.py's run that finished before it was stopped."""
import random

import pytest

import review_oracle as O

N = O.P('N')
i, j = O.V('i'), O.V('j')


def term(r):
    c = r.randint(-3, 3)
    return r.choice([O.eq(i, j), O.eq(i, O.md(O.add(j, O.I(c)), N)), O.eq(i, O.add(j, O.I(c))), ('lt', i, j),
                     ('lt', j, O.I(abs(c) + 1)), O.eq(O.add(i, j), O.sub(N, O.I(1))), O.eq(i, O.md(O.mul(O.I(2), j), N)),
                     O.mul(O.weight(r), O.eq(i, O.md(O.add(j, O.I(c)), N))), O.add(i, O.I(1))])


def summed(r, k):
    out = term(r)
    for _ in range(k - 1):
        out = O.add(out, term(r))
    return out


@pytest.mark.parametrize('seed', range(24))
def test_a_product_of_sums_split_by_scale_keeps_the_matrix(seed):
    r = random.Random(7000 + seed)
    found, compiled = [], 0
    for _ in range(25):
        e = O.mul(O.weight(r), O.mul(summed(r, r.choice([1, 2, 3])), summed(r, r.choice([2, 3]))))
        if r.random() < 0.3:
            e = O.mul(e, summed(r, 2))
        least = r.choice([1, 2, 3])
        f, c = O.entry_case_findings(e, N, N, {'N': least}, [{'N': v} for v in range(least, 6)])
        found += f
        compiled += c
    assert compiled > 0
    assert not found, found[:3]
