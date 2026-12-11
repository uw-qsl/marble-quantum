"""A diagonal whose weight is c·b^k, b a polynomial of degree at most two in the index (review x's B3, the power of an
index times its reflection): its σ₁ is |c|·(max |b|)^k, where |b| is largest at an end of the range or beside b's
vertex. The certificate takes it as "maximum absolute diagonal entry", lower and upper bound at once with the power kept
open, so σ₁ is pinned and no witness is pushed through the k factors (a push wrote b^k out as polynomials of degree
about 2k in N): the compile's steps do not grow with k beyond the bits of k, and lo and hi are σ₁ at small sizes."""
from decimal import Decimal

import pytest

from marble_quantum.report_certificate import certificate_at
from test_meter_guard import compiled, core_of

RULE = "maximum absolute diagonal entry"
# the relative slack of a decimal of ten significant digits
DIGITS = Decimal("1e-9")


def diagonal(weight):
    return f"param n\n[| [i == j] * {weight} | i, j : Qubits n |]\n"


# name: (weight written with {k}, b as a function of (i, N), c, whether the ends are no maximum)
CASES = {
    "an index times its reflection": ("(i * (2^n - 1 - i))^{k}", lambda i, N: i * (N - 1 - i), 1, True),
    "a vertex at an integer": ("(i * (2^n - 2 - i))^{k}", lambda i, N: i * (N - 2 - i), 1, True),
    "a scaled power": ("3 * (i * (2^n - 1 - i))^{k}", lambda i, N: i * (N - 1 - i), 3, True),
    "a convex base, largest at an end": ("(i * i - 5 * i + 3)^{k}", lambda i, N: i * i - 5 * i + 3, 1, False),
}


def report(source, n):
    core, param = core_of(source)
    return compiled(core, param, [n])[0]


def steps(source, n):
    return report(source, n)["work"]["steps"]


@pytest.mark.parametrize("n", [3, 4, 5])
@pytest.mark.parametrize("k", [1, 2, 5])
@pytest.mark.parametrize("case", list(CASES))
def test_lo_and_hi_are_the_largest_entry(case, k, n):
    weight, b, c, interior = CASES[case]
    N = 2 ** n
    sigma = Decimal(abs(c) * max(abs(b(i, N)) ** k for i in range(N)))
    r = report(diagonal(weight.format(k=k)), n)
    assert r["frontier"]
    for member in r["frontier"]:
        proof = certificate_at(member, 0)
        lo, hi = Decimal(proof["lo"]["decimal"]), Decimal(proof["hi"]["decimal"])
        assert sigma * (1 - DIGITS) <= lo <= sigma * (1 + DIGITS), (member["realization"], lo, sigma)
        assert sigma * (1 - DIGITS) <= hi <= sigma * (1 + DIGITS), (member["realization"], hi, sigma)
        if interior:  # no corner is σ₁: the bound's rule is shown (a scale's of it), and no witness was searched for
            assert RULE in proof["lo"]["rule"], proof["lo"]["rule"]
            assert not any("Rayleigh" in a["rule"] or "Ritz" in a["rule"] for a in proof["lo"]["also"])


def bits(k):
    return k.bit_length()


@pytest.mark.parametrize("case", list(CASES))
def test_the_steps_do_not_grow_with_the_exponent(case):
    """The steps at an exponent 2^12 times larger are at most the square of the ratio of the exponents' bit lengths
    times those at the smaller (work polylog in the exponent), the witness search no longer in either."""
    weight = CASES[case][0]
    small, large = 16, 16 * 2 ** 12
    s, t = steps(diagonal(weight.format(k=small)), 4), steps(diagonal(weight.format(k=large)), 4)
    assert t <= s * (bits(large) / bits(small)) ** 2, (s, t)
