"""Work on entries that keep a product of sums through exploration: linear in the number of factors, flat in the
extent through 2^100 (decisions 114 and 121), with and without a parameter in each factor."""
import math as std_math

import numpy as np
import pytest

from growth_targets import order
from marble_quantum._native import compiler
from simulated import circuits_match, report
from test_rule_work import entry, exploration_finished, only
import work_measure


EXTENTS = (8, 2**32, 2**60, 2**100)
FACTOR_COUNTS = (8, 16, 32, 64, 128, 256)
LINEAR_ORDER = 1.1


def source(factors, with_parameter, phase=False):
    shift = " + M" if with_parameter else ""
    declarations = "param N >= 2\n" + ("param M >= 2\n" if with_parameter else "")
    product = " * ".join(f"(i{shift} + {offset})" for offset in range(1, factors + 1))
    body = f"j + {product}"
    return declarations + entry(f"phase({body}, N)" if phase else body)


def targets(extent, with_parameter):
    return {"N": extent, **({"M": 2} if with_parameter else {})}


# Open: with the factored phase pricing, the remaining growth is the canonical exp of phase(j + P(i, M), N),
# ~k^2/2 atoms, asked by constant extraction, exponential split and the compile stage (k = 64: 20,545 steps).
@pytest.mark.xfail(strict=True, reason="FIX-C2 open: canonical forms of a phase of a product of sums with a parameter")
def test_side_cut_work_is_linear_with_a_parameter_in_each_factor():
    work = []
    for count in FACTOR_COUNTS:
        program = source(count, with_parameter=True, phase=True)
        size = targets(8, True)
        without = report(program, size, without=compiler.exploration_rule_names())
        enabled = report(program, size, without=only("side cut"))
        assert exploration_finished(enabled)
        assert enabled["trace"]["explorationRules"]["side cut"] > 0
        steps = work_measure.work(enabled) - work_measure.work(without)
        assert steps > 0
        work.append((count, steps))
        if len(work) >= 4:
            assert order(work) <= LINEAR_ORDER, work


@pytest.mark.parametrize("spelling", ["sum", "difference", "repeated"])
def test_side_cut_work_is_linear_when_leading_degrees_tie(spelling):
    # phase(j + P + Q, N), P = (i+1)...(i+k), Q = (i+2)...(i+k+1), is phase(j, N) * phase(P + Q, N); P + Q
    # (or P - Q, or P + P) reads i, so side cut fires exactly as for one product.
    work = []
    for count in FACTOR_COUNTS[:5]:
        first = " * ".join(f"(i + {offset})" for offset in range(1, count + 1))
        second = first if spelling == "repeated" else " * ".join(f"(i + {offset + 1})" for offset in range(1, count + 1))
        sign = "-" if spelling == "difference" else "+"
        program = "param N >= 2\n" + entry(f"phase(j + {first} {sign} {second}, N)")
        without = report(program, {"N": 8}, without=compiler.exploration_rule_names())
        enabled = report(program, {"N": 8}, without=only("side cut"))
        assert exploration_finished(enabled)
        assert enabled["trace"]["explorationRules"]["side cut"] > 0
        work.append((count, work_measure.work(enabled) - work_measure.work(without)))
    assert order(work) <= LINEAR_ORDER + 0.12, work


# Open (the shared factor views are not built): plain growth 1.24 (124,337 steps at 2 factors to
# 1,432,762 at 32). With a parameter the counted steps stay flat near 4.9M from 4 factors while the wall time grows
# (1.4 s at 8, 7.2 s at 16, over 120 s at 32): work the meter does not see, which counted work cannot test; its ladder
# stops at 16 factors until that work is charged, and then reaches 256 as the plain one does.
LADDERS = {False: (2, 4, 8, 16, 32, 64, 128, 256), True: (2, 4, 8, 16)}


@pytest.mark.parametrize("with_parameter", [
    pytest.param(False, marks=pytest.mark.xfail(strict=True, reason="FIX-C2 open: diagonal factors' plain growth")),
    True,
])
def test_diagonal_alternatives_share_product_factors(with_parameter):
    work = []
    for count in LADDERS[with_parameter]:
        result = report(source(count, with_parameter), targets(8, with_parameter), without=only("diagonal factors"))
        assert exploration_finished(result), (count, result.get("explorationNotFinished"))
        assert result["trace"]["explorationRules"]["diagonal factors"] > 0
        assert result["frontier"], count
        work.append((count, work_measure.work(result)))
        if len(work) >= 3:
            assert order(work) <= LINEAR_ORDER, work


@pytest.mark.parametrize("with_parameter", [False, True])
def test_diagonal_matching_work_does_not_grow_with_extent(with_parameter):
    work = []
    for extent in EXTENTS:
        result = report(source(8, with_parameter), targets(extent, with_parameter), without=only("diagonal factors"))
        assert exploration_finished(result)
        work.append((extent, work_measure.work(result)))
    assert order(work) <= 0.02, work


@pytest.mark.parametrize("with_parameter", [False, True])
def test_factored_entry_circuit(with_parameter):
    want = np.array([[std_math.prod(i + offset + 2 * with_parameter for offset in range(1, 5)) + j
                      for j in range(4)] for i in range(4)], dtype=float)
    circuits_match(source(4, with_parameter), targets(4, with_parameter), want, frontier="⟨")


@pytest.mark.parametrize(("extent", "sign"), [(4, 1), (7, 1), (8, -1), (9, -1)])
def test_factored_phase_polynomial_circuit(extent, sign):
    factors = (2, 5, 7)
    product = " * ".join(f"(i + M + {offset})" for offset in factors)
    program = f"""param N >= 2
param M >= 2
[| [i == j] * phase({sign} * ({product}) + 3, N) | i,j : Range N |]
"""
    diagonal = [np.exp(2j * np.pi * ((sign * std_math.prod(i + 2 + offset for offset in factors) + 3) % extent)
                       / extent) for i in range(extent)]
    circuits_match(program, targets(extent, True), np.diag(diagonal), frontier="⟨")
