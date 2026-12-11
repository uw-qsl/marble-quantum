"""A sum nested inside sums is priced with the sum it is part of, and loses nothing by it.

Matrix distribution leaves a sum in the nesting it met: a polynomial in Horner form, U @ (U + U @ (U + ...)), reduces
at each of its d levels to a sum of powers held as a chain of two-term sums, (U^2 + (U^3 + (U^4 + ...))), where a sum
written by hand arrives as one node. Each tail of each chain was a class of its own, priced by a full join of its two
parts' frontiers, and selection's bound for partial sums (a partial sum is left out where a complete candidate of its
class is at least as good as everything that contains it) never saw them, since it reads the partial sums of one
node. Such a tail, read by one sum and by nothing else, is priced where that sum is, and its members are bounded as an
n-ary sum's partial sums are.

The class: three families of nested sums (the product on the left, on the right, and two different matrices with a
scalar), at several depths. Held:
- the frontier with the parts bounded is the frontier with every part priced in full (compile's bound_sums off),
  member by member with every cost;
- the bound leaves pairs out: the joins price fewer pairs than with every part priced in full, at every depth past the
  shallowest. Past depth 32 these sums' α has more digits than an enclosure's 64 bits: the bound compares an α that is
  a number exactly, since a candidate of the same α as a completion is at most it and no enclosure of fewer digits
  shows that (read by enclosures alone, the parts past that depth were joined in full again);
- the requirement that is not met yet, as a strict expected failure: the meter's steps grow at most linearly with the
  depth. The d levels' tails are still d^2/2 classes, each priced on its own before the bound leaves it out (the pairs
  grow faster than the depth too, on a ladder long enough to show it); that goes only when a sum has one
  representation however it arose.
Work, not time."""
import functools
import json

import pytest

import growth_targets
import native_override  # noqa: F401  (MARBLE_NATIVE's extension, before marble loads one)
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

HEADER = ('param N >= 2\n'
          'def U = [| [i <= j] | i, j : Range N |]\n'
          'def V = [| [i == j + 1] | i, j : Range N |]\n')
FAMILIES = {
    'the product on the left': lambda depth: 'U @ (U + ' * depth + 'U' + ')' * depth,
    'the product on the right': lambda depth: '(' * depth + 'U' + ' + U) @ U' * depth,
    'two matrices and a scalar': lambda depth: 'U @ (2 * V + ' * depth + 'V' + ')' * depth,
}
SAME_AT = (4, 8, 12)
LADDER = (9, 18, 36)  # past depth 32, where α has more digits than an enclosure's 64 bits


@functools.cache
def compiled(family, depth, bound_sums=True):
    core = core_mlir.program(marble.check_source(HEADER + FAMILIES[family](depth) + '\n'))
    report, _, diagnostics, failed = compiler.compile(core, {'N': ['4']}, lower=False, bound_sums=bound_sums)
    if failed:  # an error reported is no expected failure of a growth order
        pytest.fail(diagnostics)
    return json.loads(report)


def members(report):
    """Every member of the frontier with each of its costs, in the report's order."""
    return [{key: member[key] for key in ('realization', 'alpha', 't', 'r', 'qubits', 'gates', 'efficient')}
            for member in report['frontier']]


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('depth', SAME_AT)
def test_a_nested_sum_keeps_the_frontier_it_has_with_every_part_priced_in_full(family, depth):
    bounded, full = compiled(family, depth), compiled(family, depth, bound_sums=False)
    assert members(bounded) == members(full)


def work(family, counter):
    return [(depth, compiled(family, depth)['work'][counter]) for depth in LADDER]


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('depth', SAME_AT[1:])
def test_the_bound_leaves_out_pairs_the_full_join_prices(family, depth):
    bounded, full = (compiled(family, depth, bound)['work']['joinPairs'] for bound in (True, False))
    assert bounded < full, (family, depth, bounded, full)


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason='a nested sum\'s tails are still classes of their own, d^2/2 of them for d levels, each '
                          'priced on its own before the bound leaves it out: the steps grow faster than the depth '
                          'until a sum has one representation however it arose')
def test_a_nested_sums_work_grows_no_faster_than_its_depth(family):
    steps = work(family, 'steps')
    order = growth_targets.order(steps)
    assert order <= growth_targets.LINEAR_ORDER, (family, steps, order)
