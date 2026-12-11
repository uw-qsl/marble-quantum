"""A nested sum is priced with its sum however its terms' signs are spelled.

A polynomial in Horner form written with subtraction, U @ (V - U @ (V - ...)), or with an explicit -1,
U @ (V + (-1) * (U @ ...)), reduces to a chain of partial sums with a scale by -1 between each sum and the tail it
reads. A scale by a number of magnitude 1 leaves what the bound on a sum's parts reads unchanged (its α is its body's,
and it only adds gates), so such a tail is priced with its sum as a + tail is. Before, no such tail was: written with
-, depth 9 / 18 / 36 joined 61,884 / 317,576 / 1,468,813 pairs (2.4 / 9.8 / 44 s) where + joined 29,277 / 75,182 /
158,844.

Held, for each spelling with a sign: the frontier with the parts bounded is the frontier with every part priced in
full (compile's bound_sums off), member by member with every cost; and the joins price at most twice the pairs the +
spelling's do at the same depth (equivalent spellings cost alike). Work, not time."""
import functools
import json

import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE's extension, before marble loads one)
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

HEADER = ('param N >= 2\n'
          'def U = [| [i <= j] | i, j : Range N |]\n'
          'def V = [| [i == j + 1] | i, j : Range N |]\n')
SPELLINGS = {
    'plus': lambda depth: 'U @ (V + ' * depth + 'V' + ')' * depth,
    'minus': lambda depth: 'U @ (V - ' * depth + 'V' + ')' * depth,
    'times -1': lambda depth: 'U @ (V + (-1) * (' * depth + 'V' + '))' * depth,
    'minus on the left': lambda depth: '(' * depth + 'V' + ' - V) @ U' * depth,
}
SIGNED = [name for name in SPELLINGS if name != 'plus']
SAME_AT = (4, 8, 12)
PAIRS_AT = (18, 36)
ALIKE = 2  # equivalent spellings cost alike: at most this factor apart in the pairs their joins price


@functools.cache
def compiled(spelling, depth, bound_sums=True):
    core = core_mlir.program(marble.check_source(HEADER + SPELLINGS[spelling](depth) + '\n'))
    report, _, diagnostics, failed = compiler.compile(core, {'N': ['4']}, lower=False, bound_sums=bound_sums)
    if failed:
        pytest.fail(str(diagnostics))
    return json.loads(report)


def members(report):
    """Every member of the frontier with each of its costs, in the report's order."""
    return [{key: member[key] for key in ('realization', 'alpha', 't', 'r', 'qubits', 'gates', 'efficient')}
            for member in report['frontier']]


@pytest.mark.parametrize('spelling', SIGNED)
@pytest.mark.parametrize('depth', SAME_AT)
def test_a_signed_nested_sum_keeps_the_frontier_it_has_with_every_part_priced_in_full(spelling, depth):
    assert members(compiled(spelling, depth)) == members(compiled(spelling, depth, bound_sums=False))


@pytest.mark.parametrize('spelling', ['minus', 'times -1'])
@pytest.mark.parametrize('depth', PAIRS_AT)
def test_a_signed_nested_sums_joins_cost_what_the_plus_spellings_do(spelling, depth):
    signed, plus = compiled(spelling, depth)['work']['joinPairs'], compiled('plus', depth)['work']['joinPairs']
    assert signed <= ALIKE * plus, (spelling, depth, signed, plus)
