"""A zero matrix has one written form, so the exploration of a sum of zero summands comes to an end.

A rule's right side writes a zero as 0·⟦1⟧ with the variables Build::identity names (writeZero, Writing.cpp). If that
⟦1⟧ took fresh names (row3041, column3041) wherever the rewritten term was no comprehension, as would the ⟦0⟧ written
for a sum whose summands were all dropped, every zero merging built would be a new term, and the exploration of 0·A +
0·B + 0·A would grow to its node limit (about 23 minutes at the default limit, in three of test_generated_variants'
bases). The dropped sum's zero must also take the sum's own type where the sum sits inside a ⊗: with the whole term's
type it is an ill-typed alternative, on which selection aborted the process for 0·(A ⊗ C) + 0·(B ⊗ C) below (a division
by zero in FLINT).

Each program here is explored to its end (no explorationStopped). A sum of k copies each of two zero summands ends with
the same node count at k = 3 and k = 6; a sum of k distinct zero summands grows linearly with them; zero summands that
share a factor (merging drops them all) leave the least α of the summand beside them as it is alone. The node limit
below is a guard, so that such a fault fails within a second instead of growing for minutes; no count is compared with
it."""
import json

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir

GUARD = math.Budget(exploration_nodes=2000)
HEADER = ('type D = Range 4\ndef J = [| 1 | p, q : Range 2 |]\n'
          'def A = [| [a == b] * sqrt(1 + a) | a, b : D |]\n'
          'def B = [| [a == (b + 1) mod 4] * phase(1, 3) | a, b : D |]\n'
          'def C = [| [a == b] * (a + 2) | a, b : D |]\n'
          'def W(t) = [| [a == b] * (t + a) | a, b : D |]\n')


def explored(matrix):
    core = core_mlir.program(marble.check_source(HEADER + matrix + '\n'))
    text, _, diagnostics, failed = compiler.compile(core, {}, {}, False, False, False, budget=GUARD)
    assert not failed, diagnostics
    report = json.loads(text)
    assert report.get('explorationStopped') is None, (matrix[:80], report['work'])
    return report, diagnostics


def least_alpha(report):
    return min(float(member['alpha']['decimal'][0]) for member in report['frontier'])


def copies(k):
    return ' + '.join(['0.0 * (J kron A)', '0.0 * (J kron B)'] * k)


def distinct(k):
    return ' + '.join(f'0.0 * (J kron W({t}))' for t in range(1, k + 1))


def test_copies_of_zero_summands_add_no_nodes():
    (fewer, warned), (more, _) = explored(copies(3)), explored(copies(6))
    assert 'zero-matrix' in warned
    assert more['work']['nodes'] == fewer['work']['nodes']


def test_distinct_zero_summands_grow_the_graph_linearly():
    nodes = [explored(distinct(k))[0]['work']['nodes'] for k in (3, 6, 12)]
    lower, upper = (nodes[1] - nodes[0]) / 3, (nodes[2] - nodes[1]) / 6
    assert upper <= 1.5 * lower, nodes


@pytest.mark.parametrize('beside', ['', ' + 2.0 * (A kron B)'])
def test_zero_summands_merging_drops_together_leave_the_rest_alone(beside):
    report, warned = explored('0.0 * (A kron C) + 0.0 * (B kron C)' + beside)
    if not beside:
        assert 'zero-matrix' in warned
        return
    alone, _ = explored(beside.removeprefix(' + '))
    assert least_alpha(report) == least_alpha(alone)
