"""A report's costs print, and their text grows with the program, not with the tree of their expression.

A candidate's T, R, qubits, gates and α·cost are exact expressions in the sizes, built by composition: a realization's
cost reads its parts' costs, and a part read in several places is one shared subexpression. Written as a tree, such an
expression repeats every shared part at each use: for a polynomial in Horner form 3 levels deep, cost texts of 300,000
characters, 26 MB of report, and 29 costs past the text budget and not printed at all. The report writes each cost by
math's readable_text: the shorter of the tree and the spelling with each shared part written once and named.

The class: Horner forms of several depths. Held: no cost of any frontier member is the marker of a text not printed;
and the longest cost text grows at most linearly with the depth (it doubles when the depth doubles). Text size, not
time."""
import json

import pytest

import growth_targets
import native_override  # noqa: F401  (MARBLE_NATIVE's extension, before marble loads one)
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

HEADER = 'param N >= 2\ndef U = [| [i <= j] | i, j : Range N |]\n'
COSTS = ('alpha', 't', 'r', 'qubits', 'gates', 'alphaCost')
DEPTHS = (3, 6, 12)


def cost_texts(depth):
    core = core_mlir.program(marble.check_source(HEADER + 'U @ (U + ' * depth + 'U' + ')' * depth + '\n'))
    report, _, diagnostics, failed = compiler.compile(core, {'N': ['4']}, lower=False)
    assert not failed, diagnostics
    return [member[cost]['expression'] for member in json.loads(report)['frontier'] for cost in COSTS]


@pytest.fixture(scope='module')
def texts():
    return {depth: cost_texts(depth) for depth in DEPTHS}


@pytest.mark.parametrize('depth', DEPTHS)
def test_every_cost_of_the_frontier_is_printed(texts, depth):
    assert not [text[:80] for text in texts[depth] if text.startswith('<not printed')]


def test_a_costs_text_grows_no_faster_than_the_depth(texts):
    longest = [(depth, max(len(text) for text in texts[depth])) for depth in DEPTHS]
    order = growth_targets.order(longest)
    assert order <= growth_targets.LINEAR_ORDER, (longest, order)
