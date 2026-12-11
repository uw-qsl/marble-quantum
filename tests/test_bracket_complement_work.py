"""Work and graph growth from opening a negated bracket in a written entry."""
from pathlib import Path

import numpy as np
import pytest

from simulated import circuits_match, report


def bracket_entry(shape, count, repeated=False):
    # Distinct written predicates on a two-element register, each an inequality: bracket complement leaves an
    # equality alone (a map's bracket), and [not (a != b)] is the equality [a == b] (one spelling per condition).
    brackets = [f'[i != (j + {0 if repeated else k}) mod 2]' for k in range(count)]
    if shape == 'nested':
        body = brackets[-1]
        for bracket in reversed(brackets[:-1]):
            body = f'if i < j then {bracket} else ({body})'
    else:
        body = (' * ' if shape == 'product' else ' + ').join(brackets)
    return f'[| {body} | i, j : Range 2 |]'


@pytest.mark.parametrize('count', [1, 2, 4, 8, 16, 64])
@pytest.mark.parametrize('shape', ['product', 'sum', 'nested'])
def test_bracket_complement_work_per_distinct_bracket(shape, count):
    source = bracket_entry(shape, count)
    written = report(source, {}, without=['bracket complement'])
    opened = report(source, {})
    added = opened['trace']['explorationRules']['bracket complement']
    if count == 1:
        assert added > 0 and opened['work']['nodes'] > written['work']['nodes']
        assert opened['work']['steps'] <= 3 * written['work']['steps']
    elif shape == 'sum':
        # Normalization splits the sum into comprehensions of one bracket each, which share one complemented
        # comprehension: what the complement adds does not grow with the number of brackets.
        single = report(bracket_entry(shape, 1), {})
        single_written = report(bracket_entry(shape, 1), {}, without=['bracket complement'])
        assert 0 < added <= single['trace']['explorationRules']['bracket complement']
        assert (opened['work']['steps'] - written['work']['steps']
                <= single['work']['steps'] - single_written['work']['steps'])
        assert opened['frontier'] == written['frontier']
    else:
        assert added == 0
        assert opened['work']['nodes'] == written['work']['nodes']
        # At most 20 nodes and argument slots per bracket, plus the shared variables and root.
        # The meter accumulates 1024 operations per step and carries the remainder.
        allowed = (20 * count + 8 + 1023) // 1024
        # And the rule's own match, which tries its Any at each bracket and so reads each one (the matcher's reads are
        # charged): work linear in the brackets, so at most twice what the rule adds at half of them (with no
        # opening either), a step more for the carried remainder.
        if count // 2 >= 2:
            half = bracket_entry(shape, count // 2)
            allowed += 2 * (report(half, {})['work']['steps']
                            - report(half, {}, without=['bracket complement'])['work']['steps']) + 1
        assert opened['work']['steps'] <= written['work']['steps'] + allowed
        assert opened['frontier'] == written['frontier']


def test_bracket_complement_of_64_uses_of_one_scalar():
    single = report(bracket_entry('product', 1), {})
    shared = report(bracket_entry('product', 64, repeated=True), {})
    assert shared['trace']['explorationRules']['bracket complement'] == single['trace']['explorationRules']['bracket complement'] > 0
    assert shared['work']['nodes'] == single['work']['nodes']


def test_bracket_complement_leaves_two_distinct_guards_in_place():
    source = (Path(__file__).parent / 'programs/rules/bracket-complement-multiple.mb').read_text()
    matrix = np.array([[int(i != j and i != j + 1) for j in range(4)] for i in range(4)])
    result, _ = circuits_match(source, {'N': 4}, matrix, frontier='⟨')
    assert result['trace']['explorationRules']['bracket complement'] == 0

