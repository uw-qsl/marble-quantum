"""Bracket complement on every spelling of a condition: rest·[c] is also rest − rest·[not c].

Every spelling of one condition is written as one bracket (Written.h): [i > j], [not (i <= j)] and 1 - [i <= j] are
[j < i]; [i != j], [not (i == j)] and 1 - [i == j] are [not i == j]. So each spelling reaches the same frontier, the
best any of them reached before: an ordered comparison's split (the all-ones rank one minus the strict triangle) is
found for the direct spelling too, and a complement under a binder that collapses is split after it collapses. The
rule's own [not c]·rest gives back rest·[c], so its alternatives close at a count that grows with neither the size nor
the spelling."""
from functools import cache

import pytest

import marble_quantum as marble
from marble_quantum._native.math import require_decision
from simulated import costs, report
from test_guard_equivalence import COMPARISONS, spell_guard

SIZES = (4, 2**20)
# Both rank-one-based points on the stack base, as (alpha, T, rotations, qubits).
INCLUSIVE_UPPER_PRICES = {
    4: (('7', 116, 6, 15), ('8', 104, 8, 16)),
    2**20: (('2097151', 2060, 78, 105), ('2097152', 1328, 2097152, 106)),
}


@cache
def at_most(actual, want):
    """Whether the exact value `actual` is at most `want`, decided by the front end's evaluation."""
    source = f"[| if j==0 then ({actual}) else ({want}) | i : Unit, j : Range 2 |]"
    values = marble.evaluate(marble.check_source(source), {}).matrix
    return not require_decision(values[0, 1].real_less(values[0, 0]))


def frontier(result):
    return sorted((tuple(member['alpha']['decimal']), costs(member)) for member in result['frontier'])


def program(entry):
    return f'param N >= 2\n[| {entry} | i, j : Range N |]'


@pytest.mark.parametrize('op', ('<', '<=', '>', '>='))
@pytest.mark.parametrize('extent', SIZES)
def test_every_spelling_of_an_ordered_bracket_has_its_complement_split(op, extent):
    sizes = {'N': extent}
    direct = report(program(spell_guard(op, 'i', 'j', 'direct', False)), sizes)
    if op == '<':
        assert any('rank one' in member['realization'] for member in direct['frontier']), direct['frontier']
    if op == '<=':
        prices = [(member['alpha']['at'][0], *costs(member)) for member in direct['frontier']]
        for reference in INCLUSIVE_UPPER_PRICES[extent]:
            assert any(at_most(point[0], reference[0])
                       and all(actual <= want for actual, want in zip(point[1:], reference[1:]))
                       for point in prices), (reference, prices)
    for spelling in ('direct', 'not', '1', '1.0'):
        for reverse in (False, True):
            result = report(program(spell_guard(op, 'i', 'j', spelling, reverse)), sizes)
            assert result['trace']['explorationRules']['bracket complement'] > 0, (spelling, reverse)
            assert frontier(result) == frontier(direct), (spelling, reverse)


@pytest.mark.parametrize('extent', SIZES)
def test_a_complement_under_a_binder_is_split_once_the_binder_collapses(extent):
    sizes = {'N': extent}
    direct = report(program('[i != j]'), sizes)
    assert any('rank one' in member['realization'] for member in direct['frontier']), direct['frontier']
    for entry in ('[not (i == j)]', '(1 - [i == j])', '[j != i]', 'sum k : Range N. [k != i] * [k == j]',
                  'sum k : Range N. [k == j] * [not (k == i)]', 'sum k : {x : Range N | x != i}. [k == j]'):
        result = report(program(entry), sizes)
        assert result['trace']['explorationRules']['bracket complement'] > 0, entry
        assert frontier(result) == frontier(direct), entry


@pytest.mark.parametrize('rest', ('', ' * (i + 1)', ' * (i + j)'))
@pytest.mark.parametrize('op', ('<', '<='))
def test_bracket_complement_of_its_own_split_closes(op, rest):
    """The complement of the complement is the bracket again: an ordered bracket and its complement (again an ordered
    bracket), in either orientation, open the same comprehensions, the same number at every size, and exploration
    finishes."""
    _, reversed_op, complement = COMPARISONS[op]
    counts = set()
    for bracket in (f'[i {op} j]', f'[j {reversed_op} i]', f'[i {complement} j]', f'[j {COMPARISONS[complement][1]} i]'):
        for extent in (4, 2**20, 2**100):
            result = report(program(bracket + rest), {'N': extent})
            assert 'explorationStopped' not in result
            assert not result.get('explorationNotFinished')
            counts.add(result['trace']['explorationRules']['bracket complement'])
    assert len(counts) == 1 and counts.pop() > 0


@pytest.mark.parametrize('rest', ('', ' * (i + 1)', ' * (i + j)'))
def test_an_inequality_and_its_spellings_close_on_one_split(rest):
    counts = set()
    for bracket in ('[i != j]', '[j != i]', '[not (i == j)]', '(1 - [i == j])', '(1.0 - [j == i])'):
        for extent in (4, 2**20, 2**100):
            result = report(program(bracket + rest), {'N': extent})
            assert 'explorationStopped' not in result
            counts.add(result['trace']['explorationRules']['bracket complement'])
    assert len(counts) == 1 and counts.pop() > 0


def test_an_equality_is_not_complemented():
    """A map's bracket is already the sparsest form: no split, whatever the rest."""
    for entry in ('[i == j]', '[i == j] * (i + 1)', '[i == j + 1] * (j + 2)', '[(i, 0) == (j, 0)]'):
        assert report(program(entry), {'N': 8})['trace']['explorationRules']['bracket complement'] == 0, entry
