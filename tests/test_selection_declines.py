"""Unfinished dense matching is not a proof that its candidate does not apply.

Rectangles avoid the square-matrix precheck that masked the dense matcher's own
size guard. Repeated pieces extend arithmetic declines across shared definitions.
"""
import numpy as np
import pytest

from selection_coverage import checked_circuits, compiled, missing_candidates


@pytest.mark.parametrize('rows,columns', ((2, 3), (3, 2), (3, 4), (4, 3)))
@pytest.mark.parametrize('fits', (False, True))
def test_dense_size_guard_is_an_unfinished_attempt(rows, columns, fits):
    source = f'[| 1 + i * j | i : Range {rows}, j : Range {columns} |]'
    want = 1 + np.outer(np.arange(rows), np.arange(columns))
    codes = 1 << (max(rows, columns) - 1).bit_length()
    ordinary = compiled(source)
    limited = checked_circuits(source, want, {'construction_plan_size': codes ** 3 - (not fits)})
    missing = missing_candidates(limited, ordinary)
    if fits:
        assert not missing, missing
    else:
        assert limited['selectionNotFinished'], (missing, limited['warnings'])


@pytest.mark.parametrize('bits', (4, 8))
@pytest.mark.parametrize('copies', (1, 2, 3))
def test_arithmetic_declines_survive_repeated_pieces(bits, copies):
    piece = '[| [i == j] * (i + 1) | i, j : Range 4 |] + [| [i == 0 and j == 1] | i, j : Range 4 |]'
    source = 'def A = ' + piece + '\n' + ' + '.join(['A'] * copies)
    want = np.diag(np.arange(1, 5)).astype(float)
    want[0, 1] = 1
    limited = checked_circuits(source, copies * want, {'number_bits': bits})
    ordinary = compiled(source)
    assert missing_candidates(limited, ordinary), 'the arithmetic limit must leave a candidate unbuilt'
    assert limited['selectionNotFinished']


def reasons(report):
    entries = report['selectionNotFinished']
    pairs = [(entry['attempt'], entry['reason']) for entry in entries]
    details = [(*pair, entry['advice']) for pair, entry in zip(pairs, entries)]
    assert details == sorted(set(details)), 'unfinished attempts are stable and deduplicated'
    return set(pairs)


@pytest.mark.parametrize('size', (3, 5, 6, 7))
def test_dense_limit_does_not_apply_to_the_diagonal_table(size):
    source = f'[| [i == j] * (i + 1) | i, j : Range {size} |]'
    report = checked_circuits(source, np.diag(np.arange(1, size + 1)), {'construction_plan_size': size * size})
    seen = reasons(report)
    assert ('dense', 'construction_plan_size') in seen
    assert ('diagonal table', 'construction_plan_size') not in seen
    assert [row['alpha']['at'] for row in report['frontier']
            if row['realization'] == 'diagonal⟨table⟩'] == [[str(size)]]


@pytest.mark.parametrize('bits', (4, 8))
def test_arithmetic_refusal_explains_the_missing_dense_candidate(bits):
    source = '[| [i == j] * (i + 1) | i, j : Range 4 |] + [| [i == 0 and j == 1] | i, j : Range 4 |]'
    report = compiled(source, {'number_bits': bits})
    assert ('dense core', 'unresolved norm') in reasons(report)


def test_selection_trace_explains_each_unfinished_attempt():
    from test_selection_coverage import certification_text
    report = compiled('[| [i == j] * (i + 1) | i, j : Range 3 |]', {'construction_plan_size': 9})
    text = certification_text(report)
    for attempt, reason in reasons(report):
        assert f'{attempt}: {reason}' in text


def test_complete_selection_has_no_unfinished_attempts():
    report = compiled('[| [i == j] | i, j : Range 2 |]')
    assert not report['selectionNotFinished']
    assert reasons(report) == set()
