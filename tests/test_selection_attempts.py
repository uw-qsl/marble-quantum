"""A restriction of candidate enumeration carries its reason, even if another route survives."""
import numpy as np
import pytest

from selection_coverage import checked_circuits
from test_selection_declines import reasons


REASON_KINDS = ('attempt_steps', 'construction_plan_size', 'fixed limit: machine word', 'unresolved norm', 'unwritable angle',
                'unproved cut', 'member restriction', 'scope restriction', 'cycle', 'candidates_per_class',
                'unresolved decision')


def only_failed_stages(report, expected):
    reported = reasons(report)
    assert {reason for _, reason in reported} <= set(REASON_KINDS)
    # Check every kind, including absent kinds: a child decline cannot manufacture
    # an angle, norm, scope, or member failure in a parent that never reached it.
    for kind in REASON_KINDS:
        actual = {attempt for attempt, reason in reported if reason == kind}
        failed = {attempt for attempt, reason in expected if reason == kind}
        assert actual <= failed, (kind, actual - failed)
    assert reported == expected


@pytest.mark.parametrize('size', (2, 3))
def test_dense_block_selector_is_an_unproved_cut(size):
    selector = f'[| 1 + i + 2 * j | i, j : Range {size} |]'
    corner = f'[| [i == 0 and j == 0] | i, j : Range {size} |]'
    shift = '[| [j == (i + 1) mod 2] | i, j : Range 2 |]'
    diagonal = '[| [i == j] * (i + 1) | i, j : Range 2 |]'
    source = f'({selector}) kron ({shift}) + ({corner}) kron ({diagonal})'
    s = 1 + np.arange(size)[:, None] + 2 * np.arange(size)[None, :]
    c = np.zeros((size, size)); c[0, 0] = 1
    want = np.kron(s, np.array([[0, 1], [1, 0]])) + np.kron(c, np.diag([1, 2]))
    report = checked_circuits(source, want)
    assert ('block selector', 'unproved cut') in reasons(report)


@pytest.mark.parametrize('copies', (2, 4))
def test_nested_sum_restrictions_are_reported(copies):
    piece = '[| [i == j] * (i + 1) | i, j : Range 4 |] + [| [i == 0 and j == 1] | i, j : Range 4 |]'
    source = f'def A = {piece}\nA kron [| [i == j] | i, j : Range {copies} |]'
    a = np.diag(np.arange(1, 5)).astype(float); a[0, 1] = 1
    report = checked_circuits(source, np.kron(a, np.eye(copies)))
    assert any(reason == 'scope restriction' for _, reason in reasons(report))


@pytest.mark.parametrize('size', (5, 6))
def test_compression_symmetry_limit_is_reported(size):
    source = f'[| [i == 0 and j == 1] | i, j : Range {size} |]'
    want = np.zeros((size, size))
    want[0, 1] = 1
    report = checked_circuits(source, want, {'construction_plan_size': size * size})
    assert ('compression symmetry', 'construction_plan_size') in reasons(report)


@pytest.mark.parametrize('size', (3, 5))
@pytest.mark.parametrize('fits', (False, True))
def test_compression_reasons_describe_only_stages_that_failed(size, fits):
    # Rank-one J has an exact core diag(size, 0). At size² nodes both frame
    # representations stop before any frame angle is computed. The padded cube
    # admits both frames; only the larger symmetry enumeration can still stop.
    codes = 1 << (size - 1).bit_length()
    nodes = codes ** 3 if fits else size * size
    report = checked_circuits(f'[| 1 | i, j : Range {size} |]', np.ones((size, size)), {'construction_plan_size': nodes})
    expected = {('compression symmetry', 'construction_plan_size')} if size == 5 or not fits else set()
    if not fits:
        expected |= {(attempt, 'construction_plan_size') for attempt in ('dense', 'compression frame', 'sector frame')}
    only_failed_stages(report, expected)


@pytest.mark.parametrize('weight', (0, 1, 2))
def test_known_block_weights_are_resolved_even_when_zero(weight):
    # The fixed scalar stays symbolic until block selection; zero fails the
    # strictly positive weight premise. It is not an unknown norm.
    from pathlib import Path
    source = (Path(__file__).parent / 'integration_cases/selection_zero_block_weight.mb').read_text()
    want = np.diag([weight, weight, 0, 0]).astype(float)
    want[2, 3] = want[3, 2] = 1
    report = checked_circuits(source, want, consts={'a': str(weight)})
    expected = {('compression', 'scope restriction'), ('coupling', 'unproved cut')}
    if weight == 0:
        # The separate square compression frame lacks a sign-correction partner.
        # Its reduction stops on scope, with no failed angle-writing decision.
        expected.add(('compression frame', 'scope restriction'))
    only_failed_stages(report, expected)


@pytest.mark.parametrize('limits', ({'attempt_steps': 0}, {'attempt_steps': 1}, {'candidates_per_class': 1}))
def test_budget_and_frontier_reasons_name_only_the_stages_that_stopped(limits):
    report = checked_circuits('[| [i == j] * (i + 1) | i, j : Range 3 |]', np.diag([1, 2, 3]), limits)
    if 'attempt_steps' in limits:
        # The active candidate meter refuses these stages; the exact sign and frame-writing stages do not supply
        # independent failures.
        stopped = {(attempt, 'attempt_steps') for attempt in ('candidate', 'dense', 'dense core', 'diagonal')}
        # An attempt whose work is less than a step (1,024 operations) is not stopped by a budget of none or one, and
        # which of the cheaper ones cost a step is the build's, found here and not pinned: the entry loader's own work
        # beside its per-value loader, a product over bits, the constructions offered at the forms scale split makes
        # (the one rule that applies here), whose compression declines on its scope as it does without a budget. The
        # per-value loader the diagonal offers beside its own leaves is a candidate like them, stopped by the same
        # meter where the diagonal reaches it; the diagonal's attempt, which sees the storage it keeps, can end before
        # that (the piece is still built: the per-value loader's route as the fallback, never stopped, below). None of
        # them may give another reason.
        may_stop = {(attempt, 'attempt_steps')
                    for attempt in ('entry loader', 'per-value loader', 'product over bits', 'Walsh–Hadamard',
                                    'characters', 'fourier', 'gather', 'map', 'map with fibres', 'rank one')} | {
                        ('compression', 'scope restriction')}
        applied = {rule for rule, count in report['trace']['explorationRules'].items() if count > 0}
        assert applied <= {'scale split'}, applied
        reported = reasons(report)
        assert stopped <= reported <= stopped | may_stop, (reported - stopped - may_stop, stopped - reported)
        assert [member['realization'] for member in report['frontier']] == ['per-value loader⟨diagonal⟩']
        return
    expected = {('candidate enumeration', 'candidates_per_class'), ('compression', 'scope restriction'),
                ('coupling', 'unproved cut')}
    only_failed_stages(report, expected)
