"""Selection records observed stops. A proved exclusion finishes its attempt.

The older small-budget sweep checked reported alpha/lo/hi, but never missing candidates or silent prechecks.
The identity family reaches both resource prechecks before any matrix is stored. Rational, irrational, and
parametric neighbours distinguish those declines from legitimate inapplicability. Caps and metered stops are
passing controls; a bits-budget decline and a certificate cut test absence without a metered selection warning.
"""
from fractions import Fraction

import numpy as np
import pytest

from marble_quantum import trace_stages
from marble_quantum.compiler_errors import is_compiler_fault
from selection_coverage import checked_circuits, compiled, compiler, missing_candidates
from simulated import report as report_at


def identity(size, coefficient=None):
    entry = '[i == j]' if coefficient is None else f'{coefficient} * [i == j]'
    return f'[| {entry} | i, j : Range {size} |]'


def diagonal(size):
    return f'[| [i == j] * (i + 1) | i, j : Range {size} |]'


DIRICHLET_STENCIL = '[| 2*[i == j] - [i == j+1] - [j == i+1] | i, j : Range 9 |]'


# One product itself exceeds nodes; or the extent fits but its square does not. No matrix entry is visited.
PRECHECKS = [(size, size - 1) for size in (4, 5)] + [(size, size * size - 1) for size in (2, 3, 4, 5)]


@pytest.mark.parametrize('size,nodes', PRECHECKS)
def test_a_resource_precheck_records_an_untried_candidate(size, nodes):
    report = checked_circuits(identity(size), np.eye(size), {'construction_plan_size': nodes})
    assert report['work']['matrixEntries'] == 0
    assert 'explorationStopped' not in report and not report.get('explorationNotFinished')
    assert report['selectionNotFinished'], (size, nodes, report['warnings'])


@pytest.mark.parametrize('size', (2, 3, 4, 5))
def test_a_matrix_that_fits_has_no_recorded_stop(size):
    codes = 1 << (size - 1).bit_length()
    report = checked_circuits(identity(size), np.eye(size), {'construction_plan_size': codes ** 3})
    assert not report['selectionNotFinished'], report['warnings']


@pytest.mark.parametrize('size', (2, 3, 4, 5))
def test_nonrational_matrix_absence_is_not_a_resource_decline(size):
    report = checked_circuits(identity(size, 'sqrt(2)'), np.sqrt(2) * np.eye(size))
    assert not report['selectionNotFinished'], report['warnings']


@pytest.mark.parametrize('size', (2, 3, 4, 5))
def test_parametric_matrix_absence_is_not_a_resource_decline(size):
    report = report_at('param N >= 1\n' + identity('N'), {'N': size})
    assert not report['selectionNotFinished'], report['warnings']


@pytest.mark.parametrize('size', (3, 4, 5))
@pytest.mark.parametrize('limits', ({'attempt_steps': 0}, {'attempt_steps': 1}, {'candidates_per_class': 1}))
def test_metered_stops_and_caps_report_the_unfinished_attempts(size, limits):
    source = diagonal(size)
    report = checked_circuits(source, np.diag(np.arange(1, size + 1)), limits)
    assert report['selectionNotFinished']
    assert any(w['code'] == 'selection' for w in report['warnings'])


@pytest.mark.parametrize('bits', (4, 8))
def test_a_decline_without_a_metered_stop_still_records_an_attempt(bits):
    source = diagonal(4) + ' + [| [i == 0 and j == 1] | i, j : Range 4 |]'
    want = np.diag(np.arange(1, 5)).astype(float)
    want[0, 1] = 1
    ordinary = compiled(source)
    limited = checked_circuits(source, want, {'number_bits': bits})
    missing = missing_candidates(limited, ordinary)
    assert missing, 'the fixture must lose a candidate under its arithmetic limit'
    assert limited['selectionNotFinished'], missing


def certification_text(report):
    return trace_stages.explain(trace_stages.Stages(name='diagonal.mb', written='', expanded='', typed='', core='',
                                                   cut='', normal='', report=report, qasm=None))


def test_the_cut_at_the_least_compilation_budget_is_reported_where_it_fell_and_never_by_the_certificate():
    """At the least compilation budget that gives a result, the compilation_steps cut is reported by the stage the
    budget ran out in, naming the budget once: a selection attempt cut, or the priced result's decimal display cut
    short (which of the two the least budget meets depends on the order of the last charges); the certificate is
    never stopped by it, and its proof and text are the ordinary compile's."""
    source = diagonal(4)
    ordinary = compiled(source)
    assert ordinary['frontier'][0]['lo']['decimal'] == ['4.000000000']
    refused_steps, priced_steps = 0, ordinary['work']['steps']
    limited = ordinary
    while priced_steps - refused_steps > 1:
        steps = (refused_steps + priced_steps) // 2
        try:
            candidate = compiled(source, {'compilation_steps': steps})
        except compiler.CompilerError as error:
            message = str(error)
            assert not is_compiler_fault(message) and 'Raise compilation_steps' in message, message
            refused_steps = steps
        else:
            limited, priced_steps = candidate, steps

    reported = [stop['advice'] for stop in limited['selectionNotFinished'] if stop['reason'] == 'compilation_steps']
    reported += [warning['message'] for warning in limited['warnings']
                 if warning['code'] == 'pricing' and 'compilation_steps' in warning['message']]
    assert reported and all(r.count('--budget compilation_steps=') == 1 for r in reported), limited['warnings']
    proof = limited['frontier'][0]
    assert proof['lo']['decimal'] == ordinary['frontier'][0]['lo']['decimal']
    assert 'stoppedBy' not in proof['verdicts']
    text = certification_text(limited)
    assert 'no rule of the certificate applies' not in text
    assert 'cut short' not in text


# The varying power must be read to get an entry proof, and a certificate pays for what it reads: with no
# certificate steps no bound is established, and nothing is computed for display after the cut. The stencil's
# entry is read before its first decision, so its entry proof stands at decision_steps = 0.
POWER_DIAGONAL = '[| [i == j] * (1 + 1/2^(i+1))^64 | i, j : Range 4 |]'
CERTIFICATE_CUTS = [
    pytest.param(POWER_DIAGONAL, dict(candidates_per_class=1, certificate_steps_per_size=0),
                 'certificate_steps_per_size', id='before-any-proof'),
    pytest.param(DIRICHLET_STENCIL, dict(attempt_steps=0, decision_steps=0), 'decision_steps', id='after-entry-proof'),
]


def assert_lower_bound_at_cut(report, resource):
    proof = report['frontier'][0]['lo']
    if resource == 'certificate_steps_per_size':
        assert proof['rule'] == [None]
        assert proof['decimal'] == proof['at'] == proof['ball'] == ['unknown']
    else:
        assert Fraction(proof['decimal'][0]) >= 2
        # The trace calculation can establish a stronger bound while the original entry proof remains published.
        proofs = [{'rule': proof['rule'][0], 'decimal': proof['decimal'][0]}, *proof['also'][0]]
        assert any(bound['rule'].startswith('its entry') and bound['decimal'] == '2.000000000'
                   for bound in proofs)


def test_a_bound_shown_under_a_certificate_cut_is_kept_at_every_larger_budget():
    """A lower bound appears at the certificate budget that establishes it and is never lost at a larger one, up to
    the budget that leaves the certificate whole. (A bound computed after the cut is not shown at the
    least budgets, lost at the next ones and shown again later.)"""
    limits = dict(candidates_per_class=1)
    ordinary = compiled(POWER_DIAGONAL, limits)
    norm = Fraction(3, 2) ** 64
    shown = dict.fromkeys(('rule', 'decimal', 'tight'), False)
    for budget in range(ordinary['work']['steps'] + 1):
        report = compiled(POWER_DIAGONAL, limits | dict(certificate_steps_per_size=budget))
        candidate = report['frontier'][0]
        proof, verdicts = candidate['lo'], candidate['verdicts']
        if 'stoppedBy' not in verdicts:
            assert proof == ordinary['frontier'][0]['lo'], budget
            assert 'cut short' not in certification_text(report), budget
            break
        assert verdicts['stoppedBy'] == [['certificate_steps_per_size']], budget
        text = certification_text(report)
        assert 'cut short' in text and 'Raise certificate_steps_per_size' in text, budget
        assert 'no rule of the certificate applies' not in text, budget
        now = dict(rule=proof['rule'] != [None], decimal=proof['decimal'] != ['unknown'],
                   tight=verdicts['tight']['verdict'] == ['yes'])
        assert all(now[field] or not shown[field] for field in shown), (budget, now, shown)
        shown = now
        if now['rule']:
            assert proof['rule'][0].startswith('its entry'), budget
            assert Fraction(proof['at'][0]) == norm, budget
            low, high = map(Fraction, proof['ball'][0][1:-1].split(', '))
            assert low <= norm <= high, budget
        else:
            assert proof['decimal'] == proof['at'] == proof['ball'] == ['unknown'], budget
    else:
        pytest.fail('the certificate stayed cut at every budget up to the whole compilation\'s steps')
    assert all(shown.values()), shown


@pytest.mark.parametrize('source, limits, resource', CERTIFICATE_CUTS)
def test_a_certificate_cut_does_not_claim_no_rule_applies(source, limits, resource):
    ordinary = compiled(source)
    ordinary_bound = ordinary['frontier'][0]['lo']['decimal']
    if resource == 'certificate_steps_per_size':
        norm = Fraction(3, 2) ** 64
        assert norm * (1 - Fraction(1, 10**9)) <= Fraction(ordinary_bound[0]) <= norm
    else:
        assert float(ordinary_bound[0]) > 2
    assert 'cut short' not in certification_text(ordinary)
    limited = compiled(source, limits)
    assert limited['selectionNotFinished'], limited['warnings']
    assert_lower_bound_at_cut(limited, resource)
    text = certification_text(limited)
    assert 'no rule of the certificate applies' not in text
    assert 'cut short' in text


@pytest.mark.parametrize('limits', [None, dict(compilation_steps=960, certificate_steps_per_size=960)])
def test_a_completed_certificate_does_not_report_a_cut(limits):
    report = compiled(diagonal(4), limits)
    assert report['frontier'][0]['lo']['decimal'] == ['4.000000000']
    text = certification_text(report)
    assert 'cut short' not in text
    assert 'σ₁ ≥ lo' in text


# These two plan sizes straddle the former limit on the diagonal's padded register.
# The table remains available at both sizes, even if dense matching is unfinished.
@pytest.mark.parametrize('size', (3, 5, 6, 7))
@pytest.mark.parametrize('fits', (False, True))
def test_a_fixed_diagonal_table_does_not_use_the_dense_plan_limit(size, fits):
    source = diagonal(size)
    ordinary = compiled(source)
    codes = 1 << (size - 1).bit_length()
    limited = checked_circuits(source, np.diag(np.arange(1, size + 1)),
                               {'construction_plan_size': codes * codes if fits else size * size})
    missing = missing_candidates(limited, ordinary)
    assert not missing, missing
    assert any(row['realization'] == 'diagonal⟨table⟩' for row in limited['frontier'])
    if not fits:
        assert limited['selectionNotFinished'], missing


@pytest.mark.parametrize('source, limits, resource', CERTIFICATE_CUTS)
def test_a_certificate_cut_retains_its_reason_even_when_selection_is_incomplete(source, limits, resource):
    limited = compiled(source, limits)
    assert_lower_bound_at_cut(limited, resource)
    assert limited['selectionNotFinished']
    assert limited['frontier'][0]['verdicts']['stoppedBy'] == [[resource]]
    text = certification_text(limited)
    assert 'was cut short' in text
    assert f'Raise {resource}' in text


@pytest.mark.parametrize('size', (2, 3, 4, 5))
def test_identity_matrix_budget_does_not_cover_the_dense_construction(size):
    report = checked_circuits(identity(size), np.eye(size), {'construction_plan_size': size * size})
    assert report['selectionNotFinished']
