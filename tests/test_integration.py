"""The integration oracle (integration.py) on its corpus (tests/integration_cases). The slice, run by the check: every
regression case (a fixed bug, or a case marked xfail that is not yet), the oracle's own faults (a
tampered report or file is caught), and the base and contexts of the samples marked @slice at the domain's minimum.
`corpus`: all samples times contexts times sizes, which the slice leaves out. Work, not time, is asserted."""
import pytest

import integration
import integration_cases as K
import integration_contexts as X
import marble_quantum as marble
from marble_quantum._native import compiler

REGRESSIONS = K.regressions()
SLICE = [c for c in K.cases('sample_') if 'slice' in c.settings]


def param(case):
    return pytest.param(case, id=case.name, marks=[pytest.mark.xfail(strict=False, reason=case.xfail)] if case.xfail else [])


@pytest.mark.parametrize('case', [param(c) for c in REGRESSIONS])
def test_a_regression_case(case):
    """Each bug found, as the oracle checks it; an xfail case in a process of its own (a
    crash of the compiler is then a failure of the case)."""
    if case.xfail:
        K.run_apart(case)
        return
    result = K.run(case)
    assert result is None or result.compared or result.refused, 'nothing was checked'


@pytest.mark.parametrize('case', SLICE, ids=lambda c: c.name)
def test_a_sample_and_its_contexts_at_the_minimum(case):
    sizes = X.sizes(case.source)[:1]
    variants = X.contexts(case.source)
    assert len(variants) >= 4, 'the contexts of a square program'
    compared = integration.check(case.source, sizes, case.consts(), refuses='').compared
    for name, text in variants:
        compared += integration.check(text, sizes, case.consts(), refuses='').compared
    assert compared


@pytest.mark.corpus
@pytest.mark.parametrize('case', K.cases('sample_'), ids=lambda c: c.name)
def test_every_sample_in_every_context_at_every_size(case):
    for text in [case.source, *(t for _, t in X.contexts(case.source))]:
        integration.check(text, X.sizes(case.source), case.consts(), refuses='')


# the oracle's own faults: each claim it checks is caught when it is false
SOURCE = '[| [i == j] * (i + 1) | i, j : Range 4 |]\n'


def tampered(monkeypatch, edit):
    """integration.compile_point with `edit(report, files)` applied to what the compiler gave."""
    real = integration.compile_point

    def compile_point(*args, **kwargs):
        report, files = real(*args, **kwargs)
        edit(report, files)
        return report, files
    monkeypatch.setattr(integration, 'compile_point', compile_point)


def swapped(report, files, old, new):
    for name, text in files.items():
        files[name] = text.replace(old, new, 1) if old in text else text


@pytest.mark.parametrize('edit, claim', [
    (lambda r, f: swapped(r, f, 'ry(', 'ry(1.0+'), 'block'),
    (lambda r, f: r['circuits'][0]['afterPasses'].update(qubits=r['circuits'][0]['afterPasses']['qubits'] + 1), 'qubits'),
    (lambda r, f: r['circuits'][0]['afterPasses'].update(t=r['circuits'][0]['afterPasses']['t'] + 1), '(T, R)'),
    (lambda r, f: r['circuits'][0]['layout'].update(rows=r['circuits'][0]['layout']['rows'][:-1]), 'layout'),
    (lambda r, f: r['frontier'][0]['lo'].update(ball=['[1000, 1000]']), 'lo'),
    (lambda r, f: r['frontier'][0].update(alpha={**r['frontier'][0]['alpha'], 'decimal': ['0.5']}, lo={
        **r['frontier'][0]['lo'], 'ball': ['[0, 0]']}), 'below sigma_1'),
], ids=['angle', 'qubits', 'counts', 'layout', 'lower bound', 'alpha below sigma_1'])
def test_a_false_claim_is_caught(monkeypatch, edit, claim):
    tampered(monkeypatch, edit)
    with pytest.raises(integration.Violation, match=claim):
        integration.check(SOURCE, [{}], refuses='')


def test_a_claim_at_another_target_is_caught(monkeypatch):
    """The sizes that differ in one parameter compiled together: a false lo at the second target alone is caught (a
    claim from a threshold, wrong at a size the compilation at one size never sees)."""
    def edit(report, files):
        if len(report['targets']) > 1:
            report['frontier'][0]['lo']['ball'][-1] = '[1000, 1000]'
    tampered(monkeypatch, edit)
    with pytest.raises(integration.Violation, match=r"N in \['2', '3'\]: target \{'N': 3\}: .*lo 1000"):
        integration.check('param N >= 1\n[| [i == j] * (i + 1) | i, j : Range N |]\n', [{'N': 2}, {'N': 3}], refuses='')


@pytest.mark.parametrize('scale', ['9264066937 / 67108864', '1 / 3', '123456789012 / 7'])
def test_alpha_is_read_to_its_significant_digits(scale):
    """alpha is printed to ten significant digits: 138.0453547 for 138.04535473..., below sigma_1 by 4e-8, which an
    absolute slack of 1e-9 read as a violation (every alpha past 10)."""
    assert integration.check(f'[| ({scale}) * [i == j] | i, j : Range 2 |]\n', [{}]).says('sigma_1')


def test_a_refusal_is_allowed_only_where_the_case_says(monkeypatch):
    def refuse(*_, **__):
        raise compiler.CompilerError('error: the thing is refused')
    monkeypatch.setattr(integration, 'compile_point', refuse)
    with pytest.raises(integration.Violation, match='unexpected refusal'):
        integration.check(SOURCE, [{}])
    assert integration.check(SOURCE, [{}], refuses='refused').refused


def test_an_internal_error_is_never_a_refusal(monkeypatch):
    def broken(*_, **__):
        raise compiler.CompilerError('internal error: ...')
    monkeypatch.setattr(integration, 'compile_point', broken)
    with pytest.raises(integration.Violation, match='internal error'):
        integration.check(SOURCE, [{}], refuses='')


def test_the_contexts_add_controls_and_phases():
    names = [n for n, _ in X.contexts('param n >= 1\n[| [i == j] | i, j : Qubits n |]\n')]
    assert names == list(X.VARIANTS)
    assert X.contexts('param n >= 1\n[| [i == j] | i : Qubits n, j : Qubits 1 |]\n') == []  # not square
    assert X.contexts('[| 1 | i, j : Range 2 |]\ndef f = 1\n') == []  # the last line is no expression


def test_the_sizes_hold_a_modulus_that_is_not_a_power_of_2_and_a_large_target():
    source = 'param N >= 2\n[| [i == (j + 1) mod N] | i, j : Range N |]\n'
    points = X.sizes(source, large=20)
    assert points[:2] == [{'N': 2}, {'N': 3}] and {'N': 5} in points and points[-1] == {'N': 2 ** 20}
    assert marble.check_source(source).domain().minima == {'N': 2}
