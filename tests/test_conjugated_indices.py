"""Conjugating an Index preserves its value and produces a scalar in a Value power.

Decision 227 changes the conjugate's sort, never a value: an entry that conjugates an Index, whole or inside a sum, a
product or a bracket's weight, keeps every frontier point and every decided verdict of the same entry without conj."""
import json

import marble_quantum as marble
import pytest
from compare_builds_judge import beats, describe, normal_member
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir
from qasm_sim import block


AXES = {'i': lambda i, j: i, 'j': lambda i, j: j, 'i + j': lambda i, j: i + j, 'j - i': lambda i, j: j - i}


@pytest.mark.parametrize('base', [2, 3, -2])
@pytest.mark.parametrize('axis', list(AXES))
def test_conjugating_an_index_preserves_value_power_in_the_circuit(base, axis):
    body = f'({base})^(conj({axis}) - 1)'
    program = marble.check_source(f'[| {body} | i, j : Range 2 |]')
    report, files, diagnostics, failed = compiler.compile(core_mlir.program(program))
    assert not failed, diagnostics
    result = json.loads(report)
    assert result['circuits']
    for circuit in result['circuits']:
        assert circuit['refusal'] is None
        point = next(p for p in result['frontier'] if p['headline'] in (circuit['headline'], 'both'))
        alpha = float(circuit['writtenInstead']['alpha'] if circuit['writtenInstead'] else point['alpha']['decimal'][0])
        encoded = block(dict(files)[circuit['file']]) * alpha
        for i in range(2):
            for j in range(2):
                exponent = AXES[axis](i, j) - 1
                assert encoded[i, j] == pytest.approx(base ** exponent, abs=1e-9), body


def _ir(source):
    return core_mlir.program(marble.check_source(f'param N >= 2\n{source}'))


def _members(core, size):
    result, _, diagnostics, failed = compiler.compile(core, {'N': [str(size)]}, lower=False)
    assert not failed, diagnostics
    return [normal_member(m, 0) for m in json.loads(result)['frontier']]


def _decided(members, kind):
    return {m['verdicts'][kind]['verdict'] for m in members} & {'yes', 'no'}


def _assert_keeps(control, subject, sizes):
    original, conjugate = _ir(control), _ir(subject)
    for size in sizes:
        candidates = _members(conjugate, size)
        written = _members(original, size)
        for point in written:
            assert any(beats(c, point) for c in candidates), (
                f'At N={size}, preserve the frontier for {subject}. Missing {describe(point)}.')
        for kind in ('bounded', 'tight'):
            assert _decided(written, kind) <= _decided(candidates, kind), (
                f'At N={size}, keep the {kind} verdict of {control} for {subject}.')


@pytest.mark.parametrize('entry', ['i', 'i mod 3', '-j', 'i + j', 'i + 2 * j'])
@pytest.mark.parametrize('adjoint', [False, True], ids=['conj', 'adjoint'])
def test_conjugating_a_real_index_entry_keeps_its_frontier(entry, adjoint):
    matrix = f'[| {entry} | i, j : Range N |]'
    subject = f"({matrix})'" if adjoint else f'[| conj({entry}) | i, j : Range N |]'
    control = matrix.replace('i, j :', 'j, i :') if adjoint else matrix
    _assert_keeps(control, subject, [2, 3, 4, 8, 16, 32, 1024, 2**100])


# A conjugated Index inside an entry: a summand, a factor, a difference of two, a bracket's weight, a scaled sum. At
# most 2^40: at 2^100 the control i - j itself spends the whole work limit, so both sides would be cut short.
@pytest.mark.parametrize('entry, control', [
    ('conj(i) + 1', 'i + 1'),
    ('conj(i) - conj(j)', 'i - j'),
    ('conj(i + j) * [i == j]', '(i + j) * [i == j]'),
    ('conj(i) * [i == j]', 'i * [i == j]'),
    ('2 * conj(i)', '2 * i'),
    ('-conj(j)', '-j'),
    ('3 * conj(i - 2 * j) + 1', '3 * (i - 2 * j) + 1'),
    ('conj(N - 1 - i) * [i == j]', '(N - 1 - i) * [i == j]'),
])
def test_a_conjugated_index_inside_an_entry_keeps_its_frontier(entry, control):
    _assert_keeps(f'[| {control} | i, j : Range N |]', f'[| {entry} | i, j : Range N |]', [2, 8, 2**40])
