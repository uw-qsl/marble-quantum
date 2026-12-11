import pytest

import marble_quantum as marble
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir
from simulated import EXPLORATION_SIDES, applied, costs, number, report
from test_rule_work import assert_linear_work
import work_measure


def diagonal_power(exponent, base='i'):
    return f'param N >= 2\n[| [i == j] * {base}^{exponent} | i, j : Range N |]\n'


@pytest.mark.parametrize('base', ['i', '(i + 1)', '(j + 1)'])
@pytest.mark.parametrize('exponent', [2, 3, 100_000, 100_001, 2**17 + 1, 2**20 + 1, 2**31 + 1, 2**32 + 1,
                                      10**12, 10**30, 2**100 + 1])
def test_a_positive_literal_power_splits_in_two(exponent, base):
    written, applications = applied(diagonal_power(exponent, base), 'diagonal factors')
    assert applications == 1
    assert written.count('marble.matmul') == 1
    if exponent > 3:
        assert str(exponent // 2) in written
        assert str((exponent + 1) // 2) in written


@pytest.mark.parametrize('base', ['(i + 1)', '(j + 1)'])
@pytest.mark.parametrize(('exponent', 'value'), [('2 * 2', 4), ('6 - 2', 4), ('12 / 3', 4), ('1 + 1', 2),
                                                ('2 - 1', 1), ('N + N', None), ('9 / 2', None)])
def test_a_closed_integer_exponent_is_read_by_value(exponent, value, base):
    written, applications = applied(diagonal_power(f'({exponent})', base), 'diagonal factors')
    expected = int(value is not None and value >= 2)
    assert applications == expected
    assert written.count('marble.matmul') == expected
    if expected and value > 3:
        assert f'^{value // 2}' in written.replace(' ', '')


def test_large_literal_powers_finish_and_work_scales_with_the_exponent_bit_length():
    baseline = None
    for digits in range(3, 31, 3):
        exponent = 10**digits
        out = report(diagonal_power(exponent), {'N': 2})
        assert 'explorationStopped' not in out and not out.get('explorationNotFinished'), (exponent, out['work'])
        bits, steps = exponent.bit_length(), work_measure.work(out)
        if baseline is None:
            baseline = steps, bits
        first_steps, first_bits = baseline
        assert steps * first_bits <= 2 * first_steps * bits, (exponent, out['work'])


def power_split_work(source):
    core = core_mlir.program(marble.check_source(source))
    rule = 'diagonal factors'
    assert compiler.apply_rule(core, rule)[1] == 1
    low, high = 0, math.Budget().compilation_steps
    while low + 1 < high:
        middle = (low + high) // 2
        try:
            written = compiler.apply_rule(core, rule, math.Budget(compilation_steps=middle))
        except compiler.CompilerError as error:
            assert 'compilation_steps' in str(error), str(error)
            low = middle
        else:
            assert written[1] == 1
            high = middle
    return high


@pytest.mark.parametrize('base', ['i', '(i + 1)', '(j + 1)'])
def test_large_literal_powers_split_with_work_linear_in_exponent_bit_length(base):
    widths = (10, 20, 32, 40, 55, 70, 85, 100)
    steps = [power_split_work(diagonal_power(2**width + 1, base)) for width in widths]
    assert_linear_work(widths, steps)


@pytest.mark.parametrize('exponent', [100_001, 10**12, 10**30])
def test_large_literal_powers_preserve_the_guarded_frontier(exponent):
    source = diagonal_power(exponent)
    out = report(source, {'N': 2})
    guarded = report(source, {'N': 2}, without=EXPLORATION_SIDES)
    assert 'explorationStopped' not in out and not out.get('explorationNotFinished')
    guarded_only = report(source, {'N': 2}, without=('diagonal factors',))
    for disabled in (guarded, guarded_only):
        assert disabled['frontier']
        for before in disabled['frontier']:
            assert any(
                after['alpha']['at'] == before['alpha']['at']
                and all(new <= old for new, old in zip(costs(after), costs(before), strict=True))
                and number(after['gates']) <= number(before['gates'])
                for after in out['frontier']
            ), (exponent, out['frontier'], before)


@pytest.mark.parametrize('exponent', [0, 1, 'N'])
def test_an_exponent_without_two_literal_halves_stays_whole(exponent):
    assert applied(diagonal_power(exponent), 'diagonal factors')[1] == 0


def test_a_small_even_power_of_a_signed_weight_keeps_its_exact_norm():
    source = 'param n\n[| [i == j] * (2 * i - 2^n + 1)^16 | i, j : Qubits n |]\n'
    out = report(source, {'n': 4})
    assert 'explorationStopped' not in out and not out.get('explorationNotFinished')
    assert min(int(member['alpha']['at'][0]) for member in out['frontier']) == 15**16
    assert all(member['verdicts']['tight']['verdict'] == ['yes'] for member in out['frontier'])
