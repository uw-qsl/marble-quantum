"""A log of powers is its exponents' multiples on the form (ExactExprs::log): log 3^N is N·log 3 at every N, so its
work does not move with N; and a number the program's sums make is tested for a power in near-linear work (FLINT's
test is quadratic). Values against mpmath; each expected value derived by hand."""
import json

import mpmath as mp
import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

mp.mp.dps = 50

# by hand: 10^N = 2^N·5^N and (6/4)^N = (3/2)^N; 2·3^N/5 has log(2/5) + N·log 3; 3^(N + i) on the diagonal
PROGRAMS = [
    ('log(3^N)', lambda n, i: n * mp.log(3)),
    ('log(10^N)', lambda n, i: n * mp.log(10)),
    ('log(6^N / 4^N)', lambda n, i: n * mp.log(mp.mpf(3) / 2)),
    ('log(2 * 3^N / 5)', lambda n, i: mp.log(mp.mpf(2) / 5) + n * mp.log(3)),
    ('log(3^(N + i))', lambda n, i: (n + i) * mp.log(3)),
]


def source(body, extent=2):
    return f'param N\n[| [i == j] * {body} | i, j : Range {extent} |]\n'


def compiled(text, n):
    core = core_mlir.program(marble.check_source(text))
    report, _, _, failed = compiler.compile(core, {'N': [str(n)]}, {}, False, False, True)
    assert not failed
    return json.loads(report)


def alpha_of(report):
    return mp.mpf(report['frontier'][0]['alpha']['decimal'][0])


@pytest.mark.parametrize('body, want', PROGRAMS, ids=[p[0] for p in PROGRAMS])
def test_a_log_of_powers_costs_the_same_at_every_size(body, want):
    steps = {}
    for k in (16, 20, 40, 100):
        report = compiled(source(body), 2 ** k)
        assert all(not c.get('refusal') for c in report['circuits']), report['circuits']
        steps[k] = report['work']['steps']
        top = max(abs(want(2 ** k, i)) for i in range(2))
        assert abs(alpha_of(report) - top) <= 1e-9 * top, (k, alpha_of(report), top)
    if body == 'log(3^(N + i))':
        # The old allowance for growth was 10% of 659 steps, including a fixed loader estimate.
        # Here the upper half must stay within that rate, with total work below the old first sample.
        old_first_sample = 659
        assert max(steps.values()) < old_first_sample, steps
        assert (steps[100] - steps[40]) * (100 - 16) <= (old_first_sample // 10) * (100 - 40), steps
    else:
        assert max(steps.values()) <= 1.1 * min(steps.values()), steps


@pytest.mark.parametrize('body, want', PROGRAMS, ids=[p[0] for p in PROGRAMS])
def test_a_log_of_powers_circuit_is_its_matrix(body, want):
    core = core_mlir.program(marble.check_source(source(body)))
    report, runs, _ = compiler.simulate_columns(core, {'N': ['5']}, {}, [0, 1], frontier='')
    report = json.loads(report)
    alpha = alpha_of(report)
    for entry, run in zip(report['circuits'], runs):
        assert not entry.get('refusal'), entry['refusal']
        assert not run[3], run[3]
        for col, nonzeros in enumerate(run[2]):
            got = sum(amplitude for row, amplitude in nonzeros if row == col) * complex(alpha)
            expected = complex(want(5, col))
            assert abs(got - expected) <= 1e-8 * abs(expected), (col, got, expected)


def test_a_sums_log_is_tested_for_a_power_in_near_linear_work():
    """3^N + 2 is a number the program's sum makes, no power: GMP's test rejects it at once, charged by its size; four
    times the bits charge at most about four times the steps (building 3^N, then the test)."""
    steps = {}
    for k in (16, 18, 20):
        report = compiled(source('log(3^N + 2)'), 2 ** k)
        steps[k] = report['work']['steps']
        want = 2 ** k * mp.log(3)  # + 2·3^(−N), past every digit printed
        assert abs(alpha_of(report) - want) <= 1e-9 * want
    assert steps[20] <= 6 * steps[18] and steps[18] <= 6 * steps[16], steps


@pytest.mark.parametrize('body, want', [
    ('log(3^65536)', 65536 * mp.log(3)),
    ('log(3^65536 / 2^65536)', 65536 * mp.log(mp.mpf(3) / 2)),
    ('log(64 / 27)', 3 * mp.log(mp.mpf(4) / 3)),
    ('log(3^65536 + 2)', 65536 * mp.log(3)),
], ids=['3^65536', '(3/2)^65536', '64/27', '3^65536 + 2'])
def test_a_written_powers_log_has_its_value(body, want):
    core = core_mlir.program(marble.check_source(f'[| [i == j] * {body} | i, j : Range 2 |]\n'))
    report, _, _, failed = compiler.compile(core, {}, {}, False, False, True)
    report = json.loads(report)
    assert not failed and all(not c.get('refusal') for c in report['circuits'])
    assert abs(alpha_of(report) - want) <= 1e-9 * want
