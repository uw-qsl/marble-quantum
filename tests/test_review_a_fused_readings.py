"""Check fused selection on sums with multiple rank-one readings per class."""
import json

import numpy as np
import pytest

from simulated import circuits_match, report, marble, compiler, core_mlir  # simulated first: it installs MARBLE_NATIVE
import growth_targets
import work_measure

LINEAR = 1.1


def summands(m):
    return ' + '.join(f'[| {k + 1} * [i < {k % 7 + 1}] * (j + {k}) | i, j : Range 8 |]' for k in range(1, m + 1)) + '\n'


def want(m):
    return np.array([[sum((k + 1) * (i < k % 7 + 1) * (j + k) for k in range(1, m + 1)) for j in range(8)]
                     for i in range(8)], dtype=complex)


def test_two_summands_with_two_readings_each_are_their_matrix():
    """Passes: every written circuit is the matrix, to the 10 digits of the reported alpha (relative)."""
    core = core_mlir.program(marble.check_source(summands(2)))
    text, runs, _ = compiler.simulate_columns(core, {}, {}, list(range(8)), frontier='⟩')
    parsed, target = json.loads(text), want(2)
    checked = 0
    for entry, run in zip(parsed['circuits'], runs):
        if entry.get('refusal'):
            continue
        mark = entry['headline']
        place = int(mark.split()[1]) if mark.startswith('frontier') else (1 if mark == 'least α·(T + R)' else 0)
        alpha = float(parsed['frontier'][place]['alpha']['decimal'][entry['target']])
        got = np.zeros((8, 8), dtype=complex)
        for col, nonzeros in zip(range(8), run[2]):
            for row, amplitude in nonzeros:
                got[row, col] = alpha * amplitude
        assert np.max(np.abs(got - target)) <= 1e-9 * np.max(np.abs(target)), parsed['frontier'][place]['realization']
        checked += 1
    assert checked


# The summands' readings repeat with period 7 (k % 7): the ladder is in whole periods, so that the upper half is not the
# first repetition's merging of equal readings, which every later period then reuses.
SUMMANDS = (7, 14, 21, 28, 35, 42)


def test_fused_work_is_linear_in_the_summands():
    steps = [(m, work_measure.work(report(summands(m), {}))) for m in SUMMANDS]
    order = growth_targets.order(steps)
    assert order is not None and order <= LINEAR, (steps, order)


def test_fourteen_summands_finish_selection():
    out = report(summands(14), {})
    assert not any(e['reason'] in ('attempt_steps', 'compilation_steps') for e in out['selectionNotFinished']), \
        out['selectionNotFinished']



@pytest.mark.parametrize('scale', [1, 32, -64])
def test_simulation_matches_large_entries_with_rounded_alpha(scale):
    source = f'{scale} * ({summands(2).strip()})'
    circuits_match(source, {}, scale * want(2), frontier='⟩')
