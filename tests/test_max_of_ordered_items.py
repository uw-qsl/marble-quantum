"""A maximum of items one of which is the greatest at every size is that item, in the report's formulas and at each
size: a diagonal whose entries are f(N) and f(N) + c has alpha (and its lower bound) the larger entry, written with no
max, its bound tight, at a cost that does not follow N (found on log(3^(N + i)), whose alpha stayed
max(N log 3, (1 + N) log 3): each size then decided the max again by digits, in work that rose where N passed the
precision of a double, of 64 bits and of 256, and the tight verdict was unknown)."""
import json
import math

import mpmath as mp
import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

mp.mp.dps = 40

# each body with its larger entry (the one at i = 1), computed here to 40 digits
LARGER = {
    'log(3^(N + i))': lambda n: (n + 1) * mp.log(3),
    '(N + i) * log(3)': lambda n: (n + 1) * mp.log(3),
    '(N + i) * 2': lambda n: mp.mpf(2 * n + 2),
    '(N + i) * sqrt(2)': lambda n: (n + 1) * mp.sqrt(2),
    '(N + i) * pi': lambda n: (n + 1) * mp.pi,
    '(N + 2 * i) * log(3)': lambda n: (n + 2) * mp.log(3),
    'log(3) * N + log(3) * i': lambda n: (n + 1) * mp.log(3),
    'log(3^(N + i)) + 1': lambda n: (n + 1) * mp.log(3) + 1,
}
BODIES = list(LARGER)


def head(body, k):
    core = core_mlir.program(marble.check_source(f'param N\n[| [i == j] * ({body}) | i, j : Range 2 |]\n'))
    report = json.loads(compiler.compile(core, {'N': [str(2 ** k)]}, {}, False, False, False)[0])
    return report['frontier'][0], report['work']['steps']


@pytest.mark.parametrize('body', BODIES)
def test_alpha_is_the_larger_entry_and_tight(body):
    for k in (2, 16, 40, 60, 100, 300):
        member, _ = head(body, k)
        assert 'max' not in member['alpha']['expression'], (k, member['alpha']['expression'])
        assert member['lo']['at'] == member['alpha']['at'], (k, member['lo'], member['alpha']['at'])
        want = LARGER[body](2 ** k)
        assert abs(mp.mpf(member['alpha']['decimal'][0]) - want) <= mp.mpf('1e-8') * want, (k, member['alpha'])
        assert member['verdicts']['tight']['verdict'] == ['yes'], (k, member['verdicts']['tight'])


@pytest.mark.parametrize('body', BODIES)
def test_its_work_grows_at_most_with_the_sizes_bits(body):
    """From N = 2^16 to 2^300 (a size no double holds, past the first two enclosures' precisions) the steps grow with
    the numbers' lengths alone: an order of at most 0.25 in the bit length, the growth targets' bound for polylog
    work."""
    steps = {k: head(body, k)[1] for k in (16, 300)}
    assert math.log(steps[300] / steps[16]) <= 0.25 * math.log(300 / 16), steps
