"""Every recorded point of the Carleman ladders' frontiers is matched or beaten.

The three LBM Carleman programs of the evaluation at a ladder of sizes through n = 100
(tests/carleman_ladder_frontiers.json: each member's exact α and α·(T + R), T, R, qubits and whether it is efficient,
as an earlier build compiled them). A recorded point is kept when some member now matches or beats it in the order the
published frontier is judged in (tools/frontier_order.py), compared exactly by the record judge
(tools/compare_builds_judge.py): no larger in α, α·(T + R) and qubits, and efficient where the point was. A point that
only trades T against R at a larger α·(T + R) is no published point, so its absence is no loss. A better frontier
passes; a lost point fails.

Why these sizes: the ladder reaches sizes between and beyond the evaluation's own, where a class can hold members the
evaluation's sizes never meet."""
import functools
import json
from pathlib import Path

import mpmath
import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import compare_builds_judge as judge
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir
from qasm_exact import DIGITS, settled, value

ROOT = Path(__file__).resolve().parent.parent
RECORD = json.loads(Path(__file__).with_name('carleman_ladder_frontiers.json').read_text())


def point(member):
    """A member's price: its exact α and α·(T + R) (None where it carries none), T, R, qubits, and whether it is
    efficient."""
    cost = (member.get('alphaCost') or {}).get('at')
    return [member['alpha']['at'][0], cost[0] if cost else None,
            *(member[count]['at'][0] for count in ('t', 'r', 'qubits')), bool(member['efficient'])]


def judged(price):
    """A recorded or present price as the record judge reads a member at one size."""
    alpha, alpha_cost, t, r, qubits, efficient = price
    return judge.priced(alpha, t, r, qubits, efficient, alpha_cost)


def keeps(now, recorded):
    """Whether the member `now` matches or beats the recorded point."""
    if 'unknown' in now[:5] or 'unknown' in recorded[:5]:
        return now[:5] == recorded[:5] and (now[5] or not recorded[5])
    return judge.beats(judged(now), judged(recorded)) is True


@functools.cache
def evaluated(text):
    """A recorded exact value's text, evaluated by the tests' own reader (tests/qasm_exact.py, mpmath at rising
    precision: no code shared with the compiler or the record judge)."""
    return settled(lambda: value(text)).real


def independent_order(left, right):
    """-1, 0 or 1: two recorded exact values ordered by their evaluations, equal within DIGITS digits."""
    a, b = evaluated(left), evaluated(right)
    if abs(a - b) <= max(mpmath.mpf(1), abs(a), abs(b)) * mpmath.mpf(10) ** -DIGITS:
        return 0
    return -1 if a < b else 1


def judged_values(price):
    """A recorded price's judged coordinates, by the independent reading: efficiency, α, α·(T + R) (from T and R where
    the price carries none), qubits."""
    alpha, alpha_cost, t, r, qubits, efficient = price
    return efficient, alpha, alpha_cost or f'({alpha}) * ({int(t) + int(r)})', int(qubits)


def independently_keeps(now, recorded):
    """Whether `now` matches or beats `recorded` in the published frontier's order, decided without the record judge:
    efficient where it is, no larger in α, α·(T + R) and qubits."""
    (now_efficient, *now_values), (old_efficient, *old_values) = judged_values(now), judged_values(recorded)
    return ((now_efficient or not old_efficient) and now_values[2] <= old_values[2] and
            all(independent_order(a, b) <= 0 for a, b in zip(now_values[:2], old_values[:2])))


def same_place(left, right):
    """Whether two prices are equal in every judged coordinate (efficiency, α, α·(T + R), qubits), by the independent
    reading."""
    (a_efficient, *a), (b_efficient, *b) = judged_values(left), judged_values(right)
    return (a_efficient == b_efficient and a[2] == b[2] and
            all(independent_order(x, y) == 0 for x, y in zip(a[:2], b[:2])))


def lost(frontier, recorded):
    """The recorded points no member of `frontier` (points) matches or beats."""
    return [old for old in recorded if not any(keeps(new, old) for new in frontier)]


def frontier(program, consts, n):
    core = core_mlir.program(marble.check_file(ROOT / program))
    return [point(m) for m in json.loads(compiler.compile(core, {'n': [str(n)]}, consts, False, False, False)[0])[
        'frontier']]


@pytest.mark.parametrize('program, consts, n, recorded', RECORD['frontiers'],
                         ids=[f'{Path(p).stem} n={n}' for p, _, n, _ in RECORD['frontiers']])
def test_every_recorded_point_is_matched_or_beaten(program, consts, n, recorded):
    now = frontier(program, consts, n)
    assert not lost(now, recorded), (lost(now, recorded), now)


def published(recorded):
    """The recorded points no other recorded point of the same frontier beats, decided without the record judge
    (independently_keeps): the points a frontier must keep (of two equal points, the first)."""
    return [p for i, p in enumerate(recorded)
            if not any(j != i and independently_keeps(q, p) and not (independently_keeps(p, q) and j > i)
                       for j, q in enumerate(recorded))]


@pytest.mark.parametrize('program, consts, n, recorded', RECORD['frontiers'],
                         ids=[f'{Path(p).stem} n={n}' for p, _, n, _ in RECORD['frontiers']])
def test_a_frontier_short_of_any_published_point_would_fail(program, consts, n, recorded):
    """The oracle's own fault check: each point the recorded frontier publishes, taken out with every point equal to
    it in the judged coordinates, is reported lost; which points those are is decided without the oracle, so that an
    oracle that hides a loss cannot also choose not to be asked about it."""
    points = published(recorded)
    assert points
    for point_out in points:
        damaged = [p for p in recorded if not same_place(p, point_out)]
        assert point_out in lost(damaged, recorded), point_out


def test_a_loss_below_the_decimals_resolution_is_a_loss():
    """α 1 and 1 + 2^-80 print the same decimal; the larger loses the smaller, exactly."""
    smaller = ['1', None, '4', '0', '4', True]
    larger = ['1 + 1/1208925819614629174706176', None, '4', '0', '4', True]
    assert lost([larger], [smaller]) == [smaller]
    assert not lost([smaller], [larger])


def test_alpha_cost_is_compared_in_exact_integers():
    """α·(T + R) at 10^29 and 10^29 + 1 differ by one, which a 28-digit decimal product would round away."""
    t = 10 ** 29
    assert not keeps(['1', None, str(t + 1), '0', '4', True], ['1', None, str(t), '0', '4', True])
    assert keeps(['1', None, str(t), '0', '4', True], ['1', None, str(t + 1), '0', '4', True])


# Two prices incomparable by construction: the first has the smaller α (1 against 2), the second the smaller
# α·(T + R) (0 against 2); both efficient, at 4 qubits.
INCOMPARABLE = [['1', None, '2', '0', '4', True], ['2', None, '0', '0', '4', True]]


def test_the_fault_check_fails_with_an_oracle_that_keeps_everything(monkeypatch):
    """The damaged frontier is found without the oracle, so an oracle that keeps everything fails the fault check."""
    import test_carleman_ladder_frontiers as ladder

    monkeypatch.setattr(ladder, 'keeps', lambda now, old: True)
    with pytest.raises(AssertionError):
        ladder.test_a_frontier_short_of_any_published_point_would_fail('synthetic', {}, 3, INCOMPARABLE)


@pytest.mark.parametrize('hidden', [0, 1])
def test_the_fault_check_fails_with_an_oracle_that_hides_one_loss(monkeypatch, hidden):
    """An oracle that wrongly says the other point beats one of two incomparable points (and is right everywhere else)
    hides that point's loss; the points the fault check takes out are chosen without the oracle, so it is still asked
    about that one, and fails."""
    import test_carleman_ladder_frontiers as ladder

    covered, other = INCOMPARABLE[hidden], INCOMPARABLE[1 - hidden]
    right = ladder.keeps
    assert not right(other, covered) and not right(covered, other)
    monkeypatch.setattr(ladder, 'keeps', lambda now, old: (now == other and old == covered) or right(now, old))
    with pytest.raises(AssertionError):
        ladder.test_a_frontier_short_of_any_published_point_would_fail('synthetic', {}, 3, INCOMPARABLE)
