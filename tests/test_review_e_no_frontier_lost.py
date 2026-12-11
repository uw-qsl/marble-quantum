"""No recorded frontier point is lost on products of interval partitions.

review_e_d8397445_frontiers.json holds the recorded per-size frontier (every point, efficient or
not) for the literal and ordered partition families and for neighbours a person would write: a polynomial or a bracket
beside the partitions, a shift map, a one-sided (rank-one) product, sign partitions. Each recorded point must be
matched or beaten under the ladder's key (α, α·(T + R), qubits) by the current frontier. A check of efficient
points only would not see every point."""
import json
from decimal import Decimal
from pathlib import Path

import pytest

from simulated import report

RECORDED = json.loads((Path(__file__).parent / 'review_e_d8397445_frontiers.json').read_text())


def key(point):
    alpha = Decimal(point['alpha'])
    return alpha, alpha * (point['t'] + point['r']), point['qubits']


@pytest.mark.parametrize('name', sorted(RECORDED))
def test_every_base_frontier_point_is_matched_or_beaten(name):
    case = RECORDED[name]
    num = lambda v: int(v['at'][0]) if isinstance(v, dict) else int(v)  # noqa: E731
    today = [{'alpha': r['alpha']['decimal'][0], 't': num(r['t']), 'r': num(r['r']), 'qubits': num(r['qubits'])}
             for r in report(case['source'], case['sizes'])['frontier']]
    lost = [p for p in case['points']
            if not any(all(a <= b for a, b in zip(key(q), key(p), strict=True)) for q in today)]
    assert not lost, [(p['alpha'][:12], p['t'], p['r'], p['qubits'], p['realization'][:80]) for p in lost]
