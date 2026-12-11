"""tools/ab_frontier.py, the A/B of the headlines over the corpus and the eval: a worker's record of one program (both
headlines' numbers at each size), and the diff of two runs (better, worse, the same; a compile that slowed)."""
import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import ab_frontier
import pytest

ROOT = Path(__file__).resolve().parent.parent

WORKER_SECONDS = 120  # one corpus program's three compiles, lowering off (L01's take milliseconds)


def test_a_worker_records_both_headlines_at_each_size():
    env = dict(os.environ)
    if env.get('MARBLE_NATIVE'):  # absolute: the worker runs in frontend/ (the faults' run names it from the root)
        env['MARBLE_NATIVE'] = str(Path(env['MARBLE_NATIVE']).resolve())
    done = subprocess.run([sys.executable, str(ROOT / 'tools' / 'ab_frontier.py'), 'one', 'corpus', 'L01'],
                          capture_output=True, text=True, cwd=ROOT / 'frontend', env=env, timeout=WORKER_SECONDS)
    assert done.returncode == 0, done.stderr[-2000:]
    record = json.loads(done.stdout.strip().splitlines()[-1])
    assert record['name'] == 'corpus:L01' and len(record['sizes']) == 3
    for size in record['sizes']:
        assert {'least α', 'least α·(T + R)'} <= set(size) and size['least α']['alpha'] == '1.000000000'


def test_the_diff_tells_better_worse_and_the_same(tmp_path, capsys):
    same = {'realization': 'y', 'alpha': '2', 'lo': '2', 't': '4', 'r': '0', 'qubits': '2', 'alphaCost': '8'}

    def run(alpha: str, seconds: float) -> list:
        head = {'realization': 'x', 'alpha': alpha, 'lo': 'unknown', 't': '4', 'r': '0', 'qubits': '2',
                'alphaCost': 'unknown' if alpha == 'unknown' else str(4 * float(alpha))}
        return [{'name': 'corpus:A', 'sizes': [{'size': {}, 'seconds': seconds, 'least α': head,
                                                'least α·(T + R)': head}]},
                {'name': 'corpus:B', 'sizes': [{'size': {}, 'seconds': 1.0, 'least α': same, 'least α·(T + R)': same}]}]
    a, b, c = tmp_path / 'a.json', tmp_path / 'b.json', tmp_path / 'c.json'
    a.write_text(json.dumps(run('3', 1.0)))
    b.write_text(json.dumps(run('2', 1.0)))
    c.write_text(json.dumps(run('4', 9.0)))
    ab_frontier.diff(str(a), str(b))
    assert 'better 2, worse 0, identical 2, failed 0' in capsys.readouterr().out
    ab_frontier.diff(str(a), str(c))
    out = capsys.readouterr().out
    assert 'better 0, worse 2, identical 2, failed 0' in out and 'SLOWER corpus:A' in out
    # a value that becomes unknown is worse, one that becomes known better; a program failed on both is reported
    unknown = run('unknown', 1.0)
    d = tmp_path / 'd.json'
    d.write_text(json.dumps(unknown + [{'name': 'corpus:C', 'failed': 'past 600 s'}]))
    a.write_text(json.dumps(run('3', 1.0) + [{'name': 'corpus:C', 'failed': 'past 600 s'}]))
    ab_frontier.diff(str(a), str(d))
    out = capsys.readouterr().out
    assert 'better 0, worse 2, identical 2, failed 1' in out and 'FAILED corpus:C' in out
    ab_frontier.diff(str(d), str(a))
    assert 'better 2, worse 0' in capsys.readouterr().out


@pytest.mark.parametrize("alpha, cost", [("4", 4), ("2/3", 7), ("1.25", 0)])
def test_number_reads_priced_factors(alpha, cost):
    assert ab_frontier.number(f"({alpha}) * {cost}") == Fraction(alpha) * cost
    assert ab_frontier.number(f"(unknown) * {cost}") is None
