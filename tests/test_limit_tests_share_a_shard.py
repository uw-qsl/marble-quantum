"""The tests that run until a guard stops them (`@pytest.mark.runs_to_its_limit`: a time alarm, the memory net, a budget)
are kept in one shard of check.sh's pool, so that they run one after another, never side by side: each may hold what the
machine allows one process, and the memory net watches one process at a time. Shown on a small suite of its own under
tools/pytest_shard.py, no compiler in it: with the last check's times (which would spread the long ones over the shards)
and without them (every k-th test), every test runs in exactly one shard and the limited ones all in the same one."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SHARDS = 3

SUITE = '''
import pytest

limit = pytest.mark.runs_to_its_limit

@limit
def test_limited_1():
    pass

def test_quick_1():
    pass

@limit
def test_limited_2():
    pass

def test_quick_2():
    pass

@limit
def test_limited_3():
    pass

def test_quick_3():
    pass

def test_quick_4():
    pass

@limit
def test_limited_4():
    pass
'''
# the last check's times: the limited tests are the longest, so time alone would put each in a shard of its own
TIMES = ('{"test_small.py::test_limited_1": 120, "test_small.py::test_limited_2": 110,'
         ' "test_small.py::test_limited_3": 100, "test_small.py::test_limited_4": 90,'
         ' "test_small.py::test_quick_1": 1, "test_small.py::test_quick_2": 2,'
         ' "test_small.py::test_quick_3": 3, "test_small.py::test_quick_4": 4}')


def shard_runs(tmp_path, k, **settings) -> set[str]:
    """The tests that shard k of SHARDS runs under tools/pytest_shard.py with `settings` in the environment."""
    (tmp_path / 'test_small.py').write_text(SUITE)
    (tmp_path / 'pytest.ini').write_text('[pytest]\nmarkers =\n    runs_to_its_limit: runs until a guard stops it\n')
    (tmp_path / 'times.json').write_text(TIMES)
    kept = {key: value for key, value in os.environ.items() if not key.startswith('MARBLE_')}
    env = kept | {'PYTHONPATH': str(ROOT / 'tools'), 'MARBLE_SHARD': f'{k}/{SHARDS}'}
    env |= {key: str(value) for key, value in settings.items()}
    ran = subprocess.run([sys.executable, '-m', 'pytest', '-v', '-p', 'no:cacheprovider', '-p', 'pytest_shard',
                          '-c', 'pytest.ini', 'test_small.py'], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert ran.returncode in (0, 5), ran.stdout + ran.stderr  # 5: a shard left with no test
    return set(re.findall(r'^test_small\.py::(test_\w+) PASSED', ran.stdout, re.M))


@pytest.mark.parametrize('with_times', [True, False], ids=['with the last times', 'without them'])
def test_the_tests_that_run_to_their_limit_share_one_shard(tmp_path, with_times):
    settings = {'MARBLE_DURATIONS': tmp_path / 'times.json'} if with_times else {}
    shards = [shard_runs(tmp_path, k, **settings) for k in range(SHARDS)]
    every = re.findall(r'^def (test_\w+)', SUITE, re.M)
    assert sorted(name for shard in shards for name in shard) == sorted(every)  # each test in exactly one shard
    holding = [shard for shard in shards if any(name.startswith('test_limited') for name in shard)]
    assert len(holding) == 1, shards
    assert {name for name in every if name.startswith('test_limited')} <= holding[0]
