"""A fault's run (tools/fault_check.sh: the Python suite under one injected fault, stopped at its first failure) starts
with the tests that declare they catch that fault (`@pytest.mark.catches('<fault>')`), whatever times are on record.

The order was the quickest test first by the last check's times (build/durations.json), and the file order where a
tree has none (a new clone, a tree whose check failed). Three faults are caught by no lit test and no C++ unit test,
and two of them only by tests of about two seconds, which the quickest-first order puts behind nearly the whole suite
and the file order behind most of it. A declared test is run first in every tree; the rest follow in the
order they had, so a fault whose declared test no longer fails is still caught, later, by any other test.

The order is tools/pytest_shard.py's; it is tested here on a small suite of its own, no compiler in it."""
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

SUITE = '''
import pytest

def test_a_quick():
    pass

def test_b_slow():
    pass

@pytest.mark.catches('late-fault')
def test_c_slowest_and_catches():
    pass

@pytest.mark.catches('other-fault', 'third-fault')
def test_d_catches_others():
    pass
'''
# the last check's times: the test that catches is the slowest
TIMES = ('{"test_small.py::test_a_quick": 0.01, "test_small.py::test_b_slow": 1.0,'
         ' "test_small.py::test_c_slowest_and_catches": 9.0, "test_small.py::test_d_catches_others": 0.5}')


def order(tmp_path, **settings) -> list[str]:
    """The order in which the small suite's tests run under tools/pytest_shard.py with `settings` in the environment."""
    (tmp_path / 'test_small.py').write_text(SUITE)
    (tmp_path / 'pytest.ini').write_text('[pytest]\nmarkers =\n    catches: a test that fails under the named fault\n')
    (tmp_path / 'times.json').write_text(TIMES)
    kept = {k: v for k, v in os.environ.items() if not k.startswith('MARBLE_')}
    env = kept | {'PYTHONPATH': str(ROOT / 'tools')} | {k: str(v) for k, v in settings.items()}
    ran = subprocess.run([sys.executable, '-m', 'pytest', '-v', '-p', 'no:cacheprovider', '-p', 'pytest_shard',
                          '-c', 'pytest.ini', 'test_small.py'], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    return re.findall(r'^test_small\.py::(test_[a-d])\w* PASSED', ran.stdout, re.M)


@pytest.mark.parametrize('switch', ['MARBLE_MATH_FAULT', 'MARBLE_COMPILER_FAULT'])
def test_a_faults_run_starts_with_the_tests_that_catch_it_then_the_quickest(tmp_path, switch):
    ran = order(tmp_path, MARBLE_FAST_FIRST=1, MARBLE_DURATIONS=tmp_path / 'times.json', **{switch: 'late-fault'})
    assert ran == ['test_c', 'test_a', 'test_d', 'test_b']
    ran = order(tmp_path, MARBLE_FAST_FIRST=1, MARBLE_DURATIONS=tmp_path / 'times.json', **{switch: 'third-fault'})
    assert ran == ['test_d', 'test_a', 'test_b', 'test_c']


def test_a_tree_with_no_times_on_record_starts_with_them_too(tmp_path):
    ran = order(tmp_path, MARBLE_FAST_FIRST=1, MARBLE_DURATIONS=tmp_path / 'none.json', MARBLE_COMPILER_FAULT='late-fault')
    assert ran == ['test_c', 'test_a', 'test_b', 'test_d']  # then the file's order


def test_no_other_run_changes_its_order(tmp_path):
    in_file_order = ['test_a', 'test_b', 'test_c', 'test_d']
    assert order(tmp_path) == in_file_order
    assert order(tmp_path, MARBLE_COMPILER_FAULT='late-fault') == in_file_order  # not a fault's run: no quickest first
    by_time = order(tmp_path, MARBLE_FAST_FIRST=1, MARBLE_DURATIONS=tmp_path / 'times.json')
    assert by_time == ['test_a', 'test_d', 'test_b', 'test_c']  # a fault's run of a fault no test declares
    named = order(tmp_path, MARBLE_FAST_FIRST=1, MARBLE_DURATIONS=tmp_path / 'times.json', MARBLE_MATH_FAULT='unnamed')
    assert named == by_time


def declared() -> dict[str, list[str]]:
    """Each fault a test of tests/ declares it catches, with the files that declare it."""
    found: dict[str, list[str]] = {}
    for path in sorted((ROOT / 'tests').glob('test_*.py')):
        if path.name == Path(__file__).name:
            continue
        for names in re.findall(r'^@pytest\.mark\.catches\(([^)]*)\)', path.read_text(), re.M):
            for name in re.findall(r"'([^']+)'", names):
                found.setdefault(name, []).append(path.name)
    return found


def test_each_declared_fault_is_a_fault_point_and_the_three_only_python_catches_are_declared():
    points = set()
    for listing in ('math/include/marble/math/Faults.def', 'compiler/include/marble/Transforms/Faults.def'):
        points |= set(re.findall(r'^MARBLE_FAULT_POINT\([a-z_]*, *"([a-z-]+)"', (ROOT / listing).read_text(), re.M))
    assert len(points) >= 50, len(points)
    named = declared()
    assert set(named) <= points, f'declared, and no fault point: {sorted(set(named) - points)}'
    # the faults no lit test and no C++ unit test catches (tools/fault_check.sh's .caught files)
    assert {'image-stray-read', 'view-stops-at-shared', 'drop-locations'} <= set(named), named


def lit_catches(tmp_path, with_no_fault: str) -> subprocess.CompletedProcess:
    """The lit branch of a fault's run (tools/fault_check.sh), on a stand-in lit that fails one test and times out
    another under the fault, and prints `with_no_fault` where no fault is on (the run that confirms a catch)."""
    script = (ROOT / 'tools' / 'fault_check.sh').read_text()
    branch = re.search(r'^      lit\)\n(.*?)^        ;;', script, re.M | re.S)
    helpers = re.search(r'^without_fault\(\) \{.*?^confirmed\(\) \{.*?^\}\n', script, re.M | re.S)
    assert branch and helpers
    lit = tmp_path / '.venv' / 'bin' / 'lit'
    lit.parent.mkdir(parents=True)
    lit.write_text('#!/bin/sh\n'
                   'if [ -n "$MARBLE_COMPILER_FAULT" ]; then\n'
                   "  printf '%s\\n' 'FAIL: MARBLE :: failure.mlir (1 of 2)' 'TIMEOUT: MARBLE :: timed.mlir (2 of 2)' "
                   "'Failed: 1'\n  exit 1\nfi\n"
                   f"printf '%s\\n' {with_no_fault}\n")
    lit.chmod(0o755)
    snippet = f'''set -eo pipefail
root={shlex.quote(str(tmp_path))}
out=fault
fault=some-fault
caught=""
stop_lit=""
export MARBLE_MATH_FAULT= MARBLE_COMPILER_FAULT=some-fault
ran() {{ grep -q "$2" "$1"; }}
{helpers.group(0)}
{branch.group(1)}
printf '%s' "$caught"
'''
    return subprocess.run(['bash', '-c', snippet], cwd=tmp_path, capture_output=True, text=True)


def test_only_a_lit_failure_counts_as_a_catch(tmp_path):
    got = lit_catches(tmp_path, "'Passed: 1'")
    assert got.returncode == 0, got.stderr
    assert got.stdout.splitlines() == ['lit failure.mlir']


def test_a_lit_test_that_fails_with_no_fault_too_is_no_catch(tmp_path):
    """Two lit tests that failed in every build once made every fault look caught: a fault's run stops at lit's first
    failure. A failing test is run again with no fault, and counts only where it passes then."""
    got = lit_catches(tmp_path, "'FAIL: MARBLE :: failure.mlir (1 of 1)' 'Failed: 1'")
    assert got.returncode == 0, got.stderr
    assert got.stdout.strip() == ''
    assert 'fails with no fault too: not a catch' in got.stderr
