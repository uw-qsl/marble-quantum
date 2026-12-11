"""tools/check.sh, read as text and by its parts.

Its jobs that run a C++ unit binary under Apple's `leaks`: each leaves the death tests out. A death test forks, and
`leaks --atExit` can wait on the forked child. The death tests run in the dev and sanitizer jobs.

The tests' times its shards write (build/durations.json): kept whether or not a job failed. The next check's fault runs
(tools/fault_check.sh) use them to run the quickest tests first.

Its scripts call the venv's interpreter by its full path: Ubuntu's Python 3.14.10 warns at start, on standard error,
when a venv's interpreter is reached through a path with `..`, and the check's import step, which reads each line of
that output as the path of the front end imported, failed on Linux with this checkout's install."""
import json
import os
import re
import shlex
import signal
import subprocess
import sys
from pathlib import Path

CHECK = Path(__file__).resolve().parent.parent / 'tools' / 'check.sh'


def test_every_unit_binary_under_leaks_leaves_the_death_tests_out():
    commands = re.findall(r'leaks_of (build/\S+_tests)([^"]*)"', CHECK.read_text())
    assert len(commands) >= 5, commands  # the math, compiler, circuit, entry and compile binaries
    death_filter = '--gtest_filter=-*DeathTest.*:*DeathTest/*'
    without = [binary for binary, options in commands if death_filter not in shlex.split(options)]
    assert not without, f'under leaks with their death tests: {without}'


def keep_durations(tree: Path) -> subprocess.CompletedProcess:
    """check.sh's own function, run in `tree` as check.sh runs it (its variables, its interpreter's path)."""
    found = re.search(r'^keep_durations\(\) \{\n.*?^\}\n', CHECK.read_text(), re.M | re.S)
    assert found, 'tools/check.sh has no function keep_durations'
    python = tree / '.venv' / 'bin' / 'python'
    python.parent.mkdir(parents=True, exist_ok=True)
    if not python.exists():
        os.symlink(sys.executable, python)
    script = f'set -euo pipefail\nlogs=build/check\ndurations=build/durations.json\n{found.group(0)}keep_durations\n'
    return subprocess.run(['bash', '-c', script], cwd=tree, capture_output=True, text=True)


def test_the_shards_times_become_the_record(tmp_path):
    logs = tmp_path / 'build' / 'check'
    logs.mkdir(parents=True)
    (logs / 'durations-0.json').write_text(json.dumps({'tests/test_a.py::test_one': 1.5}))
    (logs / 'durations-1.json').write_text(json.dumps({'tests/test_b.py::test_two[x y]': 0.25}))
    ran = keep_durations(tmp_path)
    assert ran.returncode == 0, ran.stderr
    record = json.loads((tmp_path / 'build' / 'durations.json').read_text())
    assert record == {'tests/test_a.py::test_one': 1.5, 'tests/test_b.py::test_two[x y]': 0.25}


def test_a_shard_that_wrote_no_times_leaves_the_others_and_none_leaves_the_last_record(tmp_path):
    logs = tmp_path / 'build' / 'check'
    logs.mkdir(parents=True)
    last = {'tests/test_a.py::test_one': 2.0}
    (tmp_path / 'build' / 'durations.json').write_text(json.dumps(last))
    ran = keep_durations(tmp_path)  # no shard wrote: every one of them failed, or none ran
    assert ran.returncode == 0, ran.stderr
    assert json.loads((tmp_path / 'build' / 'durations.json').read_text()) == last
    (logs / 'durations-0.json').write_text(json.dumps({'tests/test_b.py::test_two': 0.5}))
    (logs / 'durations-1.json').write_text('{"tests/test_c.py::test_cut_off": 0.')  # a shard killed as it wrote
    ran = keep_durations(tmp_path)
    assert ran.returncode == 0, ran.stderr
    assert json.loads((tmp_path / 'build' / 'durations.json').read_text()) == {'tests/test_b.py::test_two': 0.5}


def test_the_times_are_kept_before_the_pools_failures_end_the_check():
    """In the script's order: the pool, then the times, then the report of the jobs that failed (which ends it)."""
    lines = CHECK.read_text().splitlines()
    pool = next(k for k, line in enumerate(lines) if 'run_pool --times' in line)
    kept = [k for k, line in enumerate(lines) if line.strip() == 'keep_durations']
    failed = next(k for k, line in enumerate(lines) if 'jobs (above)' in line)
    assert len(kept) == 1 and pool < kept[0] < failed, (pool, kept, failed)
    between = lines[pool + 1:kept[0]]
    assert not any(re.match(r'\s*(fail|exit)\b', line) for line in between), between


def test_the_scripts_call_the_venvs_interpreter_by_its_full_path():
    through_parent = [f'{script.name}:{k}: {line.strip()}' for script in sorted(CHECK.parent.glob('*.sh'))
                      for k, line in enumerate(script.read_text().splitlines(), 1) if '../.venv' in line]
    assert not through_parent, through_parent


def pool_section(tmp_path):
    """The check's pool and verdict section, with a stand-in for the pool's Python process."""
    text = CHECK.read_text()
    section = text[text.index('step "the pool:'):text.index('# 3. The summary')]
    python = tmp_path / '.venv' / 'bin' / 'python'
    python.parent.mkdir(parents=True)
    (tmp_path / 'jobs.tsv').touch()
    library = (CHECK.parent / 'lib.sh').read_text()
    helpers = library[library.index('step()'):library.index('# configure')]
    return python, f'''set -euo pipefail
{helpers}
logs=.
jobs=jobs.tsv
shard=""  # the whole pool, as check.sh runs it without --shard
keep_durations() {{ echo kept; }}
{section}
echo passed
'''


def test_the_check_reports_the_pools_verdict(tmp_path):
    python, snippet = pool_section(tmp_path)
    for pool_status, verdict in [(0, 'passed'), (1, 'FAILED'), (3, 'INCOMPLETE')]:
        python.write_text(f'#!/bin/sh\necho "{verdict} job" | tee ./pool.log\nexit {pool_status}\n')
        python.chmod(0o755)
        result = subprocess.run(['bash', '-c', snippet], cwd=tmp_path, text=True, capture_output=True)
        assert 'kept' in result.stdout
        assert result.returncode == pool_status, result
        if pool_status:
            assert result.stderr.startswith(f'{verdict}:'), result
        else:
            assert result.stdout.splitlines()[-1] == verdict, result


def test_a_signal_to_the_check_itself_cancels_the_pool(tmp_path):
    """The stand-in pool, as tools/jobs.py does, writes nothing from inside a signal handler: it holds SIGTERM until it
    waits for it. A handler that printed could run inside the stand-in's own print of "ready" (the test reads that
    line as it reaches the pipe and signals at once), where Python refuses the second write: on a loaded machine the
    stand-in died without its line, 3 runs in 20 on the PC and on a CI runner."""
    python, snippet = pool_section(tmp_path)
    python.write_text(f'#!{sys.executable}\n' + '''import os, signal, sys

signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
print(f"ready {os.getpid()}", flush=True)
signal.sigwait({signal.SIGTERM})
print("INCOMPLETE job", flush=True)
sys.exit(3)
''')
    python.chmod(0o755)
    with subprocess.Popen(['bash', '-c', snippet], cwd=tmp_path, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as check:
        assert check.stdout.readline().startswith('== the pool:')
        ready, pid_text = check.stdout.readline().split()
        assert ready == 'ready'
        pid = int(pid_text)
        try:
            check.terminate()
            assert check.wait() == 3
            assert 'INCOMPLETE job' in check.stdout.read()
            assert check.stderr.read().startswith('INCOMPLETE:')
        finally:
            if check.returncode != 3:
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass


def shard_of_pool(tree: Path, jobs: list[str], k: int, n: int) -> list[str]:
    """check.sh's own shard_of_pool on a pool file of these jobs: the k-th of n shares, as check.sh runs it."""
    found = re.search(r'^shard_of_pool\(\) \{\n.*?^\}\n', CHECK.read_text(), re.M | re.S)
    assert found, 'tools/check.sh has no function shard_of_pool'
    pool = tree / f'jobs-{k}.tsv'
    pool.write_text(''.join(f'{name}\tbuild/check/{name}.log\ttrue\n' for name in jobs))
    ran = subprocess.run(['bash', '-c', f'set -euo pipefail\n{found.group(0)}shard_of_pool "$1" "$2" "$3"', '-',
                          str(pool), str(k), str(n)], capture_output=True, text=True)
    assert ran.returncode == 0, ran.stderr
    return [line.split('\t')[0] for line in pool.read_text().splitlines()]


def test_the_shards_run_every_job_of_the_pool_once_between_them(tmp_path):
    """The pull-request workflow runs the quick check as N shards: each job of the pool must run in exactly one, and
    the cross-language pytest shards (the longest jobs, added one after another) are dealt out evenly."""
    jobs = [f'pytest (cross-language) {k}' for k in range(8)] + [f'C++ unit tests (dev) {k}' for k in range(10)] + \
        ['lit (dev)', 'pytest (front end)']
    for n in (1, 2, 3, 4, 8):
        shares = [shard_of_pool(tmp_path, jobs, k, n) for k in range(n)]
        assert sorted(sum(shares, [])) == sorted(jobs), n
        cross = [sum(job.startswith('pytest (cross') for job in share) for share in shares]
        assert max(cross) - min(cross) <= 1, (n, cross)
