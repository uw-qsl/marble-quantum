"""tools/jobs.py, the check's pool: no job outlives it. A pool killed outright leaves its list, and the next pool kills
the groups it names; a pool whose parent dies kills its jobs; a group whose id now names another process is left
alone."""
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

import jobs

ROOT = Path(__file__).resolve().parent.parent

@pytest.fixture
def pools(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, 'POOLS', tmp_path / 'pools')
    return tmp_path / 'pools'


def pool_command(tmp_path, pools, *commands, flags=(), clock_step=0):
    """The command line of a pool of `commands` (each a job), its lists in `pools`."""
    table = tmp_path / f'jobs-{len(list(tmp_path.iterdir()))}.tsv'
    table.write_text(''.join(f'j{k}\t{tmp_path / f"j{k}.log"}\t{c}\n' for k, c in enumerate(commands)))
    code = f'''
import itertools
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, {str(ROOT / "tools")!r})
import jobs

jobs.POOLS = Path({str(pools)!r})
if {clock_step}:
    clock = itertools.count(step={clock_step})
    jobs.time = SimpleNamespace(monotonic=lambda: next(clock), sleep=time.sleep)

listed = jobs.listed

def report_groups(running, listing):
    listed(running, listing)
    if running:
        print(*(p.pid for p in running), file=sys.stderr, flush=True)

jobs.listed = report_groups
sys.argv = ["jobs.py", *{list(flags)!r}, {str(table)!r}]
sys.exit(jobs.main())
'''
    return [sys.executable, '-c', code]


def pool(tmp_path, pools, *commands, **options):
    """A pool of commands, with its published group lists also delivered on stderr for synchronization."""
    return subprocess.Popen(pool_command(tmp_path, pools, *commands, **options),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def listed_groups(process):
    return [int(pid) for pid in process.stderr.readline().split()]


def waiting_job(path):
    """A job blocked on a pipe until a test explicitly releases it."""
    os.mkfifo(path)
    return f'cat < {shlex.quote(str(path))}'


def until(condition):
    """Wait for the OS to finish changing a process state."""
    while not condition():
        time.sleep(0.05)


def alive(leader):
    """Whether the group lives: on macOS a group of a killed process not yet reaped answers EPERM, and is still there."""
    try:
        os.killpg(leader, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def gone(leader):
    def live_members():
        if not alive(leader):
            return False
        # The group may contain zombies until the system reaps them, including in a container.
        try:
            for process in psutil.process_iter(['status']):
                try:
                    if process.info['status'] != psutil.STATUS_ZOMBIE and os.getpgid(process.pid) == leader:
                        return True
                except (ProcessLookupError, PermissionError):
                    pass
        except PermissionError:
            # With a restricted process list, wait for the group itself to disappear.
            return True
        return False

    until(lambda: not live_members())


def test_a_pool_killed_outright_is_reaped_by_the_next(tmp_path, pools):
    blocked = waiting_job(tmp_path / 'blocked')
    dead = pool(tmp_path, pools, f'{blocked} & wait')
    leader, = listed_groups(dead)
    dead.kill()
    dead.wait()
    assert alive(leader) and (pools / str(dead.pid)).exists()  # what a check killed from outside left
    nxt = pool(tmp_path, pools, 'true')
    assert nxt.wait() == 0
    gone(leader)
    assert not (pools / str(dead.pid)).exists() and not (pools / str(nxt.pid)).exists()


def test_a_pool_whose_parent_dies_kills_its_jobs(tmp_path, pools):
    blocked = waiting_job(tmp_path / 'blocked')
    command = shlex.join(pool_command(tmp_path, pools, f'{blocked} & wait'))
    shell = subprocess.Popen(['bash', '-c', f'{command} & echo $!; read -r _'], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    pid = int(shell.stdout.readline())
    leader, = listed_groups(shell)
    shell.stdin.close()
    shell.wait()
    assert 'INCOMPLETE j0' in shell.stdout.read()
    gone(leader)
    assert not (pools / str(pid)).exists()


@pytest.mark.parametrize('sig', [signal.SIGINT, signal.SIGTERM])
def test_a_signalled_pool_reports_cancelled_jobs_as_incomplete(tmp_path, pools, sig):
    blocked = waiting_job(tmp_path / 'blocked')
    running = pool(tmp_path, pools, 'exit 7', f'printf "waiting\\n"; {blocked} & wait', 'echo pending',
                   flags=('--max', '1'))
    assert running.stdout.readline().startswith('FAILED j0 ')
    assert len(listed_groups(running)) == 1
    leader, = listed_groups(running)
    running.send_signal(sig)
    out, _ = running.communicate()
    gone(leader)
    assert running.returncode == 3
    assert 'INCOMPLETE j1' in out and 'INCOMPLETE j2' in out
    assert 'FAILED j1' not in out and 'FAILED j2' not in out
    assert (tmp_path / 'j1.log').is_file() and not (tmp_path / 'j2.log').exists()
    assert not (pools / str(running.pid)).exists()


def test_cancellation_keeps_its_verdicts_when_the_output_pipe_closes(tmp_path, pools):
    blocked = waiting_job(tmp_path / 'blocked')
    pool_log = tmp_path / 'pool.log'
    running = pool(tmp_path, pools, blocked, blocked, 'true',
                   flags=('--max', '2', '--log', str(pool_log)))
    assert len(listed_groups(running)) == 1
    leaders = listed_groups(running)
    assert len(leaders) == 2
    running.stdout.close()
    running.terminate()
    assert running.wait() == 3
    for leader in leaders:
        gone(leader)
    assert [line.split()[1] for line in pool_log.read_text().splitlines() if line.startswith('INCOMPLETE ')] == [
        'j0', 'j1', 'j2'
    ]


def test_a_listed_group_whose_id_names_another_process_is_left_alone(pools):
    pools.mkdir()
    dead = subprocess.Popen(['true'])
    dead.wait()
    other = subprocess.Popen(['cat'], stdin=subprocess.PIPE, start_new_session=True)
    try:
        started = psutil.Process(other.pid).create_time()
        (pools / str(dead.pid)).write_text(json.dumps([[other.pid, started - 1]]))  # its id, another start
        jobs.reap_dead_pools()
        assert alive(other.pid) and not (pools / str(dead.pid)).exists()
        (pools / str(dead.pid)).write_text(json.dumps([[other.pid, started]]))  # its id and its start: the job's
        jobs.reap_dead_pools()
        assert other.wait() == -signal.SIGKILL
    finally:
        other.kill()
        other.wait()


def test_a_live_pools_list_is_left_alone(pools):
    pools.mkdir()
    (pools / str(os.getpid())).write_text(json.dumps([[os.getpgid(0), None]]))
    jobs.reap_dead_pools()
    assert (pools / str(os.getpid())).exists() and alive(os.getpgid(0))


def test_what_a_job_leaves_running_goes_with_it(tmp_path, pools):
    """A leftover child is killed when its job ends, even while another job is still running."""
    report = tmp_path / 'child'
    os.mkfifo(report)
    blocked = waiting_job(tmp_path / 'blocked')
    running = pool(tmp_path, pools, f'{blocked} & echo $! > {shlex.quote(str(report))}; exit 0',
                   blocked, flags=('--max', '2'))
    with report.open() as ready:
        child = int(ready.readline())

    def stopped():
        try:
            return psutil.Process(child).status() == psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return True

    until(stopped)
    assert running.poll() is None
    with (tmp_path / 'blocked').open('w') as release:
        release.write('finish the second job\n')
    assert running.wait() == 0


def test_a_group_of_zombies_is_no_error(tmp_path, pools, monkeypatch):
    """macOS answers a signal to a group whose members are all zombies (a finished job's children not yet reaped) with
    EPERM: the job's end is no error, and the pool goes on to its other jobs."""
    table = tmp_path / 'jobs.tsv'
    table.write_text(f'j0\t{tmp_path / "j0.log"}\ttrue\nj1\t{tmp_path / "j1.log"}\ttrue\n')

    def refused(pid, sig):
        raise PermissionError(1, 'Operation not permitted')

    monkeypatch.setattr(jobs.os, 'killpg', refused)
    monkeypatch.setattr(jobs.signal, 'signal', lambda *args: None)  # pytest keeps its own handlers
    monkeypatch.setattr(sys, 'argv', ['jobs.py', str(table)])
    assert jobs.main() == 0
    assert (tmp_path / 'j0.log').exists() and (tmp_path / 'j1.log').exists()


@pytest.mark.parametrize('exit_status', [0, 7])
def test_elapsed_time_and_history_cannot_change_a_jobs_exit_status(tmp_path, pools, exit_status):
    times = tmp_path / 'times.json'
    times.write_text('{"j0": 0.1}')
    running = pool(tmp_path, pools, f'exit {exit_status}', flags=('--times', str(times)), clock_step=10000)
    out, _ = running.communicate()
    verdict = 'ok' if exit_status == 0 else 'FAILED'
    ended = [line for line in out.splitlines() if line.startswith(('ok ', 'FAILED '))]
    assert running.returncode == int(exit_status != 0) and len(ended) == 1, out
    assert ended[0].startswith(f'{verdict} j0 ') and f'exit {exit_status}' in ended[0]
    assert json.loads(times.read_text())['j0'] > 0.1


def test_progress_names_the_running_job_and_shows_its_last_log_line(tmp_path, pools):
    blocked = waiting_job(tmp_path / 'blocked')
    pool_log = tmp_path / 'pool.log'
    running = pool(tmp_path, pools, f'printf "first\\nlatest\\n"; {blocked}', 'true',
                   flags=('--max', '1', '--log', str(pool_log)), clock_step=10000)
    try:
        while line := running.stdout.readline():
            if line.startswith('RUNNING j0:') and line.endswith(': latest\n'):
                assert line in pool_log.read_text()
                with (tmp_path / 'blocked').open('w') as release:
                    release.write('finish the first job\n')
                assert running.wait() == 0
                return
        pytest.fail('no progress named the running job and its last log line')
    finally:
        if running.poll() is None:
            running.terminate()
        running.communicate()
