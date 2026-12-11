"""Run a TSV of name, log path and shell command (one job per line).

At most --max jobs run at once (MARBLE_JOBS or one per core by default). The --times JSON records elapsed seconds
only to schedule the longest jobs first. Each job's exit status gives its verdict, and the pool waits for every
job so it can report all failures together. While jobs run, the pool prints their names and last log lines.
With --log, the pool also saves its reports to that file.

The pool exits 0 on success, 1 on failure, and 3 on cancellation by signal or loss of its parent. Cancellation ends
the running jobs' process groups and reports the unfinished jobs as INCOMPLETE. Logs are kept.

No job outlives its pool. Each job starts in its own process group, which the pool cleans up when the job ends
or the pool exits. A pool killed outright leaves its groups listed in build/pools/<its pid>, for the next pool
to clean up. A group whose leader is gone is still ours: POSIX does not reuse its id while the group lives.
If the leader is alive, its start time identifies it.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import psutil

POOLS = Path(__file__).resolve().parent.parent / 'build' / 'pools'
INCOMPLETE = 3
POLL_INTERVAL = 0.2
# How often the pool lists the jobs still running, each with its log's last line, for a person who wonders what a
# long check is doing: it paces the printing only and decides nothing. Every five minutes keeps a two-hour check's
# output short.
PROGRESS_INTERVAL = 300


def read_times(path: Path | None) -> dict[str, float]:
    if path is None:
        return {}
    try:
        times = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(times, dict):
        return {}
    return {name: seconds for name, seconds in times.items()
            if type(seconds) in (int, float) and 0 <= seconds < float('inf')}


def write_times(path: Path, times: dict[str, float]) -> None:
    partial = path.parent / f'.{path.name}.{os.getpid()}.partial'
    try:
        partial.write_text(json.dumps(times, indent=0, sort_keys=True))
        partial.replace(path)
    except OSError as err:
        print(f'jobs.py: could not save scheduling times: {err}', file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--max', type=int, default=int(os.environ.get('MARBLE_JOBS', os.cpu_count() or 2)))
    parser.add_argument('--times', type=Path, help='JSON of elapsed seconds used only to order jobs')
    parser.add_argument('--log', type=Path, help='save pool progress and verdicts to this file')
    parser.add_argument('jobs', type=Path)
    args = parser.parse_args()
    parent = os.getppid()
    interrupted = None

    def interrupt(number, _):
        nonlocal interrupted
        interrupted = signal.Signals(number).name

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, interrupt)

    pending = []
    for line in args.jobs.read_text().splitlines():
        if line.strip():
            name, log, command = line.split('\t')
            pending.append((name, Path(log), command))
    # Start unseen jobs first, then known jobs longest first. History only orders the jobs.
    times = read_times(args.times)
    pending.sort(key=lambda job: (job[0] in times, -times.get(job[0], 0.0)))
    pending.reverse()
    listing = POOLS / str(os.getpid())
    reap_dead_pools()
    running = {}

    def cancellation():
        return interrupted or ('parent exited' if os.getppid() != parent else None)

    try:
        with args.log.open('w') if args.log else nullcontext() as pool_log:
            stdout_open = True

            def report(message):
                nonlocal stdout_open
                if pool_log is not None:
                    print(message, file=pool_log, flush=True)
                if stdout_open:
                    try:
                        print(message, flush=True)
                    except BrokenPipeError:
                        # The parent can close its end of the pipe. Keep writing the pool log and its verdict.
                        with open(os.devnull, 'w') as discard:
                            os.dup2(discard.fileno(), sys.stdout.fileno())
                        stdout_open = False

            status = run(pending, running, max(1, args.max), times, listing, cancellation, report)
        if args.times:
            write_times(args.times, times)
        return INCOMPLETE if cancellation() else status
    finally:
        for process in running:
            kill_group(process.pid)
        for process in running:
            process.wait()
        listing.unlink(missing_ok=True)


def run(pending, running, width, times, listing, cancellation, report) -> int:
    failed = False
    next_progress = time.monotonic() + PROGRESS_INTERVAL
    while pending or running:
        while pending and len(running) < width and not cancellation():
            name, log, command = pending.pop()
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open('w') as out:
                process = subprocess.Popen(['bash', '-c', command], stdout=out, stderr=subprocess.STDOUT,
                                           start_new_session=True)
            running[process] = (name, log, time.monotonic())
            listed(running, listing)

        done = [process for process in running if process.poll() is not None]
        for process in done:
            kill_group(process.pid)
            failed |= report_exit(process, running.pop(process), times, report)
        if done:
            listed(running, listing)

        if reason := cancellation():
            stopped = {process for process in running if kill_group(process.pid)}
            for process in list(running):
                returncode = process.wait()
                job = running.pop(process)
                if returncode == -signal.SIGKILL and process in stopped:
                    name, log, _ = job
                    report(f'INCOMPLETE {name} ({reason}): {log}')
                else:
                    report_exit(process, job, times, report)
            for name, _, _ in reversed(pending):
                report(f'INCOMPLETE {name} ({reason}, before start)')
            return INCOMPLETE

        now = time.monotonic()
        if running and now >= next_progress:
            for name, log, _ in running.values():
                try:
                    latest = last_log_line(log)
                except OSError:
                    latest = '(log unavailable)'
                report(f'RUNNING {name}: {log}: {latest}')
            next_progress = now + PROGRESS_INTERVAL
        if running and not done:
            time.sleep(POLL_INTERVAL)
    return int(failed)


def report_exit(process, job, times, report) -> bool:
    name, log, started = job
    seconds = time.monotonic() - started
    times[name] = round(seconds, 1)
    result = f'{name} ({seconds:.0f} s, exit {process.returncode})'
    if process.returncode == 0:
        report(f'ok {result}')
        return False
    report(f'FAILED {result}: {log}')
    return True


def kill_group(pid: int) -> bool:
    # POSIX keeps the id while the group lives. macOS can answer EPERM for a group of only zombies.
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def last_log_line(log: Path) -> str:
    """Read backwards from the end, without scanning the earlier log."""
    with log.open('rb') as out:
        end = out.seek(0, os.SEEK_END)
        if not end:
            return '(no output yet)'
        parts = []
        while end:
            start = max(0, end - 4096)
            out.seek(start)
            chunk = out.read(end - start)
            search_end = len(chunk) - (not parts and chunk.endswith(b'\n'))
            newline = chunk.rfind(b'\n', 0, search_end)
            parts.append(chunk[newline + 1:])
            if newline >= 0:
                break
            end = start
    return b''.join(reversed(parts)).decode(errors='replace').rstrip('\r\n')


def listed(running: dict, listing: Path) -> None:
    """The running jobs' groups, each its leader's id and start time, written whole (a reader never sees half)."""
    groups = []
    for process in running:
        try:
            groups.append([process.pid, psutil.Process(process.pid).create_time()])
        except psutil.NoSuchProcess:  # ended already: its group may live on, under a leader of no start time
            groups.append([process.pid, None])
    listing.parent.mkdir(parents=True, exist_ok=True)
    partial = listing.with_suffix('.partial')
    partial.write_text(json.dumps(groups))
    partial.replace(listing)


def reap_dead_pools() -> None:
    """Kills the groups that each dead pool listed, and drops its list. A pool alive is left alone (a fault check's
    pool runs inside a check's)."""
    if not POOLS.is_dir():
        return
    for listing in POOLS.iterdir():
        if not listing.name.isdigit() or psutil.pid_exists(int(listing.name)):
            continue
        try:
            groups = json.loads(listing.read_text())
        except (OSError, ValueError):
            groups = []
        for leader, started in groups:
            if ours(leader, started):
                try:
                    os.killpg(leader, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        listing.unlink(missing_ok=True)


def ours(leader: int, started: float | None) -> bool:
    """Whether the group `leader` names is still the job's: its leader gone (the id cannot have been reused while the
    group lives), or alive and started when the list says."""
    try:
        return started is not None and psutil.Process(leader).create_time() == started
    except psutil.NoSuchProcess:
        return True


if __name__ == '__main__':
    sys.exit(main())
