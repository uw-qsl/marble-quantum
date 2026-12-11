#!/usr/bin/env python3
"""tools/run_generators.py [--seconds S | --full] [--jobs N] [--only WORD ...] [--list]: the generator suite, in
one command, under a time limit.

The generators (tools/generators/) write programs, normalize them with this checkout's `marble-opt` (build/dev and
build/release, built first: `cmake --build --preset dev`, then `release`) and judge the outcome: a refusal, a crash, a
timeout, a normal form whose denotation differs from its program's, one the verifier or the pieces check rejects, one
that is not idempotent; and under each of eight random orders of the strategy, a normal form not equivalent to the
strategy's. A finding is any outcome but `ok`. Run with the checkout's python, from anywhere:

    .venv/bin/python tools/run_generators.py              # about two minutes: a prefix of every job
    .venv/bin/python tools/run_generators.py --seconds 600
    .venv/bin/python tools/run_generators.py --full       # every job to its count, with no time limit
    .venv/bin/python tools/run_generators.py --only powers --only value_sorts   # the jobs whose name has a word
    .venv/bin/python tools/run_generators.py --list

The time limit is for the whole suite. Each job is given its share (the limit times the workers over the jobs) and stops
at its next program past it, so a short run covers a prefix of every job, not all of a few; a program's sequence depends
on its seed alone, so a prefix is the same programs a full run starts with. Each job's output is a log under
build/generators/ (and each failure a line of its .dump); the summary prints every job's programs and runs, and the
findings with the first programs that show them. Exit 0 with no finding, 1 with any, 2 when a job died without a report.
Tests of work, not of time: a finding is never "too slow" except a run of marble-opt past 20 s, which is a TIMEOUT.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
DEFAULT_SECONDS = 120  # long enough that every job runs a few hundred programs
sys.path.insert(0, str(TOOLS))
from generators.suite import Job, jobs  # noqa: E402


def share(args, planned: int, workers: int) -> float:
    """The seconds each job may run: the suite's limit times the workers over the jobs (none for --full)."""
    return 0.0 if args.full else max(1.0, args.seconds * workers / planned)


def start(job: Job, seconds: float, out: Path) -> tuple[subprocess.Popen, Path]:
    log = out / (job.name.replace(' ', '_').replace(',', '+').replace(':', '-') + '.log')
    command = [sys.executable, '-m', f'generators.{job.module}', *job.args, '--dump', str(log.with_suffix('.dump'))]
    if seconds:
        command += ['--seconds', f'{seconds:.1f}']
    log.with_suffix('.dump').unlink(missing_ok=True)
    with log.open('w') as stream:  # the child keeps its own copy of the file, so closing ours here is safe
        return subprocess.Popen(command, cwd=TOOLS, stdout=stream, stderr=subprocess.STDOUT), log


def result_of(log: Path) -> dict | None:
    for line in reversed(log.read_text().splitlines()):
        if line.startswith('RESULT '):
            return json.loads(line[len('RESULT '):])
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seconds', type=float, default=DEFAULT_SECONDS, help=f'the whole suite (default {DEFAULT_SECONDS})')
    parser.add_argument('--full', action='store_true', help='every job to its count, with no time limit')
    parser.add_argument('--jobs', type=int, default=os.cpu_count() or 2, help='jobs at once (default: a core each)')
    parser.add_argument('--only', action='append', default=[], metavar='WORD', help='only the jobs whose name has WORD')
    parser.add_argument('--list', action='store_true', help='print the jobs and stop')
    parser.add_argument('--out', type=Path, default=ROOT / 'build' / 'generators', help='logs (default build/generators)')
    args = parser.parse_args()
    chosen = [job for job in jobs() if not args.only or any(word in job.name for word in args.only)]
    if args.list:
        for job in chosen:
            print(f'{job.name}: python -m generators.{job.module} {" ".join(job.args)}')
        return 0
    if not chosen:
        raise SystemExit('run_generators: no job matches --only')
    for build in ('dev', 'release'):
        if not (ROOT / 'build' / build / 'compiler' / 'marble-opt').exists():
            raise SystemExit(f'run_generators: build/{build}/compiler/marble-opt is missing: cmake --build --preset {build}')
    args.out.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(args.jobs, len(chosen)))
    seconds = share(args, len(chosen), workers)
    started = time.monotonic()
    pending, running, results = list(chosen), {}, {}
    while pending or running:
        while pending and len(running) < workers:
            job = pending.pop(0)
            running[job.name] = (*start(job, seconds, args.out), job)
        time.sleep(0.5)
        for name, (process, log, job) in list(running.items()):
            if process.poll() is not None:
                results[name] = (process.returncode, result_of(log), log)
                del running[name]
    return report(results, time.monotonic() - started, args)


def report(results: dict, elapsed: float, args) -> int:
    programs = runs = 0
    findings: dict[str, list] = {}
    died = []
    for name, (code, result, log) in results.items():
        if result is None:
            died.append((name, log))
            continue
        programs += result['programs']
        runs += result['runs']
        mark = 'stopped at the limit' if result['stopped'] else 'complete'
        print(f"{name}: {result['programs']}/{result['planned']} programs, {result['runs']} runs, {mark}")
        for finding, count in result['findings'].items():
            findings.setdefault(finding, []).append((name, count, log))
    print(f'\n{len(results)} jobs, {programs} programs, {runs} runs of marble-opt in {elapsed:.0f} s')
    for name, log in died:
        print(f'DIED without a report: {name} ({log})')
    for finding, where in findings.items():
        print(f'FINDING {finding}: ' + ', '.join(f'{name} x{count}' for name, count, _ in where) + f' (see {where[0][2]})')
    if not findings and not died:
        print('no finding')
    return 2 if died else 1 if findings else 0


if __name__ == '__main__':
    sys.exit(main())
