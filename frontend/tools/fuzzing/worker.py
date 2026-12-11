"""A fuzzing worker: runs programs k = start, start + 1, ... of its index w, and talks to the supervisor in JSON lines.

    worker -> supervisor (stdout): {"t": "start", "k"}   before program k
                                   {"t": "done", "k", "gen", "outcome", "reached", "coverage", "seconds", "rss",
                                    "finding": desc or null, "src" and "choices" with a finding, "det": {...} or null}
                                   {"t": "det_done", "origin", "finding"}   a determinism job's answer
    supervisor -> worker (stdin):  {"t": "det", "src", "text", "origin"}   check again, compare the texts

The worker runs under its own PYTHONHASHSEED, set by the supervisor, so a determinism job tests another hash seed. It
appends the k of each program it finishes to its journal (workers/w<index>.done) before reporting it, so a resumed run
starts after it even when the supervisor was killed. It exits when its stdin closes (the supervisor is gone). Its memory is capped with RLIMIT_AS where the system enforces
it; the supervisor also watches each worker's resident size.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import select
import sys
from pathlib import Path


def set_memory_cap(mb: int) -> None:
    cap = mb << 20
    for name in ('RLIMIT_AS', 'RLIMIT_DATA'):
        lim = getattr(resource, name, None)
        if lim is None:
            continue
        try:
            resource.setrlimit(lim, (cap, resource.getrlimit(lim)[1]))
            return
        except (ValueError, OSError):           # not settable here (macOS): the supervisor's watch remains
            continue


def peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1 << 20) if sys.platform == 'darwin' else r / 1024, 1)


def determinism(job: dict, out) -> None:
    """Check the program of another worker again, under this worker's hash seed, and compare the texts."""
    import signal
    import marble_quantum as marble
    from fuzzing.findings import describe
    from fuzzing.oracles import determinism_text
    from fuzzing.runone import Timeout, _alarm
    finding = None
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, job.get('timeout', 30))
    try:
        text = determinism_text(marble.check_source(job['src']))
        if text != job['text']:
            finding = {'oracle': 'determinism', 'type': 'Finding', 'frame': '',
                       'head': 'the typed core term or the normal form differs in another process',
                       'message': job['text'] + '--- under another hash seed:\n' + text, 'traceback': ''}
    except Timeout:
        pass
    except Exception as e:  # noqa: BLE001 - the first run checked it, so any failure here is a finding
        finding = describe(e)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    out({'t': 'det_done', 'origin': job['origin'], 'finding': finding})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', required=True)
    ap.add_argument('--worker', type=int, required=True)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--timeout', type=float, default=30)
    ap.add_argument('--memory', type=int, default=2048)
    ap.add_argument('--generators', default='')
    ap.add_argument('--determinism', type=float, default=0.01)
    ap.add_argument('--seeds', type=Path, required=True, help='the programs `mutate` changes')
    ap.add_argument('--journal', help='append each finished program\'s k to this file (for --resume)')
    ap.add_argument('--slow-seconds', type=float, default=1.0)
    args = ap.parse_args(argv)
    set_memory_cap(args.memory)
    proto = os.fdopen(os.dup(1), 'w', buffering=1)
    os.dup2(2, 1)                               # anything printed goes to the worker's log, not the protocol
    sys.stdout = sys.stderr

    def out(msg):
        proto.write(json.dumps(msg) + '\n')

    from fuzzing import oracles
    from fuzzing.runone import execute
    oracles.SLOW_SECONDS = args.slow_seconds
    from fuzzing.source import NAMES, Programs
    programs = Programs(args.generators.split(',') if args.generators else NAMES, args.determinism, args.seeds)
    journal = open(args.journal, 'a', buffering=1) if args.journal else None
    k = args.start
    while True:
        while select.select([sys.stdin], [], [], 0)[0]:
            line = sys.stdin.readline()
            if not line:
                return 0                        # the supervisor is gone
            determinism(json.loads(line), out)
        gen, src, choices = programs.make(args.seed, args.worker, k)
        out({'t': 'start', 'k': k, 'gen': gen})
        report, desc = execute(src, choices, args.timeout)
        msg = {'t': 'done', 'k': k, 'gen': gen, 'outcome': report.outcome, 'reached': report.reached,
               'coverage': report.coverage, 'seconds': report.seconds, 'rss': peak_rss_mb(), 'finding': desc}
        if desc is not None:
            msg.update(src=src, choices=choices.to_json(), values=report.values)
        if choices.determinism and report.text is not None and desc is None:
            msg['det'] = {'src': src, 'text': report.text}
        if journal is not None:
            journal.write(f'{k}\n')                # before the supervisor hears of it: a resume never runs k again
        try:
            out(msg)
        except BrokenPipeError:
            return 0                            # the supervisor is gone
        k += 1


if __name__ == '__main__':
    sys.exit(main())
