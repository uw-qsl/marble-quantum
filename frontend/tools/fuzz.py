"""Fuzzing the front end.

    python tools/fuzz.py --hours 48 --workers N --seed S --out runs/NAME    # a run (or --seconds)
    python tools/fuzz.py --resume runs/NAME                                 # continue it from its last progress
    python tools/fuzz.py --smoke [--seconds 300]                            # seed 0, every generator and oracle;
                                                                            # exit status 1 on any finding
    python tools/fuzz.py --replay DIR       # run saved reproducers again (a finding, a run, ../tests/programs/fuzz-regressions)

A supervisor runs N worker processes; program k of worker w is made from (S, w, k) alone. Every program goes through
every oracle (fuzzing/oracles.py); each finding is saved with a reproducer under runs/NAME/findings/, minimized, and
counted by its signature. Statistics are appended to runs/NAME/stats.jsonl every 60 s, and runs/NAME/summary.md is
written at the end, or when SIGINT or SIGTERM stops the run.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
SEEDS = TOOLS.parent.parent / 'tests' / 'programs'      # the repository's test programs
sys.path[:0] = [str(TOOLS), str(TOOLS.parent)]


def main(argv=None) -> int:
    from fuzzing.source import NAMES
    ap = argparse.ArgumentParser(description='Fuzzing the MARBLE front end.')
    ap.add_argument('--seconds', type=float, help='how long to run')
    ap.add_argument('--hours', type=float, help='how long to run')
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 1, help='worker processes (default: the cores)')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', type=Path, help='the run directory (default: runs/<date-time>)')
    ap.add_argument('--generators', default=','.join(NAMES), help='comma-separated (default: all): ' + ', '.join(NAMES))
    ap.add_argument('--timeout', type=float, default=30.0, help='seconds per program (default 30)')
    ap.add_argument('--memory', type=int, default=2048, help='MB per worker (default 2048)')
    ap.add_argument('--slow-seconds', type=float, default=1.0,
                    help='a check slower than this is a `slow` finding (default 1)')
    ap.add_argument('--shrink-budget', type=float, default=60.0, help='seconds to minimize each new signature')
    ap.add_argument('--seeds', type=Path, default=SEEDS, metavar='DIR',
                    help='the programs the `mutate` generator changes (default: the repository\'s tests/programs)')
    ap.add_argument('--resume', type=Path, metavar='RUN', help='continue a run from its last progress')
    ap.add_argument('--smoke', action='store_true', help='a short run: seed 0, every generator and every oracle')
    ap.add_argument('--stop-on-finding', action='store_true', help='stop at the first finding')
    ap.add_argument('--verify-fault', action='store_true',
                    help='with MARBLE_FAULT set: replay each new finding without the fault, and count only those '
                         'whose program then gets past the stage where it was raised (with --stop-on-finding, stop '
                         'at the first of them)')
    ap.add_argument('--baseline', type=Path, metavar='SIGNATURES',
                    help="another run's signatures.jsonl: those signatures are counted apart, not reported")
    ap.add_argument('--replay', type=Path, metavar='DIR', help='run saved reproducers again')
    ap.add_argument('--verdict', type=Path, metavar='FINDING', help=argparse.SUPPRESS)
    ap.add_argument('--shrink', type=Path, metavar='FINDING', help=argparse.SUPPRESS)
    ap.add_argument('--budget', type=float, default=60.0, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.replay:
        from fuzzing.replay import replay
        return replay(args.replay)
    if args.verdict:
        from fuzzing.replay import verdict
        print(json.dumps(verdict(args.verdict)))
        return 0
    if args.shrink:
        from fuzzing import oracles
        from fuzzing.shrink import shrink
        oracles.SLOW_SECONDS = json.loads((args.shrink / 'finding.json').read_text()).get('slow_seconds', 1.0)
        out = shrink(args.shrink, args.budget, keep_fault=args.verify_fault and bool(os.environ.get('MARBLE_FAULT')))
        print(f'{args.shrink.name}: {len(out)} characters')
        return 0
    from fuzzing.supervisor import Supervisor
    if args.resume:
        config = {'seeds': str(SEEDS), **json.loads((args.resume / 'run.json').read_text())}
        return Supervisor(args.resume, config, resume=True).run()
    seconds = args.seconds if args.seconds is not None else (args.hours * 3600 if args.hours else
                                                             (300 if args.smoke else 600))
    out = args.out or Path('runs') / time.strftime('%Y%m%d-%H%M%S')
    config = {'seed': 0 if args.smoke else args.seed, 'workers': max(1, args.workers), 'seconds': seconds,
              'slow_seconds': args.slow_seconds,
              'generators': args.generators.split(','), 'timeout': args.timeout, 'memory': args.memory,
              'determinism': 0.05 if args.smoke else 0.01, 'shrink_budget': args.shrink_budget,
              'stop_on_finding': args.stop_on_finding, 'verify_fault': args.verify_fault, 'smoke': args.smoke,
              'baseline': str(args.baseline.resolve()) if args.baseline else None, 'seeds': str(args.seeds.resolve())}
    print(f'fuzzing for {seconds:.0f} s with {config["workers"]} workers, seed {config["seed"]}; writing {out}',
          flush=True)
    return Supervisor(out, config).run()


if __name__ == '__main__':
    sys.exit(main())
