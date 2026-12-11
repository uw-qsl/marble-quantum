"""Fault injection check: every fault of marble_quantum/faults.py must make a test fail and be
reported by the fuzzer within 10 minutes.

    python tools/fault_check.py [--faults a,b] [--minutes 10] [--workers 8] [--jobs 4] [--out runs/fault-check]

For each fault, with MARBLE_FAULT set to it:
- pytest, leaving out test_no_fault_is_on: the number of failing tests and the first five;
- the fuzzer in smoke mode (seed 0, every generator and oracle) until its first finding that the fault causes, for at
  most --minutes: each new finding, and up to 40 occurrences of signatures first found without the fault, are replayed
  with the fault off, and count only when the program then gets past the stage where the finding was raised (it
  passes, or fails only at a later stage). A smoke run with no fault is run first, for the record;
- its reproducers replayed with the fault on (they must fail again, at their stage) and off (they must get past it).
It writes fault-check.md (and fault-check.json) in the output directory.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

FRONTEND = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(FRONTEND / 'tools'), str(FRONTEND)]

from marble_quantum.faults import FAULTS  # noqa: E402


def env_with(fault: str) -> dict:
    env = {k: v for k, v in os.environ.items() if k != 'MARBLE_FAULT'}
    if fault:
        env['MARBLE_FAULT'] = fault
    return env


def pytest_failures(fault: str) -> dict:
    t = time.time()
    res = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--tb=no', '-rf',
                          '--deselect', 'tests/test_faults.py::test_no_fault_is_on'], cwd=FRONTEND,
                         env=env_with(fault), capture_output=True, text=True)
    failed = re.findall(r'^FAILED (\S+)', res.stdout, flags=re.M)
    return {'failed': len(failed), 'first': failed[:5], 'seconds': round(time.time() - t)}


def fuzz(fault: str, out: Path, minutes: float, workers: int, baseline: Path | None) -> dict:
    cmd = [sys.executable, str(FRONTEND / 'tools' / 'fuzz.py'), '--smoke', '--seconds', str(minutes * 60),
           '--workers', str(workers), '--out', str(out)]
    if fault:
        cmd += ['--stop-on-finding', '--verify-fault']
    t = time.time()
    subprocess.run(cmd, cwd=FRONTEND, env=env_with(fault), capture_output=True, text=True)
    def lines(name):
        f = out / name
        return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []
    sigs = lines('signatures.jsonl')
    caused = [r for r in lines('verified.jsonl') if r['caused_by_fault']] if fault else sigs
    first = min(caused, key=lambda r: r['first_seen']) if caused else None
    rec = {'seconds': round(time.time() - t), 'signatures': len(sigs),
           'not_the_fault': len(sigs) - len(caused) if fault else 0}
    if first:
        rec.update(first_seconds=round(first['first_seen']), oracle=first['oracle'], signature=first['signature'],
                   hash=first['hash'])
    return rec


def replays(fault: str, out: Path) -> dict:
    """Each saved reproducer of the fault's run that the fault caused fails again with the fault on, and gets past the
    finding's stage with it off (replay.verdict; the others were found failing without the fault, and are listed
    apart)."""
    f = out / 'verified.jsonl'
    caused = {json.loads(x)['hash'] for x in f.read_text().splitlines() if x.strip() and
              json.loads(x)['caused_by_fault']} if f.exists() else set()
    dirs = sorted(p for p in (out / 'findings').iterdir() if (p / 'finding.json').exists() and p.name in caused) \
        if (out / 'findings').is_dir() else []
    rec = {'reproducers': len(dirs), 'fail_with_fault': 0, 'pass_without': 0}
    for d in dirs:
        for f, key, part in ((fault, 'fail_with_fault', 'again'), ('', 'pass_without', 'past')):
            res = subprocess.run([sys.executable, str(FRONTEND / 'tools' / 'fuzz.py'), '--verdict', str(d)],
                                 cwd=FRONTEND, env=env_with(f), capture_output=True, text=True)
            rec[key] += bool(res.stdout.strip()) and json.loads(res.stdout.splitlines()[-1])[part]
    return rec


def table(results: dict, baseline: dict, minutes: float) -> str:
    lines = ['# Fault check', '',
             f'Each fault of `marble_quantum/faults.py`, switched on alone. pytest leaves out `test_no_fault_is_on`. '
             f'The fuzzer '
             f'runs in smoke mode (seed 0) until its first finding that the fault causes, for at most {minutes:g} '
             f'minutes: a finding counts only when its program, with the fault off, gets past the stage where the '
             f'finding was raised: it passes, or fails only at a later stage, as a program that is slow without the '
             f'fault does (the others are counted in the last column). The run with no fault found '
             f'{baseline["signatures"]} signatures. The reproducers are replayed with the fault on and off.', '',
             '| fault | what it breaks | failing tests | first failing tests | fuzzer: first finding | oracle | '
             'reproducers fail again with it / get past without | findings not the fault\'s |',
             '|---|---|---|---|---|---|---|---|']
    for name, r in results.items():
        p, z, rp = r['pytest'], r['fuzz'], r['replay']
        first = ', '.join(f'`{x.split("::")[-1]}`' for x in p['first']) or '-'
        found = f'{z["first_seconds"]} s' if 'first_seconds' in z else f'none in {minutes:g} min'
        lines.append(f'| `{name}` | {FAULTS[name]} | {p["failed"]} | {first} | {found} | {z.get("oracle", "-")} | '
                     f'{rp["fail_with_fault"]}/{rp["reproducers"]}, {rp["pass_without"]}/{rp["reproducers"]} | '
                     f'{z.get("not_the_fault", 0)} |')
    caught = [n for n, r in results.items() if r['pytest']['failed'] and 'first_seconds' in r['fuzz']]
    lines += ['', f'Caught by both pytest and the fuzzer: {len(caught)} of {len(results)}.']
    return '\n'.join(lines) + '\n'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--faults', default=','.join(FAULTS))
    ap.add_argument('--minutes', type=float, default=10)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--jobs', type=int, default=4, help='pytest runs at once')
    ap.add_argument('--out', type=Path, default=Path('runs') / 'fault-check')
    args = ap.parse_args(argv)
    faults = args.faults.split(',')
    args.out.mkdir(parents=True, exist_ok=True)
    print('baseline: the fuzzer with no fault', flush=True)
    base = fuzz('', args.out / 'baseline', args.minutes, args.workers, None)
    results = {f: {} for f in faults}
    with cf.ThreadPoolExecutor(args.jobs) as ex:
        futures = {ex.submit(pytest_failures, f): f for f in faults}
        for fut in cf.as_completed(futures):
            f = futures[fut]
            results[f]['pytest'] = fut.result()
            print(f'pytest {f}: {results[f]["pytest"]["failed"]} failing', flush=True)
    for f in faults:
        out = args.out / f
        results[f]['fuzz'] = fuzz(f, out, args.minutes, args.workers, args.out / 'baseline' / 'signatures.jsonl')
        results[f]['replay'] = replays(f, out)
        print(f'fuzz {f}: {results[f]["fuzz"]}', flush=True)
    (args.out / 'fault-check.json').write_text(json.dumps({'baseline': base, 'faults': results}, indent=1))
    report = table(results, base, args.minutes)
    (args.out / 'fault-check.md').write_text(report)
    print(report)
    ok = all(r['pytest']['failed'] and 'first_seconds' in r['fuzz'] for r in results.values())
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
