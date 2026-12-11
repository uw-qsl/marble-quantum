"""tools/sweep_2e100.py [--native SO] [--only TEXT] [--jobs N] [--update]: the N = 2^100 sweep,
one command. Every program of the language corpus and of the eval corpus at its 2^100 size (and the eval
programs' report-only sizes, lowering off), each in a process of its own under a hard time limit (perl alarm), the
criteria of tools/sweep_checks.py at the ladder 2^8 .. 2^100. Writes logs/sweep-2e100.json (everything) and
logs/sweep-2e100.md (the table); with --only (a substring of 'corpus:L06:sweep' or 'eval:R11:0:sweep'), the programs it
did not run are kept in both. With --update it also rewrites tests/programs/sweep/expected-2e100.json, keeping each
break's recorded reason; a break new to the file is marked UNRECORDED, which tests/test_sweep_2e100.py fails on until a
reason is written.

    .venv/bin/python tools/sweep_2e100.py [--update]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'tests'))
import native_override  # noqa: F401,E402  (first: MARBLE_NATIVE, before anything imports marble)
import report_work_cuts  # noqa: E402
import sweep_sizes as S  # noqa: E402
from sweep_table import (EXPECTED, UNRECORDED, dump_expected, dump_record, key_of, load_expected, load_record,  # noqa: E402
                         markdown, merged, merged_record, needs_reason)

SECONDS = 900  # one program's whole sweep (five compiles with lowering, the readers, the columns)
JOBS = 5       # programs at once (SWEEP_JOBS)


def jobs() -> list[list[str]]:
    import corpus_compile as C
    out = [['corpus', name, 'sweep'] for name in C.names()]
    for run in json.loads((ROOT / 'eval' / 'expected.json').read_text())['runs']:
        for index, entry in enumerate(run['programs']):
            for mode, field in (('sweep', 'sweep_2e100'), ('report', 'report_only_2e100')):
                if entry.get(field):
                    out.append(['eval', run['id'], str(index), mode])
    return out


def one(job: list[str], env: dict) -> dict:
    cmd = ['perl', '-e', f'alarm {SECONDS}; exec @ARGV', sys.executable, str(ROOT / 'tools' / 'sweep_one.py'), *job]
    done = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT / 'frontend', env=env)
    lines = done.stdout.strip().splitlines()
    if done.returncode != 0 or not lines:
        tail = (done.stderr.strip().splitlines() or [f'exit {done.returncode}'])[-1]
        why = f'the time limit of {SECONDS} s' if done.returncode in (142, -14) else tail[:200]
        return {'program': S.label(*job[:-1]), 'mode': job[-1],
                'rungs': [], 'criteria': {'compiles': f'failed: {why}'}}
    return json.loads(lines[-1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--native')
    parser.add_argument('--only', default='')
    parser.add_argument('--jobs', type=int, default=int(os.environ.get('SWEEP_JOBS', JOBS)))
    parser.add_argument('--update', action='store_true')
    parser.add_argument('--table', action='store_true', help='only rewrite the .md from the .json of --out')
    parser.add_argument('--out', default=str(ROOT / 'logs' / 'sweep-2e100'))
    args = parser.parse_args()
    env = dict(os.environ)
    native = args.native or env.get('MARBLE_NATIVE')
    if native:
        env['MARBLE_NATIVE'] = str(Path(native).resolve())
    out = Path(args.out)
    if args.table:
        results = ran = load_record(out.with_suffix('.json').read_text())
    else:
        chosen = [j for j in jobs() if args.only in ':'.join(j)]
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            ran = list(pool.map(lambda j: one(j, env), chosen))
        out.parent.mkdir(parents=True, exist_ok=True)
        results = ran
        if args.only and out.with_suffix('.json').exists():  # a partial run keeps the programs it did not run
            results = merged_record(load_record(out.with_suffix('.json').read_text()), ran)
        out.with_suffix('.json').write_text(dump_record(results))
    expected = load_expected()
    out.with_suffix('.md').write_text(markdown(results, expected))
    if args.update:  # only the programs this run ran are judged again: the others keep their reasons
        EXPECTED.write_text(dump_expected(merged(ran, expected, partial=bool(args.only))))
    expected = load_expected()  # as --update left it: a reason is recorded when it is written and not UNRECORDED
    unrecorded = [key_of(r) for r in results if any(
        needs_reason(v) and expected.get(key_of(r), {}).get('reasons', {}).get(c, UNRECORDED) == UNRECORDED
        for c, v in r['criteria'].items())]
    print(f'{len(results)} programs; {len(unrecorded)} with a break not recorded with its reason')
    for key in unrecorded:
        print('  ', key)
    actual = report_work_cuts.sweep_counts(ran)
    programs = {(r["program"], r["mode"]) for r in ran} if args.only else None
    known = report_work_cuts.expected_counts("sweep", programs=programs)
    differences = report_work_cuts.differences(known, actual)
    print(f"{actual.total()} default-budget cuts, {len(differences)} differences from tests/ledger/default_work_cuts.tsv")
    for difference in differences:
        print("  ", difference)
    return 1 if differences or (unrecorded and not args.update) else 0


if __name__ == '__main__':
    sys.exit(main())
