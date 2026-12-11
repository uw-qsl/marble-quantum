#!/usr/bin/env python3
"""tools/measure_census.py: the census of the compiler's count against the steps. On the measure build (CMake preset
`measure`, marble/math/Measure.h) it compiles the corpus (each accepted program at its three smallest sizes, lowering
on), the evaluation programs (each at its simulated and target sizes, lowering on, and at its 2^100 sweep size, lowering
off) and the growth ladders (tools/growth_families.py, lowering off, each member whose compile the growth baseline
counts at most CEILING steps), and records each compile's steps and compiler's count, whole and by stage (the report's
`measure`). `table` prints how many of the compiler's counted operations a step takes: per compile and per stage, their
spread, and the compiles farthest from the rest. Counts only: a hang guard of HANG seconds per program is the only
clock. It decides nothing; the ceiling R it informs is chosen by hand.

    tools/measure_census.py run [--native SO] [--sets corpus eval ladders] [--only NAME ...] [--jobs 3] -o OUT.jsonl
    tools/measure_census.py table OUT.jsonl [--top 25]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NATIVE = ROOT / 'build' / 'measure' / 'bindings' / '_native.cpython-314-darwin.so'
CEILING = 2_000_000  # a ladder member's compile steps in the growth baseline past which it is not compiled
HANG = 1200          # seconds for one program's compiles: a hang guard, never a measure
FLOOR = 2000         # steps under which a ratio is noise (tools/growth.py's FLOOR): such compiles show the setup instead
SETS = ('corpus', 'eval', 'ladders')
CEILINGS = (3, 4, 5)        # the powers of ten a step the table tries for R
ALLOWANCES = (6, 7, 8)      # and for the setup allowance A

# One program's compiles in a process of its own: argv[1] the job as JSON. One JSON line per compile.
CHILD = r'''
import json, sys
import native_override  # MARBLE_NATIVE first
import marble_quantum as marble
from marble_quantum._native import compiler, measure
from marble_quantum.syntax import core_mlir
job = json.loads(sys.argv[1])
assert measure.counts(), 'not the measure build'

def compile_one(name, source, point, consts, explore, lower, **extra):
    """`source` is the program's text, or the checked program (a file whose libraries sit beside it)."""
    record = {'set': job['set'], 'name': name, 'point': {k: str(v) for k, v in point.items()}, 'lower': lower, **extra}
    try:
        core = core_mlir.program(marble.check_source(source) if isinstance(source, str) else source)
        text, _files, _diagnostics, failed = compiler.compile(core, {k: [str(v)] for k, v in point.items()}, consts,
                                                             False, explore, lower)
    except Exception as err:  # a refusal before any report: recorded, never a census entry
        record['stop'] = f'{type(err).__name__}: {str(err)[:160]}'
        print(json.dumps(record), flush=True)
        return False
    report = json.loads(text)
    record.update(steps=report['work']['steps'], count=report['measure']['count'],
                  measureSteps=report['measure']['steps'], stages=report['measure']['stages'],
                  frontier=len(report['frontier']), failed=failed)
    print(json.dumps(record), flush=True)
    return True

if job['set'] == 'corpus':
    import corpus_compile as C
    name = job['name']
    explore = C.exploratory(name)
    for point in C.target_points(name):
        compile_one(name, C.checked(name), point, C.consts(name), explore, True)
elif job['set'] == 'eval':
    sys.path.insert(0, job['root'] + '/tools')
    import eval_one
    entry = job['entry']
    source = (eval_one.ROOT / 'eval' / entry['file']).read_text()
    name = entry['file'].removeprefix('programs/').removesuffix('.mb')
    for consts, sizes in eval_one.variants_of(entry)[:1]:  # the entry's own consts: one census entry a size
        for point in sizes:
            compile_one(name, source, point, consts, False, True)
    if entry.get('sweep_2e100'):  # a size the ledger may write as a power, 2^100
        power = lambda v: int(v.split('^')[0]) ** int(v.split('^')[1]) if isinstance(v, str) and '^' in v else v
        point = {k: power(v) for k, v in entry['sweep_2e100'].items()}
        compile_one(name, source, point, entry.get('consts', {}), False, False, sweep=True)
else:
    import growth_families
    table = {**growth_families.families(), **growth_families.lattice_families()}
    family = table[job['name']]
    for x, source in family['members']:
        if x not in job['members']:
            continue
        if not compile_one(job['name'], source, growth_families.point_of(family, x), {}, False, False, x=x):
            break
'''


def jobs_of(sets: list[str]) -> list[dict]:
    out = []
    if 'corpus' in sets:
        names = sorted(p.stem for p in (ROOT / 'tests' / 'programs' / 'corpus').glob('*.mb') if p.stem[0] in 'LW')
        out += [{'set': 'corpus', 'name': n} for n in names]
    if 'eval' in sets:
        runs = json.loads((ROOT / 'eval' / 'expected.json').read_text())['runs']
        out += [{'set': 'eval', 'name': p['file'], 'entry': p, 'root': str(ROOT)}
                for r in runs if not r.get('refused') for p in r['programs']]
    if 'ladders' in sets:
        baseline = json.loads((ROOT / 'tools' / 'growth' / 'baseline-main.json').read_text())['families']
        for name, family in baseline.items():
            members = [m['x'] for m in family['members'] if 'stop' not in m and m['compile'] <= CEILING]
            if members:
                out.append({'set': 'ladders', 'name': name, 'members': members})
    return out


def run_job(job: dict, native: Path) -> list[dict]:
    env = {**os.environ, 'MARBLE_NATIVE': str(native),
           'PYTHONPATH': os.pathsep.join(p for p in (str(ROOT / 'tests'), str(ROOT / 'tools'),
                                                     os.environ.get('PYTHONPATH')) if p)}
    cmd = ['perl', '-e', f'alarm {HANG}; exec @ARGV', '--', sys.executable, '-c', CHILD, json.dumps(job)]
    done = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ROOT / 'frontend')
    records = [json.loads(line) for line in done.stdout.splitlines() if line.startswith('{')]
    if done.returncode != 0:
        records.append({'set': job['set'], 'name': job['name'], 'stop': f'process exit {done.returncode}: '
                        + (done.stderr.strip().splitlines() or [''])[-1][:200]})
    return records


def run(sets: list[str], only: list[str], jobs: int, native: Path, output: Path) -> None:
    todo = [job for job in jobs_of(sets) if not only or job['name'] in only]
    with output.open('w') as out, ThreadPoolExecutor(jobs) as pool:
        for i, records in enumerate(pool.map(lambda job: run_job(job, native), todo)):
            for record in records:
                out.write(json.dumps(record) + '\n')
            out.flush()
            print(f'{i + 1}/{len(todo)} {todo[i]["set"]} {todo[i]["name"]}: {len(records)} compiles', flush=True)


def spread(values: list[float]) -> str:
    if not values:
        return '-'
    values = sorted(values)
    pick = lambda q: values[min(len(values) - 1, int(q * (len(values) - 1) + 0.5))]  # noqa: E731
    return (f'{len(values)} | {values[0]:,.0f} | {pick(0.1):,.0f} | {statistics.median(values):,.0f} | '
            f'{pick(0.9):,.0f} | {pick(0.99):,.0f} | {values[-1]:,.0f}')


def label(record: dict) -> str:
    """A compile as the table names it: its set, program or family (with its member), size and lowering."""
    member = f" x={record['x']}" if 'x' in record else ''
    sizes = ','.join(f'{k}={v}' for k, v in (record.get('point') or {}).items())
    return f"{record['set']} {record['name']}{member} {sizes}{' lowered' if record.get('lower') else ''}"


def table(path: Path, top: int) -> None:
    records = [json.loads(line) for line in path.read_text().splitlines()]
    done = [r for r in records if 'stop' not in r]
    print(f'{len(records)} compiles, {len(records) - len(done)} stopped before a report')
    print("\nThe compiler's count a step, per compile (steps >= FLOOR):")
    print('set | compiles | min | p10 | median | p90 | p99 | max')
    for name in (*SETS, 'all'):
        chosen = [r for r in done if (name == 'all' or r['set'] == name) and r['measureSteps'] >= FLOOR]
        print(f'{name} | ' + spread([r['count'] / r['measureSteps'] for r in chosen]))
    print('\nPer stage (stage steps >= FLOOR):')
    print('stage | stages | min | p10 | median | p90 | p99 | max')
    stages = sorted({s['stage'] for r in done for s in r['stages']}, key=lambda s: (s != 'reading and verifying the '
                                                                                         'program', s))
    for stage in stages:
        ratios = [s['count'] / s['steps'] for r in done for s in r['stages'] if s['stage'] == stage
                  and s['steps'] >= FLOOR]
        print(f'{stage} | ' + spread(ratios))
    small = [r for r in done if r['measureSteps'] < FLOOR]
    print(f'\nThe setup (compiles under FLOOR steps, {len(small)}): count ' + spread([r['count'] for r in small]))
    for stage in stages:
        counts = [s['count'] for r in done for s in r['stages'] if s['stage'] == stage and s['steps'] < FLOOR]
        print(f'  {stage} under FLOOR steps: count ' + spread(counts))
    print(f'\nThe {top} compiles with the most counted operations a step (steps >= FLOOR), with their largest stage:')
    ranked = sorted((r for r in done if r['measureSteps'] >= FLOOR), key=lambda r: -r['count'] / r['measureSteps'])
    for r in ranked[:top]:
        stage = max(r['stages'], key=lambda s: s['count'])
        print(f"  {r['count'] / r['measureSteps']:>12,.0f}  {label(r)}: {r['count']:,} in {r['measureSteps']:,} "
              f"steps; {stage['stage']} {stage['count']:,} in {stage['steps']:,} steps")
    print(f'\nThe {top} stages with the most counted operations a step (stage steps >= FLOOR):')
    ranked = sorted(((s, r) for r in done for s in r['stages'] if s['steps'] >= FLOOR),
                    key=lambda sr: -sr[0]['count'] / sr[0]['steps'])
    for s, r in ranked[:top]:
        print(f"  {s['count'] / s['steps']:>12,.0f}  {label(r)}: {s['stage']} {s['count']:,} in {s['steps']:,} "
              f"steps")
    ratios = [r['count'] / r['measureSteps'] for r in done if r['measureSteps'] >= FLOOR]
    if ratios:
        print('\nCompiles past each power of ten a step (steps >= FLOOR):')
        for power in range(int(math.log10(min(ratios))), int(math.log10(max(ratios))) + 2):
            past = sum(1 for x in ratios if x > 10 ** power)
            print(f'  R = 10^{power}: {past} of {len(ratios)} past it')
    # The ceiling's form: at most R counted operations a step plus a fixed setup allowance A, for a
    # whole compile and for each of its stages; every compile read, whatever its steps.
    stage_records = [s for r in done for s in r['stages']]
    print(f'\nPast count <= R * steps + A, of {len(done)} compiles and {len(stage_records)} stages:')
    print('R \\ A | ' + ' | '.join(f'10^{a}' for a in ALLOWANCES))
    for power in CEILINGS:
        cells = []
        for a in ALLOWANCES:
            whole = sum(1 for r in done if r['count'] > 10 ** power * r['measureSteps'] + 10 ** a)
            parts = sum(1 for s in stage_records if s['count'] > 10 ** power * s['steps'] + 10 ** a)
            cells.append(f'{whole} / {parts}')
        print(f'10^{power} | ' + ' | '.join(cells))
    stopped = [r for r in records if 'stop' in r]
    if stopped:
        print(f'\nStopped before a report ({len(stopped)}):')
        for r in stopped[:top]:
            print(f"  {label(r)}: {r['stop']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('run')
    p.add_argument('--native', default=str(NATIVE))
    p.add_argument('--sets', nargs='*', default=list(SETS), choices=SETS)
    p.add_argument('--only', nargs='*', default=[], help='programs or families by name (default: all)')
    p.add_argument('--jobs', type=int, default=2)
    p.add_argument('-o', '--output', required=True)
    p = sub.add_parser('table')
    p.add_argument('path')
    p.add_argument('--top', type=int, default=25)
    args = parser.parse_args(argv)
    if args.command == 'run':
        run(args.sets, args.only, args.jobs, Path(args.native).resolve(), Path(args.output))
    else:
        table(Path(args.path), args.top)
    return 0


if __name__ == '__main__':
    sys.exit(main())
