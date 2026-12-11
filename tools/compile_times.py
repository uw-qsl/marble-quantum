#!/usr/bin/env python3
"""tools/compile_times.py [--runs K] [--only PROGRAM ...] [-o FILE]: MARBLE's compile time for each row of the eval
table, one row per eval program and const setting at the largest size the eval compiles it at (the ledger,
eval/expected.json).

Each row is compiled end to end by `marble compile` at that size and those consts: parse, type check, compile, lower,
and write the OpenQASM files. Every run is a fresh process, and the time is taken inside it around the command
(marble.cli.main), so the interpreter's start-up and the imports are not counted; the whole process's time is recorded
too. One warm-up run, then K timed runs (default 5), all one after another, never in parallel: the median, the least
and the greatest. A row the ledger expects refused is timed the same way, its time to refuse. The output records the
machine, the commit and the build of marble_quantum._native beside the times.

    tools/compile_times.py -o build/compile-times.json
    tools/compile_times.py --compare eval/results/compile-times.json build/compile-times.json
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TIMEOUT = 3600  # one run's limit, in seconds

# One timed run, in its own process: argv[1] the command's arguments as JSON, argv[2] the file for the result.
CHILD = r'''
import contextlib, io, json, sys, time
from marble_quantum.cli import main
argv = json.loads(sys.argv[1])
out = io.StringIO()
start = time.perf_counter()
with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
    code = main(argv)
seconds = time.perf_counter() - start
json.dump({'code': code, 'seconds': seconds, 'output': out.getvalue()[-2000:]}, open(sys.argv[2], 'w'))
'''


def size_key(size: dict) -> tuple:
    return tuple(sorted((k, int(v) if str(v).lstrip('-').isdigit() else 0) for k, v in size.items()))


def rows() -> list[dict]:
    """The eval table's rows, in its order, from the ledger (eval/expected.json, as tools/eval_one.py reads it): per
    program, per const setting, the largest size the eval compiles it at; a run the ledger expects refused, one row."""
    sys.path.insert(0, str(ROOT / 'tools'))
    import eval_one
    out = []
    for run in json.loads((ROOT / 'eval' / 'expected.json').read_text())['runs']:
        for entry in run['programs']:
            program = Path(entry['file']).stem
            if 'refused' in run:
                out.append({'program': program, 'refused': True})
                continue
            for consts, sizes in eval_one.variants_of(entry):
                out.append({'program': program, 'size': max(sizes, key=size_key), 'consts': dict(consts)})
    return out


def command(row: dict, out_dir: Path) -> list[str]:
    argv = ['compile', f'eval/programs/{row["program"]}.mb', '-o', str(out_dir)]
    for k, v in row['size'].items():
        argv += ['-p', f'{k}={v}']
    for k, v in row['consts'].items():
        argv += ['-c', f'{k}={v}']
    return argv


def run_once(argv: list[str], scratch: Path) -> dict:
    result = scratch / 'result.json'
    result.unlink(missing_ok=True)
    out_dir = Path(argv[argv.index('-o') + 1])
    shutil.rmtree(out_dir, ignore_errors=True)
    start = time.perf_counter()
    done = subprocess.run([sys.executable, '-c', CHILD, json.dumps(argv), str(result)], capture_output=True,
                          text=True, timeout=TIMEOUT, cwd=ROOT)
    process = time.perf_counter() - start
    if done.returncode != 0 or not result.exists():
        return {'error': (done.stderr or done.stdout)[-2000:]}
    measured = json.loads(result.read_text())
    measured['process_seconds'] = process
    return measured


def environment() -> dict:
    import marble_quantum._native as native

    def text(cmd):
        return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).stdout.strip()
    cpu = text(['sysctl', '-n', 'machdep.cpu.brand_string']) if sys.platform == 'darwin' else platform.processor()
    cache = ROOT / 'build' / 'python' / 'CMakeCache.txt'
    build = next((line.split('=', 1)[1] for line in cache.read_text().splitlines()
                  if line.startswith('CMAKE_BUILD_TYPE:')), 'unknown') if cache.exists() else 'unknown'
    native_path = Path(native.__file__).resolve()
    return {'commit': text(['git', 'rev-parse', 'HEAD']),
            'uncommitted': [line[3:] for line in text(['git', 'status', '--porcelain']).splitlines()],
            'cpu': cpu, 'cores': text(['sysctl', '-n', 'hw.ncpu']) if sys.platform == 'darwin' else '',
            'os': platform.platform(), 'python': platform.python_version(),
            'native': str(native_path.relative_to(ROOT)) if native_path.is_relative_to(ROOT) else native_path.name,
            'build': build, 'date': time.strftime('%Y-%m-%d %H:%M:%S %z')}


def compare(old: Path, new: Path) -> None:
    """Each row's median in two measurements, and their ratio; the geometric mean of the ratios."""
    a, b = (json.loads(path.read_text()) for path in (old, new))
    for name, m in (('committed', a), ('this run', b)):
        e = m['environment']
        print(f'{name}: {e["cpu"]}, {e["os"]}, {e["build"]} build, commit {e["commit"][:8]}')
    ratios = []
    for x, y in zip(a['rows'], b['rows']):
        if 'median' in x and 'median' in y:
            ratios.append(y['median'] / x['median'])
            print(f'{x["row"]:3} {x["program"]:48} {x["median"]:8.3f} s {y["median"]:8.3f} s  x{ratios[-1]:.2f}')
    print(f'geometric mean of the ratios: x{statistics.geometric_mean(ratios):.2f} over {len(ratios)} rows')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--runs', type=int, default=5, help='timed runs per row, after one warm-up run')
    parser.add_argument('--only', nargs='*', help='only these programs')
    parser.add_argument('-o', type=Path, default=ROOT / 'build' / 'compile-times.json')
    parser.add_argument('--compare', nargs=2, type=Path, metavar=('OLD', 'NEW'), help='compare two measurements')
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
        return 0
    table = []
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        for k, row in enumerate(rows(), 1):
            entry = {'row': k, **row}
            if args.only and row['program'] not in args.only:
                continue
            # a row the ledger expects refused is timed too: its time to refuse (marble compile's exit code nonzero)
            argv = command({'size': {}, 'consts': {}, **row}, scratch / 'out')
            warm = run_once(argv, scratch)
            runs = [run_once(argv, scratch) for _ in range(args.runs)] if 'error' not in warm else []
            times = [r['seconds'] for r in runs if 'error' not in r]
            entry.update({'command': 'marble ' + ' '.join(argv[:argv.index('-o')] + argv[argv.index('-o') + 2:]),
                          'code': warm.get('code'), 'error': warm.get('error'),
                          'seconds': times, 'process_seconds': [r['process_seconds'] for r in runs if 'error' not in r]})
            if times:
                entry.update({'median': statistics.median(times), 'min': min(times), 'max': max(times)})
            table.append(entry)
            print(k, row['program'], row.get('size'), row.get('consts'), f'{entry.get("median", float("nan")):.3f} s'
                  + (' (refused)' if row.get('refused') else ''), flush=True)
    args.o.parent.mkdir(parents=True, exist_ok=True)
    args.o.write_text(json.dumps({'environment': environment(), 'runs': args.runs, 'rows': table}, indent=1) + '\n')
    print('->', args.o)
    return 0


if __name__ == '__main__':
    sys.exit(main())
