#!/usr/bin/env python3
"""tools/scaling_study.py [--family F | --program P --consts JSON --param NAME] [--sizes K ...] [-o FILE]: MARBLE's
compile time against the size N = 2^K of one eval program, with tools/compile_times.py's protocol (`marble compile` end
to end; a warm-up run, then five timed runs, each in a fresh process, one after another; the median, the least and the
greatest, of the time inside the process and of the whole process's wall clock, interpreter start-up and imports
included). The sizes run in a random order (a seed, recorded), so that a drift of the machine is not read as a trend in
N. By default the slowest family of the eval table: the second-order Carleman D2Q9 collision on a lattice of N = 2^n
sites at omega = 3/2, from N = 2 to N = 2^100; --family names one of tools/fable_compare.py's three, at its sizes.

    tools/scaling_study.py -o build/scaling.json
    tools/scaling_study.py --family mm1 -o build/scaling-mm1.json
    tools/scaling_study.py --slowest -o build/scaling-slowest.json   # the table's six slowest programs with a size
    tools/scaling_study.py --compare eval/results/scaling.json build/scaling.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
import compile_times  # noqa: E402

PROGRAM = 'lbm_carleman_second_order_d2q9_lattice'
CONSTS = {'omega': '3/2'}
SIZES = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 80, 100]
SEED = 2026
# --slowest: the six slowest programs of the eval table that have a size (by eval/results/compile-times.json), each
# from its smallest size to the table's: how their compile time changes with the size
GROWTH = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 100]
SLOWEST = [
    {'program': 'lbm_carleman_second_order_d2q9_lattice', 'param': 'n', 'consts': {'omega': '3/2'}, 'sizes': GROWTH},
    {'program': 'hubbard_torus_majorana', 'param': 'L', 'consts': {'t': '1', 'u': '8'},
     'sizes': [2, 3, 4, 6, 8, 12, 16, 24, 32]},
    {'program': 'lbm_d3q27_carleman', 'param': 'n', 'consts': {'tau': '3/5'}, 'sizes': GROWTH},
    {'program': 'lbm_d3q27_carleman_quarter', 'param': 'n', 'consts': {}, 'sizes': GROWTH},
    {'program': 'fem_q4_poisson_periodic_inclusion', 'param': 'n', 'consts': {}, 'sizes': GROWTH},
    {'program': 'lbm_d1q3_carleman', 'param': 'n', 'consts': {'tau': '3/5'}, 'sizes': GROWTH},
]


def spread(values: list[float], name: str) -> dict:
    return {f'{name}median': statistics.median(values), f'{name}min': min(values), f'{name}max': max(values)}


def measure(program: str, param: str, consts: dict, sizes: list[int], runs: int, seed: int) -> list[dict]:
    order = list(sizes)
    random.Random(seed).shuffle(order)
    out = {}
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        for position, k in enumerate(order):
            argv = compile_times.command({'program': program, 'size': {param: k}, 'consts': consts}, scratch / 'out')
            warm = compile_times.run_once(argv, scratch)
            timed = [compile_times.run_once(argv, scratch) for _ in range(runs)] if 'error' not in warm else []
            seconds = [r['seconds'] for r in timed if 'error' not in r]
            process = [r['process_seconds'] for r in timed if 'error' not in r]
            entry = {param: k, 'position': position, 'code': warm.get('code'), 'error': warm.get('error'),
                     'seconds': seconds, 'process_seconds': process}
            if seconds:
                entry.update(spread(seconds, '') | spread(process, 'process_'))
            out[k] = entry
            print(f'{param} = {k}: ' + (f'{entry["median"]:.3f} s, process {entry["process_median"]:.3f} s'
                                        if seconds else f'failed: {entry["error"]}'), flush=True)
    return [out[k] for k in sizes]


def compare(old: Path, new: Path) -> None:
    a, b = (json.loads(path.read_text()) for path in (old, new))
    print(f'committed (commit {a["environment"]["commit"][:8]}, {a["environment"]["cpu"]}) and this run '
          f'({b["environment"]["cpu"]})')
    for x_program, y_program in zip(a.get('programs', [a]), b.get('programs', [b])):
        param = x_program['param']
        print(f'{x_program["program"]} at {x_program["consts"]}:')
        new = {y[param]: y for y in y_program['rows']}
        for x in x_program['rows']:
            y = new.get(x[param], {})
            if 'median' in x and 'median' in y:
                print(f'  {param} = {x[param]:<3} {x["median"]:7.3f} s {y["median"]:7.3f} s  x{y["median"] / x["median"]:.2f}')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--family', help="one of tools/fable_compare.py's families, at its MARBLE sizes")
    parser.add_argument('--slowest', action='store_true', help="the eval table's six slowest programs with a size")
    parser.add_argument('--program', default=PROGRAM)
    parser.add_argument('--param', default='n', help='the parameter N = 2^param')
    parser.add_argument('--consts', type=json.loads, default=CONSTS, help='the consts, as JSON')
    parser.add_argument('--sizes', type=int, nargs='*')
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--seed', type=int, default=SEED, help='the order of the sizes')
    parser.add_argument('-o', type=Path, default=ROOT / 'build' / 'scaling.json')
    parser.add_argument('--compare', nargs=2, type=Path, metavar=('OLD', 'NEW'), help='compare two measurements')
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
        return 0
    if args.slowest:
        programs = [{**{k: v for k, v in p.items() if k != 'sizes'},
                     'rows': measure(p['program'], p['param'], p['consts'], p['sizes'], args.runs, args.seed)}
                    for p in SLOWEST]
        args.o.parent.mkdir(parents=True, exist_ok=True)
        args.o.write_text(json.dumps({'environment': compile_times.environment(), 'runs': args.runs, 'seed': args.seed,
                                      'programs': programs}, indent=1) + '\n')
        print('->', args.o)
        return 0
    program, param, consts, sizes = args.program, args.param, args.consts, args.sizes or SIZES
    if args.family:
        import fable_compare
        f = fable_compare.FAMILIES[args.family]
        program, param, consts = f['program'], f['param'], f['consts']
        sizes = args.sizes or [k for k in fable_compare.MARBLE_SIZES if k >= f['least']]
    rows = measure(program, param, consts, sizes, args.runs, args.seed)
    args.o.parent.mkdir(parents=True, exist_ok=True)
    args.o.write_text(json.dumps({'environment': compile_times.environment(), 'program': program, 'param': param,
                                  'consts': consts, 'runs': args.runs, 'seed': args.seed, 'rows': rows},
                                 indent=1) + '\n')
    print('->', args.o)
    return 0


if __name__ == '__main__':
    sys.exit(main())
