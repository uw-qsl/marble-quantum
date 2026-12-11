#!/usr/bin/env python3
"""tools/overlap_census.py [--corpus eval|language|both] [--only WORD ...] [--seconds S] [--jobs J] [-o FILE]: finds
where normalization drops a side. At every term of a normal form's own path the strategy takes one rule application;
the fork check lists the others that applied there. This runs each program of the eval and language corpora through
`marble-opt --marble-unfold --marble-cut --marble-normalize -debug-only=marble-overlaps` (the dev build's, which has
assertions) and counts, per program, each pair (the rule the strategy took, the rule that applied beside it, or the
same rule at another position), and each rule that matched but waited (Normalize/Census.cpp: the letters name the
priorities that held it back: F a family's rule, S a formula sum's, E entry sum's or distribution's, X the exponential
split, C a constant, D a diagonal, W a one-sided factor, Mk k mixed sums), with one example term of each. The waits
name the dropped sides: scale extraction held back by a pin (FW), a second mixed sum, ...

    tools/overlap_census.py --jobs 3 -o build/overlaps.json
    tools/overlap_census.py --table build/overlaps.json       # pair by pair: the programs that have it"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'eval'))
import native_override  # noqa: E402,F401
from native_override import MARBLE_OPT  # noqa: E402

OVERLAP = re.compile(r'^overlap: (?P<taken>.+?) \| the rule `(?P<other>[^`]+)`(?P<where>[^|]*) \| (?P<term>.*)$')
WAIT = re.compile(r'^wait: (?P<rule>[^|]+?) \| (?P<why>[A-Z0-9]*) \| (?P<term>.*)$')


def eval_programs() -> list[tuple[str, str, str]]:
    """(unit, name, cut) of each eval program: the cut is the least of its sizes, as compile cuts the domain."""
    import eval_one as E
    out = []
    ledger = json.loads((ROOT / 'eval' / 'expected.json').read_text())
    for run in ledger['runs']:
        if 'refused' in run:
            continue
        for k, entry in enumerate(run['programs']):
            sizes = [s for _, group in E.variants_of(entry) for s in group]
            least = {p: min(int(s[p]) for s in sizes) for p in sizes[0]} if sizes and sizes[0] else {}
            out.append((f'eval:{run["id"]}:{k}', Path(entry['file']).stem, ', '.join(f'{p} >= {v}' for p, v in least.items())))
    return out


def language_programs() -> list[tuple[str, str, str]]:
    import corpus_compile as C
    out = []
    for name in C.names():
        least = {p: min(point[p] for point in C.target_points(name)) for p in C.checked(name).parameters}
        out.append((f'language:{name}', name, ', '.join(f'{p} >= {v}' for p, v in least.items())))
    return out


def text_of(unit: str) -> str:
    import marble_quantum as marble
    from marble_quantum.syntax import core_mlir
    if unit.startswith('language:'):
        import corpus_compile as C
        return core_mlir.program(C.checked(unit.split(':')[1]))
    ledger = json.loads((ROOT / 'eval' / 'expected.json').read_text())
    _, run_id, index = unit.split(':')
    run = next(r for r in ledger['runs'] if r['id'] == run_id)
    return core_mlir.program(marble.check_file(ROOT / 'eval' / run['programs'][int(index)]['file']))


def census(unit: str, name: str, cut: str, seconds: int) -> dict:
    passes = ['--marble-unfold'] + ([f'--marble-cut=cut="{cut}"'] if cut else []) + [
        '--marble-normalize=fork-check=true', '-debug-only=marble-overlaps']
    try:
        done = subprocess.run(['perl', '-e', f'alarm {seconds}; exec @ARGV', str(MARBLE_OPT), *passes, '-'],
                              input=text_of(unit), capture_output=True, text=True)
    except Exception as err:  # noqa: BLE001  (the front end's refusal: recorded, not fatal)
        return {'unit': unit, 'program': name, 'failed': f'{type(err).__name__}: {str(err)[:200]}'}
    if done.returncode != 0:
        tail = (done.stderr.strip().splitlines() or [f'exit {done.returncode}'])[-1]
        return {'unit': unit, 'program': name, 'failed': tail[:300]}
    pairs: collections.Counter = collections.Counter()
    examples: dict[str, str] = {}
    for line in done.stderr.splitlines():
        if m := OVERLAP.match(line):
            same = m['other'] == m['taken']
            key = f"overlap {m['taken']} | {m['other']}{' (another position)' if same else ''}"
        elif m := WAIT.match(line):
            key = f"wait {m['rule']} [{m['why']}]"
        else:
            continue
        pairs[key] += 1
        examples.setdefault(key, m['term'][:600])
    return {'unit': unit, 'program': name, 'cut': cut, 'pairs': dict(pairs), 'examples': examples}


def table(path: Path) -> int:
    data = json.loads(path.read_text())
    by_pair: dict[str, list[str]] = collections.defaultdict(list)
    for record in data:
        if 'failed' in record:
            print(f'{record["program"]}: FAILED {record["failed"]}')
            continue
        for key, count in record['pairs'].items():
            by_pair[key].append(f'{record["program"]}×{count}')
    for key in sorted(by_pair):
        print(f'{key}: {len(by_pair[key])} programs: {" ".join(by_pair[key])}')
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--corpus', choices=['eval', 'language', 'both'], default='both')
    parser.add_argument('--only', action='append', default=[], metavar='WORD')
    parser.add_argument('--seconds', type=int, default=900)
    parser.add_argument('--jobs', type=int, default=3)
    parser.add_argument('-o', default='build/overlaps.json', metavar='FILE')
    parser.add_argument('--table', metavar='FILE')
    args = parser.parse_args()
    if args.table:
        return table(Path(args.table))
    units = (eval_programs() if args.corpus in ('eval', 'both') else []) + (
        language_programs() if args.corpus in ('language', 'both') else [])
    units = [u for u in units if not args.only or any(w in u[0] or w in u[1] for w in args.only)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(lambda u: census(*u, args.seconds), units))
    (ROOT / args.o).write_text(json.dumps(results, indent=1, ensure_ascii=False) + '\n')
    return table(ROOT / args.o)


if __name__ == '__main__':
    sys.exit(main())
