#!/usr/bin/env python3
"""tools/fable_compare.py [--families F ...] [-o FILE]: MARBLE against FABLE, the generic block encoding with a public
implementation (the package fable-circuits), on three families of the eval table as N grows: the second-order Carleman
D2Q9 collision on a lattice of N sites (omega = 3/2), the M/M/1 queue on N states (lam = 1, mu = 3/2) and the
transverse-field Ising ring on N = 2^spins states (J = h = 1).

MARBLE: one compile per size (lowering off: T and R are the lemmas' counts, which every written circuit equals); its
least-alpha circuit's alpha and T + R, and sigma_1's certified lower bound, from N = 2 to 2^100. FABLE: the family's
dense matrix (built and saved first), encoded exactly (no epsilon compression, since MARBLE is exact) in a process of
its own and timed around the encoding: a warm-up run, then up to five timed runs while their total stays under
TIMED_TOTAL seconds, at growing N until a run passes LIMIT_SECONDS or LIMIT_RSS_GB. FABLE encodes A / (d · max|a|), d
the dimension padded to a power of two, so its alpha is d · max|a|, and its non-Clifford gates are its rotations.

    tools/fable_compare.py -o build/fable-compare.json
    tools/fable_compare.py --compare eval/results/fable-compare.json build/fable-compare.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
import compile_times  # noqa: E402

LIMIT_SECONDS, LIMIT_RSS_GB, TIMED_TOTAL = 300, 8, 120
MARBLE_SIZES = [*range(1, 13), 16, 20, 24, 32, 48, 64, 80, 100]
FAMILIES = {
    'carleman': {'program': 'lbm_carleman_second_order_d2q9_lattice', 'param': 'n', 'consts': {'omega': '3/2'},
                 'least': 1, 'fable': range(1, 7)},
    'mm1': {'program': 'queue_mm1', 'param': 'b', 'consts': {'lam': '1', 'mu': '3/2'}, 'least': 1, 'fable': range(1, 14)},
    'tfim': {'program': 'tfim_ring', 'param': 'n', 'consts': {'J': '1', 'h': '1'}, 'least': 3, 'fable': range(3, 14)},
}


def carleman(n: int) -> np.ndarray:
    """I (x) the one-site block, the block being MARBLE's denotation of lbm_carleman_second_order_d2q9 (90 x 90)."""
    import marble_quantum as marble
    program = marble.check_file(ROOT / 'eval' / 'programs' / 'lbm_carleman_second_order_d2q9.mb')
    block = marble.evaluate_with_doubles(program, {}, {'omega': 1.5}).matrix
    return np.kron(np.eye(2 ** n), np.real(block))


def mm1(b: int, lam: float = 1.0, mu: float = 1.5) -> np.ndarray:
    """The M/M/1 generator on 2^b states, column convention, as eval/programs/queue_mm1.mb."""
    size = 2 ** b
    a = np.zeros((size, size))
    for j in range(size):
        if j + 1 < size:
            a[j + 1, j] = lam
        if j > 0:
            a[j - 1, j] = mu
        a[j, j] = -(lam * (j < size - 1) + mu * (j > 0))
    return a


def tfim(n: int, coupling: float = 1.0, field: float = 1.0) -> np.ndarray:
    """-J sum Z_k Z_(k+1) - h sum X_k on a ring of n spins, as eval/programs/tfim_ring.mb."""
    x, z, i = np.array([[0.0, 1.0], [1.0, 0.0]]), np.diag([1.0, -1.0]), np.eye(2)

    def word(ops):
        out = np.array([[1.0]])
        for op in ops:
            out = np.kron(out, op)
        return out
    h = np.zeros((2 ** n, 2 ** n))
    for k in range(n):
        h -= coupling * word([z if q in (k, (k + 1) % n) else i for q in range(n)])
        h -= field * word([x if q == k else i for q in range(n)])
    return h


DENSE = {'carleman': carleman, 'mm1': mm1, 'tfim': tfim}


def marble_side(family: str) -> dict:
    """One compile per size, as `marble compile -p param=K` and the eval do: a compile given many sizes at once prices
    every candidate at each, within one work budget, and can cut candidates a compile at one size keeps."""
    import marble_quantum as marble
    from marble_quantum._native import compiler
    from marble_quantum.syntax import core_mlir
    f = FAMILIES[family]
    core = core_mlir.program(marble.check_file(ROOT / 'eval' / 'programs' / f'{f["program"]}.mb'))
    points = []
    for k in (k for k in MARBLE_SIZES if k >= f['least']):
        report = json.loads(compiler.compile(core, {f['param']: [str(k)]}, f['consts'], False, False, False)[0])
        [head] = [m for m in report['frontier'] if m.get('headline') in ('least α', 'both')]
        points.append({f['param']: k, 'alpha': head['alpha']['decimal'][0], 't': head['t']['at'][0],
                       'r': head['r']['at'][0], 'lo': (head.get('lo') or {}).get('decimal', [None])[0],
                       'efficient': head['efficient'], 'realization': head['realization']})
    return {'program': f['program'], 'param': f['param'], 'consts': f['consts'], 'points': points}


# One FABLE encoding, in its own process: argv[1] the matrix (.npy), argv[2] the file for the result.
CHILD = r'''
import json, sys, time
import numpy as np
from fable import fable
a = np.load(sys.argv[1])
start = time.perf_counter()
circuit, alpha = fable(a)
seconds = time.perf_counter() - start
d = 1 << int(np.ceil(np.log2(a.shape[0])))
ops = dict(circuit.count_ops())
json.dump({'seconds': seconds, 'alpha': float(alpha) * d, 'dim': d, 'rotations': ops.get('ry', 0) + ops.get('rz', 0),
           'cnot': ops.get('cx', 0)}, open(sys.argv[2], 'w'))
'''


def fable_once(matrix: Path, scratch: Path) -> dict:
    out = scratch / 'fable.json'
    out.unlink(missing_ok=True)
    child = subprocess.Popen([sys.executable, '-c', CHILD, str(matrix), str(out)], stdout=subprocess.DEVNULL,
                             stderr=subprocess.PIPE, text=True)
    start, peak = time.perf_counter(), 0
    while child.poll() is None:
        rss = subprocess.run(['ps', '-o', 'rss=', '-p', str(child.pid)], capture_output=True, text=True).stdout.strip()
        peak = max(peak, int(rss or 0))
        if peak > LIMIT_RSS_GB * 1024 * 1024:
            child.kill()
            child.wait()
            return {'failed': f'memory past {LIMIT_RSS_GB} GB'}
        if time.perf_counter() - start > LIMIT_SECONDS:
            child.kill()
            child.wait()
            return {'failed': f'time past {LIMIT_SECONDS} s'}
        time.sleep(0.2)
    if child.returncode != 0 or not out.exists():
        return {'failed': 'error: ' + child.stderr.read()[-300:]}
    result = json.loads(out.read_text())
    result['peak_rss_mb'] = peak / 1024
    return result


def fable_side(family: str, scratch: Path) -> list[dict]:
    out = []
    for k in FAMILIES[family]['fable']:
        a = DENSE[family](k)
        matrix = scratch / 'matrix.npy'
        np.save(matrix, a)
        entry = {'family': family, FAMILIES[family]['param']: k, 'rows': a.shape[0]}
        first = fable_once(matrix, scratch)  # the warm-up
        if 'failed' in first:
            entry['failed'] = first['failed']
            out.append(entry)
            print(f'  FABLE {family} at 2^{k}: {entry["failed"]}', flush=True)
            break
        timed = []
        while len(timed) < 5 and sum(r['seconds'] for r in timed) < TIMED_TOTAL:
            r = fable_once(matrix, scratch)
            if 'failed' in r:
                break
            timed.append(r)
        timed = timed or [first]
        entry.update({key: first[key] for key in ('alpha', 'dim', 'rotations', 'cnot')},
                     seconds=[r['seconds'] for r in timed], median=statistics.median(r['seconds'] for r in timed),
                     peak_rss_mb=max(r['peak_rss_mb'] for r in timed))
        out.append(entry)
        print(f'  FABLE {family} at 2^{k}: {entry["median"]:.3f} s, alpha {entry["alpha"]:.6g}, '
              f'{entry["rotations"]} rotations', flush=True)
    return out


def environment() -> dict:
    env = compile_times.environment()
    from importlib.metadata import version
    # the installed package's version (the fable module's own string lags it: 1.0.1 in fable-circuits 1.0.2)
    env.update(fable=version('fable-circuits'), qiskit=version('qiskit'), numpy=np.__version__)
    return env


def compare(old: Path, new: Path) -> None:
    """MARBLE's results and FABLE's alpha must agree exactly; FABLE's rotation count and the times are printed beside
    the committed ones. FABLE, run as its package provides it, keeps every rotation whose angle is not exactly 0, angles
    that are 0 only up to rounding included, so its count can differ slightly from one platform's arithmetic to
    another's."""
    a, b = (json.loads(path.read_text()) for path in (old, new))
    for family in a['marble']:
        same = a['marble'][family]['points'] == b['marble'][family]['points']
        print(f'{family}: MARBLE alpha, T, R and lo per size {"as committed" if same else "DIFFER"}')
    size = lambda r: r[next(k for k in ('n', 'b') if k in r)]  # noqa: E731
    committed = {(r['family'], size(r)): r for r in a['fable']}
    measured = {(r['family'], size(r)): r for r in b['fable']}
    platform = 0  # FABLE runs whose rotation count differs from the committed one
    for family, k in dict.fromkeys([*committed, *measured]):  # each run by family and size, committed order first
        x, y = committed.get((family, k), {'failed': 'not run'}), measured.get((family, k), {'failed': 'not run'})
        if 'median' in x and 'median' in y:
            exact = 'as committed' if x['alpha'] == y['alpha'] else 'DIFFERS'
            rotations = ('as committed' if x['rotations'] == y['rotations']
                         else f'{y["rotations"]}, committed {x["rotations"]} (this platform\'s rounding: see below)')
            platform += x['rotations'] != y['rotations']
            print(f'  FABLE {family} at 2^{k}: alpha {exact}, rotations {rotations}; '
                  f'{x["median"]:.3f} s, now {y["median"]:.3f} s')
        else:
            print(f'  FABLE {family} at 2^{k}: {x.get("failed", "ran")}, now {y.get("failed", "ran")}')
    if platform:
        runs = f'{platform} run' + 's' * (platform != 1)
        print(f"FABLE's rotation count differs from the committed one in {runs}. This is expected across\n"
              "platforms: FABLE, run out of the box (fable-circuits, its authors' Qiskit implementation), keeps\n"
              'every rotation whose angle is not exactly 0, and an angle that is 0 in exact arithmetic comes out as\n'
              'exactly 0 on some platforms and as about 1e-17 on others, so the count depends on the machine\'s\n'
              "floating-point arithmetic. FABLE's alpha and every MARBLE value are exact and must match.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--families', nargs='*', default=list(FAMILIES))
    parser.add_argument('-o', type=Path, default=ROOT / 'build' / 'fable-compare.json')
    parser.add_argument('--compare', nargs=2, type=Path, metavar=('OLD', 'NEW'), help='compare two measurements')
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
        return 0
    result = {'marble': {}, 'fable': []}
    with tempfile.TemporaryDirectory() as scratch:
        for family in args.families:
            print(family, flush=True)
            result['marble'][family] = marble_side(family)
            result['fable'] += fable_side(family, Path(scratch))
    args.o.parent.mkdir(parents=True, exist_ok=True)
    args.o.write_text(json.dumps({'environment': environment(), 'limits': {'seconds': LIMIT_SECONDS,
                                  'rss_gb': LIMIT_RSS_GB, 'timed_total': TIMED_TOTAL}, **result}, indent=1) + '\n')
    print('->', args.o)
    return 0


if __name__ == '__main__':
    sys.exit(main())
