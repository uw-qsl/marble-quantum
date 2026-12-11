"""tools/ab_frontier.py: compares two compiler builds on every program, so a change's effect is seen everywhere and
not only on the eval rows. A run compiles the corpus (each program at its three smallest sizes), the eval programs (at
their sizes) and any extra programs, each in its own process under a time limit with lowering off, and records both
headlines' α, lo, T, R, qubits and α·(T + R) and the compile's seconds. diff of two runs lists the headlines that got
better, worse or stayed the same, and the compiles that slowed.

    .venv/bin/python tools/ab_frontier.py run A.json [--native A.so] [--extra NAME=FILE.mb[:CONST=VALUE,...]]...
    .venv/bin/python tools/ab_frontier.py diff A.json B.json
    .venv/bin/python tools/ab_frontier.py one KIND NAME [INDEX]          (the worker: one program, one JSON line)

--native names a build's extension (copy it first: a rebuild during the run changes it under the workers).
"""
from __future__ import annotations

import argparse
import json
from fractions import Fraction
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SECONDS = 600  # one program's compiles at all its sizes: past it the program is reported failed
JOBS = 5       # the workers at once; AB_JOBS overrides it


def extra(spec: str) -> tuple[str, Path, dict[str, str]]:
    """Parses an --extra spec, NAME=FILE.mb[:CONST=VALUE,...], into its name, path and consts."""
    name, rest = spec.split('=', 1)
    path, _, consts = rest.partition(':')
    return name, Path(path).resolve(), dict(c.split('=', 1) for c in consts.split(',') if c)


def worker(kind: str, name: str, index: str | None) -> None:
    sys.path.insert(0, str(ROOT / 'tests'))
    sys.path.insert(0, str(ROOT / 'tools'))
    import native_override  # noqa: F401  (MARBLE_NATIVE)
    import corpus_compile as C
    import eval_one as E
    import marble_quantum as marble
    from marble_quantum._native import compiler
    from marble_quantum.syntax import core_mlir
    if kind == 'corpus':
        prog = C.checked(name)
        sizes, consts = C.target_points(name), C.consts(name)
    elif kind == 'eval':
        run = next(r for r in json.loads((ROOT / 'eval' / 'expected.json').read_text())['runs'] if r['id'] == name)
        entry = run['programs'][int(index)]
        prog = marble.check_file(ROOT / 'eval' / entry['file'])
        sizes, consts = E.sizes_of(entry), entry.get('consts', {})
        name = f'{name}/{Path(entry["file"]).stem}'
    else:
        _, path, consts = extra(name)
        prog = marble.check_file(path)
        sizes = [{}]
        name = name.split('=', 1)[0]
    text = core_mlir.program(prog)
    out = {'name': f'{kind}:{name}', 'sizes': []}
    for size in sizes:
        rec = {'size': {p: str(v) for p, v in size.items()}}
        start = time.monotonic()
        try:
            report, *_ = compiler.compile(text, {p: [str(v)] for p, v in size.items()}, consts, False, True, False)
        except compiler.CompilerError as err:
            from marble_quantum.compiler_errors import is_compiler_fault  # the one predicate: a fault is never a
            # refusal
            rec['fault' if is_compiler_fault(str(err)) else 'refused'] = str(err).splitlines()[0][:200]
            out['sizes'].append(rec)
            continue
        rec['seconds'] = round(time.monotonic() - start, 2)
        r = json.loads(report)
        for mark in ('least α', 'least α·(T + R)'):
            h = next((m for m in r['frontier'] if m.get('headline') in (mark, 'both')), None)
            if h is None:
                continue
            at = lambda v: v['at'][0] if v and v.get('at') else None
            rec[mark] = {'realization': h['realization'][:160], 'alpha': h['alpha']['decimal'][0],
                         'lo': h['lo']['decimal'][0], 't': at(h['t']), 'r': at(h['r']), 'qubits': at(h['qubits']),
                         'alphaCost': at(h['alphaCost'])}
        rec['frontier'] = len(r['frontier'])
        out['sizes'].append(rec)
    print(json.dumps(out, ensure_ascii=False))


def jobs(extras: list[str]) -> list[list[str]]:
    sys.path.insert(0, str(ROOT / 'tests'))
    import corpus_compile as C
    out = [['corpus', n] for n in C.names()]
    for run in json.loads((ROOT / 'eval' / 'expected.json').read_text())['runs']:
        out += [['eval', run['id'], str(k)] for k in range(len(run['programs']))]
    return out + [['extra', spec] for spec in extras]


def run(path: str, native: str | None, extras: list[str]) -> None:
    env = dict(os.environ)
    native = native or env.get('MARBLE_NATIVE')
    if native:  # absolute: the workers run in frontend/
        env['MARBLE_NATIVE'] = str(Path(native).resolve())

    def one(job: list[str]) -> dict:
        cmd = ['perl', '-e', f'alarm {SECONDS}; exec @ARGV', sys.executable, str(Path(__file__).resolve()), 'one', *job]
        done = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT / 'frontend', env=env)
        lines = done.stdout.strip().splitlines()
        if done.returncode != 0 or not lines:
            tail = (done.stderr.strip().splitlines() or [f'exit {done.returncode}'])[-1]
            return {'name': ':'.join(job), 'failed': tail[:300]}
        return json.loads(lines[-1])

    with ThreadPoolExecutor(max_workers=int(os.environ.get('AB_JOBS', JOBS))) as pool:
        results = list(pool.map(one, jobs(extras)))
    Path(path).write_text(json.dumps(results, ensure_ascii=False, indent=1))


def number(v) -> Fraction | None:
    """A rational report value, including a product of the exact priced factors."""
    try:
        if isinstance(v, str) and v.startswith('(') and ') * ' in v:
            alpha, cost = v[1:].rsplit(') * ', 1)
            return Fraction(alpha) * Fraction(cost)
        return Fraction(v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def diff(a_path: str, b_path: str) -> None:
    """The headlines better, worse and the same from A to B (a value that becomes known is better, one that becomes
    unknown worse), the compiles that slowed, and what neither side could compare: a program failed on both, or sizes
    that differ in number."""
    a = {r['name']: r for r in json.loads(Path(a_path).read_text())}
    b = {r['name']: r for r in json.loads(Path(b_path).read_text())}
    better = worse = same = failed = 0
    for name in sorted(set(a) | set(b)):
        x, y = a.get(name, {}), b.get(name, {})
        if 'failed' in x or 'failed' in y:
            failed += 1
            print(f'FAILED {name}: A={x.get("failed", "ok")} B={y.get("failed", "ok")}')
            continue
        if len(x.get('sizes', [])) != len(y.get('sizes', [])):
            print(f'SIZES {name}: A has {len(x.get("sizes", []))}, B {len(y.get("sizes", []))}')
        for sx, sy in zip(x.get('sizes', []), y.get('sizes', [])):
            for mark in ('least α', 'least α·(T + R)'):
                hx, hy = sx.get(mark), sy.get(mark)
                if hx is None or hy is None:
                    if (hx is None) != (hy is None):
                        print(f'{name} {sx["size"]} {mark}: A={hx} B={hy} {sx.get("refused")} {sy.get("refused")}')
                    continue
                key = 'alpha' if mark == 'least α' else 'alphaCost'
                va, vb = number(hx[key]), number(hy[key])
                if (va is None) != (vb is None):  # unknown on one side: the known one is the better
                    gained = va is None
                elif va is None or abs(va - vb) <= Fraction(1, 10**9) * max(1, abs(va)):
                    same += hx == hy
                    if hx != hy:
                        print(f'{name} {sx["size"]} {mark}: same {key}, A {hx["realization"][:70]} | B '
                              f'{hy["realization"][:70]} T {hx["t"]}->{hy["t"]} R {hx["r"]}->{hy["r"]}')
                    continue
                else:
                    gained = vb < va
                better += gained
                worse += not gained
                print(f'{"BETTER" if gained else "WORSE"} {name} {sx["size"]} {mark}: {key} {hx[key]} -> {hy[key]}, '
                      f'lo {hx["lo"]} -> {hy["lo"]}, T {hx["t"]}->{hy["t"]} R {hx["r"]}->{hy["r"]} '
                      f'q {hx["qubits"]}->{hy["qubits"]}\n    A {hx["realization"][:110]}\n'
                      f'    B {hy["realization"][:110]}')
            ta, tb = sx.get('seconds'), sy.get('seconds')
            if ta and tb and tb > 2 * ta + 1:
                print(f'SLOWER {name} {sx["size"]}: {ta}s -> {tb}s')
    print(f'better {better}, worse {worse}, identical {same}, failed {failed}')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run')
    r.add_argument('out')
    r.add_argument('--native')
    r.add_argument('--extra', action='append', default=[])
    d = sub.add_parser('diff')
    d.add_argument('a')
    d.add_argument('b')
    o = sub.add_parser('one')
    o.add_argument('kind')
    o.add_argument('name')
    o.add_argument('index', nargs='?')
    args = parser.parse_args()
    if args.command == 'one':
        worker(args.kind, args.name, args.index)
    elif args.command == 'run':
        run(args.out, args.native, args.extra)
    else:
        diff(args.a, args.b)
    return 0


if __name__ == '__main__':
    sys.exit(main())
