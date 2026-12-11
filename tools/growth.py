#!/usr/bin/env python3
"""tools/growth.py: the growth sweep. Each family of tools/growth_families.py (literal powers in k, chains in m,
sizes in n) is compiled member by member, each in a fresh process, lowering off and then on; it records work counted,
never time: the meter's steps by stage (compile: up to the headlines; lower: on minus off), classes, nodes and the
frontier's size, and the circuit's qubits, T, R and gates, with the headline's α, lo and tight verdict. A family stops
at its first member that is refused or fails, or whose compile or lowering takes more than CEILING steps: its reach
(cap) is a count, the same on a busy machine and a quiet one. A perl alarm of HANG seconds only guards against a hang
(a finding, never a cap). Each family's growth order is the slope of log(count) against log(x) over its upper half;
`compare` flags a family whose order in steps or classes is worse than the baseline's (by more than ORDER_SLACK, its top
count also more than TOP_SLACK times the baseline's, past FLOOR), and a member the baseline compiled that the new build
does not, unless tools/growth/families-known.json records the flag (the work list, which only shrinks: --update-known
drops what is gone). `targets` reads the contracts the compiler does not meet (tools/growth/targets.json,
tools/growth_targets.py) from a run, PASS or FAIL with the measured value; `check` reports them too, and fails only on
its flags. tests/test_growth_orders.py runs a slice of the valued families on every check (each family flat or growing
as tests/ledger/growth_orders.tsv records it), and all of them with MARBLE_LONG=1.

In the measure build (CMake preset `measure`, marble/math/Measure.h) each member also records the compiler's count of
its compile (`counted`) and of its lowering (`lowerCounted`, on minus off), with their orders beside the steps': the
measure the cost promise is tested by. `compare` and the ceiling read steps only.

The report has no per-site tally of steps in its work, so no gate on each conversion site's own work is made here.

    tools/growth.py run [--native SO] [--only FAMILY ...] [--ceiling 4000000] [--jobs 2] -o OUT.json
    tools/growth.py compare BASE.json NEW.json
    tools/growth.py check [--native SO] [--baseline tools/growth/baseline-main.json] [-o OUT.json] [--update-known]
    tools/growth.py targets [RUN.json]   (default: the baseline)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
import growth_families  # noqa: E402
import growth_targets  # noqa: E402

BASELINE = ROOT / 'tools' / 'growth' / 'baseline-main.json'
FAMILIES_KNOWN = ROOT / 'tools' / 'growth' / 'families-known.json'  # compare's known flags
CEILING = 4_000_000  # steps of a member's compile, or of its lowering, past which its family stops: below the
#                      witnesses' cut (Budget::decision_steps, 5M), where steps flatten and lo is lost
HANG = 600           # seconds after which a member's process is killed: a hang guard far above the ceiling's time
ORDER_SLACK = 0.25   # an order this much above the baseline's is flagged ...
TOP_SLACK = 1.25     # ... where the top member's count is also this many times the baseline's ...
FLOOR = {'compile': 2000, 'lower': 2000, 'classes': 20}  # ... and at least this (small counts are noise)
STAGES = ('compile', 'lower', 'classes')
COUNTED = ('counted', 'lowerCounted')  # the compiler's count, in the measure build only

# One compile, in its own process: argv[1] the source, argv[2] the point as JSON, argv[3] '1' to lower.
CHILD = r'''
import json, sys
import native_override  # MARBLE_NATIVE first
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir
source, point, lower = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3] == '1'
try:
    core = core_mlir.program(marble.check_source(source))
    r = json.loads(compiler.compile(core, {k: [str(v)] for k, v in point.items()}, {}, False, False, lower)[0])
except Exception as e:
    print(json.dumps({'stop': f'error: {type(e).__name__}: {str(e)[:200]}'}))
    sys.exit(0)
w = r['work']
out = {'steps': w['steps'], 'classes': w['classes'], 'nodes': w['nodes'], 'held': w['held'],
       'expressions': w['expressions'], 'bits': w['bits'], 'frontier': len(r['frontier'])}
if 'measure' in r:  # the measure build: the compiler's count of the whole compile
    out['counted'] = r['measure']['count']
head = next((m for m in r['frontier'] if m.get('headline')), None)
if head is None:
    out['stop'] = 'refused: ' + ('; '.join(r.get('refusals') or []) or 'no frontier')[:200]
else:
    tight = head['verdicts']['tight']  # at the one size compiled
    out.update(route=head['realization'][:200], alpha=head['alpha']['decimal'][0],
               lo=((head.get('lo') or {}).get('decimal') or [None])[0], tight=tight['verdict'][0],
               constant=tight['constant'][0], ratio=((head.get('ratio') or {}).get('high') or [None])[0])
c = (r.get('circuits') or [None])[0]
if lower and c is not None:
    out['circuit'] = {'qubits': c['qubits'], 't': c['t'], 'r': c['r'], 'gates': c['gates'], 'refusal': c['refusal']}
print(json.dumps(out))
'''


def environment(native: str | None) -> dict:
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(p for p in (str(ROOT / 'tests'), os.environ.get('PYTHONPATH'))
                                                       if p)}
    if native:
        env['MARBLE_NATIVE'] = str(Path(native).resolve())
    return env


def compile_once(source: str, point: dict, lower: bool, env: dict) -> dict:
    cmd = ['perl', '-e', f'alarm {HANG}; exec @ARGV', '--', sys.executable, '-c', CHILD, source, json.dumps(point),
           '1' if lower else '0']
    done = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ROOT / 'frontend')
    if done.returncode in (142, -14):
        return {'stop': f'HANG: killed after {HANG} s'}
    try:
        return json.loads(done.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        return {'stop': f'exit {done.returncode}: ' + (done.stderr.strip().splitlines() or [''])[-1][:200]}


def member(x: int, source: str, point: dict, ceiling: int, env: dict) -> dict:
    """One member: lowering off (the compile's counts), then on (lowering's steps and the circuit); past the ceiling
    its counts are kept beside the stop. `src` is the source's digest, by which a baseline's member is matched."""
    rec = {'x': x, 'src': hashlib.sha1(source.encode()).hexdigest()[:12]}
    off = compile_once(source, point, False, env)
    if 'stop' in off:
        return {**rec, 'stop': off['stop']}
    counts = {'compile': off['steps'], **{k: off[k] for k in ('classes', 'nodes', 'held', 'expressions', 'bits',
                                                               'frontier', 'counted') if k in off}}
    if off['steps'] > ceiling:
        return {**rec, **counts, 'stop': f"past the ceiling: {off['steps']} compile steps"}
    on = compile_once(source, point, True, env)
    if 'stop' in on:
        return {**rec, **counts, 'stop': 'lowering: ' + on['stop']}
    if on['steps'] - off['steps'] > ceiling:
        return {**rec, **counts, 'stop': f"past the ceiling: {on['steps'] - off['steps']} lowering steps"}
    lowered = {'lowerCounted': on['counted'] - off['counted']} if 'counted' in on and 'counted' in off else {}
    return {**rec, **counts, 'lower': on['steps'] - off['steps'], **lowered,
            **{k: off.get(k) for k in ('route', 'alpha', 'lo', 'tight', 'constant', 'ratio')},
            'circuit': on.get('circuit')}


def sweep(name: str, family: dict, ceiling: int, env: dict) -> dict:
    """A family's members in order until the first one that stops."""
    members = []
    for x, source in family['members']:
        rec = member(x, source, growth_families.point_of(family, x), ceiling, env)
        members.append(rec)
        circuit = rec.get('circuit') or {}
        print(f"{name} {family['axis']}={x}: " + (rec.get('stop') or f"compile {rec['compile']} lower {rec['lower']} "
                                                  f"classes {rec['classes']} gates {circuit.get('gates')} "
                                                  f"{circuit.get('refusal') or ''}"), flush=True)
        if 'stop' in rec:
            break
    return summarize({'axis': family['axis'], 'point': family['point'], 'example': family['members'][0][1],
                      'members': members})


def counts(members: list[dict], stage: str) -> list[tuple[int, int]]:
    """(x, count) of the members that compiled; lowering's only where a circuit was written (not refused)."""
    return [(m['x'], m[stage]) for m in members if 'stop' not in m and stage in m
            and not (stage in ('lower', 'lowerCounted') and (m.get('circuit') or {}).get('refusal'))]


def summarize(family: dict) -> dict:
    """The family's cap (its last member that compiled), why it stopped, and each stage's order."""
    ok = [m for m in family['members'] if 'stop' not in m]
    stages = STAGES + tuple(st for st in COUNTED if any(st in m for m in ok))
    return {**family, 'cap': ok[-1]['x'] if ok else None,
            'stopped': next((m['stop'] for m in family['members'] if 'stop' in m), None),
            'order': {st: order(counts(family['members'], st)) for st in stages}}


order = growth_targets.order  # the slope of log(count) on log(x) over the upper half


def run(names: list[str], ceiling: int, jobs: int, native: str | None) -> dict:
    env, table = environment(native), {**growth_families.families(), **growth_families.lattice_families()}
    unknown = [n for n in names if n not in table]
    if unknown:
        raise SystemExit(f'growth: no family {unknown}; families: {", ".join(table)}')
    with ThreadPoolExecutor(jobs) as pool:
        futures = {n: pool.submit(sweep, n, table[n], ceiling, env) for n in names}
        fams = {n: f.result() for n, f in futures.items()}
    return {'native': native or 'installed', 'ceiling': ceiling, 'families': fams}


def dump(run: dict) -> str:
    """A run as JSON, a member a line."""
    def items(obj: dict, indent: str, skip: str) -> list[str]:
        return [f'{indent}{json.dumps(k)}: {json.dumps(v, ensure_ascii=False)},' for k, v in obj.items() if k != skip]
    lines = ['{', *items(run, ' ', 'families'), ' "families": {']
    for i, (name, fam) in enumerate(run['families'].items()):
        members = [json.dumps(m, ensure_ascii=False) for m in fam['members']]
        lines += [f'  {json.dumps(name)}: {{', *items(fam, '   ', 'members'), '   "members": [',
                  *(f'    {m},' for m in members[:-1]), *(f'    {m}' for m in members[-1:]), '   ]',
                  '  }' + (',' if i < len(run['families']) - 1 else '')]
    return '\n'.join(lines + [' }', '}']) + '\n'


def compare(base: dict, new: dict, known: Path = FAMILIES_KNOWN, update: bool = False) -> list[str]:
    """The flags of `new` against `base` that the known list does not record (known_gate), printed per family with
    each stage's order."""
    flags = []  # (known_key, line)
    for name, b in base['families'].items():
        n = new['families'].get(name)
        if n is None:
            continue
        bm, nm = {m['x']: m for m in b['members']}, {m['x']: m for m in n['members']}
        common = {x for x in bm if x in nm and 'stop' not in bm[x] and 'stop' not in nm[x]}
        line = [f"{name}: cap {b['cap']} -> {n['cap']}"]
        for x in sorted(bm):
            if 'stop' not in bm[x] and (x not in nm or 'stop' in nm[x]):
                now = nm.get(x, {}).get('stop', 'not run')
                flags.append(((name, 'lost', x), f"{name}: {b['axis']}={x} compiled in the baseline, now {now}"))
        for st in STAGES:
            both = sorted({x for x, _ in counts(b['members'], st)} & {x for x, _ in counts(n['members'], st)} & common)
            ob, on = (order([(x, m[x][st]) for x in both]) for m in (bm, nm))
            if ob is None or on is None:
                continue
            top_b, top_n = bm[both[-1]][st], nm[both[-1]][st]
            line.append(f'{st} {b["axis"]}^{ob} -> ^{on} (top {top_b} -> {top_n})')
            worse = worse_order([(x, bm[x][st]) for x in both], [(x, nm[x][st]) for x in both], st)
            if worse:
                flags.append(((name, 'order', st), f"{name}: {st} {worse.replace('k^', b['axis'] + '^')}"))
        print('  '.join(line))
    return known_gate(flags, set(base['families']) & set(new['families']), known, update)


def worse_order(base: list[tuple[int, int]], new: list[tuple[int, int]], stage: str) -> str:
    """'' unless the counts `new` grow worse than `base` at the same members: an order more than ORDER_SLACK above
    the baseline's, the top member's count more than TOP_SLACK times the baseline's and at least FLOOR; else what
    grew."""
    ob, on = order(base), order(new)
    if ob is None or on is None:
        return ''
    (top, top_b), (_, top_n) = base[-1], new[-1]
    if on > ob + ORDER_SLACK and top_n > TOP_SLACK * top_b and top_n >= FLOOR[stage]:
        return f"grows as k^{on} against the baseline's ^{ob} ({top_n} against {top_b} at {top})"
    return ''


def known_key(entry: dict) -> tuple[str, str, int | str]:
    return entry['family'], entry['flag'], entry['at']


def known_flags(path: Path = FAMILIES_KNOWN) -> list[dict]:
    return json.loads(path.read_text())['known'] if path.exists() else []


def known_gate(found: list[tuple[tuple, str]], measured: set[str], path: Path = FAMILIES_KNOWN,
               update: bool = False) -> list[str]:
    """The found flags, each (known_key, line), that the list at `path` does not record, and each recorded flag of a
    `measured` family no longer found (GONE: a stale entry fails as a new flag does, until `update` drops it); the
    recorded ones found printed KNOWN with their owners and reasons. Nothing adds to the list but a hand, with an owner
    and a reason."""
    recorded, keys = {known_key(e): e for e in known_flags(path)}, {k for k, _ in found}
    new, stale = [], []
    for k, line in found:
        if k in recorded:
            print(f"KNOWN {line}; owner {recorded[k]['owner']}: {recorded[k]['reason']}")
        else:
            new.append(line)
    gone = [e for k, e in recorded.items() if e['family'] in measured and k not in keys]
    for e in gone:
        line = f"GONE {e['family']}: {e['flag']} at {e['at']} no longer flagged (owner {e['owner']})"
        print(line + ('' if update else '; drop it with --update-known'))
        if not update:
            stale.append(line)
    if update and gone:
        doc = json.loads(path.read_text())
        doc['known'] = [e for e in doc['known'] if e not in gone]
        path.write_text(dump_known(doc))
    print(f'families: {len(new)} new, {len(found) - len(new)} known, {len(gone)} gone')
    return new + stale


def dump_known(doc: dict) -> str:
    """The known list as JSON, an entry a line."""
    entries = ',\n'.join(f'  {json.dumps(e, ensure_ascii=False)}' for e in doc['known'])
    return ('{\n "about": ' + json.dumps(doc['about'], ensure_ascii=False) + ',\n "known": [\n' + entries
            + ('\n' if entries else '') + ' ]\n}\n')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('run', 'check'):
        p = sub.add_parser(name)
        p.add_argument('--native', help='a build\'s _native*.so (MARBLE_NATIVE); default: the installed extension')
        p.add_argument('--only', nargs='*', default=[], help='families (default: all)')
        p.add_argument('--ceiling', type=int, help=f'steps (default: the baseline\'s for check, else {CEILING})')
        p.add_argument('--jobs', type=int, default=2)
        p.add_argument('-o', '--output')
        if name == 'check':
            p.add_argument('--baseline', default=str(BASELINE))
            p.add_argument('--update-known', action='store_true', help='drop the known flags no longer found')
    p = sub.add_parser('compare')
    p.add_argument('base')
    p.add_argument('new')
    sub.add_parser('targets').add_argument('run', nargs='?', default=str(BASELINE))
    args = parser.parse_args(argv)
    if args.command == 'targets':
        growth_targets.report(json.loads(Path(args.run).read_text()))
        return 0
    if args.command == 'compare':
        flags = compare(json.loads(Path(args.base).read_text()), json.loads(Path(args.new).read_text()))
    else:
        base = json.loads(Path(args.baseline).read_text()) if args.command == 'check' else None
        names = args.only or (list(base['families']) if base else list(growth_families.families()))
        ceiling = args.ceiling or (base['ceiling'] if base else CEILING)
        out = run(names, ceiling, args.jobs, args.native)
        if args.output:
            Path(args.output).write_text(dump(out))
        flags = compare(base, out, update=args.update_known) if base else []
        if base:
            growth_targets.report(out)
    for f in flags:
        print('FLAG', f)
    print(f'growth: {len(flags)} flag(s)')
    return 1 if flags else 0


if __name__ == '__main__':
    sys.exit(main())
