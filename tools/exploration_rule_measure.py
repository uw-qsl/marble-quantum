#!/usr/bin/env python3
"""tools/exploration_rule_measure.py [--corpus eval|language] [--only WORD ...] [--rule NAME ...] [--jobs J] [--seconds S]
[--lower] [-o DIR]: leaves out individual exploration rules, to show what each one contributes. Every program of the eval corpus
(eval/expected.json: its simulated sizes, its targets' sizes, the 2^100 sweep's numeric sizes) and of the language
corpus (tests/programs/corpus: its three smallest target sizes) is compiled at each size with every rule on, and again
with each rule that added a node left out (`--without-rule`; a rule that added none leaves the graph as it is). Per
size and per headline: the realization, alpha, T, R, qubits, alpha·(T + R) and the verdicts (efficient, the blockers,
alpha polylog). Lowering is off by default (the report's T, R and qubits are the lemmas' costs, equal to the written
circuit's wherever one is written; --lower writes the circuits, and adds their depth and gates).

    tools/exploration_rule_measure.py --corpus eval --jobs 3 -o build/exploration-rules
    tools/exploration_rule_measure.py --summary build/exploration-rules        # the differences, program by program
    tools/exploration_rule_measure.py --targets build/exploration-rules        # the eval targets against the default headline

One JSON file per program in DIR; each program runs in a process of its own under a time limit."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'tests'))
DEFAULT_SECONDS = 3600  # one program's compilations at every size and variant


def eval_units() -> list[tuple[str, str]]:
    ledger = json.loads((ROOT / 'eval' / 'expected.json').read_text())
    out = []
    for run in ledger['runs']:
        if 'refused' in run:
            continue
        for k, entry in enumerate(run['programs']):
            out.append((f'eval:{run["id"]}:{k}', Path(entry['file']).stem))
    return out


def language_units() -> list[tuple[str, str]]:
    import corpus_compile as C
    return [(f'language:{name}', name) for name in C.names()]


def eval_cases(unit: str):
    """(program text, [(consts, size, explore)]) of one eval program: sizes_of and variants_of as tools/eval_one.py."""
    import eval_one as E
    import marble_quantum as marble
    from marble_quantum.syntax import core_mlir
    _, run_id, index = unit.split(':')
    run = next(r for r in json.loads((ROOT / 'eval' / 'expected.json').read_text())['runs'] if r['id'] == run_id)
    entry = run['programs'][int(index)]
    text = core_mlir.program(marble.check_file(ROOT / 'eval' / entry['file']))
    cases = []
    for consts, sizes in E.variants_of(entry):
        extra = entry.get('sweep_2e100')
        every = list(sizes)
        if extra and not any(isinstance(v, str) for v in extra.values()) and extra not in every and consts == entry.get(
                'consts', {}):
            every.append(dict(extra))
        cases += [(consts, size, False) for size in every]
    return text, cases


def language_cases(unit: str):
    import corpus_compile as C
    from marble_quantum.syntax import core_mlir
    name = unit.split(':')[1]
    explore = C.exploratory(name)
    values = C.consts(name)
    return core_mlir.program(C.checked(name)), [(values, point, explore) for point in C.target_points(name)]


def members(report: dict, lowered: bool) -> list[dict]:
    out = []
    circuits = {c['headline']: c for c in report.get('circuits', [])}
    for r in report['frontier']:
        if not r.get('headline'):
            continue
        at = lambda v: v['at'][0] if v and v.get('at') else None
        m = {'headline': r['headline'], 'realization': r['realization'], 'alpha': r['alpha']['decimal'][0],
             'alphaExpression': r['alpha'].get('expression'), 't': at(r['t']), 'r': at(r['r']),
             'qubits': at(r['qubits']), 'alphaCost': at(r['alphaCost']), 'efficient': r['efficient'],
             'blockers': sorted([b['piece'], b['fallback']] for b in r['blockers']),
             'alphaPolylog': r['alphaPolylog']['verdict']}
        if lowered:
            c = circuits.get(r['headline'])
            if c and not c.get('refusal'):
                m |= {'circuitT': c['t'], 'circuitR': c['r'], 'circuitQubits': c['qubits'], 'depth': c['depth'],
                      'gates': c['gates']}
        out.append(m)
    return out


def measure(unit: str, rules: list[str], lower: bool, target_rules: list[str] | None) -> dict:
    from marble_quantum._native import compiler
    text, cases = eval_cases(unit) if unit.startswith('eval:') else language_cases(unit)
    out = {'unit': unit, 'sizes': []}
    for consts, size, explore in cases:
        targets = {p: [str(v)] for p, v in size.items()}
        record = {'size': size, 'consts': consts, 'variants': {}}

        def run(without):
            try:
                report, *_ = compiler.compile(text, targets, consts, False, explore, lower, without_rules=without)
            except compiler.CompilerError as err:
                from marble_quantum.compiler_errors import is_compiler_fault  # the one predicate: a fault is never a
                # refusal
                kind = 'fault' if is_compiler_fault(str(err)) else 'refused'
                return {kind: str(err).strip().splitlines()[0][:200] if str(err).strip() else kind}, {}
            parsed = json.loads(report)
            return {'headlines': members(parsed, lower)}, dict(parsed['trace']['explorationRules'])

        record['variants']['default'], added = run([])
        record['added'] = added
        for rule in rules:
            if target_rules is not None and rule not in target_rules:
                continue
            if added.get(rule, 0) == 0 and 'refused' not in record['variants']['default']:
                record['variants'][rule] = 'inert'  # it added no node: leaving it out changes nothing
                continue
            record['variants'][rule], _ = run([rule])
        out['sizes'].append(record)
    return out


def one(args) -> int:
    import native_override  # noqa: F401
    from marble_quantum._native import compiler
    rules = compiler.exploration_rule_names()
    print(json.dumps(measure(args.one, rules, args.lower, args.rule or None), ensure_ascii=False))
    return 0


def run_unit(unit: str, name: str, args, out_dir: Path) -> str:
    target = out_dir / (unit.replace(':', '_') + '.json')
    command = ['perl', '-e', f'alarm {args.seconds}; exec @ARGV', sys.executable, str(Path(__file__).resolve()), '--one',
               unit] + (['--lower'] if args.lower else []) + [x for m in args.rule for x in ('--rule', m)]
    done = subprocess.run(command, capture_output=True, text=True, cwd=ROOT / 'frontend')
    lines = done.stdout.strip().splitlines()
    if done.returncode != 0 or not lines:
        tail = (done.stderr.strip().splitlines() or [f'exit {done.returncode}'])[-1]
        target.write_text(json.dumps({'unit': unit, 'program': name, 'failed': tail[:300]}) + '\n')
        return f'{unit} {name} FAILED {tail[:100]}'
    result = json.loads(lines[-1])
    result['program'] = name
    target.write_text(json.dumps(result, indent=1, ensure_ascii=False) + '\n')
    return f'{unit} {name}'


def tr(m: dict) -> str | None:
    """T + R of a member as a decimal text (None if either is missing)."""
    try:
        return str(int(m['t']) + int(m['r']))
    except (TypeError, ValueError):
        return None


def differences(a: dict, b: dict) -> dict[str, tuple]:
    """What differs between two members of one headline: alpha, T + R (and T, R, qubits), the verdicts, or only the
    realization's text."""
    out = {}
    if a['alpha'] != b['alpha']:
        out['alpha'] = (a['alpha'], b['alpha'])
    if tr(a) != tr(b):
        out['T+R'] = (tr(a), tr(b))
    elif (a['t'], a['r']) != (b['t'], b['r']):
        out['T,R'] = ((a['t'], a['r']), (b['t'], b['r']))
    if a['qubits'] != b['qubits']:
        out['qubits'] = (a['qubits'], b['qubits'])
    if (a['efficient'], a['blockers'], a['alphaPolylog']) != (b['efficient'], b['blockers'], b['alphaPolylog']):
        out['verdict'] = ((a['efficient'], len(a['blockers']), a['alphaPolylog']),
                          (b['efficient'], len(b['blockers']), b['alphaPolylog']))
    if not out and a['realization'] != b['realization']:
        out['realization'] = (a['realization'][:60], b['realization'][:60])
    return out


def summary(directory: Path) -> int:
    """Per program and rule: the nodes it adds, and where leaving it out changes a headline, grouped by what changes,
    with the first size's before (every rule on) and after (the rule left out)."""
    fired: dict[str, set[str]] = {}
    failed = []
    rows = []
    for path in sorted(directory.glob('*.json')):
        data = json.loads(path.read_text())
        if 'failed' in data:
            failed.append(f"{data.get('program')}: FAILED {data['failed']}")
            continue
        found: dict[tuple, list] = {}
        for record in data['sizes']:
            for rule, added in record['added'].items():
                if added:
                    fired.setdefault(rule, set()).add(data['program'])
            base = record['variants']['default']
            for rule, variant in record['variants'].items():
                if rule == 'default' or variant == 'inert':
                    continue
                if 'refused' in base or 'refused' in variant:
                    if base != variant:
                        found.setdefault((rule, 'refusal'), []).append((record['size'], base.get('refused'), variant.get('refused')))
                    continue
                if len(base['headlines']) != len(variant['headlines']):  # one realization is both headlines, or not
                    found.setdefault((rule, 'headlines', 'count'), []).append(
                        (record['size'], [(h['alpha'], tr(h)) for h in base['headlines']],
                         [(h['alpha'], tr(h)) for h in variant['headlines']]))
                    continue
                for a, b in zip(base['headlines'], variant['headlines']):
                    for kind, change in differences(a, b).items():
                        found.setdefault((rule, a['headline'], kind), []).append((record['size'], *change))
        for key, hits in found.items():
            sizes = ', '.join(','.join(f'{k}={v}' for k, v in h[0].items()) or '-' for h in hits[:6])
            rows.append((data['program'], *key, len(hits), sizes, hits[0][1], hits[0][2]))
    for rule, programs in fired.items():
        print(f'{rule}: adds nodes in {len(programs)} programs')
    for r in rows:
        print(' | '.join(str(x) for x in r))
    print('\n'.join(failed))
    print(f'{len(rows)} program/exploration rule/headline/kind groups')
    return 0


def targets(directory: Path) -> int:
    """Each target of eval/expected.json at the sizes measured, against the least alpha of the default (every rule on):
    how far above it the headline is, in percent (a result within 1% of its target counts as met)."""
    import eval_target
    ledger = json.loads((ROOT / 'eval' / 'expected.json').read_text())
    checked, over = 0, []
    for run in ledger['runs']:
        for k, entry in enumerate(run['programs']):
            path = directory / f'eval_{run["id"]}_{k}.json'
            if not path.exists() or 'failed' in json.loads(path.read_text()):
                continue
            data = json.loads(path.read_text())
            base = entry.get('consts', {})
            for t in entry.get('targets', []):
                at, kind = t.get('at'), t.get('kind', '')
                if kind.startswith('lower') or (at and any(isinstance(v, str) for v in at.values())):
                    continue
                consts = t.get('consts', base)
                for record in data['sizes']:
                    default = record['variants']['default']
                    if record['consts'] != consts or (at and record['size'] != at) or 'refused' in default:
                        continue
                    want = eval_target.read(t, record['size'], consts).number
                    if want is None:
                        continue
                    checked += 1
                    got = min(float(h['alpha']) for h in default['headlines'])
                    if got > float(want) * 1.01:
                        over.append((data['program'], record['size'], kind, float(want), got))
    print(f'{checked} target checks, {len(over)} more than 1% above the target')
    for row in over:
        print(row)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--corpus', choices=['eval', 'language', 'both'], default='both')
    parser.add_argument('--only', action='append', default=[], metavar='WORD', help='the programs whose unit or name has WORD')
    parser.add_argument('--rule', action='append', default=[], metavar='NAME', help='leave out only the named exploration rules, one at a time')
    parser.add_argument('--jobs', type=int, default=3)
    parser.add_argument('--seconds', type=int, default=DEFAULT_SECONDS)
    parser.add_argument('--lower', action='store_true', help='write the circuits too (their depth and gates)')
    parser.add_argument('-o', default='build/exploration-rules', metavar='DIR')
    parser.add_argument('--one', metavar='UNIT', help='(internal) one unit, one JSON line on stdout')
    parser.add_argument('--summary', metavar='DIR', help='the differences of the files in DIR')
    parser.add_argument('--targets', metavar='DIR', help='the eval targets against the default headline in DIR')
    args = parser.parse_args()
    if args.one:
        return one(args)
    if args.summary:
        return summary(Path(args.summary))
    if args.targets:
        return targets(Path(args.targets))
    units = (eval_units() if args.corpus in ('eval', 'both') else []) + (
        language_units() if args.corpus in ('language', 'both') else [])
    units = [(u, n) for u, n in units if not args.only or any(w in u or w in n for w in args.only)]
    out_dir = ROOT / args.o
    out_dir.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for line in pool.map(lambda un: run_unit(*un, args, out_dir), units):
            print(line, flush=True)
    return summary(out_dir)


if __name__ == '__main__':
    sys.exit(main())
