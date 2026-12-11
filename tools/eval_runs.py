#!/usr/bin/env python3
"""tools/eval_runs.py [--only R22 ...] [--seconds S] [--jobs J]: runs the evaluation. Every program of every run of
eval/expected.json is evaluated in a process of its own under a time limit (tools/eval_one.py): the frontier at every
simulated and target size with both headlines, T, R, qubits, depth and α·(T + R), the verdicts, and the simulated
sizes' circuits checked against the denotation and oracles.py. Writes eval/results/<run>.json (each run's
results, with their times), eval/results/record.json (the evaluation's record: the rows by size, Table 1 and Table 2,
each a list of rows by column, no time in them) and eval/results/tables.md, the record rendered for reading, which
nothing reads back. Table 2 is each target of the ledger against the frontier at its size; Table 1's formulas are the
report's own (the lemma's T, R and qubits as expressions in the parameters: the circuit's as built wherever the report
says they are exact at that size, upper bounds on its T + R and qubits where it says they are bounds).

    .venv/bin/python tools/eval_runs.py --only R22 --only R23   # the runs whose id has a word
    .venv/bin/python tools/eval_runs.py --jobs 4                 # every run, four programs at a time
    .venv/bin/python tools/eval_runs.py --render                 # no run: the record and its table from the results

Programs run beside each other share the machine: one near its time limit alone may pass it under --jobs.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_target  # noqa: E402  (a target's value at a size, and whether a frontier meets it)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / 'eval' / 'results'
DEFAULT_SECONDS = 900  # one program's compilations and simulations
# The record's tables: each a list of (column key, header), a row a dict by column key (a column it lacks is empty).
RUNS = [('run', 'run'), ('program', 'program'), ('size', 'size'), ('headline', 'block encoding'), ('alpha', 'α'),
        ('t', 'T'), ('r', 'R'), ('qubits', 'qubits'), ('depth', 'depth'), ('alpha_cost', 'α·(T + R)'),
        ('verdicts', 'verdicts'), ('checks', 'checks')]
FORMULAS = [('run', 'run'), ('program', 'program'), ('headline', 'block encoding'), ('t', 'T'), ('r', 'R'),
            ('qubits', 'qubits'), ('gates', 'gates'), ('checked', 'checked')]
TARGETS = [('run', 'run'), ('program', 'program'), ('size', 'size'), ('kind', 'kind'), ('target', 'target'),
           ('ours', 'ours'), ('status', 'status'), ('member', 'member'), ('note', 'note')]


def run_program(run: str, index: int, seconds: int) -> dict:
    command = ['perl', '-e', f'alarm {seconds}; exec @ARGV', sys.executable, str(ROOT / 'tools' / 'eval_one.py'), run,
               str(index)]
    done = subprocess.run(command, capture_output=True, text=True, cwd=ROOT / 'frontend')
    lines = done.stdout.strip().splitlines()
    if done.returncode != 0 or not lines:
        tail = (done.stderr.strip().splitlines() or [f'exit {done.returncode}'])[-1]
        return {'run': run, 'index': index, 'failed': tail[:300]}
    return json.loads(lines[-1])


def rows_of(result: dict) -> list[dict]:
    """The record's rows by size of one program's result (RUNS' columns)."""
    named = {'run': result['run'], 'program': result.get('program', '?')}
    if 'refused' in result:  # the ledger expects it (eval_one.py): the language's refusal is the result
        return [{**named, 'size': '-', 'headline': f"refused at the check: {result['refused']}, as the ledger expects"}]
    out = []
    for s in result.get('sizes', []):
        size = ', '.join(f'{k} = {v}' for k, v in s['size'].items()) or '-'
        if s.get('consts', result.get('consts')) != result.get('consts'):
            size += ' (' + ', '.join(f'{k} = {v}' for k, v in s['consts'].items()) + ')'
        if 'refused' in s or 'fault' in s:
            kind = 'compiler fault' if 'fault' in s else 'refused'
            out.append({**named, 'size': size, 'headline': f"{kind}: {s.get('fault', s.get('refused'))[:80]}"})
            continue
        frontier = s['frontier']
        sim = s.get('simulation', {})
        checks = ', '.join(f'{k} {v}' for k, v in sim.items()) or 'not simulated'
        for m in frontier:
            if m['headline'] is None:
                continue
            circuit = next((c for c in s['circuits'] if c['headline'] in (m['headline'], 'both')), None)
            depth = circuit['depth'] if circuit and not circuit['refusal'] else '-'
            out.append({**named, 'size': size, 'headline': f"{m['headline']}: {m['realization'][:48]}",
                        'alpha': f"{m['alpha']}", 't': f"{m['t']}", 'r': f"{m['r']}", 'qubits': f"{m['qubits']}",
                        'depth': f'{depth}', 'alpha_cost': f"{m['alphaCost']}",
                        'verdicts': f"{m['efficient']}, {m['alphaPolylog']}, bounded {m['verdicts']['bounded']['verdict']}",
                        'checks': checks})
    return out


def table1(result: dict) -> list[dict]:
    """Table 1 gives each headline's priced formulas for T, R, qubits and gates.
    At the two largest sizes with a circuit, check written counts after the passes and priced counts as built."""
    sizes = [s for s in result.get('sizes', []) if s.get('size') and 'frontier' in s]
    if not sizes:
        return []  # a program without parameters: its numbers are the rows'
    out = []
    for mark in ('least α', 'least α·(T + R)'):
        written = []
        formulas = None
        for s in sizes:
            m = next((r for r in s['frontier'] if r.get('headline') in (mark, 'both')), None)
            c = next((c for c in s.get('circuits', []) if c['headline'] in (mark, 'both') and not c['refusal']), None)
            if m is None:
                continue
            formulas = formulas or m.get('formulas')
            if c is not None:
                written.append((s, m, c))
        if not formulas or not any(formulas.values()):
            continue
        both = all(r.get('headline') == 'both' for s in sizes for r in s['frontier'] if r.get('headline'))
        if both and mark != 'least α':
            continue  # one headline: its row is the least α's
        checks = []
        for s, m, c in written[-2:]:
            size = ', '.join(f'{k} = {v}' for k, v in s['size'].items())
            published = (int(m['t']), int(m['r']), int(m['qubits']))
            if m['countsAre'] == 'written':
                written = c['afterPasses']
                circuit = (written['t'], written['r'], written['qubits'])
                verdict = 'equal' if circuit == published else 'NOT THE WRITTEN COUNT'
                checks.append(f"{size}: published {m['t']} T, {m['r']} R, {m['qubits']} q, "
                              f"written circuit {circuit[0]} T, {circuit[1]} R, {circuit[2]} q ({verdict})")
                continue
            lemma = published
            circuit = (int(c['t']), int(c['r']), int(c['qubits']))
            within = circuit[0] + circuit[1] <= lemma[0] + lemma[1] and circuit[2] <= lemma[2]
            verdict = ('equal' if circuit == lemma else 'NOT THE EXACT COUNT' if m['countsAre'] == 'exact'
                       else 'within the upper bounds' if within else 'ABOVE THE UPPER BOUNDS')
            checks.append(f"{size}: lemma {m['t']} T, {m['r']} R, {m['qubits']} q; circuit {c['t']} T, {c['r']} R, "
                          f"{c['qubits']} q ({verdict})")
        f = formulas
        out.append({'run': result['run'], 'program': result['program'], 'headline': 'both' if both else mark,
                    't': f"{f.get('t')}", 'r': f"{f.get('r')}", 'qubits': f"{f.get('qubits')}", 'gates': f"{f.get('gates')}",
                    'checked': '; '.join(checks) or 'no circuit written'})
    return out


def table2(result: dict, entry: dict) -> list[dict]:
    out = []
    # a record by its size and its consts (a target at other consts than the program's is compiled at them)
    base = entry.get('consts', {})
    by_size = {json.dumps([s['size'], s.get('consts', base)], sort_keys=True): s for s in result.get('sizes', [])}
    for t in entry.get('targets', []):
        at = t.get('at')
        if at and any(isinstance(v, str) for v in at.values()):
            continue  # report only (the 2^100 sweep)
        consts = t.get('consts', base)
        sizes = [at] if at else [s['size'] for s in result.get('sizes', []) if s.get('consts', base) == consts]
        for size in sizes:
            s = by_size.get(json.dumps([size, consts], sort_keys=True))
            if s is None or 'frontier' not in s:
                continue
            status, m = eval_target.met(t, s['frontier'], s['size'], consts)
            size = ', '.join(f'{k} = {v}' for k, v in s['size'].items()) or '-'
            if consts != base:
                size += ' (' + ', '.join(f'{k} = {v}' for k, v in consts.items()) + ')'
            got = (m['lo'] if t.get('kind', '').startswith('lower bound') else m['alpha']) if m else '-'
            value = eval_target.read(t, s['size'], consts).number
            shown = t.get('decimal') or f"{t.get('alpha')}" + (f' = {float(value):.10g}' if value is not None else '')
            out.append({'run': result['run'], 'program': result['program'], 'size': size, 'kind': t.get('kind', ''),
                        'target': shown, 'ours': f'{got}', 'status': status,
                        'member': (m or {}).get('realization', '-')[:40], 'note': t.get('note', '')[:40]})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--only', action='append', default=[], metavar='WORD', help='the runs whose id has WORD')
    parser.add_argument('--seconds', type=int, default=DEFAULT_SECONDS, help='each program\'s time limit')
    parser.add_argument('--jobs', type=int, default=1, help='programs at a time, each in a process of its own')
    parser.add_argument('--render', action='store_true', help='run nothing: the record and its table from the results')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs is at least 1')
    ledger = json.loads((ROOT / 'eval' / 'expected.json').read_text())
    RESULTS.mkdir(parents=True, exist_ok=True)
    runs = [] if args.render else [run for run in ledger['runs'] if not args.only or any(w in run['id'] for w in args.only)]
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs)
    try:
        pending = {run['id']: [pool.submit(run_program, run['id'], k, args.seconds)
                               for k in range(len(run['programs']))] for run in runs}
        for run in runs:  # in the ledger's order, each as its programs end
            results = [f.result() for f in pending[run['id']]]
            (RESULTS / f"{run['id']}.json").write_text(json.dumps(results, indent=1, ensure_ascii=False) + '\n')
            print(run['id'], ', '.join(r.get('program', '?') + (' FAILED ' + r['failed'] if 'failed' in r else '')
                                       for r in results), flush=True)
    except BaseException:  # an interrupt or an error: the programs not started are not run
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown()
    record = record_of(ledger, RESULTS)
    (RESULTS / 'record.json').write_text(dumped(record))
    (RESULTS / 'tables.md').write_text(rendered(record))
    print(f"{len(record['rows'])} rows, {len(record['targets'])} targets: {RESULTS / 'record.json'}")
    wrong = mismatches(ledger, RESULTS)
    for line in wrong:
        print('MISMATCH', line)
    return 1 if wrong else 0


def record_of(ledger: dict, results: Path) -> dict:
    """The evaluation's record from the runs' results in the ledger's order: rows (RUNS), formulas (FORMULAS) and
    targets (TARGETS), each a list of rows by column; a program that failed is a row of rows saying so."""
    rows, formulas, targets = [], [], []
    for run in ledger['runs']:
        path = results / f"{run['id']}.json"
        if not path.exists():
            continue
        for entry, result in zip(run['programs'], json.loads(path.read_text())):
            if 'failed' in result:
                rows.append({'run': run['id'], 'program': Path(entry['file']).stem, 'size': '',
                             'headline': f"FAILED: {result['failed'][:80]}"})
                continue
            rows += rows_of(result)
            formulas += table1(result)
            targets += table2(result, entry)
    return {'rows': rows, 'formulas': formulas, 'targets': targets}


RECORD_COMMENT = ("Do not delete: the evaluation's record (the rows by size, Table 1 and Table 2). tools/eval_runs.py "
                  'writes it from eval/results/<run>.json, and tables.md from it.')


def dumped(record: dict) -> str:
    """The record as JSON, its comment first and a row a line, so that a row that changes is one line of a diff."""
    tables = [f' "comment": {json.dumps(RECORD_COMMENT, ensure_ascii=False)}']
    for name, rows in record.items():
        body = ',\n'.join('  ' + json.dumps(row, ensure_ascii=False) for row in rows)
        tables.append(f' {json.dumps(name)}: [\n{body}\n ]')
    return '{\n' + ',\n'.join(tables) + '\n}\n'


def table_lines(columns: list[tuple[str, str]], rows: list[dict]) -> list[str]:
    return (['| ' + ' | '.join(header for _, header in columns) + ' |', '|' + '---|' * len(columns)] +
            ['| ' + ' | '.join(row.get(key, '') for key, _ in columns) + ' |' for row in rows])


def rendered(record: dict) -> str:
    """The record as Markdown tables, for reading: nothing reads this text back."""
    return '\n'.join(['# The evaluation', '', 'Generated by `tools/eval_runs.py` from record.json.', '',
                      '## The runs by size', '', *table_lines(RUNS, record['rows']), '',
                      '## Table 1: gates and qubits as formulas in the parameters', '',
                      'Each reported block encoding\'s T, R, qubits and gates as the report gives them, the',
                      'lemma\'s expressions in the parameters (no fit), checked at the two largest sizes where the',
                      'circuit was written against the circuit as built: equal where the report says the counts are',
                      'exact, T + R and qubits at most the formula\'s where it says they are upper bounds.',
                      'w(x) is a register\'s width, tz the trailing zeros, popcount the ones, positive(x) 1 where x > 0.', '',
                      *table_lines(FORMULAS, record['formulas']), '',
                      '## Table 2: α against the ledger', '', *table_lines(TARGETS, record['targets']), ''])


def mismatches(ledger: dict, results: Path) -> list[str]:
    """Each program that failed, and each simulated circuit that differs from the denotation, the oracle or the oracle's
    columns: a reproduction that records one fails, whatever the table says."""
    out = []
    for run in ledger['runs']:
        path = results / f"{run['id']}.json"
        for result in json.loads(path.read_text()) if path.exists() else []:
            if 'failed' in result:
                out.append(f"{run['id']} {result.get('program', '?')}: failed: {result['failed'][:120]}")
            for s in result.get('sizes', []):
                for check, value in (s.get('simulation') or {}).items():
                    if isinstance(value, str) and value.startswith('differs'):
                        out.append(f"{run['id']} {result['program']} at {s['size']}: {check} {value}")
    return out


if __name__ == '__main__':
    sys.exit(main())
