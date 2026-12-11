"""tools/sweep_one.py KIND NAME [INDEX] MODE: one program of the 2^100 sweep, in this process (tools/sweep_2e100.py runs
it under a time limit): its compile at the ladder's rungs (sweep: lowering on; report: the top size only, lowering
off), and each criterion's result (sweep_checks.py). Prints one JSON object."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BITS_X = 20  # a first parameter of 2^20 or more at the top is read by its bits in the depth's fit
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'tools'))
import native_override  # noqa: F401,E402  (MARBLE_NATIVE)
import corpus_compile as C  # noqa: E402
import marble_quantum as marble  # noqa: E402
import report_work_cuts  # noqa: E402
import sweep_checks as K  # noqa: E402
import sweep_columns  # noqa: E402
import sweep_sizes as S  # noqa: E402
from marble_quantum._native import compiler  # noqa: E402
from marble_quantum.syntax import core_mlir  # noqa: E402


def stage(message: str) -> str:
    """The stage that refused, from the diagnostic."""
    for needle, name in (('no construction', 'select'), ('cannot price', 'price'), ('cannot size', 'normalize'),
                         ('lowering', 'lower'), ('cannot check', 'price'), ('exploration', 'exploration')):
        if needle in message:
            return name
    return 'compile'


def headline(report: dict) -> dict | None:
    m = next((m for m in report['frontier'] if m['headline'] in ('least α', 'both')), None)
    if m is None:
        return None
    members = [{'realization': x['realization'][:120], 'alpha': x['alpha']['at'][0], 'alphaDecimal': x['alpha']['decimal'][0]}
               for x in report['frontier']]
    return {'members': members, 'realization': m['realization'][:200], 'alpha': m['alpha']['at'][0],
            'alphaDecimal': m['alpha']['decimal'][0],
            'countsAre': m['countsAre'][0], 'efficient': m['efficient'], 'alphaPolylog': m['alphaPolylog']['verdict'],
            'blockers': sorted({b['fallback'] for b in m['blockers']}),
            'lemma': {k: m[k]['at'][0] for k in ('t', 'r', 'qubits')}}


def circuit_of(report: dict) -> tuple[dict | None, str | None]:
    c = next((c for c in report['circuits'] if c['headline'] in ('least α', 'both')), None)
    if c is None or c['refusal']:
        return None, (c['refusal'] if c else 'none written')[:160]
    keep = ('t', 'r', 'qubits', 'depth', 'gates', 'afterPasses', 'unitaryT', 'file', 'unitaryFile')
    return {k: c[k] for k in keep}, None


def rung(text: str, bits: int, size: dict, consts: dict, lower: bool, explore: bool) -> tuple[dict, dict]:
    record = {'bits': bits, 'size': size}
    start = time.monotonic()
    try:
        out, files, _, _ = compiler.compile(text, {p: [str(v)] for p, v in size.items()}, consts, False, explore, lower)
    except compiler.CompilerError as err:
        kind = 'fault' if C.is_compiler_fault(str(err)) else 'refused'  # the one predicate: a fault is never a refusal
        record.update({'seconds': round(time.monotonic() - start, 2), kind: C.refusal(str(err)),
                       'stage': stage(str(err))})
        return record, {}
    record['seconds'] = round(time.monotonic() - start, 2)
    report = json.loads(out)
    record['work'] = report['work']
    if cuts := report_work_cuts.default_work_cuts(report):
        record['workCuts'] = cuts
    record['headline'] = headline(report)
    record['circuit'], record['noCircuit'] = circuit_of(report) if lower else (None, 'lowering off')
    record['refusals'] = report['refusals']
    return record, dict(files)


def load(kind: str, name: str, index: str | None):
    """(the checked program, its consts, its expected.json entry or None)."""
    if kind == 'corpus':
        return C.checked(name), C.consts(name), None
    entry = S.eval_entry(name, int(index))
    return marble.check_file(ROOT / 'eval' / entry['file']), entry.get('consts', {}), entry


def closed_form(entry: dict | None, consts: dict) -> str | None:
    """expected.json's exact closed form for this program's consts: the first exact target with no other consts."""
    for t in (entry or {}).get('targets', []):
        if t['kind'] == 'exact' and t.get('consts', consts) == consts and not t['alpha'].startswith(('sigma', '|')):
            return t['alpha']
    return None


def main() -> int:
    kind, name = sys.argv[1], sys.argv[2]
    index, mode = (sys.argv[3], sys.argv[4]) if len(sys.argv) == 5 else (None, sys.argv[3])
    prog, consts, entry = load(kind, name, index)
    text = core_mlir.program(prog)
    explore = C.exploratory(name) if kind == 'corpus' else False  # a witnessed convention: errors as warnings
    listed = (entry or {}).get('sweep_2e100' if mode == 'sweep' else 'report_only_2e100')
    out = {'program': S.label(kind, name, index), 'mode': mode, 'consts': consts, 'closed': closed_form(entry, consts)}
    if mode == 'report':
        size = {p: S.expand(v) for p, v in listed.items()}
        r, _ = rung(text, S.TOP, size, consts, False, explore)
        out['rungs'] = [r]
        compiles = f"compiler fault: {r['fault']}" if 'fault' in r else r.get('refused', 'ok')
        out['criteria'] = {'compiles': compiles, 'alpha': K.alpha(r, out) if 'work' in r else 'unmeasured'}
        print(json.dumps(out, ensure_ascii=False))
        return 0
    rungs, files = [], {}
    for bits, size in S.ladder(prog, listed):
        r, f = rung(text, bits, size, consts, True, explore)
        rungs.append(r)
        files = f
    top = rungs[-1]
    first = next(iter(sorted(prog.parameters)), None)
    by_bits = first is not None and top['size'][first] >= 2 ** BITS_X  # a size N: the polynomial is in log N
    x_of = (lambda size: size[first].bit_length() - 1 if by_bits else size[first]) if first else (lambda size: 0)
    out['rungs'] = rungs
    kind = 'compiler fault' if 'fault' in top else 'refused'
    stopped = f"{kind} at {top.get('stage')}: {top.get('fault', top.get('refused'))}"
    crit = {'compiles': 'ok' if 'work' in top else stopped}
    if 'work' in top:
        crit.update(flat=K.flat(rungs), alpha=K.alpha(top, out), depth=K.depth(rungs, x_of), costs=K.costs(top),
                    readback=K.readback(top, files) if top.get('circuit') else 'no circuit: ' + str(top.get('noCircuit')),
                    columns=sweep_columns.check(prog, text, top['size'], consts, explore) if top.get('circuit')
                    else 'unchecked: no circuit: ' + str(top.get('noCircuit')))
    out['criteria'] = crit
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
