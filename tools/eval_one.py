"""tools/eval_one.py RUN INDEX: evaluates one program of an eval run (eval/expected.json); tools/eval_runs.py runs it
in a process of its own under a time limit. Prints one JSON object: the program compiled at its simulated sizes and at
its targets' sizes (lowering on, so that every size has its circuit's counts, depth among them), the frontier at each
size, and each simulated size's headline circuit checked against the front end's denotation and against oracles.py's
reference (two oracles, neither derived from the compiler's input), or, where the block is too large for the dense
oracles, by a few of its columns against the reference's (tools/eval_columns.py). A program the ledger says the
language refuses (its run's `refused`) is checked to be refused with that code, and its record says so."""
from __future__ import annotations

import contextlib
import importlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'eval'))
sys.path.insert(0, str(ROOT / 'tests'))
import check_eval  # noqa: E402  (the oracles of each program, by name)
import corpus_compile as C  # noqa: E402
import eval_columns  # noqa: E402
import marble_quantum as marble  # noqa: E402
import oracles  # noqa: E402
from marble_quantum._native import compiler  # noqa: E402
from marble_quantum.compiler_errors import is_compiler_fault  # noqa: E402
from marble_quantum.diagnostics import MarbleError  # noqa: E402
from marble_quantum.report_certificate import certificate_at  # noqa: E402
from marble_quantum.syntax import core_mlir  # noqa: E402

DENSEST = 2 ** 12  # the largest dimension the dense oracles are compared at (oracles.py's matrices)
# the front end's modules that hold the evaluation guard, MAX_DIM (the second's a copy of the first's)
GUARDED = ('marble_quantum.limits', 'marble_quantum.semantics.denotation_matrix')


def sizes_of(entry: dict) -> list[dict]:
    """The sizes this program is compiled at: its simulated ones, then its targets' (except the report-only 2^100)."""
    out = [dict(s) for s in entry.get('simulate', [])]
    for t in entry.get('targets', []):
        at = t.get('at')
        if at and not any(isinstance(v, str) for v in at.values()) and at not in out:
            out.append(dict(at))
    return out or [{}]


def variants_of(entry: dict) -> list[tuple[dict, list[dict]]]:
    """Each set of consts the program is compiled with and its sizes: the entry's at every size, then each target's
    own consts (another relaxation rate, another field) at that target's size, or at every size where it has none."""
    base = entry.get('consts', {})
    every = sizes_of(entry)
    out = [(base, every)]
    for t in entry.get('targets', []):
        consts = t.get('consts', base)
        if consts == base:
            continue
        at = t.get('at')
        if at and any(isinstance(v, str) for v in at.values()):
            continue  # report only (the 2^100 sweep)
        sizes = [dict(at)] if at else every
        known = next((s for c, s in out if c == consts), None)
        if known is None:
            out.append((consts, list(sizes)))
        else:
            known.extend(s for s in sizes if s not in known)
    return out


def member(r: dict, k: int) -> dict:
    """A frontier member's numbers at target k."""
    at = lambda v: v['at'][k] if v and v.get('at') and k < len(v['at']) else None
    return {'realization': r['realization'], 'headline': r.get('headline'), 'alpha': r['alpha']['decimal'][k],
            'alphaExpression': r['alpha'].get('expression'), 't': at(r['t']), 'r': at(r['r']),
            'qubits': at(r['qubits']), 'alphaCost': at(r['alphaCost']), 'countsAre': r['countsAre'][k],
            'efficient': r['efficient'],
            'alphaPolylog': r['alphaPolylog']['verdict'] + (f" ({r['alphaPolylog']['cause']})"
                                                           if r['alphaPolylog'].get('cause') else ''),
            'lo': r['lo']['decimal'][k], 'hi': r['hi']['decimal'][k], 'verdicts': certificate_at(r, k)['verdicts'],
            'ratio': {'low': r['ratio']['low'][k], 'high': r['ratio']['high'][k]},
            # the counts as expressions in the parameters: the same at every target
            'formulas': {key: (r.get(key) or {}).get('expression') for key in ('t', 'r', 'qubits', 'gates')}}


def check(prog, name: str, size: dict, consts: dict, block, alpha: float) -> dict:
    """The block against the denotation and against the dense oracle."""
    out = {}
    try:
        out['denotation'] = C.compare(prog, size, consts, block, alpha) or 'ok'
    except MarbleError as err:
        out['denotation'] = f'no denotation: {err.code}'
    run = check_eval.RUNS.get(name)
    if run is None:
        out['oracle'] = 'no dense oracle'
        return out
    k = {c: Fraction(v) for c, v in consts.items()}
    ref = np.asarray(run[2](size, k), dtype=complex)
    # the reference's positions as the register's codes, from the type alone, padding included, so that the oracle is
    # checked even where the denotation is too large to build
    out_extent, in_extent = C.extents(prog.result_type.out, size), C.extents(prog.result_type.inp, size)
    if ref.shape != (math.prod(out_extent), math.prod(in_extent)):
        out['oracle'] = f'differs: the reference is {ref.shape[0]} x {ref.shape[1]}'
        return out
    r_codes = np.array([C.code(eval_columns.parts(i, out_extent), out_extent) for i in range(ref.shape[0])], dtype=np.int64)
    c_codes = np.array([C.code(eval_columns.parts(j, in_extent), in_extent) for j in range(ref.shape[1])], dtype=np.int64)
    full = alpha * block
    worst = float(np.abs(full[np.ix_(r_codes, c_codes)] - ref).max(initial=0.0))
    padding = np.abs(full)
    padding[np.ix_(r_codes, c_codes)] = 0.0
    worst = max(worst, float(padding.max(initial=0.0)))
    out['oracle'] = 'ok' if worst <= C.TOLERANCE * max(1.0, alpha) else f'differs by {worst:.3g}'
    return out


@contextlib.contextmanager
def raised_guard(bound: int = DENSEST):
    """Raises the front end's evaluation guard to `bound` for this check only, as check_eval.py does (in every loaded
    marble_quantum module that holds a MAX_DIM), and restores it after: main() may run in a test's process, whose
    later tests read the guard. The modules that hold it are loaded first, because one loaded later keeps its own
    default (a `from ... import MAX_DIM` is a copy) and would refuse denotations the raised guard allows."""
    for name in GUARDED:
        importlib.import_module(name)
    saved = [(module, module.MAX_DIM) for module in list(sys.modules.values())
             if getattr(module, '__name__', '').startswith('marble_quantum')
             and isinstance(getattr(module, 'MAX_DIM', None), int)]
    for module, value in saved:
        module.MAX_DIM = max(value, bound)
    try:
        yield
    finally:
        for module, value in saved:
            module.MAX_DIM = value


def main() -> int:
    with raised_guard():
        return run_program()


def run_program() -> int:
    """One program of a run (sys.argv's RUN INDEX): its record printed as one line of JSON."""
    run_id, index = sys.argv[1], int(sys.argv[2])
    run = next(r for r in json.loads((ROOT / 'eval' / 'expected.json').read_text())['runs'] if r['id'] == run_id)
    entry = run['programs'][index]
    name = Path(entry['file']).stem
    consts = entry.get('consts', {})
    out = {'run': run_id, 'program': name, 'consts': consts, 'sizes': []}
    try:
        prog = marble.check_file(ROOT / 'eval' / entry['file'])
    except MarbleError as err:
        refusal = f'{err.severity}[{err.code}]'
        if refusal != run.get('refused'):
            raise  # refused, and the ledger does not say so: the program's row is FAILED
        out['refused'] = refusal  # the ledger's expected result: a refusal by the language itself
        print(json.dumps(out, ensure_ascii=False))
        return 0
    text = core_mlir.program(prog)
    simulated = [dict(s) for s in entry.get('simulate', [])]
    for variant, sizes in variants_of(entry):
        compile_at(text, prog, name, variant, sizes, simulated if variant == consts else [], out)
    print(json.dumps(out, ensure_ascii=False))
    return 0


def simulation(prog, text: str, name: str, size: dict, consts: dict, targets: dict) -> dict:
    """The headline circuit against the denotation and the dense oracle where the block is within DENSEST, else by a
    few of its columns against the reference's (a block's whole simulation costs one for each of its columns)."""
    if max(eval_columns.dimensions(prog, size)) > DENSEST:
        return eval_columns.columns(prog, text, name, size, consts)
    srep, blocks, _, _ = compiler.simulate(text, targets, consts, False, False)
    rows, cols, entries, error, _ = blocks[0]
    if error and error.startswith('a block of 2^'):  # within DENSEST, but its registers exceed the simulator's
        return eval_columns.columns(prog, text, name, size, consts)
    if error:
        return {'denotation': f'unsimulable: {error[:80]}'}
    alpha = float(json.loads(srep)['frontier'][0]['alpha']['decimal'][0])
    return check(prog, name, size, consts, np.array(entries, dtype=complex).reshape(rows, cols), alpha)


def compile_at(text: str, prog, name: str, consts: dict, sizes: list[dict], simulated: list[dict], out: dict) -> None:
    """The program at `consts` at each size, into out['sizes'] (each record names its consts); the sizes in
    `simulated` simulated."""
    for size in sizes:
        record = {'size': size, 'consts': consts}
        targets = {p: [str(v)] for p, v in size.items()}
        try:
            report, _, _, _ = compiler.compile(text, targets, consts, False, False, True)
        except compiler.CompilerError as err:
            record['fault' if is_compiler_fault(str(err)) else 'refused'] = C.refusal(str(err))
            out['sizes'].append(record)
            continue
        r = json.loads(report)
        record['frontier'] = [member(m, 0) for m in r['frontier']]
        record['circuits'] = [{'headline': c['headline'], 't': c['t'], 'r': c['r'], 'qubits': c['qubits'],
                               'depth': c['depth'], 'gates': c['gates'], 'afterPasses': c['afterPasses'],
                               'refusal': c['refusal']}
                              for c in r['circuits']]
        if size in simulated:
            try:
                record['simulation'] = simulation(prog, text, name, size, consts, targets)
            except compiler.CompilerError as err:
                kind = 'fault' if is_compiler_fault(str(err)) else 'refused'
                record['simulation'] = {'denotation': f'{kind}: ' + C.refusal(str(err))}
        out['sizes'].append(record)


if __name__ == '__main__':
    sys.exit(main())
