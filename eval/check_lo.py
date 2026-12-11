"""The compiler's certified lower bounds against the ledger's gates (extension C, section 6): each certificate gate of
expected.json (a "lower bound" target with a `rule`) of the programs named (all by default), compiled at each size
alone, and compared with tools/eval_target.py's rule: the lo reaches the closed form without passing σ₁, the `tight` and
`bounded` verdicts are the ledger's, the ratio inside its bound.

usage: python3 check_eval.py FRONTEND_DIR --lo [name ...]   (or check_lo.check_lo(names) with the front end on the path)
It needs the compiler's extension (MARBLE_NATIVE, as the tests set it). The exit status is the number of gates missed."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def gates(names=()):
    """The ledger's certificate gates: (file stem, consts, target) for each "lower bound" target with a `rule` of the
    programs named (all when none are)."""
    ledger = json.loads((HERE / 'expected.json').read_text())
    for run in ledger['runs']:
        for entry in run['programs']:
            stem = Path(entry['file']).stem
            if names and stem not in names:
                continue
            for target in entry.get('targets', []):
                if target.get('kind', '').startswith('lower bound') and target.get('rule'):
                    yield run['id'], stem, entry, target


def gate_sizes(entry, target):
    """The sizes a gate is checked at, each alone: its own `at`, else the program's simulated sizes and its
    `sweep_2e100`'s, the sizes under the threshold left to the comparison to name."""
    sizes = [target['at']] if target.get('at') else [*entry.get('simulate', []), *filter(None, [entry.get('sweep_2e100')])]
    out = []
    for size in sizes:
        # (2^100, written as text, is the sweep's: report only)
        if not any(isinstance(v, str) for v in size.values()) and size not in out:
            out.append(dict(size))
    return out or [{}]


def check_lo(names):
    """Each certificate gate compiled and compared; prints one line each and returns the number not reached."""
    sys.path.insert(0, str(HERE.parent / 'tools'))
    sys.path.insert(0, str(HERE.parent / 'tests'))
    import eval_target
    import marble_quantum as marble
    import native_override  # noqa: F401  (MARBLE_NATIVE: the extension of the tree under test)
    from marble_quantum._native import compiler
    from marble_quantum.report_certificate import certificate_at
    from marble_quantum.syntax import core_mlir
    bad = 0
    cache = {}
    for run_id, stem, entry, target in gates(names):
        if stem not in cache:
            cache[stem] = core_mlir.program(marble.check_file(HERE / entry['file']))
        consts = target.get('consts', entry.get('consts', {}))
        for size in gate_sizes(entry, target):
            record = {p: [str(v)] for p, v in size.items()}
            try:
                text, _, _, _ = compiler.compile(cache[stem], record, consts, False, False, False)
            except compiler.CompilerError as error:  # one size refused: said, counted, and the run goes on
                bad += 1
                from marble_quantum.compiler_errors import is_compiler_fault  # the one predicate: a fault is never a
                # refusal
                kind = 'compiler fault' if is_compiler_fault(str(error)) else 'refused'
                print(f"{run_id} {stem} {size or ''}: {kind}: {str(error)[:100]}   <-- MISSED")
                continue
            member = json.loads(text)['frontier'][0]
            view = {'alpha': member['alpha']['decimal'][0], 'lo': member['lo']['decimal'][0],
                    'hi': member['hi']['decimal'][0],
                    'ratio': {'low': member['ratio']['low'][0], 'high': member['ratio']['high'][0]},
                    'verdicts': certificate_at(member, 0)['verdicts'], 'realization': member['realization']}
            status, _ = eval_target.met(target, [view], size, consts)
            ok = status == 'reached' or status.startswith('not comparable: below the threshold')
            bad += not ok
            print(f"{run_id} {stem} {size or ''}: lo {view['lo']} against {target.get('decimal') or target['alpha']}: "
                  f"{status}{'' if ok else '   <-- MISSED'}")
    print('gates missed:', bad)
    return bad
