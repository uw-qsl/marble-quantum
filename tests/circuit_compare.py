"""One program's circuits against its denotation, for the anchored families' tests: the headline's and, in `frontier`
mode, every other anchored result of the frontier (simulate_columns's `frontier` option, a test oracle), each simulated
on the columns asked and compared with the dense denotation entry by entry."""
import json

import numpy as np

import marble_quantum as marble
from eval_one import raised_guard
from fractions import Fraction
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

TOLERANCE = 1e-8

# the pairing interaction's operators on 2m Jordan-Wigner modes the head of the programs that use them
PAIRING = """param m >= 1
def c(p) = [| (-1)^parity(j & ((1 << p) - 1)) * bit(j, p) * [i == j xor (1 << p)] | i, j : Qubits (2 * m) |]
def pair(l) = c(2 * l + 1) @ c(2 * l)
"""


def result_of(report: dict, entry: dict) -> dict:
    """The frontier result a circuit of the report is of: a headline's, or the one its mark `frontier k` names."""
    mark = entry['headline']
    place = int(mark.split()[1]) if mark.startswith('frontier') else (1 if mark == 'least α·(T + R)' else 0)
    return report['frontier'][place]


def every_circuit_matches(text, params, consts=None, columns=None, frontier='anchored', require=None):
    """Every circuit the compiler writes for `text` at the point (the headlines' and the results of the frontier whose
    description has `frontier`) simulated on `columns` (all by default) against the denotation. Asserts that some circuit
    was simulated, and, with `require` (a text), that one of a realization with that text was. Returns (the report, the
    list of the realizations simulated)."""
    consts = consts or {}
    prog = marble.check_source(text)
    with raised_guard():
        want = marble.evaluate_with_doubles(prog, params, {c: Fraction(v) for c, v in consts.items()}).matrix
    columns = list(range(want.shape[1])) if columns is None else columns
    report, runs, _ = compiler.simulate_columns(core_mlir.program(prog), {k: [str(v)] for k, v in params.items()},
                                                consts, columns, frontier=frontier)
    report = json.loads(report)
    checked = []
    for entry, run in zip(report['circuits'], runs):
        if entry.get('refusal'):
            continue  # no circuit at this size
        result = result_of(report, entry)
        assert not run[3], (entry['headline'], run[3])
        alpha = float(result['alpha']['decimal'][entry['target']])
        got = np.zeros_like(want)
        for col, nz in zip(columns, run[2]):
            for r, a in nz:
                got[r, col] = alpha * a
        assert np.max(np.abs(got[:, columns] - want[:, columns])) < TOLERANCE, (params, result['realization'],
                                                                                 entry['headline'])
        checked.append(result['realization'])
    assert checked, ('no circuit was simulated', report['circuits'])
    if require is not None:
        assert any(require in realization for realization in checked), (require, checked)
    return report, checked
