"""What the rule-side tests share: a compilation's report, a rule alone, and each circuit simulated against a matrix."""
import itertools
import json

import numpy as np

import corpus_compile as C
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

TOLERANCE = 1e-8


EXPLORATION_SIDES = (
    'side cut', 'bitwise brackets', 'scale extraction', 'diagonal factors',
    'scale split', 'Kronecker split', 'image extraction',
)


def side_nodes(result):
    return sum(result['trace']['explorationRules'][rule] for rule in EXPLORATION_SIDES)


def report(source, sizes, consts=None, without=(), budget=None):
    core = core_mlir.program(marble.check_source(source))
    text, *_ = compiler.compile(core, {k: [str(v)] for k, v in sizes.items()}, consts or {}, False, False, False,
                                without_rules=list(without), budget=budget)
    return json.loads(text)


def applied(source, rule):
    """The rule alone once over the program as written: its text and the terms it rewrote."""
    return compiler.apply_rule(core_mlir.program(marble.check_source(source)), rule)


def number(field):
    return int(field['at'][0]) if isinstance(field, dict) else int(field)


def costs(entry):
    return number(entry['t']), number(entry['r']), number(entry['qubits'])


def circuits_match(source, sizes, want, consts=None, frontier=' @ '):
    """Each circuit written for the program (the headlines' and the frontier's products) against `want`, entry by
    entry: the realizations simulated."""
    core = core_mlir.program(marble.check_source(source))
    columns = list(range(want.shape[1]))
    text, runs, _ = compiler.simulate_columns(core, {k: [str(v)] for k, v in sizes.items()}, consts or {}, columns,
                                              frontier=frontier)
    parsed = json.loads(text)
    tolerance = TOLERANCE * np.maximum(1, np.abs(want))
    checked = []
    for entry, run in zip(parsed['circuits'], runs):
        if entry.get('refusal'):
            continue
        mark = entry['headline']
        place = int(mark.split()[1]) if mark.startswith('frontier') else (1 if mark == 'least α·(T + R)' else 0)
        result = parsed['frontier'][place]
        assert not run[3], (entry['headline'], run[3])
        # where lowering refused the headline's own result, the next on its ladder was written, with its own α
        instead = entry.get('writtenInstead')
        alpha = float(instead['alpha'] if instead else result['alpha']['decimal'][entry['target']])
        written = instead['realization'] if instead else result['realization']
        got = np.zeros_like(want, dtype=complex)
        for col, nonzeros in zip(columns, run[2]):
            for row, amplitude in nonzeros:
                if row < want.shape[0]:
                    got[row, col] = alpha * amplitude
                else:
                    assert abs(alpha * amplitude) < TOLERANCE, (written, 'padding', row, col)
        assert np.all(np.abs(got - want) < tolerance), (written, entry['headline'])
        checked.append(written)
    assert checked
    return parsed, checked


def diagonal(values):
    return np.diag(np.array(values, dtype=complex))


def stored_dense(entry, extents):
    """entry(a, b) over the shape, at the codes of its register, with 0 on its padding."""
    rows = list(itertools.product(*[range(e) for e in extents]))
    codes = C.codes(rows, extents)
    size = 2 ** sum((e - 1).bit_length() for e in extents)
    want = np.zeros((size, size), dtype=complex)
    for i, a in zip(codes, rows):
        for j, b in zip(codes, rows):
            want[i, j] = entry(a, b)
    return want
