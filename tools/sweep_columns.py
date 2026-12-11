"""The 2^100 sweep's column check: three columns of the top size simulated (compiler.simulate_columns, basis states of
any width) and every nonzero entry compared with the denotation's, evaluated at its row and column with Python integers
(sweep_denotation.Pointwise); `unchecked: <reason>` where the circuit's state does not stay sparse or the denotation's
entry would need a sum over a register of more than MAX_VALUES values."""
from __future__ import annotations

import json
import random
from fractions import Fraction

import corpus_compile as C
import sweep_denotation as D
from marble_quantum._native import compiler

SUPPORT = 2 ** 16     # the basis states a column's state may hold: past it the column is unchecked
PICK_SEED = 2 ** 100  # the pseudo-random column: random.Random(PICK_SEED) picks it, the same on every machine


def picks(cols: int) -> list[int]:
    """The columns: 0, the last, and a fixed pseudo-random one."""
    out = [0, cols - 1, random.Random(PICK_SEED).randrange(cols)]
    return list(dict.fromkeys(out))


def check(prog, text: str, size: dict, consts: dict, exploratory: bool = False) -> str:
    inp = C.extents(prog.result_type.inp, size)
    out = C.extents(prog.result_type.out, size)
    chosen = picks(D.size(inp))
    targets = {p: [str(v)] for p, v in size.items()}
    report, runs, _ = compiler.simulate_columns(text, targets, consts, [D.encode(c, inp) for c in chosen],
                                                None, SUPPORT, exploratory)
    head = next((m for m in json.loads(report)['frontier'] if m['headline'] in ('least α', 'both')), None)
    if head is None or head['alpha']['decimal'][0] == 'unknown':
        return 'unchecked: α is not valued at this size'
    _, _, columns, error, _ = runs[0]
    if error:
        return 'unchecked: simulator: ' + error.splitlines()[0][:120]
    alpha = float(head['alpha']['decimal'][0])
    point = D.Pointwise(prog, size, {c: complex(Fraction(v)) for c, v in consts.items()})
    tolerance = C.TOLERANCE * max(1.0, alpha)
    entries = 0
    for column, nonzeros in zip(chosen, columns):
        for code, amplitude in nonzeros:
            row = D.decode(code, out)
            want = 0j
            if row is not None:
                try:
                    want = point.result(row, column)
                except D.Unchecked as why:
                    return f'unchecked: {why}'
            if abs(alpha * amplitude - want) > tolerance:
                return f'differs: column {column}, row code {code}: {alpha * amplitude}, the denotation {want}'
            entries += 1
    return f'ok: {entries} nonzero entries of {len(chosen)} columns'
