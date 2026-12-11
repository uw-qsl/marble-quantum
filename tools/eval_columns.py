"""Checks a block too large for the dense oracle (tools/eval_one.py) by columns: a few columns of the circuit, each a
basis state of the input, are simulated alone (their nonzeros only) and compared with the same columns of the reference
(oracles.py's matrix, or a column oracle where even the reference is too large for a matrix). The whole block would
cost one simulation for each of its 2^w columns; this costs one for each of COLUMNS."""
from __future__ import annotations

import json
from fractions import Fraction

import check_eval
import corpus_compile as C
import numpy as np
import oracles
from marble_quantum._native import compiler

# Column oracles for programs whose blocks pass the simulator: {row: entry} of column c, and the columns checked.
COLUMN_ORACLES = {
    'hubbard_torus_majorana': lambda p, k, c: oracles.hubbard_column(p['L'], float(k['t']), float(k['u']), c),
}
COLUMNS = (0, 1, 3, 5, 6, 9, 12, 17, 33, 1234 % 4096)  # spread over the low codes, every column a basis state's
# Column references in the reference's positions, for blocks too large even for a reference matrix (3 N^3 rows for
# a third-order Carleman system): {row: (want(size, consts, j) -> {row position: entry}, the positions checked at a
# size)}.
COLUMN_REFERENCES = {
    'lbm_d3q27_carleman': (lambda p, k, j: oracles.carleman_column('d3q27', p['n'], float(k['tau']), j),
                           lambda p: oracles.carleman_columns('d3q27', p['n'])),
    'lbm_d3q27_carleman_quarter': (lambda p, k, j: oracles.carleman_column('d3q27_quarter', p['n'], 1.0, j),
                                   lambda p: oracles.carleman_columns('d3q27_quarter', p['n'])),
}


def dimensions(prog, size: dict) -> tuple[int, int]:
    """The block's rows and columns: the product of its output's and its input's extents."""
    rows, cols = 1, 1
    for m in C.extents(prog.result_type.out, size):
        rows *= m
    for m in C.extents(prog.result_type.inp, size):
        cols *= m
    return rows, cols


def parts(index: int, extent: tuple[int, ...]) -> tuple[int, ...]:
    """A position's components in a shape of these extents, the first the slowest: the reference matrix's order."""
    out = []
    for m in reversed(extent):
        index, x = divmod(index, m)
        out.append(x)
    return tuple(reversed(out))


def position(code: int, extent: tuple[int, ...]) -> int | None:
    """The reference position of a basis code (the first component in the highest bits), None for a code that is no
    value: padding, a component at or past its extent, or a bit past the register."""
    out = []
    for m in reversed(extent):
        w = C.width(m)
        x, code = code & ((1 << w) - 1), code >> w
        if x >= m:
            return None
        out.append(x)
    if code:
        return None
    index = 0
    for x, m in zip(reversed(out), extent, strict=True):
        index = index * m + x
    return index


def reference(prog, name: str, size: dict, consts: dict):
    """(the columns to check, their basis codes, want(column) -> {row: entry}, the output's extents or None) from
    oracles.py's matrix, or from a column oracle, whose rows and columns are the basis codes themselves."""
    k = {c: Fraction(v) for c, v in consts.items()}
    oracle = COLUMN_ORACLES.get(name)
    if oracle is not None:
        return list(COLUMNS), list(COLUMNS), lambda c: oracle(size, k, c), None
    by_column = COLUMN_REFERENCES.get(name)
    if by_column is not None:
        want, positions = by_column
        extent = C.extents(prog.result_type.inp, size)
        chosen = positions(size)
        return (chosen, [C.code(parts(c, extent), extent) for c in chosen], lambda c: want(size, k, c),
                C.extents(prog.result_type.out, size))
    run = check_eval.RUNS.get(name)
    if run is None:
        return None
    ref = np.asarray(run[2](size, k), dtype=complex)
    extent = C.extents(prog.result_type.inp, size)
    chosen = sorted({c for c in (*COLUMNS, ref.shape[1] - 1) if c < ref.shape[1]})
    return (chosen, [C.code(parts(c, extent), extent) for c in chosen],
            lambda c: {int(r): ref[r, c] for r in np.flatnonzero(ref[:, c])}, C.extents(prog.result_type.out, size))


def columns(prog, text: str, name: str, size: dict, consts: dict) -> dict:
    """The circuit's COLUMNS (and a reference matrix's last) against the reference: the worst difference, a row that is
    no value (padding) counted as an entry that must be 0."""
    found = reference(prog, name, size, consts)
    if found is None:
        return {'columns': 'no column oracle'}
    chosen, codes, want, out_extent = found
    report, runs, _ = compiler.simulate_columns(text, {p: [str(v)] for p, v in size.items()}, consts, codes)
    alpha = float(json.loads(report)['frontier'][0]['alpha']['decimal'][0])
    error, nonzeros = runs[0][3], runs[0][2]
    if error:
        return {'columns': f'simulator: {error[:80]}'}
    worst = 0.0
    for c, column in zip(chosen, nonzeros):
        got = {}
        for r, a in column:
            at = r if out_extent is None else position(int(r), out_extent)
            if at is None:
                worst = max(worst, abs(alpha * a))
            else:
                got[at] = alpha * a
        expected = want(c)
        for r in set(got) | set(expected):
            worst = max(worst, abs(got.get(r, 0) - expected.get(r, 0)))
    return {'columns': 'ok' if worst <= C.TOLERANCE * max(1.0, alpha) else f'differs by {worst:.3g}',
            'columnsChecked': len(chosen)}
