"""The compiled circuits of a program as a matrix (the numbers' third implementation): alpha times the headline's
written block, over the program's rows and columns, for the numbers' battery (test_numbers.py) and fuzzer
(tools/fuzz_numbers.py)."""
from __future__ import annotations

import json

import numpy as np

import corpus_compile as CC
import marble_quantum as marble
from marble_quantum.types import rtypes as R
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir


def circuit(text: str, params: dict, consts: dict, with_alpha: bool = False):
    """(alpha * the written block over the program's rows and columns, None) of the compiled program's headline, or
    (None, why it has none): compile with --lenient (a reached convention, 1/0 = 0, is an obligation's error
    there), the circuits simulated (compiler.simulate). With `with_alpha`, alpha third (None where there is no block):
    the simulation reads the block in doubles, so an entry is resolved to about alpha * 1e-16."""
    prog = marble.check_source(text)
    values = {c: str(v) for c, v in consts.items()}
    try:
        report, blocks, diagnostics, _ = compiler.simulate(core_mlir.program(prog), {p: [str(v)] for p, v in
                                                                                         params.items()}, values,
                                                              False, True)
    except compiler.CompilerError as err:
        return (None, f'refused: {CC.refusal(str(err))}') + ((None,) if with_alpha else ())
    parsed = json.loads(report)
    head = parsed['frontier']
    rows, cols, entries, error, _ = blocks[0]
    if error or not head:
        return (None, f'unsimulated: {error or diagnostics}') + ((None,) if with_alpha else ())
    # a circuit simulated but not written (its file refused: an angle not decided) is no circuit delivered
    # (a decline must not count as agreeing)
    refusal = (parsed.get('circuits') or [{}])[0].get('refusal')
    if refusal:
        return (None, f'not written: {refusal}') + ((None,) if with_alpha else ())
    point = {**prog.given_values(), **params}  # the rows and columns in the denotation's order, without its values
    r = CC.codes(R.values(prog.result_type.out, point), CC.extents(prog.result_type.out, params))
    c = CC.codes(R.values(prog.result_type.inp, point), CC.extents(prog.result_type.inp, params))
    alpha = float(head[0]['alpha']['decimal'][0])
    full = alpha * np.array(entries, dtype=complex).reshape(rows, cols)
    return (full[np.ix_(r, c)], None) + ((alpha,) if with_alpha else ())

