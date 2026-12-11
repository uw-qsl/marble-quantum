"""The oracle on the compiler's normal form: the program printed as the marble dialect and
normalized through marble_quantum._native. Sound: the normal form, read back, has the
program's denotation at the run's parameter values. Irreducible, and every comprehension a piece:
`compiler.check_normal` (--marble-verify-normal, --marble-pieces). Idempotent: normalizing it gives it again.
Deterministic: the determinism oracle compares the normal form too, in another process (oracles.determinism_text).
Normalizing, and the checks, are held to the `slow` deadline; a compiler error that is not a refusal within a budget
is a finding, and so is a runaway construction of normal terms: a fuzzed program is small, and reaching it is a rewrite that runs away
(a release build has no termination checks, and a loop that grows ends there)."""
from __future__ import annotations

import time

import numpy as np

import marble_quantum as marble
from fuzzing.oracles import Finding, Report, slow
from marble_quantum._native import compiler
from marble_quantum.compiler_errors import is_compiler_fault
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import core_mlir, core_mlir_read

# What the compiler's refusals within a budget say (docs/REFUSALS.md), in its first diagnostic: marble_math's
# budgets and caps, the budget of expanded trees, the text budget. Any other compiler error on a program the front
# end checked is a finding, and so is a runaway construction of normal terms.
REFUSALS = ('budget', 'nests deeper than', 'is too large')
TERM_WORK = 'building matrix terms and operands'


def diagnostic(message: str) -> str:
    """The first diagnostic's text, without its location."""
    first = message.split('\n')[0]
    return first.split(' error: ', 1)[-1]


def refused(message: str) -> bool:
    first = diagnostic(message)
    return TERM_WORK not in first and not is_compiler_fault(first) and any(words in first for words in REFUSALS)


def normal_form(prog) -> str:
    """The compiler's normal form of the program, or the refusal within a budget that ends it ('refused: ...', by the
    front end's printer or by the compiler). A compiler error that is not a refusal raises Finding."""
    try:
        text = core_mlir.program(prog)
    except MarbleError as err:
        return f'refused: {err.message}'
    try:
        return compiler.normalize(text, {})
    except compiler.CompilerError as err:
        if refused(str(err)):
            return f'refused: {diagnostic(str(err))}'
        raise Finding('normal', f'the compiler fails on a checked program: {diagnostic(str(err))}',
                      str(err)[:2000]) from None


def normal(prog, params, report: Report) -> str:
    """7.5.1 to 7.5.4 on one program; its normal form (or refusal) for the determinism oracle."""
    t = time.perf_counter()
    out = normal_form(prog)
    slow(report, 'normalize', time.perf_counter() - t)
    if out.startswith('refused: '):
        report.count('refused by the compiler')
        return out
    report.hit('normal')
    t = time.perf_counter()
    try:
        compiler.check_normal(out)
        again = compiler.normalize(out, {})
    except compiler.CompilerError as err:
        raise Finding('normal', f'the normal form fails its checks: {diagnostic(str(err))}', out) from None
    slow(report, 'normal checks', time.perf_counter() - t)
    if again != out:
        raise Finding('normal', 'normalizing the normal form changes it', f'{out}--- normalized again:\n{again}')
    if params is not None:
        report.stage = 'read back'  # the front end's work, sympy's: its time is not normalization's
        sound(prog, out, params)
    return out


def sound(prog, out: str, params) -> None:
    """The two denotations agree at `params`, the constants distinct values. A size the program's denotation refuses
    is not compared, nor one the normal form's refuses as too large (its index maps can be wider than the program's
    terms); any other error reading or evaluating the normal form is a finding."""
    consts = {c: complex(0.5 + 0.25 * k, 0.125 * k) for k, c in enumerate(prog.constants)}
    try:
        want = marble.evaluate_with_doubles(prog, params, consts).matrix
    except MarbleError:
        return
    try:
        read = core_mlir_read.read(out, '<normal form>')
        got = marble.evaluate_with_doubles(read, {p: params[p] for p in read.parameters}, consts).matrix
    except MarbleError as err:
        if err.code == 'too-large':
            return
        raise Finding('normal', f'the normal form does not read back or evaluate: {err.code}', str(err)) from None
    if want.shape != got.shape or not np.allclose(want, got, rtol=1e-9, atol=1e-12):
        raise Finding('normal', "the normal form's denotation differs from the program's", f'at {params}')
