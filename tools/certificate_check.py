"""Checks the compiler's σ₁ certificate against an independent dense computation; shared by
tests/test_certificate_soundness.py and tools/fuzz_certificate.py. A program is compiled at some sizes, and at each
size every frontier result must satisfy lo ≤ σ₁ ≤ hi and lo ≤ α, σ₁ being the 2-norm of the denotation
(marble.evaluate_with_doubles), computed here and nowhere else.

A lo or hi is compared by its ball: the lo's lower end and the hi's upper end (the report's balls enclose the exact
values), so the only slack is the dense σ₁'s own rounding, DENSE (a relative 10^-10: numpy's 2-norm of a matrix up to
LARGEST square is accurate to a few units in the sixteenth place). α is a decimal of ten significant digits, so its
slack is a relative ALPHA_DIGITS (an absolute tolerance alone would be finer than the rounding of every α past 10)."""
from __future__ import annotations

import itertools
import json
from fractions import Fraction

import numpy as np

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.diagnostics import MarbleError
from marble_quantum.compiler_errors import is_compiler_fault
from marble_quantum.syntax import core_mlir
from marble_quantum.types.rtypes import count

# the largest dense matrix decomposed, which costs d³ operations, so the check stays cheap
LARGEST = 2048
DENSE = 1e-10          # the dense σ₁'s relative rounding
ALPHA_DIGITS = 1e-9    # α is printed to ten significant digits: its relative rounding


def sigma1(prog, point: dict, values: dict) -> float | None:
    """The dense σ₁ of the program at the point, or None where the matrix is past LARGEST or has no denotation."""
    if max(count(prog.result_type.out, point), count(prog.result_type.inp, point)) > LARGEST:
        return None  # sized before it is built
    try:
        den = marble.evaluate_with_doubles(prog, point, {c: Fraction(v) for c, v in values.items()})
    except MarbleError:
        return None
    return float(np.linalg.norm(den.matrix, 2)) if den.matrix.size else 0.0


def ball(text: str) -> tuple[float, float] | None:
    """The ends of a report's ball "[a, b]" (decimals, fractions, inf and -inf), or None for "unknown". A text that is
    neither raises ValueError: a bound that cannot be read must not be skipped in silence."""
    if text.strip() == 'unknown':
        return None
    low, high = text.strip().strip('[]').split(',')
    return _number(low), _number(high)


def report_number(text: str) -> float | None:
    """A reported decimal, when the member applies at this size and the value was priced."""
    return None if text == 'unknown' else float(text)


def _number(text: str) -> float:
    """A ball end: a decimal (inf too, which Fraction cannot read) or a fraction."""
    try:
        return float(text.strip())
    except ValueError:
        return float(Fraction(text.strip()))


def check(prog, points: list[dict], values: dict, explore: bool = False) -> int:
    """One compilation at the points' sizes (a bound chosen at one target is checked at the others), each frontier
    result's lo and hi against σ₁ at each target (the Cartesian product of each parameter's sizes, the names in order
    and the last fastest, as the compiler makes them) and lo against α. Returns the number of bounds compared; a
    refusal is no result and compares none. A violated bound raises AssertionError, and so does an internal error."""
    names = sorted(points[0]) if points else []
    sizes = {p: list(dict.fromkeys(point[p] for point in points)) for p in names}
    try:
        text, _, _, _ = compiler.compile(core_mlir.program(prog), {p: [str(v) for v in sizes[p]] for p in names},
                                         values, False, explore, False)
    except compiler.CompilerError as e:
        assert not is_compiler_fault(str(e)), str(e)  # includes lo > α, which the compiler checks itself
        return 0
    report = json.loads(text)
    compared = 0
    slots = [{p: int(v) for p, v in t.items()} for t in report['targets']]
    for combination in itertools.product(*(sizes[p] for p in names)):
        point = dict(zip(names, combination))
        k = slots.index({p: int(v) for p, v in point.items()})
        s = sigma1(prog, point, values)
        for r in report['frontier']:
            lo, hi = ball(r['lo']['ball'][k]), ball(r['hi']['ball'][k])
            # α found by lowering (a fallback's), which this compilation does not do, is "unknown": lo meets σ₁ alone
            alpha = report_number(r['alpha']['decimal'][k])
            if lo is not None and alpha is not None:
                assert lo[0] <= alpha * (1 + ALPHA_DIGITS) + ALPHA_DIGITS, ('lo above α', point, r['realization'], r['lo'])
                compared += 1
            if lo is not None and s is not None:
                assert lo[0] <= s * (1 + DENSE) + DENSE, (point, r['realization'], r['lo'], s)
                compared += 1
            if hi is not None and s is not None:
                assert hi[1] >= s * (1 - DENSE) - DENSE, (point, r['realization'], r['hi'], s)
                compared += 1
    return compared
