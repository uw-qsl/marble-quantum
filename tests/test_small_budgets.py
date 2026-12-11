"""Small budgets never cost soundness: every corpus program, at its smallest target size, compiled under a ladder of
reduced budgets (the work meter's steps, a number's bits, a value's nodes), either refuses (a CompilerError that is no
internal error) or reports, and whatever the report still claims holds against the dense matrix: each result's lo is
at most σ₁ and its α, and its hi at least σ₁ (tools/certificate_check.py's balls and roundings). A budget decides how
much is proved, never what: running out of one is an error path, which the default budgets rarely reach and a fault
would hide in (a guard such as tightByLimit must not read α where only lo is available, and a dev build's termination-order check
must not run out of a caller's bits budget, which would be an internal error at bits = 8 to 24). The ladder also checks for
a reported exploration or selection cut when the ordinary budget finds an undominated member missing at a smaller budget."""
import json

import pytest

import corpus_compile as C
from selection_coverage import missing_candidates, stage_step_limits
from certificate_check import ALPHA_DIGITS, DENSE, ball, sigma1
from marble_quantum._native import compiler, math
from marble_quantum.compiler_errors import is_compiler_fault
from marble_quantum.syntax import core_mlir


# Each limit where the corpus starts to refuse under it, and above: partial reports, the certificate's bounds proved for some results and not others.
def sizes(limit):
    return dict(value_size=limit, construction_plan_size=limit, text_size=limit, unfolded_program_size=limit,
                exploration_nodes=limit, stencil_polynomial_terms=limit,
                class_matrix_cache_entries=limit)


LADDER = (*map(stage_step_limits, (300, 1_000, 3_000)), *({'number_bits': bits} for bits in (8, 16, 32)),
          *map(sizes, (8, 16, 32)), {'decision_steps': 1})


@pytest.mark.corpus
@pytest.mark.parametrize('name', C.names())
def test_a_corpus_program_under_small_budgets_refuses_or_stays_sound(name):
    prog, values, explore = C.checked(name), C.consts(name), C.exploratory(name)
    point = C.target_points(name)[0]
    s = sigma1(prog, point, values)
    ordinary_text, *_ = compiler.compile(core_mlir.program(prog), {p: [str(v)] for p, v in point.items()},
                                         values, False, explore, False)
    ordinary = json.loads(ordinary_text)
    reported = 0  # the rungs that report: some must, or nothing below is checked
    for limits in LADDER:
        try:
            text, _, diagnostics, failed = compiler.compile(core_mlir.program(prog), {p: [str(v)] for p, v in point.items()},
                                                            values, False, explore, False, math.Budget(**limits))
        except compiler.CompilerError as e:
            assert not is_compiler_fault(str(e)), (limits, str(e)[:300])
            continue
        assert failed or not reported_an_error(diagnostics), (limits, diagnostics[:300])
        reported += 1
        report = json.loads(text)
        if not failed:
            missing = missing_candidates(report, ordinary)
            if missing:
                assert (report['selectionNotFinished'] or report.get('explorationNotFinished')
                        or report.get('explorationStopped') == {'limit': 'exploration_nodes'}), (limits, missing)
        for member in report['frontier']:
            where = (limits, member['realization'])
            lo, hi = ball(member['lo']['ball'][0]), ball(member['hi']['ball'][0])
            alpha = None if member['alpha']['decimal'][0] == 'unknown' else float(member['alpha']['decimal'][0])
            if lo is not None and alpha is not None:
                assert lo[0] <= alpha * (1 + ALPHA_DIGITS) + ALPHA_DIGITS, ('lo above α', where, lo, alpha)
            if s is not None and lo is not None:
                assert lo[0] <= s * (1 + DENSE) + DENSE, ('lo above σ₁', where, lo, s)
            if s is not None and hi is not None:
                assert hi[1] >= s * (1 - DENSE) - DENSE, ('hi below σ₁', where, hi, s)
            if s is not None and alpha is not None:
                assert alpha * (1 + ALPHA_DIGITS) + ALPHA_DIGITS >= s * (1 - DENSE), ('α below σ₁', where, alpha, s)
    assert reported, ('every rung refused', name)


def reported_an_error(diagnostics: str) -> bool:
    """Whether the diagnostics hold an error (MLIR renders each as `location: error: message`)."""
    return ': error: ' in diagnostics


# A decision a construction cannot make under a small budget ends that construction: a compilation that reports an
# error has failed, never succeeded beside its error. The map's flips by constants on a power-of-two extent decide each
# flip's range, the decisions that a small budget refuses.
FLIPS = ['param n >= 2\n[| [j == i xor 3] | i, j : Qubits n |]\n',
         'param n >= 3\n[| [j == (i xor 5) xor 2] | i, j : Qubits n |]\n',
         'param n >= 2\n[| [j == i xor 1] * (i + 1) | i, j : Qubits n |]\n']


@pytest.mark.parametrize('source', FLIPS)
def test_a_compilation_that_reports_an_error_has_failed(source):
    import marble_quantum as marble
    prog = marble.check_source(source)
    for limits in LADDER:
        try:
            _, _, diagnostics, failed = compiler.compile(core_mlir.program(prog), {'n': ['3']}, {}, False, False, False,
                                                         math.Budget(**limits))
        except compiler.CompilerError as e:
            assert not is_compiler_fault(str(e)), (limits, str(e)[:300])
            continue
        assert failed or not reported_an_error(diagnostics), (limits, diagnostics[:300])
