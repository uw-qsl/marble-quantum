"""A tight verdict that holds from a size on, against the dense σ₁: every result of every corpus program, and of every
eval program at its consts, whose verdict is `tight within c from P` (verdicts.tight.from), compiled at P and at the
sizes one and two past it in each parameter, where the matrix is within SIDE: there α / σ₁ ≤ c.
tests/integration_certificate.py checks a constant that holds at every size and leaves a thresholded one out, and most
of the eval table's Tight column is thresholded (the M/M/1 queue: within 1.0625 from b = 5)."""
import json
from fractions import Fraction
from pathlib import Path

import pytest

import corpus_compile as C
import marble_quantum as marble
from certificate_check import report_number, sigma1
from integration_certificate import RATIO_SLACK
from marble_quantum._native import compiler
from marble_quantum.report_certificate import certificate_at
from marble_quantum.diagnostics import MarbleError
from marble_quantum.compiler_errors import is_compiler_fault
from marble_quantum.syntax import core_mlir
from marble_quantum.types.rtypes import count

ROOT = Path(__file__).resolve().parent.parent

LEDGER = json.loads((ROOT / 'eval' / 'expected.json').read_text())
SIDE = 512   # the largest matrix whose dense σ₁ is taken here: a threshold past it is checked by nothing
STEPS = 2    # the sizes past the threshold, in each parameter


def report(prog, sizes: dict, values: dict, explore: bool = False):
    """The report at each parameter's sizes (their product; no circuit written), or None where the compiler refuses
    them."""
    try:
        text, _, _, _ = compiler.compile(core_mlir.program(prog), {p: [str(v) for v in s] for p, s in sizes.items()},
                                         values, False, explore, False)
    except compiler.CompilerError as e:
        assert not is_compiler_fault(str(e)), str(e)
        return None
    return json.loads(text)


def frontier(prog, point: dict, values: dict, explore: bool = False):
    """The frontier at one point, or None where the compiler refuses the point."""
    out = report(prog, {p: [v] for p, v in point.items()}, values, explore)
    return None if out is None else out['frontier']


def beyond(start: dict) -> list[dict]:
    """The threshold's point, and each parameter moved one and two sizes past it, the others at the threshold."""
    return [dict(start)] + [{**start, p: start[p] + step} for p in start for step in range(1, STEPS + 1)]


def both_targets(both: dict) -> list[dict]:
    return [{p: int(v) for p, v in t.items()} for t in both['targets']]


def primary_tight_claim(member: dict, at: int) -> tuple:
    tight = member['verdicts']['tight']
    return tight['verdict'][at], tight['constant'][at], tight['from'][at]


def check_thresholds(prog, first: dict, values: dict, explore: bool = False) -> int:
    """Each result's thresholded tight verdict, read from the compilation at `first`, checked at its threshold and past
    it: one compilation at `first` and those points, so that the result is one realization with its α at each (a
    result undominated at `first` is at more sizes, by its name, or as the realization the more targets choose for one
    of its parts: L40's Hamiltonian part, split at n = 1 alone and one anchored word set at more n, with the same α at
    `first` and the same claim); the number of ratios compared."""
    compared = 0
    for member in frontier(prog, first, values, explore) or []:
        tight = certificate_at(member, 0)['verdicts']['tight']  # the one size `first`
        if tight['verdict'] != 'yes' or not tight['from']:
            continue
        constant = float(Fraction(tight['constant']))
        start = {**first, **{p: int(v) for p, v in tight['from'].items()}}
        points = [point for point in beyond(start)
                  if max(count(prog.result_type.out, point), count(prog.result_type.inp, point)) <= SIDE]
        if not points:
            continue
        both = report(prog, {p: sorted({first[p], *(point[p] for point in points)}) for p in first}, values, explore)
        assert both is not None, ('refused at the sizes past its threshold', member['realization'], points)
        same = [m for m in both['frontier'] if m['realization'] == member['realization']]
        if not same:  # more targets may choose another realization of a part, same α at `first`, same claim: each
            at = both_targets(both).index(first)
            same = [m for m in both['frontier'] if primary_tight_claim(m, at) == primary_tight_claim(member, 0)
                    and m['alpha']['decimal'][at] == member['alpha']['decimal'][0]]
        assert same, ('the result is not among those at more sizes', member['realization'])
        targets = both_targets(both)
        for point, one in ((point, one) for point in points for one in same):
            alpha = report_number(one['alpha']['decimal'][targets.index(point)])
            s = sigma1(prog, point, values)
            if alpha is None or not s:
                continue  # no price at this size, or a zero matrix
            ratio = alpha / s
            assert ratio <= constant * (1 + RATIO_SLACK), (member['realization'], point, ratio, tight)
            compared += 1
    return compared


def test_the_queues_threshold_is_checked_past_it():
    """The M/M/1 queue's least-α result: tight within 1.0625 from b = 5 (its ratio at b = 3 is 8/7, above it), so the
    check compares b = 5, 6 and 7, and each ratio is at most the constant."""
    prog = marble.check_file(ROOT / 'eval' / 'programs' / 'queue_mm1.mb')
    values = {'lam': '1', 'mu': '3/2'}
    head = frontier(prog, {'b': 3}, values)[0]
    assert primary_tight_claim(head, 0) == ('yes', '1.062500000', {'b': '5'})
    assert check_thresholds(prog, {'b': 3}, values) >= 3


@pytest.mark.corpus
@pytest.mark.parametrize('name', C.names())
def test_a_corpus_programs_thresholded_tightness_holds(name):
    check_thresholds(C.checked(name), C.target_points(name)[0], C.consts(name), C.exploratory(name))


def eval_cases():
    for run in LEDGER['runs']:
        for program in run['programs']:
            first = (program.get('simulate') or [{}])[0]
            yield pytest.param(program['file'], {k: int(v) for k, v in first.items()}, program.get('consts') or {},
                               id=f"{run['id']}-{Path(program['file']).stem}")


@pytest.mark.corpus
@pytest.mark.parametrize('file, first, values', list(eval_cases()))
def test_an_eval_programs_thresholded_tightness_holds(file, first, values):
    try:
        prog = marble.check_file(ROOT / 'eval' / file)
    except MarbleError:
        return  # refused by the front end: a table that grows with n
    check_thresholds(prog, first, values)


# α and lo must be one value in one form: the Walsh sum's 2^n must be a size beside lo's, and α's
# |(2^n − 1)/2| and max(3, |−2^n − 2|) must be read on n ≥ 1, or the tight verdict's reader reads no α. Each
# headline here has α = lo at every size: tight within 1, and each thresholded verdict holds against the dense σ₁.
EQUAL = ['transpose([| [a == b] * (((b + 0) mod 2^n) mod 2^n) * ((-3) - b) | a, b : Qubits n |])',
         '[| [a == b] * ((b + 0) mod 2^n) * ((-3) - b) | a, b : Qubits n |]',
         '[| [a == b] * ((b + 1) mod 2^n) | a, b : Qubits n |]',
         '[| [a == b] * 2^n * (b + 1) | a, b : Qubits n |]',
         '[| [a == b] * (b + 1) * (b + 1) | a, b : Qubits n |]']


@pytest.mark.parametrize('body', EQUAL)
def test_a_headline_whose_alpha_is_its_lo_is_tight_within_one(body):
    prog = marble.check_source(f'param n >= 1\n{body}\n')
    for n in (1, 2, 3):
        head = frontier(prog, {'n': n}, {})[0]
        assert head['alpha']['decimal'][0] == head['lo']['decimal'][0], (body, n, head['realization'])
        tight = certificate_at(head, 0)['verdicts']['tight']
        assert tight['verdict'] == 'yes' and Fraction(tight['constant']) == 1, (body, n, head['realization'], tight)
    check_thresholds(prog, {'n': 1}, {})  # a verdict from a size: α / σ₁ ≤ c there and past it
