"""(d) of the integration oracle (integration.py): the report's certificate against the dense matrix. Each frontier
member's lo <= sigma_1 <= alpha at the target (certificate_check's sigma1 and ball: the bounds' balls and the dense
sigma_1's rounding), a tight verdict's constant and the ratio's ends around alpha / sigma_1, and the claims a case
forbids. A violation raises Violation."""
from __future__ import annotations

from fractions import Fraction

from certificate_check import ALPHA_DIGITS, DENSE, ball, report_number, sigma1
from marble_quantum.types.rtypes import count
from marble_quantum.report_certificate import certificate_at


class Violation(AssertionError):
    """A claim of the report that the circuit or the denotation does not bear out."""


SIGMA_SIDE = 256             # the largest matrix whose dense sigma_1 is taken (its denotation is built in Python)
RATIO_SLACK = 1e-8           # the ratio's decimals are printed to nine places


def check_certificate(prog, point, values, report, result, label: str, target: int = 0) -> None:
    """(d): each frontier member's lo <= sigma_1 <= alpha, its tight verdict and ratio around alpha / sigma_1, at the
    report's target `target` (the point)."""
    big = max(count(prog.result_type.out, point), count(prog.result_type.inp, point)) > SIGMA_SIDE
    s = None if big else sigma1(prog, point, values)
    if s is None:
        result.skipped.append(f'{label}: sigma_1: {"matrix past SIGMA_SIDE" if big else "no denotation"}')
    for member in report['frontier']:
        lo, alpha = ball(member['lo']['ball'][target]), report_number(member['alpha']['decimal'][target])
        where = f'{label}: {member["realization"]}'
        if lo is not None and alpha is not None and lo[0] > alpha * (1 + ALPHA_DIGITS) + ALPHA_DIGITS:
            raise Violation(f'{where}: lo {lo[0]} is above alpha {alpha}')
        if s is None:
            continue
        if lo is not None and lo[0] > s * (1 + DENSE) + DENSE:
            raise Violation(f'{where}: lo {lo[0]} is above sigma_1 {s}')
        if alpha is not None and alpha * (1 + ALPHA_DIGITS) < s * (1 - DENSE) - DENSE:
            raise Violation(f'{where}: alpha {alpha} is below sigma_1 {s}')
        if alpha is not None and s > 0:
            check_ratio(member, alpha / s, where, target)
        result.compared.append(f'{label}: sigma_1 against lo and alpha')


def check_ratio(member, ratio: float, where: str, target: int) -> None:
    """A tight verdict's constant bounds alpha / sigma_1 (where it holds), and the ratio's ends enclose it."""
    low, high = (report_number(x) for x in (member['ratio']['low'][target], member['ratio']['high'][target]))
    if low is not None and ratio < low * (1 - RATIO_SLACK):
        raise Violation(f'{where}: alpha / sigma_1 = {ratio} is below the ratio\'s low end {low}')
    if high is not None and ratio > high * (1 + RATIO_SLACK):
        raise Violation(f'{where}: alpha / sigma_1 = {ratio} is above the ratio\'s high end {high}')
    tight = certificate_at(member, target)['verdicts']['tight']
    if tight['verdict'] == 'yes' and not tight['from'] and ratio > float(Fraction(tight['constant'])) * (1 + RATIO_SLACK):
        raise Violation(f'{where}: tight within {tight["constant"]}, but alpha / sigma_1 = {ratio}')


def check_forbidden(report, forbid: tuple[str, ...], where: str) -> None:
    """Claims the case says the report must not make: 'alphaPolylog:yes', 'bounded:no', 'tight:yes', a warning
    ('warning:norm-grows')."""
    warned = {f'warning:{w["code"]}' for w in report['warnings']}
    for member in report['frontier']:
        verdicts = member['verdicts']  # each size's
        claims = {f'alphaPolylog:{member["alphaPolylog"]["verdict"]}',
                  *(f'bounded:{v}' for v in verdicts['bounded']['verdict']),
                  *(f'tight:{v}' for v in verdicts['tight']['verdict'])} | warned
        if claims & set(forbid):
            raise Violation(f'{where}: the report claims {sorted(claims & set(forbid))} of {member["realization"]}')
