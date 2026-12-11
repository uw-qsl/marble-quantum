"""Programs with an entry that is 0 by an identity its forms do not show, at n = 2^40 and 2^100. H = sqrt(2^(2n + 1)) -
sqrt(2) * 2^n is 0 at every n (sqrt(2^(2n + 1)) = 2^n sqrt(2)); sigma one of each program is derived here by hand.

A program that divides by H reaches the convention s / 0 = 0 at every entry it reads the quotient at. That is an
error, as a division by a rational zero is, whether or not the zero shows in the divisor's form: Z = H / H and
Z * (5 / Z) are refused at every size, the refusal names the division and an entry where the divisor is 0, and no
frontier is published.

Each program is compiled at both sizes in a child process under a hang guard (a guard, never an assertion on time).
Every frontier member is held to sigma one (alpha >= sigma, lo <= sigma <= hi, a tight claim's alpha at most its constant
times sigma), some member's alpha is sigma itself, and the work at 2^100 is within twice the work at 2^40. With every
limit at a tenth of what a compile spends, the meter stops it: refused, or within the work the limits allow
(test_meter_guard's bound, the compilation's limit once and three times for each size). A decimal of
the report is read by its digits and its exponent, never built as a number: the per-value loader's alpha of
I + shift * Z(5/Z) is 8.06e+330985980541, a valid upper bound whose integer has 10^12 bits; a probe that built
it in Python would be taken for a compile that does not come back (the compile returns in 2,260 steps, where a build
without the numbers package spent 20M and kept every alpha unknown).

H * I's certificate is not cut (the square root of H^2, whose series' clusters all cancel, is not read as a series
with no lead, which would send the decision to H's digits: "Raise decision_steps to at least 20535312525" at n = 2^40).

I + H * I and I + shift * H are held apart: their compile still spends its whole meter (about 20M steps at the default
limits) on the digits of 1 + H in the decimal display of a priced alpha and the certificate's decimals
(ExactExprs::rounded_decimal doubles its precision while H's two terms of about 2^n cancel; an open item). Here they are
held to the meter: with every limit at a tenth of its default, each stops within the work those limits allow, and no
member's bound contradicts sigma one."""
import json
import os
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
from marble_quantum._native import math as M
from selection_coverage import stage_step_limits

ROOT = Path(__file__).resolve().parent.parent
HANG = 60  # seconds: a guard against a hang, never an assertion on time
SIZES = [2 ** 40, 2 ** 100]
H = '(sqrt(2^(2 * n + 1)) - sqrt(2) * 2^n)'
H3 = '(sqrt(2) * 2^n - sqrt(2) * 2^(n - 1) - 2 * sqrt(2) * 2^(n - 2))'  # 0: three powers
Z = f'({H} / {H})'
SHIFT = '[i == (j + 1) mod 2^n]'
REFUSED = {  # name: the matrix; each divides by H, which is 0 at every entry
    'I + shift * Z(5/Z)': f'[| [i == j] + {SHIFT} * ({Z} * (5 / {Z})) | i, j : Qubits n |]',
    '2 I + shift * Z(5/Z)': f'[| 2 * [i == j] + {SHIFT} * ({Z} * (5 / {Z})) | i, j : Qubits n |]',
    'shift * Z(5/Z)': f'[| {SHIFT} * ({Z} * (5 / {Z})) | i, j : Qubits n |]',
    'diag(Z(5/Z), 2, 0, ...)': f'[| [i == j] * ([j == 0] * ({Z} * (5 / {Z})) + [j == 1] * 2) | i, j : Qubits n |]',
    'Z(5/Z) * I': f'[| ({Z} * (5 / {Z})) * [i == j] | i, j : Qubits n |]',
    '(1 + Z(5/Z)) * I': f'[| (1 + {Z} * (5 / {Z})) * [i == j] | i, j : Qubits n |]',
}
PROGRAMS = {  # name: (the matrix, sigma one by hand)
    'shift * H': (f'[| {SHIFT} * {H} | i, j : Qubits n |]', 0),
    'H * I': (f'[| {H} * [i == j] | i, j : Qubits n |]', 0),
    'H3 * I': (f'[| {H3} * [i == j] | i, j : Qubits n |]', 0),
}
SPENDING_THE_METER = {  # the open item above
    'I + H * I': (f'[| [i == j] + {H} * [i == j] | i, j : Qubits n |]', 1),
    'I + shift * H': (f'[| [i == j] + {SHIFT} * {H} | i, j : Qubits n |]', 1),
}
TOLERANCE = Fraction(1, 10 ** 8)
FAR = 50  # a decimal exponent past which a value is read as huge (or, negative, as 0) beside a sigma of at most 2

# argv[1] the source, argv[2] the budget's limits as JSON ({} for the defaults), argv[3:] the sizes: each size's report,
# or {"refusal": the compiler's message}
CHILD = r'''
import json, sys
import native_override
import marble_quantum as marble
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir
core = core_mlir.program(marble.check_source(sys.argv[1]))
budget = math.Budget()
for name, value in json.loads(sys.argv[2]).items():
    setattr(budget, name, value)
out = []
for n in sys.argv[3:]:
    try:
        raw, _, diagnostics, failed = compiler.compile(core, {"n": [n]}, {}, False, False, False, budget=budget)
        out.append(json.loads(raw) | {"failed": failed, "diagnostics": str(diagnostics)})
    except compiler.CompilerError as e:
        out.append({"refusal": str(e)})
print(json.dumps(out))
'''


def compiled(body: str, limits: dict | None = None) -> list[dict]:
    """The program's reports at SIZES under `limits` (the defaults where None), compiled in a child process under the
    hang guard."""
    source = 'param n >= 2\n' + body
    try:
        done = subprocess.run([sys.executable, '-c', CHILD, source, json.dumps(limits or {}), *map(str, SIZES)],
                              capture_output=True, text=True, timeout=HANG,
                              env={**os.environ, 'PYTHONPATH': os.pathsep.join(sys.path)}, cwd=ROOT)
    except subprocess.TimeoutExpired:
        pytest.fail(f'no answer after {HANG} s: a loop the meter does not stop')
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout)


def value(text: str) -> Fraction | None:
    """A report's decimal, read without building a number of its exponent's size: exact up to 10^FAR, else 10^FAR
    times its sign past it, and 0 below 10^(-FAR); None for unknown."""
    if text == 'unknown':
        return None
    digits, _, exponent = text.partition('e')
    power = int(exponent or 0)
    mantissa = Fraction(digits)
    if power > FAR:
        return Fraction(10) ** FAR * (1 if mantissa > 0 else -1 if mantissa < 0 else 0)
    return Fraction(0) if power < -FAR else mantissa * Fraction(10) ** power


def faults(member: dict, sigma: int) -> list[str]:
    """What in a frontier member contradicts sigma one."""
    out = []
    alpha, lo, hi = (value(member[field]['decimal'][0]) for field in ('alpha', 'lo', 'hi'))
    if alpha is None or alpha < sigma * (1 - TOLERANCE):
        out.append(f'alpha {member["alpha"]["decimal"][0]}')
    if lo is not None and lo > sigma * (1 + TOLERANCE) + TOLERANCE:
        out.append(f'lo {member["lo"]["decimal"][0]}')
    if hi is not None and hi < sigma * (1 - TOLERANCE):
        out.append(f'hi {member["hi"]["decimal"][0]}')
    tight = (member.get('verdicts') or {}).get('tight') or {}
    if tight.get('verdict') == ['yes'] and alpha is not None:
        constant = value(tight['constant'][0])
        if constant is None or alpha > constant * sigma * (1 + TOLERANCE) + TOLERANCE:
            out.append(f'tight with constant {tight["constant"][0]}')
    return out


@pytest.mark.parametrize('name', PROGRAMS)
def test_a_hidden_zero_entry_is_held_to_its_norm_in_flat_work(name):
    body, sigma = PROGRAMS[name]
    reports = compiled(body)
    for n, report in zip(SIZES, reports):
        frontier = report['frontier']
        assert frontier, (n, report.get('warnings'))
        held = {m['realization'][:60]: faults(m, sigma) for m in frontier}
        assert not any(held.values()), (n, held)
        alphas = [value(m['alpha']['decimal'][0]) for m in frontier]
        assert any(a is not None and abs(a - sigma) <= TOLERANCE * (1 + sigma) for a in alphas), (n, alphas)
    steps = [r['work']['steps'] for r in reports]
    assert steps[1] <= 2 * steps[0], steps


@pytest.mark.parametrize('name', REFUSED)
def test_a_division_by_a_hidden_zero_is_refused_with_its_witness(name):
    for n, report in zip(SIZES, compiled(REFUSED[name])):
        assert report['failed'] and not report['frontier'], (n, report['diagnostics'][:300])
        reached = [line for line in report['diagnostics'].splitlines() if 'reaches the convention "s / 0 = 0"' in line]
        assert reached and all(re.search(r' at n = \d+, i = \d+, j = \d+', line) for line in reached), (
            n, report['diagnostics'][:600])
        witnessed = [o for o in report['obligations']['obligations']
                     if o['code'] == 'zero' and o['state'] == 'witnessed']
        assert witnessed, (n, report['obligations']['obligations'])
        for obligation in witnessed:
            # H is 0 at every n, so every entry of the domain is a witness: the one named is an entry of it.
            at = {key: int(text) for key, text in obligation['witness'].items()}
            assert at['n'] >= 2 and 0 <= at['i'] < 2 ** at['n'] and 0 <= at['j'] < 2 ** at['n'], (n, obligation)


@pytest.mark.parametrize('name', ['H * I', 'H3 * I'])
def test_a_hidden_zero_times_the_identity_has_no_certificate_cut(name):
    for n, report in zip(SIZES, compiled(PROGRAMS[name][0])):
        cuts = [w['message'] for w in report.get('warnings', []) if w.get('code') == 'certificate']
        assert not cuts, (n, cuts)


@pytest.mark.parametrize('name', [*PROGRAMS, *REFUSED])
def test_a_tenth_of_the_work_a_hidden_zero_entry_takes_stops_it(name):
    body = PROGRAMS[name][0] if name in PROGRAMS else REFUSED[name]
    spent = max(r['work']['steps'] for r in compiled(body))
    limits = stage_step_limits(max(1, spent // 10))
    for n, outcome in zip(SIZES, compiled(body, limits)):
        if 'refusal' not in outcome:
            assert outcome['work']['steps'] <= limits['compilation_steps'] * (1 + 3 * 1), (n, outcome['work'], limits)


@pytest.mark.parametrize('name', SPENDING_THE_METER)
def test_a_compile_that_spends_its_meter_stops_at_a_tenth_of_the_limits(name):
    body, sigma = SPENDING_THE_METER[name]
    limits = stage_step_limits(M.Budget().compilation_steps // 10)
    for n, outcome in zip(SIZES, compiled(body, limits)):
        if 'refusal' not in outcome:
            assert outcome['work']['steps'] <= limits['compilation_steps'] * (1 + 3 * 1), (n, outcome['work'], limits)
            bounds = {m['realization'][:60]: [f for f in faults(m, sigma) if not f.startswith('alpha unknown')]
                      for m in outcome['frontier']}
            assert not any(bounds.values()), (n, bounds)
