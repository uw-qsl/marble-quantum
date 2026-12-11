"""A product of long numbers that a program writes is still an exact number to what reads it: constructions that
take an entry as a number, cancellations against the same value written out, lowering's angles and error bounds.

Selection keeps a size's alpha open (ExactExprs::mul_open: a number multiplied by itself is its open power, so that a
matrix power's alpha is never its digits). The same reading inside every product of the exact layer loses these:
t·t is then an open power of more than 1,024 bits, which no construction reads as a number, which does not cancel
against t² written out, and which the decider encloses only to 1,024 bits. Each program below is one such loss, with
the value derived by hand: C = 3^400 has 634 bits and C² 1,268.
"""
from __future__ import annotations

import json
from decimal import Decimal, getcontext

import pytest

import growth_targets
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

C = 3 ** 400
TOLERANCE = 2e-9      # a report's decimal carries ten significant digits
WRITTEN_ERROR = 1e-12  # a written circuit's error bound relative to alpha: double precision, with room


def compiled(text: str, sizes: dict | None = None) -> dict:
    report, _, diagnostics, failed = compiler.compile(core_mlir.program(marble.check_source(text)),
                                                      {p: [str(v)] for p, v in (sizes or {}).items()}, {}, False, False,
                                                      True)
    assert not failed, diagnostics
    return json.loads(report)


def least_alpha(report: dict) -> dict:
    return next(m for m in report['frontier'] if m['headline'] in ('least α', 'both'))


def assert_decimal(text: str, value: int):
    getcontext().prec = 60
    want = growth_targets.scientific(f'{Decimal(value):.20e}')
    got = growth_targets.scientific(text)
    assert got is not None and got[1] == want[1] and abs(got[0] - want[0]) <= TOLERANCE, (text, want)


def assert_written(report: dict):
    """The least-alpha headline's circuit is written, its error bound (as printed and in doubles) a double's."""
    circuit = next(c for c in report['circuits'] if c['headline'] in ('least α', 'both'))
    assert not circuit['refusal'], circuit['refusal']
    assert circuit['file']
    for kind, bound in circuit['normalizedError'].items():
        assert float(bound) <= WRITTEN_ERROR, (kind, bound)


def test_a_product_cancels_against_the_same_value_written_out():
    """t0·t0 − t1 is 0 for t = (C, C²), so the matrix is the swap of two rows: its norm is 1, and so is alpha."""
    report = compiled(f'table t : Range 2 -> Value = ({C}, {C * C})\n'
                      '[| [i == j] * (t[0] * t[0] - t[1]) + [i == j xor 1] | i, j : Range 2 |]\n')
    assert least_alpha(report)['alpha']['at'][0] == '1'
    assert_written(report)


@pytest.mark.parametrize('table, alpha', [
    pytest.param((C, C, 1, 2), 2 * C * C + 5, id='C C 1 2'),  # the outer product of t with itself: its norm is t·t
    pytest.param((C, C, 3 * C, 1), 11 * C * C + 1, id='C C 3C 1'),
])
def test_a_rank_one_matrix_of_long_entries_is_written(table, alpha):
    report = compiled(f'table t : Range 4 -> Value = ({", ".join(map(str, table))})\n'
                      '[| t[i] * t[j] | i, j : Range 4 |]\n')
    assert_decimal(least_alpha(report)['alpha']['decimal'][0], alpha)
    assert_written(report)


def test_a_diagonal_of_products_of_long_entries_is_written():
    """diag(C·C, C·C + 1): alpha is its largest entry."""
    report = compiled(f'table t : Range 2 -> Value = ({C}, {C})\n'
                      '[| [i == j] * (t[i] * t[1 - i] + i) | i, j : Range 2 |]\n')
    assert_decimal(least_alpha(report)['alpha']['decimal'][0], C * C + 1)
    assert_written(report)


SPELLINGS = ('3^n * 3^n', '3^(2 * n)', '9^n', '(3^n)^2')
NEIGHBOURS = (('+ i', C * C + 1), ('- i', C * C), ('+ 2 * i', C * C + 2), ('* (1 + i)', 2 * C * C))
# A power that is one node (3^(2n), 9^n, (3^n)^2: past 1,024 bits it is kept open) beside a short number: the value
# and its bound are then two open forms, and their quotient a hair below 1 has an arccos no enclosure reads.
KEPT_OPEN = 'the power is one open power beside a short number: the angle arccos(P / (P + 1)) is not read'


def spelled():
    for power in SPELLINGS:
        for rest, most in NEIGHBOURS:
            refused = power != SPELLINGS[0] and not rest.startswith('*')
            yield pytest.param(power, rest, most, id=f'{power} {rest}',
                               marks=[pytest.mark.xfail(strict=True, reason=KEPT_OPEN)] if refused else [])


@pytest.mark.parametrize('power, rest, most', list(spelled()))
def test_a_diagonal_of_a_long_power_in_any_spelling_is_written(power, rest, most):
    """diag(C², C² + 1) and its neighbours at n = 400, the power spelled four ways: the loader divides each value by
    their bound, and a value that is a number over a bound whose power is kept open (or the reverse) is still the
    number it is, so every angle's turn is decided and the circuit is written."""
    report = compiled(f'param n >= 1\n[| [i == j] * ({power} {rest}) | i, j : Qubits 1 |]\n', {'n': 400})
    assert_decimal(least_alpha(report)['alpha']['decimal'][0], most)
    assert_written(report)


def test_a_diagonal_of_a_power_times_itself_at_a_size_is_written():
    """diag(3^n·3^n, 3^n·3^n + 1) at n = 400."""
    report = compiled('param n >= 1\n[| [i == j] * (3^n * 3^n + i) | i, j : Qubits 1 |]\n', {'n': 400})
    assert_decimal(least_alpha(report)['alpha']['decimal'][0], C * C + 1)
    assert_written(report)
