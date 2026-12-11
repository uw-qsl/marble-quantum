"""A diagonal of (i + 1)^k compiles whatever k is, to the greatest int64 (tests/int64_limits/power-int64-max.mb,
k = 2^63 - 1), its alpha (2^n)^k in a form that writes no long number, in work that does not grow with k once 2^k is
past the bits a number may have.

The power is built by squaring, each square a product of a part with itself, so alpha at a size is a number
multiplied by itself again and again. Written out, it has k bits: its digits doubled with every bit of k, the steps
with them, and at k = 2^63 - 1 the compile did not end. A number written twice in a product is its power as
ExactExprs::pow_open makes it, an open power takes its base's factors from the product's other numbers
(math/lib/ExactPowers.cpp, open_number_powers), and two products of powers are compared by their exponents
(math/lib/ExactPowerProducts.cpp).

Below the bits a number may have (number_bits, 2^24), the steps still grow with k: the polynomial layer writes a
constant's literal power out while it fits (the fault power-written-out; test_the_steps_do_not_grow_below_the_bits_a_
number_may_have is its expected failure).

The expected alphas are computed here, by Python's integers where the value is short and by its decimal logarithm
where it is not; nothing of the compiler's arithmetic is read to make them."""
from __future__ import annotations

import json
import re
from decimal import Decimal, getcontext
from pathlib import Path

import pytest

import growth_targets
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

ROOT = Path(__file__).resolve().parent.parent
GREATEST = ROOT / 'tests' / 'int64_limits' / 'power-int64-max.mb'
GREATEST_EXPONENT = 2 ** 63 - 1
FLAT = 0.25       # the growth tests' bound for polylog in a value (tests/test_growth_orders.py)
TOLERANCE = 2e-9  # a report's decimal carries ten significant digits
# The longest run of digits an alpha may write: a number of twice the bits a power is written out to (1,024,
# ExactExprs::open_power_bits) has 617 digits; an exponent has far fewer, and the written-out 2^k had k / 3.3.
LONGEST_DIGITS = len(str(2 ** 2048))


def source(k: int) -> str:
    return f'param n >= 1\n[| [i == j] * (i + 1)^{k} | i, j : Qubits n |]\n'


def compiled(text: str, n: int) -> dict:
    report, _, diagnostics, failed = compiler.compile(core_mlir.program(marble.check_source(text)), {'n': [str(n)]}, {},
                                                      False, False, False)
    assert not failed, diagnostics
    return json.loads(report)


def power_of_two(bits: int) -> tuple[float, int]:
    """2^bits as (mantissa in [1, 10), exponent of ten), by its decimal logarithm to sixty digits."""
    getcontext().prec = 60
    log = bits * Decimal(2).log10()
    exponent = int(log)
    return float(Decimal(10) ** (log - exponent)), exponent


def assert_alpha_is_two_to(report: dict, bits: int):
    assert report['frontier'], 'no result'
    want = power_of_two(bits)
    for member in report['frontier']:
        got = growth_targets.scientific(member['alpha']['decimal'][0])
        assert got is not None and got[1] == want[1] and abs(got[0] - want[0]) <= TOLERANCE, (
            member['realization'], member['alpha']['decimal'][0], want)


def longest_digits(report: dict) -> int:
    return max(max((len(run) for run in re.findall(r'\d+', member['alpha']['at'][0])), default=0)
               for member in report['frontier'])


@pytest.mark.parametrize('n', [1, 2, 3, 5])
def test_the_greatest_int64_exponent_compiles_to_its_alpha_and_writes_no_long_number(n):
    assert str(GREATEST_EXPONENT) in GREATEST.read_text()
    report = compiled(GREATEST.read_text(), n)
    assert_alpha_is_two_to(report, n * GREATEST_EXPONENT)  # the greatest entry is (2^n)^k
    assert longest_digits(report) <= LONGEST_DIGITS


@pytest.mark.parametrize('bits_of_k', [10, 11, 12, 16, 20, 24, 32, 40, 48, 62])
@pytest.mark.parametrize('offset', [-1, 0, 1])  # 2^b: squares alone; 2^b - 1: every square multiplied in
def test_alpha_is_the_power_where_it_was_written_out_and_where_it_is_kept_open(bits_of_k, offset):
    k = 2 ** bits_of_k + offset
    for n in (1, 2):
        report = compiled(source(k), n)
        assert_alpha_is_two_to(report, n * k)
        assert longest_digits(report) <= LONGEST_DIGITS


@pytest.mark.parametrize('k', [1, 2, 3, 7, 15, 100, 255, 1000])
def test_a_short_alpha_is_still_its_number(k):
    for member in compiled(source(k), 1)['frontier']:
        assert member['alpha']['at'][0] == str(2 ** k), member['realization']


def ladder(bits_of_ks, n: int = 1, counter: str = 'steps') -> list[tuple[int, int]]:
    return [(2 ** bits - 1, compiled(source(2 ** bits - 1), n)['work'][counter]) for bits in bits_of_ks]


@pytest.mark.parametrize('n', [1, 2, 3])
def test_the_steps_do_not_grow_with_an_exponent_past_the_bits_a_number_may_have(n):
    """Steps against k = 2^b - 1 for b from 26 to 63, every one past number_bits (2^24): the slope of log(steps) on
    log(k) over the ladder's upper half is within the bound for polylog (the growth tests' reading)."""
    steps = ladder((26, 30, 34, 38, 42, 46, 50, 54, 58, 63), n)
    order = growth_targets.order(steps)
    assert order <= FLAT, f'steps {steps}: order {order}'


@pytest.mark.parametrize('counter', ['steps', 'held'])
def test_the_steps_do_not_grow_below_the_bits_a_number_may_have(counter):
    counts = ladder((12, 14, 16, 18, 20, 22, 23), counter=counter)
    order = growth_targets.order(counts)
    assert order <= FLAT, f'{counter} {counts}: order {order}'
