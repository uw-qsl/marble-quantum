"""A value's decimal whose exponent of ten has more bits than number_bits is refused at once, naming number_bits and
the bits it needs (math/lib/ExactDecide.cpp, rounded_decimal: a value placed by its logarithm's form).

- The remedy is the bits of the decimal's exponent of ten: α of (1/2)^(2^b)·I at b = 2^25 has 2^(2^25)·log₁₀ 2 there,
  in [2^(2^25 − 2), 2^(2^25 − 1)), so 2^25 − 1 = 33554431 bits. A warning asking for 33554430 would be one
  bit too few: at that setting the decimal is refused again.
- Open: a SUM of such values is not placed by its terms. Each term is refused at once, at a work that does not grow
  with number_bits; the sum refines its precision until it is refused, at a work that grows with number_bits (959
  steps at number_bits = 2^16, 13,559 at 2^20; at the default 2^24 and b = 2^60 it ran past 90 s, uncharged by the
  meter). The expected failure below holds the ratio of the sum's work to its terms' at a small number_bits, where it
  runs in a second."""
import json

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir


def compiled(entry, b, budget=None):
    source = f'param b >= 1\n[| {entry} * [i == j] | i, j : Qubits 1 |]'
    core = core_mlir.program(marble.check_source(source))
    text, files, diagnostics, failed = compiler.compile(core, {'b': [str(b)]}, {}, False, False, False,
                                                        budget=budget)
    return json.loads(text), diagnostics


@pytest.mark.parametrize('entry, bits', [('(1/2)^(2^b)', 33554431), ('exp(-1)^(2^b)', 33554431),
                                         ('sqrt(3)^(2^b)', 33554430)])
def test_a_decimal_past_the_bits_budget_asks_for_the_bits_of_its_place(entry, bits):
    report, diagnostics = compiled(entry, 2**25)
    assert report['frontier'][0]['alpha']['decimal'][0] == 'unknown'
    display = [line for line in diagnostics.splitlines() if 'decimal display' in line]
    assert display and f'Raise number_bits to at least {bits} with --budget number_bits={bits}.' in display[0], diagnostics


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason='a sum of values past number_bits is not placed by its terms: it refines up to the budget')
@pytest.mark.parametrize('bits', [2**16, 2**18])
def test_a_sum_past_the_bits_budget_is_refused_at_the_work_of_its_terms(bits):
    budget = math.Budget(number_bits=bits)
    b = 2 * bits  # each value's decimal place, about 2^b·log₁₀ 2, has about b bits: past the budget
    steps = {entry: compiled(entry, b, budget)[0]['work']['steps']
             for entry in ('(1/2)^(2^b)', '(1/3)^(2^b)', '((1/2)^(2^b) + (1/3)^(2^b))')}
    terms = steps['(1/2)^(2^b)'] + steps['(1/3)^(2^b)']
    assert steps['((1/2)^(2^b) + (1/3)^(2^b))'] <= 4 * terms, steps
