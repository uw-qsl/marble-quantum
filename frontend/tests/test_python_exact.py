"""Exact values outside a program (marble.python.exact): the marble.* functions and constants as Python numbers that
stay exact, decided by marble_math, with Python's errors where Python raises, and the refusal of every value that is not
exact, saying what to write."""
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError


def test_each_number_function_is_exact():
    assert marble.sqrt(2) ** 2 == 2
    assert marble.sqrt(-1) == marble.i                   # the principal root
    assert marble.sqrt(Fraction(9, 4)) == Fraction(3, 2)
    assert marble.exp(0) == 1 and marble.log(1) == 0
    assert marble.exp(marble.log(2)) == 2
    assert marble.conjugate(1 + 2 * marble.i) == 1 - 2 * marble.i
    assert marble.root_of_unity(1, 4) == marble.i          # e^(2 pi i / 4)
    assert marble.root_of_unity(1, 8) ** 8 == 1
    assert marble.root_of_unity(3, 8) == marble.root_of_unity(1, 8) ** 3


def test_arithmetic_stays_exact_with_ints_fractions_and_decimals():
    z = Fraction(1, 10) + 2 * marble.i
    assert z * 10 == 1 + 20 * marble.i
    assert marble.sqrt(2) / 3 * 3 == marble.sqrt(2)
    assert Decimal('0.1') + marble.sqrt(2) - marble.sqrt(2) == Fraction(1, 10)
    assert np.int64(3) * marble.sqrt(2) == 3 * marble.sqrt(2)
    assert -marble.pi + marble.pi == 0 and +marble.pi == marble.pi
    assert abs(3 + 4 * marble.i) == 5                     # the modulus, sqrt(z * conjugate(z))


def test_order_is_decided_exactly_for_real_values():
    assert marble.pi > 3 and marble.pi < Fraction(22, 7)
    assert marble.sqrt(2) < Fraction(3, 2) <= Fraction(3, 2) * marble.exp(0)
    assert not (marble.sqrt(2) >= Fraction(3, 2))
    with pytest.raises(TypeError, match='only real numbers are ordered'):
        marble.i < 1


def test_float_and_bool_display_and_test_the_value():
    assert float(marble.pi) == 3.141592653589793
    assert float(marble.sqrt(2) / 3) == pytest.approx(0.4714045207910317)
    assert bool(marble.sqrt(2) - marble.sqrt(2)) is False and bool(marble.i) is True
    with pytest.raises(TypeError, match='not real'):
        float(marble.i)


def test_python_errors_where_python_raises():
    with pytest.raises(ZeroDivisionError):
        marble.sqrt(2) / 0
    with pytest.raises(ZeroDivisionError):
        1 / (marble.pi - marble.pi)
    with pytest.raises(ValueError, match='log'):
        marble.log(0)
    with pytest.raises(ZeroDivisionError):
        marble.root_of_unity(1, 0)
    zero = marble.sqrt(0)
    with pytest.raises(ZeroDivisionError):
        zero ** -1
    with pytest.raises(ZeroDivisionError):
        zero ** Fraction(-1, 2)
    with pytest.raises(ZeroDivisionError):
        zero ** marble.i
    assert zero ** 0 == 1 and zero ** Fraction(1, 2) == 0


@pytest.mark.parametrize('value, message', [
    (0.1, '`0.1` is a float, which is not exact (0.1 is 0.10000000000000000555111...): write `fractions.Fraction("0.1")`'),
    (np.float64(0.5), 'is a float, and a program reads exact numbers, not floats: write `fractions.Fraction("0.5")`'),
    (float('nan'), 'is a float with no exact value: write an exact number, as `fractions.Fraction("0.1")`'),
    (2j, '`2j` is a Python complex, a pair of floats: write the imaginary unit as `marble.i`, as in `2 * marble.i`'),
    (1.5 + 1j, 'as in `fractions.Fraction("1.5") + marble.i`'),
    ('1/3', '`\'1/3\'` is a string, not a number (`"1" + "2"` is `"12"`): write `fractions.Fraction(\'1/3\')`'),
    ('x', 'write `fractions.Fraction("0.1")`'),
    (True, '`True` is a bool, not an integer: write 1'),
    (Decimal('NaN'), 'is a Decimal with no exact value (NaN or infinite): write an exact number'),
    (Decimal('-Infinity'), 'is a Decimal with no exact value'),
])
def test_an_inexact_operand_is_refused_saying_what_to_write(value, message):
    with pytest.raises(MarbleError) as caught:
        marble.sqrt(2) + value
    assert message in caught.value.message
    with pytest.raises(MarbleError):
        marble.sqrt(value)


def test_an_unknown_operand_is_python_s_type_error():
    with pytest.raises(TypeError):
        marble.sqrt(2) + object()
    with pytest.raises(MarbleError, match='takes an exact number'):
        marble.exp([1])


def test_repr_is_the_python_spelling():
    assert repr(marble.sqrt(2) / 3) == 'marble.sqrt(2) / 3'
    assert repr(Fraction(1, 10) + 2 * marble.i) == 'Fraction(1, 10) + 2 * marble.i'
    assert repr(marble.root_of_unity(1, 8)) == 'marble.root_of_unity(1, 8)'
    assert repr(-marble.pi ** 2) == '-marble.pi ** 2'


def test_an_exact_value_is_not_hashable_since_two_spellings_are_equal():
    assert marble.sqrt(8) == 2 * marble.sqrt(2)
    with pytest.raises(TypeError):
        hash(marble.sqrt(2))


def test_the_matrix_names_refuse_outside_a_program():
    for call in (lambda: marble.Matrix([[1]]), lambda: marble.kron(None, None), lambda: marble.require(True),
                 lambda: marble.transpose(None), lambda: marble.conjugate_transpose(None),
                 lambda: marble.block_diag(None)):
        with pytest.raises(MarbleError, match='is read inside a @marble.program and never called'):
            call()

    class Pauli(marble.Library):
        def __init__(self, R):
            self.R = R
    with pytest.raises(MarbleError, match=r'`Pauli\(\.\.\.\)` is read inside a @marble.program'):
        Pauli(range(4))


def test_a_built_value_keeps_no_native_object_after_its_decisions():
    """A value Python builds holds only its MARBLE expression: each decision makes marble_math's expression for itself,
    so nothing such a value holds can outlive the extension at exit (nanobind reports an instance still alive then)."""
    import subprocess
    import sys
    from marble_quantum._native import math
    from marble_quantum.python.exact import Exact
    v = marble.sqrt(2) / 3
    assert v > 0 and v != 1 and float(v) > 0.47 and v.value.rational() is None
    assert not any(isinstance(getattr(v, slot, None), math.ExactExpression) for slot in Exact.__slots__)
    script = ('import marble_quantum as marble\n'
              'kept = [marble.sqrt(2) / 3, marble.pi, float(marble.pi), marble.sqrt(2) ** 2 == 2]\n'
              'print(all(kept[3:]))\n')
    done = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and done.stdout.strip() == 'True', done.stderr
    assert 'nanobind: leaked' not in done.stderr
