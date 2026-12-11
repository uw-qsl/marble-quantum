"""The closed forms of expected.json, evaluated at a sweep size (tools/sweep_closed.py)."""
from fractions import Fraction

import native_override  # noqa: F401
import mpmath
import pytest

import sweep_closed as F


SIZES = {'n': 100, 'N': 2 ** 100, 'L': 10, 'm': 50, 'b': 100}
CONSTS = {'J': 1, 'h': 1, 'J1': 1, 'J2': '1/2', 'v': 1, 'w': '1/2', 'lam': 1, 'mu': '3/2', 'sigma': '1/5', 'r': '1/20'}


@pytest.mark.parametrize('text, value', [
    ('v + w', Fraction(3, 2)), ('2 (lam + mu)', Fraction(5)), ('6', Fraction(6)), ('16/3', Fraction(16, 3)),
    ('(N - 1) x'.replace(' x', ' 5'), Fraction(5 * (2 ** 100 - 1))), ('4^(n + 1)', Fraction(4) ** 101),
    ('2 sigma^2 N^2 + r', 2 * Fraction(1, 25) * Fraction(2 ** 200) + Fraction(1, 20)),
    ('m (m + 1) / 2', Fraction(1275)), ('L^2 max(|J1 + J2|/2, |J2 - J1|/2, |J1 - J2/2|, |J2|/2, 3|J2|/2)', Fraction(75)),
    ('3 (2^(n - 1) - 1)^2', 3 * (2 ** 99 - 1) ** 2),
])
def test_a_closed_form_is_exact_where_it_is_rational(text, value):
    assert F.closed_form(text, SIZES, CONSTS).value.rational() == value


def test_a_closed_form_with_a_root_is_a_ball_of_50_digits():
    got = F.closed_form('n sqrt(J^2 + h^2)', SIZES, CONSTS)
    with mpmath.workdps(50):
        assert abs(mpmath.mpf(got.value.display(50)) - 100 * mpmath.sqrt(2)) < mpmath.mpf(10) ** -45
    assert F.closed_form('sqrt(4)', {}, {}).value.rational() == Fraction(2)          # a perfect square stays rational
    assert F.closed_form('sqrt(1/4)', {}, {}).value.rational() == Fraction(1, 2)


@pytest.mark.parametrize('prose', ['sigma1', 'sigma1 of the block', 'same', '||h||_2', '2 (sum of rates)',
                                   '18 L / 5 for even L', 'windows at each n', '8 t (2 csc(pi/L)^2 - 1)'])
def test_prose_is_no_closed_form(prose):
    assert F.closed_form(prose, SIZES, CONSTS) is None


def test_a_sign_is_taken_before_the_operand_is_read():
    assert F.closed_form('1 - 2 + 3', {}, {}).value.rational() == Fraction(2)
    assert F.closed_form('10 - (2 + 3)', {}, {}).value.rational() == Fraction(5)


def test_alpha_matches_by_exact_value():
    five = F.closed_form('5', {}, {})
    assert five.order('5') == 0
    assert five.order('6') == 1
    root = F.closed_form('sqrt(2)', {}, {})
    assert root.order('2 * sqrt(1/2)') == 0
    assert root.order('sqrt(2) + 1/10') == 1


def test_a_large_power_stays_symbolic():
    got = F.closed_form('3 (2^(np - 1) - 1)^2', {'np': 2 ** 100}, {})
    assert got.value.rational() is None
    assert got.order(f'3 (2^({2 ** 100 - 1}) - 1)^2') == 0
    assert got.order('x') is None
    assert F.closed_form('2^100', {}, {}).value.rational() == 2 ** 100
    assert F.closed_form('2^(2^20)', {}, {}).value.rational() is None


@pytest.mark.parametrize('opening, closing, value', [('(', ')', 1), ('abs(', ')', 1), ('-', '', 1)])
def test_nested_closed_forms_use_an_explicit_stack(opening, closing, value):
    depth = 2000
    text = opening * depth + '1' + closing * depth
    assert F.closed_form(text, {}, {}).value.rational() == value
    assert F.closed_form(text, {}, {}).order('1') == 0


def test_operator_precedence_and_nested_extrema():
    got = F.closed_form('max(-2^2, 2^-3, ||-3|/2 - 2|, min(1, 3))', {}, {})
    assert got.value.rational() == Fraction(1)
