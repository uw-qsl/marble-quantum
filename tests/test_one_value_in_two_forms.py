"""One value reached in two forms, neither a rational number's: the compiler tells them equal where a fraction of
polynomials in their atoms does (marble_math's ExactFormal.cpp: (x² − 1)/(x − 1) is x + 1 for x = e^(1/4), a quotient
cross-multiplied where its divisor is decided not 0), and by its form where it is a power of a real exponential
(e^(log 2) is 2: exp(a)^b is exp(a·b)); where no question decides them equal (2^(log 3) is 3^(log 2)) the decimal on
that rounding boundary is unknown at once (ExactExprs::rounded_decimal): no precision settles an equality.
Each compile costs a small part of the compilation's allowance, where both spent all of it (9 to 18 million steps)."""
import json

import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import marble_quantum as marble
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir

ALLOWANCE = math.Budget().compilation_steps


def compiled(scale, targets):
    prog = marble.check_source(f'param n >= 1\nparam m >= 1\n[| [i == j] * ({scale}) | i, j : Range 2 |]\n')
    text, _, diagnostics, failed = compiler.compile(core_mlir.program(prog), {p: [str(v)] for p, v in targets.items()},
                                                    {}, False, False, False)
    report = json.loads(text)
    assert not failed and not report['refusals'], diagnostics
    return report


@pytest.mark.parametrize('x', ['exp(0.25)', 'pi', 'log(3)', 'sqrt(2)'])
def test_a_fraction_of_polynomials_in_an_atom_is_its_value(x):
    """1 + (1 + x) − (x² − 1)/(x − 1) is 1."""
    report = compiled(f'1 + (1 + {x}) - ({x} ^ 2 - 1) / ({x} - 1)', {'n': 1, 'm': 1})
    head = report['frontier'][0]
    assert head['alpha']['at'] == ['1'] and head['lo']['at'] == ['1'] and head['hi']['at'] == ['1']
    assert 'certificate' not in [w['code'] for w in report['warnings']]
    assert 100 * report['work']['steps'] < ALLOWANCE


@pytest.mark.parametrize('m', [2, 5, 13, 34])
@pytest.mark.parametrize('bracket', ['[k <= k]', '[(k + 3) != 1]'])
def test_a_sums_points_and_its_closed_form_are_one_alpha(bracket, m):
    """A bracket that holds at every point keeps the sum's points beside the geometric closed form exploration finds:
    two members of one alpha, (e^(m/4) − 1)/(e^(1/4) − 1), told equal."""
    report = compiled(f'sum k : Range m. ({bracket} * exp(0.25 * k))', {'n': 1, 'm': m})
    assert 'certificate' not in [w['code'] for w in report['warnings']]
    assert 100 * report['work']['steps'] < ALLOWANCE
    want = sum(2.718281828459045 ** (k / 4) for k in range(m))
    assert report['frontier']
    for member in report['frontier']:
        assert float(member['alpha']['decimal'][0]) == pytest.approx(want, rel=1e-9)


UNDECIDED = '(2 ^ log(3) - 3 ^ log(2))'  # 0, by no form read here


@pytest.mark.parametrize('scale, nearest', [(f'1 + {UNDECIDED}', '1.000000000'), (f'2 + {UNDECIDED}', '2.000000000'),
                                            (f'1 - {UNDECIDED}', '1.000000000')])
def test_a_value_on_a_boundary_no_question_decides_compiles_at_once(scale, nearest):
    """2^(log 3) is 3^(log 2) by no form read here. Rounded to the nearest the decimal is the boundary's; rounded
    down and up (lo and hi) it is unknown: which side of the boundary the value is on, no digits say."""
    report = compiled(scale, {'n': 1, 'm': 1})
    head = report['frontier'][0]
    assert head['alpha']['decimal'] == [nearest]
    assert head['lo']['decimal'][0] in ('unknown', nearest) and head['hi']['decimal'][0] in ('unknown', nearest)
    assert 100 * report['work']['steps'] < ALLOWANCE


@pytest.mark.parametrize('scale, lo, alpha, hi', [
    ('exp(1) ^ log(2) - 1', '1.000000000', '1.000000000', '1.000000000'),
    ('exp(1) ^ log(2)', '2.000000000', '2.000000000', '2.000000000'),
    ('3 - exp(1) ^ log(2)', '1.000000000', '1.000000000', '1.000000000'),
    ('exp(1) ^ log(2) - 1 + 1e-1000', '1.000000000', '1.000000000', '1.000000001'),
    ('exp(1) ^ log(2) - 1 - 1e-1000', '0.9999999999', '1.000000000', '1.000000000'),
])
def test_a_power_of_a_real_exponential_is_the_exponential_of_the_product(scale, lo, alpha, hi):
    """e^(log 2) is 2 as it is built, so its decimals are certified on every side, and a value 10^-1000 off a rounding
    boundary has its directed decimals (they were unknown: the power was no form any decision read)."""
    report = compiled(scale, {'n': 1, 'm': 1})
    head = report['frontier'][0]
    assert (head['lo']['decimal'], head['alpha']['decimal'], head['hi']['decimal']) == ([lo], [alpha], [hi])
    assert 100 * report['work']['steps'] < ALLOWANCE
