"""The saved display, terminal display and strict API each preserve what determines every cell."""
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum.cli import main
from helpers import PROGRAMS, assert_displayed_matrix


EXAMPLES = {
    'all-rational': [['1/3', '0'], ['0', '2/3']],
    'sqrt-two': [['1.41421']],
    'exp-small': [['5.07596e-435', '1']],
    'zero-power-cancellation': [['1']],
    'complex-phase': [['0.707107 + 0.707107*im']],
}


@pytest.mark.parametrize('example', EXAMPLES)
def test_exact_display_examples(example, capsys, tmp_path):
    assert_displayed_matrix(PROGRAMS / 'exactness' / f'eval-{example}.mb', EXAMPLES[example], capsys, tmp_path)


@pytest.mark.parametrize('body, expected', [
    ('sqrt(2)^2', '2'), ('sqrt(3) - sqrt(3)', '0'), ('1 / exp(-1000)', '1.97007e+434'),
    ('1 / 0', '0'), ('log(0)', '0'), ('0^0', '1'), ('0^sqrt(2)', '0'), ('phase(1, 0)', '1'),
    ('1 + 1e-400 * im', f'1 + 1/{10**400}*im'),
    ('1 - exp(-1000) * im', '1 - 5.07596e-435*im'),
    ('if i == j then 7 else parity(1 << 100000000)', '7'),
    ('[i < j] * parity(1 << 100000000)', '0'),
])
def test_each_choice_and_component_is_exact(body, expected, tmp_path, capsys):
    path = tmp_path / 'value.mb'
    path.write_text(f'[| {body} | i, j : Range 1 |]\n')
    assert_displayed_matrix(path, [[expected]], capsys, tmp_path)


def test_only_the_selected_table_entry_is_evaluated(tmp_path, capsys):
    path = tmp_path / 'table.mb'
    path.write_text('table t : Range 2 -> Index = (3, parity(1 << 100000000))\n[| t[0] | i, j : Unit |]\n')
    assert_displayed_matrix(path, [['3']], capsys, tmp_path)


@pytest.mark.parametrize('digits', [1, 6, 12, 50])
@pytest.mark.parametrize('body', ['sqrt(2)', 'phase(1, 8)'])
def test_each_rounded_part_is_within_half_a_decimal_unit(body, digits, capsys, tmp_path):
    # The real part is sqrt(2) or sqrt(1/2), and both parts of the phase coincide.
    path = tmp_path / 'radical.mb'
    path.write_text(f'[| {body} | i, j : Unit |]\n')
    target = tmp_path / 'parts.npy'
    assert main(['eval', str(path), '--digits', str(digits), '--npy', str(target)]) == 0
    capsys.readouterr()
    text = np.load(target, allow_pickle=False).item()
    parts = text.removesuffix('*im').split(' + ')
    square = 2 if body == 'sqrt(2)' else Fraction(1, 2)
    assert len(parts) == (1 if square == 2 else 2)
    for part in parts:
        decimal = Decimal(part)
        unit = Fraction(10) ** (decimal.adjusted() - digits + 1)
        low, high = Fraction(decimal) - unit / 2, Fraction(decimal) + unit / 2
        assert low**2 < square < high**2
        assert (Fraction(decimal) / unit).denominator == 1


@pytest.mark.parametrize('exponent', [-1000, -1, 1, 1000])
def test_strict_and_reference_matrix_types_have_distinct_contracts(exponent):
    checked = marble.check_source(f'[| exp({exponent}) | i, j : Unit |]\n')
    entry = marble.evaluate(checked, {}).matrix.item()
    from marble_quantum._native import math
    assert isinstance(entry, math.ExactExpression)
    with pytest.raises(TypeError):
        float(entry)
    with pytest.raises(TypeError):
        complex(entry)
    # Decimal.exp is correctly rounded. One unit in its last place encloses the exact value.
    with localcontext() as context:
        context.prec = 80
        reference = Decimal(exponent).exp()
        error = Fraction(10) ** (reference.adjusted() - context.prec + 1)
    shown = Fraction(entry.as_certified_decimal(6))
    half = Fraction(10) ** (reference.adjusted() - 5) / 2
    assert abs(shown - Fraction(reference)) + error < half


@pytest.mark.parametrize('body, reference, marked', [('1/3', 1/3, False), ('sqrt(2)', 2**0.5, True),
                                                      ('exp(-1000)', 0, True)])
def test_explicit_double_oracle_preserves_its_own_representation(body, reference, marked):
    checked = marble.check_source(f'[| {body} | i, j : Unit |]\n')
    result = marble.evaluate_with_doubles(checked, {})
    assert result.matrix.dtype == np.complex128
    assert result.matrix.item() == pytest.approx(reference)
    assert result.inexact.item() is marked


def test_strict_cli_rejects_a_witnessed_convention(tmp_path, capsys):
    path = tmp_path / 'division.mb'
    path.write_text('[| 1 / 0 | i, j : Unit |]\n')
    assert main(['eval', str(path), '--strict']) == 1
    assert 's / 0 = 0' in capsys.readouterr().err


@pytest.mark.parametrize('digits', [1, 6, 12, 50])
@pytest.mark.parametrize('sign', [-1, 1])
def test_halfway_rounds_to_an_even_significand_including_a_carry(digits, sign):
    from marble_quantum._native import math
    arena = math.ExactExpressions()
    for below in [10**(digits - 1), 10**digits - 2, 10**digits - 1]:
        halfway = Fraction(sign * (2 * below + 1), 2)
        value = arena.number(halfway)
        assert value.rational() == halfway
        for offset in [-Fraction(1, 1000), Fraction(0), Fraction(1, 1000)]:
            exact = halfway + offset
            rounded = Fraction(arena.number(exact).as_certified_decimal(digits))
            assert rounded == round(exact)

@pytest.mark.parametrize('sign', [1, -1])
@pytest.mark.parametrize('operation', ['sqrt', 'log', 'half-power'])
def test_the_principal_branch_retains_both_sides_of_the_cut(sign, operation, capsys, tmp_path):
    value = f'(-1 + {sign} * 1e-400 * im)'
    body = f'{value} ^ 0.5' if operation == 'half-power' else f'{operation}({value})'
    # log|z| = log(1+10^-800)/2; for sqrt(z), 2*Re(sqrt(z))*Im(sqrt(z)) = Im(z).
    real, imaginary = ('5.00000e-801', '3.14159') if operation == 'log' else ('5.00000e-401', '1.00000')
    path = tmp_path / 'cut.mb'
    path.write_text(f'[| {body} | i, j : Unit |]\n')
    expected = f'{real} {"+" if sign > 0 else "-"} {imaginary}*im'
    assert_displayed_matrix(path, [[expected]], capsys, tmp_path)


def test_a_complex_exponent_uses_the_principal_logarithm(capsys, tmp_path):
    # im^(1+im) = exp(-pi/2) * im.
    path = tmp_path / 'power.mb'
    path.write_text('[| im ^ (1 + im) | i, j : Unit |]\n')
    assert_displayed_matrix(path, [['0.207880*im']], capsys, tmp_path)

def test_exact_expressions_keep_the_arena_alive_and_check_binary_operands():
    from marble_quantum._native import math
    third = math.ExactExpressions().number(Fraction(1, 3))
    assert third.rational() == Fraction(1, 3)
    assert (third + third).rational() == Fraction(2, 3)
    assert third.is_zero() == math.Tri.false_
    with pytest.raises(TypeError):
        bool(third.is_zero())
    with pytest.raises(ValueError, match='arena'):
        third + math.ExactExpressions().number(1)


def test_decimal_budget_failure_leaves_the_exact_expression_and_other_cells_usable():
    from marble_quantum._native import math
    arena = math.ExactExpressions(math.Budget(compilation_steps=100))
    radical = arena.number(2).sqrt()
    failure = radical.as_certified_decimal(1000000)
    assert isinstance(failure, math.Error) and failure.resource == 'compilation_steps'
    assert radical.display(1000000) == 'sqrt(2)'
    assert arena.number(1).display(6) == '1'
    assert math.ExactExpressions().number(2).sqrt().as_certified_decimal(6) == '1.41421'


def test_decisions_about_complex_values_use_the_required_part():
    from marble_quantum._native import math
    arena = math.ExactExpressions()
    value = arena.number(2).sqrt() + arena.imag()
    assert value.floor_of_real() == 1
    assert value.as_integer() is None
    assert value.real_less(arena.number(2)) == math.Tri.true_
    assert arena.number(2).as_integer() == 2


def test_a_shared_branch_is_evaluated_at_each_point_that_reads_it():
    program = marble.check_source('def f(i) = 1 / i\n'
                                  '[| (if i == j then f(i) else 0) + (if j == 1 then f(i) else 0) '
                                  '| i, j : Range 2 |]\n')
    result = marble.evaluate(program, {})
    assert [[v.rational() for v in row] for row in result.matrix] == [[0, 0], [0, 2]]
    assert sum(count for (_, kind), count in result.hits.items() if kind == 'zero-denominator') == 2


def test_every_cell_is_printed_at_the_dimension_limit(tmp_path, capsys):
    path = tmp_path / 'identity.mb'
    path.write_text('[| [i == j] | i, j : Range 256 |]\n')
    assert main(['eval', str(path)]) == 0
    assert capsys.readouterr().out.splitlines()[2:] == [
        '  '.join(str(int(i == j)) for j in range(256)) for i in range(256)]


def test_exact_evaluation_does_not_enter_the_double_oracle(monkeypatch, capsys, tmp_path):
    from marble_quantum.semantics import denotation, partly_exact
    def forbidden(*args, **kwargs):
        pytest.fail('strict evaluation entered the independent double oracle')
    monkeypatch.setattr(denotation.Evaluator, 'evaluate_node', forbidden)
    monkeypatch.setattr(partly_exact, 'doubles_at', forbidden)
    monkeypatch.setattr(marble, 'evaluate_with_doubles', forbidden)
    import sys

    def numeric_input(value):
        if isinstance(value, (float, complex, np.inexact)):
            return True
        if isinstance(value, np.ndarray):
            return value.dtype.kind in 'fc' or value.dtype == object and any(numeric_input(v) for v in value.flat)
        if isinstance(value, dict):
            return any(numeric_input(item) for pair in value.items() for item in pair)
        return isinstance(value, (list, tuple)) and any(numeric_input(v) for v in value)

    # This boundary audit cannot see a temporary created and consumed within one Python expression.
    def audit(frame, event, value):
        module = frame.f_globals.get('__name__', '')
        if event == 'return' and (module.startswith('marble_quantum.semantics.') or frame.f_code.co_name == 'cmd_eval'):
            assert not any(numeric_input(v) for v in [value, *frame.f_locals.values()]), frame.f_code.co_name
        if event == 'c_call' and module.startswith('marble_quantum.semantics.'):
            assert getattr(value, '__module__', '') != 'cmath'

    previous = sys.getprofile()
    sys.setprofile(audit)
    try:
        for example, cells in EXAMPLES.items():
            assert_displayed_matrix(PROGRAMS / 'exactness' / f'eval-{example}.mb', cells, capsys, tmp_path)
    finally:
        sys.setprofile(previous)


@pytest.mark.parametrize('large', [2**63 + 1, 2**64 - 1, 2**64 + 1])
def test_selecting_an_integer_never_promotes_it_to_a_double(large):
    program = marble.check_source(f'[| (if i == 0 then {large} else -1) mod 3 | i, j : Range 2 |]')
    result = marble.evaluate(program, {}).matrix
    assert [[x.rational() for x in row] for row in result] == [[large % 3] * 2, [2] * 2]


def test_the_oracle_has_no_dependency_on_exact_evaluation():
    import subprocess
    import sys
    probe = """import sys
from marble_quantum import check_source, evaluate_with_doubles
p = check_source('[| sqrt(2) | i, j : Unit |]')
assert evaluate_with_doubles(p, {}).matrix.dtype.kind == 'c'
assert 'marble_quantum.semantics.exact_evaluation' not in sys.modules"""
    subprocess.run(['perl', '-e', 'alarm 30; exec @ARGV', '--', sys.executable, '-c', probe], check=True)


def test_precision_larger_than_a_native_int_still_displays_an_exact_value(tmp_path, capsys):
    path = tmp_path / 'radical.mb'
    path.write_text('[| sqrt(2) | i, j : Unit |]')
    assert_displayed_matrix(path, [['sqrt(2)']], capsys, tmp_path, digits=2**64)


@pytest.mark.parametrize('value', ['1/7', Fraction(1, 7), (Fraction(1, 7), Fraction(0))])
def test_exact_constant_preserves_its_rational_value(value):
    p = marble.check_source('const c\n[| c | i, j : Unit |]')
    assert marble.evaluate(p, {}, {'c': value}).matrix.item().rational() == Fraction(1, 7)


def test_an_uncertified_shared_expression_defines_each_name():
    from marble_quantum._native import math
    arena = math.ExactExpressions()
    shared = arena.number(2).sqrt()
    expression = shared.exp() + shared.log()
    exact = 'exp(#1) + log(#1) (#1 = sqrt(2))'
    assert expression.shared_text() == exact
    assert expression.display(2**64) == exact


@pytest.mark.parametrize('weight,expected', [('2', 4), ('im', -1)])
def test_a_sparse_matrix_product_spends_its_work_on_the_entries_that_meet(weight, expected, monkeypatch):
    from marble_quantum._native import math
    arena = math.ExactExpressions
    monkeypatch.setattr(math, 'ExactExpressions', lambda: arena(math.Budget(compilation_steps=10000)))
    program = marble.check_source(f'def A = [| [j == (i + 1) mod 32] * {weight} | i, j : Range 32 |]\nA @ A')
    matrix = marble.evaluate(program, {}).matrix
    assert [[x.display(6) for x in row] for row in matrix] == [
        [str(expected if j == (i + 2) % 32 else 0) for j in range(32)] for i in range(32)]


def test_saved_unicode_storage_is_charged_at_its_allocated_width(tmp_path, capsys, monkeypatch):
    from marble_quantum import limits
    path = tmp_path / 'different-widths.mb'
    path.write_text('[| if j == 0 then 1 else 1000 | i, j : Range 2 |]')
    target = tmp_path / 'cells.npy'
    # Four cells, each padded to four Unicode code points, packed into native words.
    array = np.array([['1', '1000']] * 2)
    words = (array.nbytes + np.dtype(np.uintp).itemsize - 1) // np.dtype(np.uintp).itemsize
    monkeypatch.setattr(limits, 'MAX_NUMPY_DISPLAY_WORDS', words - 1)
    assert main(['eval', str(path), '--npy', str(target)]) == 1
    assert f'NumPy display storage: used {words}, allowed {words - 1}' in capsys.readouterr().err
    assert not target.exists()
    monkeypatch.setattr(limits, 'MAX_NUMPY_DISPLAY_WORDS', words)
    assert main(['eval', str(path), '--npy', str(target)]) == 0
    np.testing.assert_array_equal(np.load(target, allow_pickle=False), array)


@pytest.mark.parametrize('base', [2, 3, 7])
@pytest.mark.parametrize('distance', [-3, 1, 4])
def test_open_powers_with_a_small_rational_quotient_print_the_reduced_value(base, distance):
    exponent = 1000000000
    program = marble.check_source(f'[| {base}^{exponent + distance} / {base}^{exponent} | i, j : Unit |]')
    cell = marble.evaluate(program, {}).matrix.item()
    assert cell.display(6) == str(Fraction(base) ** distance)


def test_a_large_rational_power_is_displayed_without_expanding_its_integer():
    p = marble.check_source('[| 3^1000000000 | i, j : Unit |]')
    cell = marble.evaluate(p, {}).matrix.item()
    assert cell.display(6) == '3^1000000000'


def test_a_masked_integer_product_remains_exact_before_its_remainder():
    large = 2**62 + 1
    p = marble.check_source(f'[| if i == j then (2 * {large}) mod 5 else 0 | i, j : Range 2 |]')
    matrix = marble.evaluate(p, {}).matrix
    assert [[v.rational() for v in row] for row in matrix] == [[2 * large % 5, 0], [0, 2 * large % 5]]


@pytest.mark.parametrize('exponent,expected', [('0', '1'), ('1', None), ('2', None), ('0.5', None)])
def test_a_nonnegative_power_needs_no_zero_decision_about_its_base(exponent, expected):
    # This formal difference vanishes by distributivity. The native zero predicate leaves it open.
    p = marble.check_source('def a = exp(1)\ndef b = pi\ndef z = (a+b)*(a-b) - (a*a-b*b)\n'
                            f'[| z^{exponent} | i, j : Unit |]')
    result = marble.evaluate(p, {})
    cell = result.matrix.item()
    if expected:
        assert cell.rational() == int(expected)
    else:
        # A nonnegative power of z can retain its exact form when the digits cannot be certified.
        difference = '(#1 + pi) * (#1 - pi) + pi * pi - exp(2)'
        form = {'1': difference, '2': f'({difference})^2', '0.5': f'sqrt({difference})'}[exponent]
        assert cell.display(6) in ('0', form + ' (#1 = exp(1))')
    assert not result.hits


def test_a_negative_power_that_needs_an_undecided_zero_convention_reports_its_site(tmp_path, capsys):
    # (√2^√2)^√2 - 2 is 0 (the principal powers of a positive base: Log(√2^√2) = √2 log √2), and nothing decides it:
    # no ball separates it from 0; its powers have irrational exponents, so the expansion reads each as an indeterminate
    # of its own (only rational exponents of one base merge, and (b^t)^k folds only for an integer k); it is not
    # algebraic, so the algebraic numbers do not read it. (A ring identity in exponentials, (e + π)(e - π) - (e² - π²),
    # is decided by its expansion since REVIEW-F.)
    path = tmp_path / 'undecided.mb'
    path.write_text('def r = sqrt(2)\ndef z = (r ^ r) ^ r - 2\n[| z^(-1) | i, j : Unit |]')
    assert main(['eval', str(path)]) == 1
    error = capsys.readouterr().err
    assert 'error[undecided]' in error and 'simplify' in error and 'smaller size' not in error and path.name in error

