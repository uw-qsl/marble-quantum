"""The front end's soundness findings, each with its neighbours: a decimal literal within marble_math's bits budget; the evaluator refusing a value past a double's range where it makes a double (an
OverflowError, or nan), and exact on the way (2^1100 / 2^1099 is 2); the warnings a command reads computed alone
(the witness search is run only for the warnings a command reads); a target's parameters checked together (n = 4,
m = 2 refused on Range (n - m)); a shift's range only for a natural amount; a family's binder renamed apart from an
enclosing one's (the dialect's verifier rejects a rebinding); a constant past any number in an interval's end."""
import pytest

import marble_quantum as marble
from marble_quantum import cli
from marble_quantum.analysis.warnings import find_warnings
from marble_quantum.diagnostics import MarbleError
from marble_quantum import evaluate_with_doubles
from marble_quantum.syntax import core_mlir

from helpers import steps


def comp(body: str, axes: str = 'i, j : Range 2', params: str = '') -> str:
    return f'{params}[| {body} | {axes} |]\n'


@pytest.mark.parametrize('literal', ['1e999999999', '1e-6000000', '0.' + '0' * 6_000_000 + '1'],
                         ids=['exponent', 'negative exponent', 'places'])
def test_a_decimal_past_its_bits_budget_is_refused(literal):
    with pytest.raises(MarbleError) as err:
        marble.check_source(comp(f'{literal} * [i == j]'))
    assert err.value.code == 'too-large' and 'number_bits' in str(err.value)


@pytest.mark.parametrize('literal, value', [('1e-19000', 0), ('2.5e3', 2500), ('1e6', 10 ** 6)])
def test_a_decimal_within_its_bits_budget_is_read(literal, value):
    prog = marble.check_source(comp(f'{literal} * [i == j]', 'i, j : Range 1'))
    assert evaluate_with_doubles(prog, {}, {}).matrix[0, 0] == pytest.approx(value)


def test_a_decimal_past_the_denotations_bits_is_refused_never_a_double():
    """1e-100000 is read by the front end (it is within the compiler's number_bits budget); the denotation, which holds it exactly,
    refuses a number past MAX_BITS bits rather than make it the double 0."""
    with pytest.raises(MarbleError) as err:
        evaluate_with_doubles(marble.check_source(comp('1e-100000 * [i == j]', 'i, j : Range 1')), {}, {})
    assert err.value.site == 'fe.bits'


@pytest.mark.parametrize('body', ['1e400 * [i == j]', '2^1100 * 1.0 * [i == j]', 'sqrt(2^1100 * 2) * [i == j]',
                                  '(2^1100 * sqrt(2)) - (2^1100 * sqrt(2)) + [i == j]'])
def test_a_value_past_a_double_is_refused_not_inf(body):
    prog = marble.check_source(comp(body))
    with pytest.raises(MarbleError) as err:
        evaluate_with_doubles(prog, {}, {})
    assert 'float-range' in str(err.value)


@pytest.mark.parametrize('body, want', [('2^1100 / 2^1099 * [i == j]', [[2, 0], [0, 2]]),
                                        ('(2^1100 * 1.0) - (2^1100 * 1.0) + [i == j]', [[1, 0], [0, 1]]),
                                        ('phase(i, 2^1100 + j)', [[1, 1], [1, 1]])])  # e^(2 pi i / 2^1100) is 1.0
def test_a_value_past_a_double_on_the_way_has_its_value(body, want):
    """The phase's entries are irrational but for phase(0, m) = 1: their doubles, marked."""
    assert (evaluate_with_doubles(marble.check_source(comp(body)), {}, {}).matrix == want).all()


def test_a_phase_modulo_a_number_past_a_double_has_its_value():
    prog = marble.check_source(comp('phase(i, 2^1025) * [i == j]'))
    assert evaluate_with_doubles(prog, {}, {}).matrix[1, 1] == pytest.approx(1)  # e^(2πi/2^1025)


def test_the_never_warnings_alone_search_no_points():
    params = ''.join(f'param p{k}\n' for k in range(4))  # the others' search: 5^k points, 54 times never's at k = 4
    shifts = ' - '.join(f'p{k}' for k in range(4))
    prog = marble.check_source(comp(f'i >> (100 - {shifts})', params=params))
    assert steps(lambda: find_warnings(prog, frozenset({'never'}))) * 20 < steps(lambda: find_warnings(prog))
    assert find_warnings(prog, frozenset({'never'})) == []


@pytest.mark.parametrize('body', ['i mod (n - 4^(2^100))', 'i >> (n - 4^(2^100))', '[i == j] / (4^(2^100))'])
def test_a_constant_past_any_number_is_checked(body):
    marble.check_source(comp(body, params='param n\n'))


def test_a_targets_parameters_are_checked_together(tmp_path, capsys):
    src = tmp_path / 'p.mb'
    src.write_text(comp('[i == j]', 'i, j : Range (n - m)', 'param n, m\n'))
    assert cli.main(['compile', str(src), '-p', 'n=4', '-p', 'm=2', '-o', str(tmp_path / 'out')]) == 0
    src.write_text(comp('[i == j]', 'i, j : Range (11 - n * m)', 'param n, m\n'))
    assert cli.main(['compile', str(src), '-p', 'n=5', '-p', 'm=5', '-o', str(tmp_path / 'out')]) != 0
    assert 'outside the program' in capsys.readouterr().err


def test_a_negative_shift_has_no_parameter_value():
    prog = marble.check_source('param n\ntable t : Range 1 -> Index = ((0 - 1 << (0 - n - 1)) * 4)\n'
                               '[| t[0] * [i == j] | i, j : Range 2 |]\n')
    assert evaluate_with_doubles(prog, {'n': 0}, {}).matrix[0, 0] == pytest.approx(-4)
    from marble_quantum.analysis.ranges import parameter_value
    assert parameter_value(prog.tables[0].entries[0], prog.domain().world) is None


def test_a_family_binder_is_renamed_apart_from_an_enclosing_one():
    src = ('sum a : Range 2. sum b : Range 2. (a * [| [i == j] * b | i, j : Range 2 |] + '
           '(sum a : Range 3. (a + 2 * b) * [| [i == j] | i, j : Range 2 |]))\n')
    text = core_mlir.program(marble.check_source(src))
    assert text.count('marble.sum "a"') == 1 and 'marble.sum "a_1"' in text


@pytest.mark.parametrize('src, renamed', [
    ('sum i : Range 3. sum k : Range 2. (i + 1) * [| (k + 1) * [i == j] + j | i, j : Range 2 |]\n', '"i_1", "j"'),
    ('sum j : Range 3. sum k : Range 2. (j + 1) * [| (k + 1) * [i == j] + j | i, j : Range 2 |]\n', '"i", "j_1"'),
    ('sum i : Range 3. sum j : Range 2. sum k : Range 2. (i + j) * [| (k + 1) * [i == j] + i | i, j : Range 2 |]\n',
     '"i_1", "j_1"'),
])
def test_a_comprehensions_row_and_column_are_renamed_apart(src, renamed):
    """A comprehension under a family that binds its row's or its column's name (it reads another family, so it is not
    hoisted): renamed, as the verifier rejects a rebinding; the matrix is the same."""
    prog = marble.check_source(src)
    text = core_mlir.program(prog)
    assert f'marble.comp {renamed}' in text, text
    from marble_quantum.syntax import core_mlir_read
    assert (evaluate_with_doubles(core_mlir_read.read(text, 'p'), {}, {}).matrix == evaluate_with_doubles(prog, {}, {}).matrix).all()
