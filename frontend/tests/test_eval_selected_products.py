"""Selected indices, shared exact products and the terminal display of their entries."""
from decimal import Decimal, localcontext
from fractions import Fraction
import re

import pytest

import marble_quantum as marble
from helpers import PROGRAMS
from marble_quantum._native import math
from marble_quantum.cli import main


CASES = PROGRAMS.parent / 'integration_cases'


def test_an_unread_table_power_has_no_zero_decision(capsys):
    assert main(['eval', str(CASES / 'eval_unread_power.mb')]) == 0
    assert capsys.readouterr().out.splitlines()[-2:] == ['11', '17']


@pytest.mark.parametrize('index', ['i', 'i*1', '(i*1) div 1', '(i*1) mod 2', '(i*1) << 0',
                                    'if i == 1 then i*1 else 0', 'sum k : Range 2. [k == i] * k'])
@pytest.mark.parametrize('unused', ['0.0^z', 'log(0)', 'outside'])
def test_only_active_indices_can_select_a_cell(index, unused):
    source = (CASES / 'eval_unread_power.mb').read_text()
    outside = unused == 'outside'
    source = source.replace('0.0^z', '0.0^z' if outside else unused)
    offset = f'({index}) + 1' if outside else index
    source = source.replace('v[i*1]', f'v[{offset}]')
    result = marble.evaluate(marble.check_source(source), {})
    assert [cell.rational() for cell in result.matrix.flat] == [11, 0 if outside else 17]
    assert [(kind, count) for (_, kind), count in result.hits.items()] == ([('lookup-outside', 1)] if outside else [])


@pytest.mark.parametrize('side, rational', [(64, False), (128, False), (256, False), (256, True)])
def test_the_whole_dense_product_prints(side, rational, tmp_path, capsys):
    path = tmp_path / 'product.mb'
    entry = '(i+1)/(j+1)' if rational else '1'
    path.write_text(f'def A = [| {entry} | i, j : Range {side} |]\nA @ A')
    code = main(['eval', str(path)])
    output = capsys.readouterr()
    assert code == 0, output.err
    rows = output.out.splitlines()[2:]
    assert len(rows) == side
    for i, row in enumerate(rows):
        assert row.split() == [str(Fraction(side * (i+1), j+1)) if rational else str(side) for j in range(side)]


def test_equal_dot_products_share_one_nary_sum(monkeypatch):
    program = marble.check_file(CASES / 'eval_dense_distinct.mb')
    constructor = math.ExactExpressions
    work = []
    for side in [16, 32, 64]:
        arena = constructor()
        monkeypatch.setattr(math, 'ExactExpressions', lambda: arena)
        result = marble.evaluate(program, {'n': side}).matrix
        with localcontext() as context:
            context.prec = 80
            expected = sum((Decimal(k)/37).exp() for k in range(side))
            unit = Decimal(10) ** (expected.adjusted() - 5)
            assert abs(Decimal(result[0, 0].display(6)) - expected) < unit/2
        assert all(value is result[0, 0] for value in result.flat)
        work.append(arena.work_spent)
    # Four times as many entries; allow one additional entry visit per four.
    assert all(larger <= 5 * smaller for smaller, larger in zip(work, work[1:]))


def test_native_product_checks_dimensions_arena_and_unconjugated_entries():
    arena = math.ExactExpressions()
    imaginary, one = arena.imag(), arena.number(1)
    assert arena.matrix_product([[imaginary, one]], [[imaginary], [one]])[0][0].rational() == 0
    with pytest.raises(ValueError, match='dimension|length|shape'):
        arena.matrix_product([[one, one]], [[one]])
    with pytest.raises(ValueError, match='arena'):
        arena.matrix_product([[one]], [[math.ExactExpressions().number(1)]])


@pytest.mark.parametrize('body,registers,header,precision,grid', [
    ('1/3', 'i,j : Unit', 'Unit <- Unit: 1 x 1', 'Exact values.', '1/3'),
    ('(i+1)/(j+1)', 'i,j : Range 2', 'Range 2 <- Range 2: 2 x 2', 'Exact values.', '1  1/2\n2    1'),
    ('sqrt(j+1)', 'i : Unit, j : Range 2', 'Unit <- Range 2: 1 x 2',
     'Exact values; decimals rounded to 6 significant digits.', '1  1.41421'),
    ('i + j*im', 'i,j : Range 2', 'Range 2 <- Range 2: 2 x 2', 'Exact values.', '0      1*im\n1  1 + 1*im'),
])
def test_terminal_grid(body, registers, header, precision, grid, tmp_path, capsys):
    path = tmp_path / 'grid.mb'
    path.write_text(f'[| {body} | {registers} |]')
    assert main(['eval', str(path)]) == 0
    assert capsys.readouterr().out == f'{header}\n{precision}\n{grid}\n'


def test_the_precision_line_names_the_digits_asked_for(tmp_path, capsys):
    # sqrt(2) = 1.414213562373095...: twelve significant digits round down.
    path = tmp_path / 'root.mb'
    path.write_text('[| sqrt(2) | i, j : Unit |]')
    assert main(['eval', str(path), '--digits', '12']) == 0
    assert capsys.readouterr().out.splitlines()[1:] == ['Exact values; decimals rounded to 12 significant digits.',
                                                        '1.41421356237']


def test_exact_expression_note_counts_cells_and_names_the_limit(tmp_path, capsys):
    path = tmp_path / 'digits.mb'
    path.write_text('[| if i == j then sqrt(7) else 5/11 | i,j : Range 2 |]')
    assert main(['eval', str(path), '--digits', '100000000']) == 0
    header, precision, first, second, note = capsys.readouterr().out.splitlines()
    assert header == 'Range 2 <- Range 2: 2 x 2' and precision == 'Exact values.'
    assert (first, second) == ('sqrt(7)     5/11', '   5/11  sqrt(7)')
    assert all(word in note for word in ['2 cells', 'decision_steps budget', 'fewer digits', 'smaller size'])


def test_save_diagnostic_names_a_writable_destination(tmp_path, capsys):
    path = CASES / 'eval_dense_distinct.mb'
    assert main(['eval', str(path), '-p', 'n=1', '--npy', str(tmp_path/'missing'/'a.npy')]) == 1
    assert 'writable' in capsys.readouterr().err


def test_lenient_with_strict_reports_obligations_as_warnings_like_compile(tmp_path, capsys):
    path = tmp_path / 'division.mb'
    path.write_text('[| 1 / 0 | i,j : Unit |]')
    assert main(['eval', str(path), '--lenient', '--strict']) == 0
    assert 'warning' in capsys.readouterr().err


@pytest.mark.parametrize('factor', ['3 * [t[i] == 0]', '[t[i] == 0] * 3'])
def test_a_table_cell_first_read_to_establish_a_guard_still_counts_when_reached(factor):
    program = marble.check_source(f'table t : Range 2 -> Index = (1 div 0, 1)\n[| {factor} | i : Range 2, j : Unit |]')
    result = marble.evaluate(program, {})
    assert [entry.rational() for entry in result.matrix.flat] == [3, 0]
    assert [(kind, count) for (_, kind), count in result.hits.items()] == [('div-zero', 1)]


@pytest.mark.parametrize('expression', [
    '[| sum k : Range n. exp(k/37) | i,j : Unit |]',
    'sum k : Range n. [| exp(k/37) | i,j : Unit |]',
])
def test_a_sum_over_a_binder_visits_each_distinct_summand_once(expression, monkeypatch):
    constructor = math.ExactExpressions
    program = marble.check_source('param n >= 1\n' + expression)
    work = []
    for size in (64, 128, 256):
        arena = constructor()
        monkeypatch.setattr(math, 'ExactExpressions', lambda: arena)
        value = marble.evaluate(program, {'n': size}).matrix.item()
        with localcontext() as context:
            context.prec = 80
            expected = sum((Decimal(k) / 37).exp() for k in range(size))
            assert abs(Decimal(value.display(6)) - expected) < Decimal(10) ** (expected.adjusted()-5) / 2
        work.append(arena.work_spent)
    assert all(larger <= 3 * smaller for smaller, larger in zip(work, work[1:]))


def evaluation_work(path, sizes, monkeypatch):
    arena = math.ExactExpressions()
    with monkeypatch.context() as scoped:
        scoped.setattr(math, 'ExactExpressions', lambda: arena)
        marble.evaluate(marble.check_file(path), sizes)
    return arena.work_spent


@pytest.mark.parametrize('program', [
    'param n >= 1\ndef A = [| exp((i*n+j)/37) | i,j : Range n |]\nA @ A',
    'param n >= 1\n[| sum k : Range n. exp((i*n+j+k)/37) | i,j : Range n |]',
])
def test_a_work_refusal_names_the_largest_doubled_size_that_evaluates(program, monkeypatch, tmp_path, capsys):
    """Sizes double their distance from the least size (1, 2, 4, 8 below 16): the one named evaluates, the next does
    not, whichever operation ran out of work."""
    path = tmp_path / 'distinct.mb'
    path.write_text(program)
    low = evaluation_work(path, {'n': 4}, monkeypatch)
    high = evaluation_work(path, {'n': 16}, monkeypatch)
    assert low < high
    arena = math.ExactExpressions
    monkeypatch.setattr(math, 'ExactExpressions', lambda: arena(math.Budget(compilation_steps=(low + high) // 2)))
    assert main(['eval', str(path), '-p', 'n=16']) == 1
    diagnostic = capsys.readouterr().err
    named = re.search(r'the matrix evaluates within compilation_steps at -p n=(\d+)$', diagnostic, re.MULTILINE)
    assert named and 'smaller size' not in diagnostic, diagnostic
    size = int(named.group(1))
    assert size in (1, 2, 4, 8)
    assert main(['eval', str(path), '-p', f'n={size}']) == 0
    assert size == 8 or main(['eval', str(path), '-p', f'n={2 * size}']) == 1
    capsys.readouterr()


@pytest.mark.parametrize('declarations, options, reason', [
    ('', [], 'the program has no size to make smaller'),
    ('param n >= 1\n', ['-p', 'n=1'], 'these are its least sizes'),
    ('param n >= 1\n', ['-p', 'n=4'], 'it runs out of work at -p n=1 too'),
], ids=['no parameter', 'at the least size', 'out of work at a smaller size'])
def test_a_work_refusal_with_no_smaller_size_asks_for_a_simpler_expression(declarations, options, reason,
                                                                            monkeypatch, tmp_path, capsys):
    path = tmp_path / 'sum.mb'
    path.write_text(declarations + '[| sum k : Range 300. exp(k/37) | i, j : Unit |]')
    work = evaluation_work(path, {'n': 1} if declarations else {}, monkeypatch)
    assert work > 0
    arena = math.ExactExpressions
    monkeypatch.setattr(math, 'ExactExpressions', lambda: arena(math.Budget(compilation_steps=work // 2)))
    assert main(['eval', str(path), *options]) == 1
    diagnostic = capsys.readouterr().err
    assert 'work' in diagnostic and f'help: simplify the expression: {reason}' in diagnostic, diagnostic
    assert 'smaller size' not in diagnostic


def test_the_size_search_skips_sizes_outside_the_domain(monkeypatch, tmp_path, capsys):
    """m - n >= 1 fails at the least sizes (1, 1): the search goes on to (2, 1), (4, 1), ... instead of stopping."""
    path = tmp_path / 'difference.mb'
    path.write_text('param m >= 1\nparam n >= 1\n[| sum k : Range (m - n). exp(k/37) | i, j : Unit |]')
    low = evaluation_work(path, {'m': 1024, 'n': 1}, monkeypatch)
    high = evaluation_work(path, {'m': 4096, 'n': 1}, monkeypatch)
    assert low < high
    arena = math.ExactExpressions
    monkeypatch.setattr(math, 'ExactExpressions', lambda: arena(math.Budget(compilation_steps=(low + high) // 2)))
    assert main(['eval', str(path), '-p', 'm=4096', '-p', 'n=1']) == 1
    diagnostic = capsys.readouterr().err
    named = re.search(r'within compilation_steps at -p m=(\d+) -p n=1$', diagnostic, re.MULTILINE)
    assert named, diagnostic
    size = int(named.group(1))
    assert main(['eval', str(path), '-p', f'm={size}', '-p', 'n=1']) == 0
    assert main(['eval', str(path), '-p', f'm={2 * size}', '-p', 'n=1']) == 1
    capsys.readouterr()
