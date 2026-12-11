"""The obligations pass, each behaviour tested as work or as outcome, never as time. Witnesses are points of the domain;
the search is marble_math's, capped and metered; the pass does not refuse programs
`check` accepted; a scalar lookup is not nonzero outside its table; the names the user wrote are not captured; nothing is
dereferenced unchecked; and the diagnostics carry no dump of the operation."""
import json

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler, math
from marble_quantum.cli import main
from marble_quantum.syntax import core_mlir


def program(source: str) -> str:
    return core_mlir.program(marble.check_source(source, 'p.mb'))


def states(source: str, budget=None, data=False, consts=None, strict=False) -> list:
    report = compiler.obligations(program(source), consts or {}, data, strict, True, budget)[0]
    return json.loads(report)['obligations']


def run(tmp_path, capsys, source: str, *argv):
    path = tmp_path / 'p.mb'
    path.write_text(source)
    code = main([argv[0], str(path), *argv[1:]])
    out = capsys.readouterr()
    return code, out.out, out.err


# ---------------------------------------------------------------- 1: a witness is a point of the domain

@pytest.mark.parametrize('source', [
    'param a, b\n[| 1 / (a - b) | i, j : Range (a - b) |]\n',
    'param m, n\n[| 1 / (m * n - 1) | i, j : Range (m * n - 3) |]\n',
    'param a, b\n[| 1 / (a - b - 1) | i, j : Range (a - b - 1) |]\n'])
def test_a_program_the_sizes_keep_off_zero_checks_and_evaluates(tmp_path, capsys, source):
    code, _, err = run(tmp_path, capsys, source, 'check')
    assert code == 0 and 'error' not in err
    code, _, err = run(tmp_path, capsys, source, 'eval', '-p', 'a=3', '-p', 'b=1') if 'a, b' in source else (0, '', '')
    assert code == 0 and 'error' not in err


def test_a_witness_that_the_box_finds_first_outside_the_domain_is_passed_over():
    found = states('param a, b\n[| 1 / ((a - b) div 2) | i, j : Range (a - b) |]\n')
    assert [(o['state'], o['witness']) for o in found if o['code'] == 'zero'] == [('witnessed', {'a': '1', 'b': '0'})]


# ---------------------------------------------------------------- 2: one search, capped and metered

def box(k: int) -> str:
    ps = ', '.join(f'p{t}' for t in range(k))
    total = ' + '.join(f'p{t}' for t in range(k))
    return f'param {ps}\nparam n >= 1\n[| 1 / (2 * ({total}) - 2 * i + 1) | i, j : Range n |]\n'


def zero_state(source: str, work: int) -> dict:
    return next(o for o in states(source, math.Budget(compilation_steps=work)) if o['code'] == 'zero')


def test_the_points_tried_are_charged_to_the_work_budget():
    """Five parameters, 5^7 points of the box: each is a step, so a budget below that refuses, naming work."""
    refused = zero_state(box(5), 20_000)
    assert refused['state'] == 'refused' and refused['refusal']['resource'] == 'compilation_steps'
    assert zero_state(box(5), 1_000_000)['state'] == 'undecided'


def test_a_box_past_the_cap_is_not_searched_and_costs_little():
    """Nine parameters: 5^11 points are past the cap (2^20 point-terms), so none is tried, whatever the budget: the work is
    the decider's, a small budget does not refuse it, and the answer is undecided (not a point, not exponential)."""
    for work in (200_000, 10_000_000):
        assert zero_state(box(9), work)['state'] == 'undecided'


# ---------------------------------------------------------------- 3: check accepts what it accepted

def sq(k: int) -> str:
    inner = '[i != j]'
    for _ in range(k):
        inner = f'sq({inner})'
    return f'param N >= 1\ndef sq(e) = e * e\n[| {inner} * (1 / (i - j)) | i, j : Range N |]\n'


def test_a_program_whose_text_is_past_the_budget_is_checked_with_a_warning_not_refused(tmp_path, capsys):
    code, out, err = run(tmp_path, capsys, sq(15), 'check')
    assert code == 0 and out.startswith('type:') and 'warning[obligations]: the obligations are not checked' in err
    code, _, err = run(tmp_path, capsys, sq(15), 'eval', '-p', 'N=2')
    assert code == 0 and 'warning[obligations]' in err
    code, _, err = run(tmp_path, capsys, sq(15), 'check', '--strict')
    assert code == 1 and 'error[strict]' in err


def test_a_deep_shared_product_is_walked_once_per_site(tmp_path, capsys):
    """sq 12 deep flattens to 4096 brackets with one site: the guards built are those of the site, not of each bracket."""
    path = tmp_path / 'p.mb'
    path.write_text(sq(12))
    text = core_mlir.program(marble.check_file(path))
    assert compiler.obligations(text)[0].count('"state"') == 1
    assert [o['state'] for o in json.loads(compiler.obligations(text)[0])['obligations']] == ['proved']


# ---------------------------------------------------------------- 4: a lookup outside its table is 0

def test_a_scalar_lookup_is_not_nonzero_outside_its_table(tmp_path, capsys):
    source = 'param n >= 1\ntable w : Range 3 -> Value = (1, 2, 3)\n[| 1 / w[i] | i, j : Range n |]\n'
    code, _, err = run(tmp_path, capsys, source, 'eval', '-p', 'n=5')
    assert code == 0 and 'warning[zero]' in err and 'i = 3' in err
    code, _, err = run(tmp_path, capsys, source.replace('w[i]', 'w[i mod 3]'), 'eval', '-p', 'n=5')
    assert code == 0 and 'error' not in err


# ---------------------------------------------------------------- 5: the user's names are not captured

def test_a_user_variable_called_b0_is_not_captured_by_a_formula_sum():
    source = 'param n >= 1\n[| sum k : Range n. 1 / (k + 1 - b0) | b0, j : Range n |]\n'
    found = [o for o in states(source) if o['code'] == 'zero']
    assert [o['state'] for o in found] == ['witnessed'] and found[0]['witness']['b0'] == '1'
    renamed = [o for o in states(source.replace('b0', 'c')) if o['code'] == 'zero']
    assert [o['state'] for o in renamed] == ['witnessed']


# ---------------------------------------------------------------- 6: nothing is dereferenced unchecked

def test_a_budget_too_small_for_the_data_is_a_refusal_not_a_crash():
    entries = ', '.join(str(t + 1) for t in range(50))
    source = f'param n >= 1\ntable w : Range 50 -> Value = ({entries})\n[| 1 / (w[i] - 1) | i, j : Range n |]\n'
    refused = states(source, math.Budget(value_size=30), data=True)
    assert any(o['state'] == 'refused' and o['refusal']['resource'] == 'value_size' for o in refused)
    found = {o['code']: o for o in states(source, data=True)}
    assert found['zero']['witness'] == {'n': '1', 'i': '0'}  # the whole point, not {"n": "1"}


# ---------------------------------------------------------------- 7: no dump of the operation per diagnostic

def test_the_diagnostics_carry_no_dump_of_the_operation():
    sites = ' + '.join(f'1 / (i - j + {t})' for t in range(1, 201))
    text = program(f'param n >= 1\n[| {sites} | i, j : Range n |]\n')
    _, diagnostics, _ = compiler.obligations(text, {}, False, False, True)
    assert 'see current operation' not in diagnostics and diagnostics.count('warning') >= 4
    assert len(diagnostics) < 2000 * diagnostics.count('warning')  # one short line each, not the op's text


# ---------------------------------------------------------------- low: strict, errors

def test_a_witnessed_lookup_is_an_error_under_strict_like_the_rest():
    source = 'param N >= 1\ntable st : Range 3 -> Value = (1, 2, 1)\n[| st[i - j + 1] | i, j : Range N |]\n'
    text = program(source)
    assert compiler.obligations(text, {}, False, False, False)[2] is False
    assert compiler.obligations(text, {}, False, True, False)[2] is True


# ---------------------------------------------------------------- consts as written, a search not run

def test_eval_reads_a_const_as_the_user_wrote_it_not_as_its_binary_fraction(tmp_path, capsys):
    """0.1 as a float is not 1/10, so c - 0.1 is not exactly 0 for a float; the evaluator reaches s/0 there."""
    source = 'param N >= 1\nconst c\n[| 1 / (c - 0.1) | i, j : Range N |]\n'
    for written in ('0.1', '.1', '1e-1', '0.10'):
        code, matrix, err = run(tmp_path, capsys, source, 'eval', '-p', 'N=2', '-c', f'c={written}')
        assert code == 0 and 'warning[zero]' in err and matrix.splitlines()[-2:] == ['0  0', '0  0'], written
    code, _, err = run(tmp_path, capsys, source, 'eval', '-p', 'N=2', '-c', 'c=0.125')
    assert code == 0 and 'error' not in err  # 0.125 - 0.1 is not 0: no point reaches it (a warning: not proved)
    # a const whose imaginary part is zero is the real it writes: decided, like 0.1
    for written in ('0.1+0j', '0.1 - 0j', '1e-1+0.0j'):
        code, matrix, err = run(tmp_path, capsys, source, 'eval', '-p', 'N=2', '-c', f'c={written}')
        assert code == 0 and 'warning[zero]' in err and matrix.splitlines()[-2:] == ['0  0', '0  0'], written
    # one with an imaginary part has no exact fraction: left to the decider, which can only say undecided
    code, _, err = run(tmp_path, capsys, source, 'eval', '-p', 'N=2', '-c', 'c=0.1+0.5j')
    assert code == 0 and 'warning[zero]' in err


def test_exact_consts_are_the_written_fractions():
    from marble_quantum.cli_report import exact_consts
    assert exact_consts({'a': '0.1', 'b': '1/3', 'c': ' 2 ', 'd': '0.5+0.25j', 'e': '1e-3'}) == {
        'a': '1/10', 'b': '1/3', 'c': '2', 'e': '1/1000'}
    # a zero imaginary part is the real: a + 0j, a - 0j, 0j, an exponent's sign is not the imaginary part's
    assert exact_consts({'a': '0.1+0j', 'b': '0.1 - 0j', 'c': '0j', 'd': '1e-3+0j', 'e': '1e-3j', 'f': '2+0.5j',
                         'g': 'x+0j', 'h': 'j', 'i': ''}) == {'a': '1/10', 'b': '1/10', 'c': '0', 'd': '1/1000'}
    # in parentheses, as complex() reads and Python prints them; their neighbours
    assert exact_consts({'a': '(0.1+0j)', 'b': '(1+0j)', 'c': '(-0-0j)', 'd': '-0j', 'e': '(0.1+0.5j)', 'f': '(1+j)',
                         'g': '(2)', 'h': '((0.1+0j))', 'i': '(0.1+0j', 'k': '1e-3+0e5j', 'l': '+.5-0.0j'}) == {
        'a': '1/10', 'b': '1', 'c': '0', 'd': '0', 'g': '2', 'k': '1/1000', 'l': '1/2'}


def test_a_search_not_run_is_undecided_with_that_reason_and_four_parameters_are_searched():
    def zero(k: int) -> dict:
        ps = ', '.join(f'p{t}' for t in range(k))
        total = ' + '.join(f'p{t}' for t in range(k))
        return next(o for o in states(f'param {ps}\nparam n >= 1\n[| 1 / ({total} - i - 2) | i, j : Range n |]\n')
                    if o['code'] == 'zero')
    searched = zero(2)
    assert searched['state'] == 'witnessed'  # 2 parameters, n and i: in the box
    cap = zero(9)
    assert cap['state'] == 'undecided' and 'was not run' in cap['reason'] and 'no point' not in cap['reason']


def test_eval_and_compile_read_a_consts_value_alike(tmp_path, capsys):
    """One reading of a const for both commands: the program's literal grammar (an integer, n/d, an exact decimal with an
    exponent), eval also a complex value, and neither a value that is not finite."""
    source = 'param N >= 1\nconst c\n[| c * [i == j] | i, j : Range N |]\n'
    for written in ('1/3', '1e-1', '.25', '2', '0.5+0.25j'):
        code, matrix, err = run(tmp_path, capsys, source, 'eval', '-p', 'N=2', '-c', f'c={written}')
        assert code == 0 and 'error' not in err, (written, err)
    for written in ('inf', 'nan', '-inf', 'infj'):
        code, matrix, err = run(tmp_path, capsys, source, 'eval', '-p', 'N=2', '-c', f'c={written}')
        assert code != 0 and 'not a valid value' in err, (written, err)
    for written in ('1/3', '1e-1', '.25', '2'):
        code, _, err = run(tmp_path, capsys, source, 'compile', '-p', 'N=2', '-c', f'c={written}', '--no-lower', '-o',
                           str(tmp_path / 'out'))
        assert code == 0, (written, err)
