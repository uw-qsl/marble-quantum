"""The obligations through the command line: `check`, `eval` and `normalize` run the compiler's
pass. A witnessed obligation warns on eval and is an error on check. An undecided one warns (an error under --strict),
--lenient turns the errors into warnings, and `eval` decides what depends on a const's value."""
import pytest

from marble_quantum.cli import main

HEAD = 'param N >= 1\nconst c\n'


def run(tmp_path, capsys, body, *argv, command='check'):
    path = tmp_path / 'p.mb'
    path.write_text(HEAD + body)
    code = main([command, str(path), *argv])
    out = capsys.readouterr()
    return code, out.out, out.err


def test_a_witnessed_obligation_is_an_error_at_its_comprehension(tmp_path, capsys):
    code, out, err = run(tmp_path, capsys, '[| 1 / (i - j) | i, j : Range N |]\n')
    assert code == 1 and out == '' and err.count('error[zero]') == 1
    assert 'at N = 1, i = 0, j = 0' in err and 'p.mb:3:1' in err and 'the obligation is i - j != 0' in err


def test_lenient_reports_the_error_as_a_warning(tmp_path, capsys):
    code, _, err = run(tmp_path, capsys, '[| 1 / (i - j) | i, j : Range N |]\n', '--lenient')
    assert code == 0 and 'warning[zero]' in err and 'error[' not in err


def test_a_guarded_site_is_silent(tmp_path, capsys):
    code, _, err = run(tmp_path, capsys, '[| [i != j] / (i - j) | i, j : Range N |]\n', '--strict')
    assert code == 0 and err == ''


def test_an_undecided_site_is_a_warning_and_an_error_under_strict(tmp_path, capsys):
    body = '[| 1 / c | i, j : Range N |]\n'
    code, _, err = run(tmp_path, capsys, body)
    assert code == 0 and 'warning[zero]' in err and 'is not proved' in err
    code, _, err = run(tmp_path, capsys, body, '--strict')
    assert code == 1 and 'error[zero]' in err and 'error[obligation]' in err


def test_eval_decides_a_const_dependent_site(tmp_path, capsys):
    body = '[| 1 / c | i, j : Range N |]\n'
    code, matrix, err = run(tmp_path, capsys, body, '-p', 'N=2', '-c', 'c=0', command='eval')
    assert code == 0 and 'warning[zero]' in err and matrix.splitlines()[-2:] == ['0  0', '0  0']
    code, _, err = run(tmp_path, capsys, body, '-p', 'N=2', '-c', 'c=2', '--strict', command='eval')
    assert code == 0 and err == ''  # proved at the value: nothing to report, even under --strict


def test_reduce_runs_the_pass(tmp_path, capsys):
    body = '[| 1 / (i - j) | i, j : Range N |]\n'
    code, _, err = run(tmp_path, capsys, body, command='reduce')
    assert code == 1 and 'error[zero]' in err
    code, _, _ = run(tmp_path, capsys, body, '--lenient', command='reduce')
    assert code == 0


@pytest.mark.parametrize('name', ['W01', 'W02', 'W03', 'W04', 'W06', 'W09', 'W10'])
def test_the_warning_samples_are_errors(name, capsys):
    from helpers import CORPUS
    assert main(['check', str(CORPUS / f'{name}.mb')]) == 1
    assert 'error[' in capsys.readouterr().err


@pytest.mark.parametrize('name', ['W05', 'W07', 'W08', 'W11'])
def test_the_other_samples_give_no_obligation(name, capsys):
    from helpers import CORPUS
    assert main(['check', str(CORPUS / f'{name}.mb')]) == 0
    assert 'error[' not in capsys.readouterr().err


def test_a_budget_that_runs_out_refuses_the_site_and_names_the_budget():
    """A refused site is reported in the refusal shape, as a warning (an undecided one); the report has its kind."""
    import json
    import marble_quantum as marble
    from marble_quantum._native import compiler, math
    from marble_quantum.syntax import core_mlir
    text = core_mlir.program(marble.check_source(
        'param N >= 1\n[| 1 / ((i + j + 1)^7 - (i + j)^7 - 1) | i, j : Range N |]\n', 'p.mb'))
    report, diagnostics, failed = compiler.obligations(text, budget=math.Budget(compilation_steps=40))
    states = {o['state'] for o in json.loads(report)['obligations']}
    assert 'refused' in states and not failed
    assert 'warning: zero' in diagnostics and 'out of a resource' in diagnostics and 'allowed 40' in diagnostics
