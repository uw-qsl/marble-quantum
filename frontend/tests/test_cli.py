"""The command line and the diagnostics format."""
import json
import os
import subprocess
import sys
from fractions import Fraction

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum.cli import main
from marble_quantum.syntax.parser import parse_program
from helpers import ACCEPTED, CORPUS, REJECTED_IDS, ROOT, assert_displayed_matrix
from corpus_matrices import REJECTED


def run(argv, capsys, cwd=CORPUS):
    old = os.getcwd()
    os.chdir(cwd)
    try:
        code = main(argv)
    finally:
        os.chdir(old)
    out = capsys.readouterr()
    return code, out.out, out.err


def test_diagnostic_format_matches_the_task(capsys):
    code, out, err = run(['check', 'E03.mb'], capsys)
    assert code == 1 and out == ''
    assert err == ('error[type]: equality needs operands of the same shape: scalar Index and pair (Index, Index)\n'
                   '  --> E03.mb:3:5\n'
                   '   |\n'
                   ' 3 | [| [i == (j, j)] | i, j : Qubits n |]\n'
                   '   |     ^^^^^^^^^^^\n')


@pytest.mark.parametrize('pid', REJECTED_IDS)
def test_rejected_programs_exit_1_with_their_code(pid, capsys):
    code, out, err = run(['check', f'{pid}.mb'], capsys)
    assert code == 1
    assert err.startswith(REJECTED[pid] + ':')
    assert f'--> {pid}.mb:' in err


def test_check(capsys):
    code, out, _ = run(['check', 'L18.mb'], capsys)
    assert code == 0
    assert out == 'type: Qubits (2 * L * L) <- Qubits (2 * L * L)\ndomain: L >= 1\n'
    code, out, _ = run(['check', 'L01.mb'], capsys)
    assert out == 'type: Qubits n <- Qubits n\ndomain: no constraint\n'


@pytest.mark.parametrize('pid', ACCEPTED)
def test_parse_prints_a_program_that_reparses(pid, capsys):
    code, out, _ = run(['parse', f'{pid}.mb'], capsys)
    assert code == 0
    parse_program(out)


def test_eval_prints_and_saves(capsys, tmp_path):
    code, out, _ = run(['eval', 'L13.mb', '-p', 'N=3', '-c', 'v=0.5+0.25j', '-c', 'w=1.0'], capsys)
    assert code == 0 and out.startswith('Range N <- Range N, at N = 3: 3 x 3\nExact values.\n')
    dest = tmp_path / 'm.npy'
    code, out, _ = run(['eval', 'L13.mb', '-p', 'N=3', '-c', 'v=0.5+0.25j', '-c', 'w=1.0', '--npy', str(dest)], capsys)
    assert code == 0
    assert np.load(dest, allow_pickle=False).tolist() == [
        ['0', '1/2 - 1/4*im', '0'], ['1/2 + 1/4*im', '0', '1'], ['0', '1', '0']]


@pytest.mark.parametrize('const, body, want', [('1/3', '3 * t - 1', 0), ('0.1', 't * 10 - 1', 0),
                                              ('1e-20', '(1 / 3 + t) * 3 - 1', 3e-20),
                                              ('0.1+0.2j', 't * 10 - (1 + 2 * im)', 0),
                                              ('1/3-2/3j', '3 * t - (1 - 2 * im)', 0),
                                              ('-0.1e-2-1e-3j', 't * 1000 + 1 + im', 0),
                                              ('0.2j', 't * 5 - im', 0), ('-1/3j', '3 * t + im', 0)])
def test_eval_reads_a_const_exactly(capsys, tmp_path, const, body, want):
    """`-c t=1/3` is 1/3, not its double: 3 * t - 1 is 0; each part of a complex const exactly too."""
    (tmp_path / 'p.mb').write_text(f'const t\n[| {body} | i, j : Unit |]\n')
    code, _, _ = run(['eval', 'p.mb', '-c', f't={const}', '--npy', str(tmp_path / 'm.npy')], capsys, cwd=tmp_path)
    assert code == 0 and np.load(tmp_path / 'm.npy').tolist() == [[str(Fraction(str(want)))]]


# Matrices derived entry by entry. Each decimal is rounded to six significant digits.
DISPLAY_GRIDS = [
    ('(i + 1) / 3 - j / 7', [['1/3', '4/21'], ['2/3', '11/21']]),
    ('sqrt(i + 1) * (j + 1) + ((1e17 + i) - 1e17 - i)', [['1', '2'], ['1.41421', '2.82843']]),
    ('sqrt(i + 1) * j', [['0', '1'], ['0', '1.41421']]),
    ('sqrt(i + j + 1)', [['1', '1.41421'], ['1.41421', '1.73205']]),
    ('sqrt(2) * (i + 1) + phase(j, 3)',
     [['2.41421', '0.914214 + 0.866025*im'], ['3.82843', '2.32843 + 0.866025*im']]),
    ('sqrt(2) - sqrt(2) + i', [['0', '0'], ['1', '1']]),
]


@pytest.mark.parametrize('exponent', [-1000, -10, 0, 10, 1000])
def test_eval_saves_a_nonzero_neighbor_of_one(capsys, tmp_path, exponent):
    """Vary the magnitude of one entry while leaving its neighbor fixed."""
    from decimal import Decimal, localcontext
    (tmp_path / 'p.mb').write_text(f'[| if j == 0 then exp({exponent}) else 1 | i : Unit, j : Range 2 |]\n')
    target = tmp_path / 'row.npy'
    code, _, error = run(['eval', 'p.mb', '--npy', str(target)], capsys, cwd=tmp_path)
    assert code == 0, error
    row = np.load(target, allow_pickle=False)
    assert row.shape == (1, 2)
    assert row.dtype.kind == 'U' and row[0, 1] == '1'
    with localcontext() as context:
        context.prec = 80
        reference = Decimal(exponent).exp()
        margin = Fraction(10) ** (reference.adjusted() - context.prec + 1)
    nearest = Fraction(row[0, 0])
    half = Fraction(10) ** (reference.adjusted() - 5) / 2
    assert abs(nearest - Fraction(reference)) + margin < half
    if exponent == 0:
        assert row[0, 0] == '1'


@pytest.mark.parametrize('body, expected', DISPLAY_GRIDS, ids=[case[0] for case in DISPLAY_GRIDS])
def test_eval_displays_each_entry_of_a_mixed_grid(capsys, tmp_path, body, expected):
    source = tmp_path / 'grid.mb'
    source.write_text(f'[| {body} | i, j : Range 2 |]\n')
    assert_displayed_matrix(source, expected, capsys, tmp_path, quiet=True)


def test_eval_digits_must_be_positive(capsys):
    code, _, error = run(['eval', 'L01.mb', '-p', 'n=0', '--digits', '0'], capsys)
    assert code == 1 and 'at least one significant digit' in error


def test_eval_errors(capsys):
    code, _, err = run(['eval', 'L23.mb', '-p', 'N=1'], capsys)
    assert code == 1 and err.startswith('error[domain]:') and 'L23.mb:3' in err
    code, _, err = run(['eval', 'L23.mb'], capsys)
    assert code == 1 and err.startswith('error[usage]:')
    code, _, err = run(['eval', 'L23.mb', '-p', 'N=two'], capsys)
    assert code == 1 and err.startswith('error[usage]:')
    code, _, err = run(['eval', 'L01.mb', '-p', 'n=9'], capsys)
    assert code == 1 and err.startswith('error[too-large]:')


def test_ranges(capsys):
    code, out, _ = run(['ranges', 'L10.mb', '-e', '(i - 1) >> 1'], capsys)
    assert code == 0
    assert 'range: [-1, floor(2^(n - 1)) - 1]' in out
    code, out, _ = run(['ranges', 'L11.mb', '-e', '(j + vel[a]) mod 2^n'], capsys)
    assert 'range: [0, 2^n - 1]\nwidth: n\n' in out
    code, out, _ = run(['ranges', 'L16.mb', '-e', 'k + 1', '--var', 'k:Range (N + 1)'], capsys)
    assert 'range: [1, N + 1]' in out
    code, _, err = run(['ranges', 'L16.mb', '-e', '1.5'], capsys)
    assert code == 1 and err.startswith('error[type]:')


def test_lib_option(capsys, tmp_path):
    (tmp_path / 'libs').mkdir()
    (tmp_path / 'libs' / 'mine.mb').write_text('library mine(R)\ndef I = [| [i == j] | i, j : R |]\n')
    (tmp_path / 'p.mb').write_text('param n\nuse mine(Qubits n)\nI\n')
    code, _, err = run(['check', 'p.mb'], capsys, cwd=tmp_path)
    assert code == 1 and err.startswith('error[def]:')
    code, out, _ = run(['check', 'p.mb', '--lib', 'libs'], capsys, cwd=tmp_path)
    assert code == 0 and out.startswith('type: Qubits n <- Qubits n')


def test_definition_chain_in_diagnostics(capsys, tmp_path):
    # a Bool where a number is needed (a const is one)
    (tmp_path / 'p.mb').write_text('param n\nconst t\nuse pauli(Qubits n)\ndef H(q) = gamma0(q) + Z(q)\nH(n == 1)\n')
    code, _, err = run(['check', 'p.mb'], capsys, cwd=tmp_path)
    assert code == 1
    assert '--> p.mb:5:1' in err
    assert 'note: in the expansion of `H`, used here' in err
    assert 'note: in the expansion of `gamma0`, used at p.mb:4:12' in err


def test_module_entry_point_and_exit_codes():
    env = {**os.environ, 'PYTHONPATH': str(ROOT)}
    ok = subprocess.run([sys.executable, '-m', 'marble_quantum', 'check', 'L02.mb'], cwd=CORPUS, env=env,
                        capture_output=True, text=True)
    assert ok.returncode == 0 and ok.stdout == 'type: Range N <- Range N\ndomain: N >= 1\n'
    bad = subprocess.run([sys.executable, '-m', 'marble_quantum', 'check', 'E16.mb'], cwd=CORPUS, env=env,
                         capture_output=True, text=True)
    assert bad.returncode == 1 and 'is written `kron`' in bad.stderr
    usage = subprocess.run([sys.executable, '-m', 'marble_quantum', 'frobnicate'], cwd=CORPUS, env=env,
                           capture_output=True, text=True)
    assert usage.returncode == 1


@pytest.mark.parametrize('value, modulus', [
    ('sqrt(2) / 3', 'marble.sqrt(2) / 3'), ('1/10 + 2 * im', 'marble.sqrt(401) / 10'), ('phase(1, 8)', '1'),
    ('exp(1) - log(2)', 'marble.exp(1) - marble.log(2)'), ('pi', 'marble.pi'), ('2^(-1)', 'Fraction(1, 2)'),
    ('(1 + 1)^(0 - 2)', 'Fraction(1, 4)'), ('4^(1/2) - 1', '1'), ('-(3^(-1))', 'Fraction(1, 3)'),
])
def test_compile_reads_a_const_s_exact_value(value, modulus, tmp_path, capsys):
    """A const's value is an exact number as a program writes it: the compiler reads it exactly (alpha |c| at N = 2,
    exactly: c times the identity is |c| times a unitary)."""
    (tmp_path / 'p.mb').write_text('param N >= 1\nconst c\n[| [i == j] * c | i, j : Range N |]\n')
    code, _, err = run(['compile', 'p.mb', '-p', 'N=2', '-c', f'c={value}', '-o', str(tmp_path / 'out')], capsys,
                       cwd=tmp_path)
    assert code == 0, err
    report = __import__('json').loads((tmp_path / 'out' / 'report.json').read_text())
    head = next(r for r in report['frontier'] if r.get('headline') in ('least α', 'both'))
    from fractions import Fraction

    import marble_quantum as marble
    from marble_quantum._native.math import ExactExpressions
    from marble_quantum.python.exact import Exact
    assert Exact(None, ExactExpressions().parse(head['alpha']['at'][0])) == eval(modulus)


_CONST = 'param n >= 1\nconst c\n[| [i == j] * c | i, j : Range n |]\n'
_EXACT_ZEROS = ('1 - 1', 'conj(im) + im', 'phase(1, 2) + 1', 'phase(1, 4)^2 + 1', 'exp(log(3)) - 3',
                'log(exp(2)) - 2', 'sqrt(2.0)^2.0 - 2')


def _compiled(value, **limits):
    import json

    from marble_quantum._native import compiler
    from marble_quantum._native.math import Budget, _set_budget_option
    from marble_quantum.syntax import core_mlir
    budget = Budget()
    for name, limit in limits.items():
        _set_budget_option(budget, name, str(limit))
    core = core_mlir.program(marble.check_source(_CONST))
    report, _, diagnostics, failed = compiler.compile(core, {'n': ['3']}, {'c': value}, lower=False, budget=budget)
    return json.loads(report), diagnostics, failed


_SUM = '+'.join(str(k) for k in range(1, 21))   # 210, each literal under 5 bits; 31 digit characters in all


@pytest.mark.parametrize('spelling', ['210', _SUM, f'(({_SUM})^(-1))^(-1)', f'sqrt(({_SUM})^2)'])
def test_a_const_expression_is_charged_by_its_literals_not_by_all_its_digits(spelling):
    # number_bits = 64 holds every literal: each spelling of 210 is read, its alpha 210
    report, diagnostics, failed = _compiled(spelling, number_bits=64)
    head = next(r for r in report['frontier'] if r.get('headline') in ('least α', 'both'))
    assert not failed and head['alpha']['at'][0] == '210', diagnostics


@pytest.mark.parametrize('template', ['1/({})', 'log({})', '({})^(-1.0)'])
@pytest.mark.parametrize('zero', _EXACT_ZEROS)
def test_a_const_whose_value_reaches_a_convention_exactly_is_refused(zero, template):
    # Each operand is exactly 0 (Euler's formula, exp and log inverse, the principal root squared): the value reaches
    # the convention (x/0 = 0, log 0 = 0, a negative power of 0), so it is refused as 1/0 is; its neighbour, 1 more, is
    # read.
    from marble_quantum._native import compiler
    with pytest.raises(compiler.CompilerError, match='the value of c'):
        _compiled(template.format(zero))
    report, diagnostics, failed = _compiled(template.format(f'({zero}) + 1'))
    assert report['frontier'] and not failed, diagnostics


@pytest.mark.parametrize('operand', ['phase(n, 2) + 1', 'exp(log(n + 2)) - 3', 'phase(n, 2) + phase(1, 2)'])
def test_a_value_that_is_exactly_zero_at_a_point_of_the_domain_is_witnessed(operand, tmp_path, capsys):
    # each operand has no rational value as a polynomial in n, and is exactly 0 at a point of the domain: at n = 1
    # (e^(i pi) + 1, exp(log 3) - 3), or at every even n from n = 0 ((-1)^n - 1): the witness search decides it exactly
    # at each point, so the program reaches its convention there, as its closed spelling does
    (tmp_path / 'p.mb').write_text(f'param n\n[| [i == j] / ({operand}) | i, j : Range 2 |]\n')
    code, _, err = run(['compile', 'p.mb', '-p', 'n=2', '-o', str(tmp_path / 'out')], capsys, cwd=tmp_path)
    if operand == 'phase(n, 2) + phase(1, 2)':  # zero at every even n: n = 0, the domain's least
        assert code != 0 and 'reaches the convention' in err and 'n = 0' in err, err
    else:
        assert code != 0 and 'reaches the convention' in err and 'n = 1' in err, err


@pytest.mark.parametrize('places', [10 ** 3, 10 ** 6])
def test_a_const_decimal_past_the_bits_budget_is_refused_by_its_digits(places, tmp_path, capsys):
    # 10^-places needs a denominator of places + 1 digits, more than number_bits = 64 allows: refused from the text's
    # digits, before they are read.
    (tmp_path / 'p.mb').write_text(_CONST)
    code, _, err = run(['compile', 'p.mb', '-p', 'n=1', '-c', 'c=0.' + '0' * (places - 1) + '1', '--budget',
                        'number_bits=64', '-o', str(tmp_path / 'out')], capsys, cwd=tmp_path)
    assert code != 0 and 'number_bits' in err and f'{places + 1} digits' in err, err


# A parameter given no size, or a const given no value, is said with the flag that gives one, for `eval` and `compile`
# alike, and a const's at its declaration, never at the file's first line.
INPUTS = '# a comment on the first line\nparam n\nparam m\nconst a, b\n' \
         '[| a * [i == j] + b * [i < j] | i : Range (n + 1), j : Range (m + 1) |]\n'


@pytest.mark.parametrize('command', ['eval', 'compile'])
@pytest.mark.parametrize('given, said, where', [
    ([], 'no size given for the parameters `n`, `m`: write `-p n=SIZE -p m=SIZE`', None),
    (['-p', 'n=1'], 'no size given for the parameter `m`: write `-p m=SIZE`', None),
    (['-p', 'n=1', '-p', 'm=1'], 'no value given for the consts `a`, `b`: write `-c a=VALUE -c b=VALUE`',
     'inputs.mb:4:1'),
    (['-p', 'n=1', '-p', 'm=1', '-c', 'a=1/2'], 'no value given for the const `b`: write `-c b=VALUE`',
     'inputs.mb:4:1'),
    (['-p', 'n=1,m=1'], 'give each parameter its own flag, as `-p n=1 -p m=1`', None),
])
def test_a_missing_size_or_const_is_said_with_its_flag(command, given, said, where, capsys, tmp_path):
    (tmp_path / 'inputs.mb').write_text(INPUTS)
    code, _, error = run([command, 'inputs.mb', *given, *(['-o', 'out'] if command == 'compile' else [])], capsys,
                         cwd=tmp_path)
    assert code == 1 and error.startswith('error[usage]:') and said in error, error
    assert 'inputs.mb:1:1' not in error
    assert where is None or where in error, error
    assert not (tmp_path / 'out').exists()


def test_every_input_given_is_no_refusal(capsys, tmp_path):
    (tmp_path / 'inputs.mb').write_text(INPUTS)
    given = ['-p', 'n=1', '-p', 'm=1', '-c', 'a=1/2', '-c', 'b=3']
    assert run(['eval', 'inputs.mb', *given], capsys, cwd=tmp_path)[0] == 0
    assert run(['compile', 'inputs.mb', *given, '-o', 'out'], capsys, cwd=tmp_path)[0] == 0
    assert (tmp_path / 'out' / 'report.json').is_file()


# `marble compile` says what it wrote: a line for each circuit, with its alpha, its counts and its file, and a line for
# a size it wrote no circuit at. The counts are the written circuit's, as the report gives them.
CIRCULANT = 'param n\nconst a, b, c\n' \
            '[| a * [i == j] + c * [j == (i + 1) mod 2^n] + b * [i == (j + 1) mod 2^n] | i, j : Qubits n |]\n'
TWO_SIZES = 'param n\nparam m\n[| [i == j] | i, j : Qubits n |] kron [| [i != j] | i, j : Range (m + 2) |]\n'
NO_SIZE = '[| [i == j] + 2 * [i != j] | i, j : Range 4 |]\n'


def compiled_lines(tmp_path, capsys, text, *flags):
    (tmp_path / 'program.mb').write_text(text)
    code, out, error = run(['compile', 'program.mb', *flags, '-o', 'out'], capsys, cwd=tmp_path)
    assert code == 0, error
    report = json.loads((tmp_path / 'out' / 'report.json').read_text())
    return [line for line in out.splitlines() if 'α' in line and 'Compiled as' not in line], report


def test_compile_says_the_circuit_it_wrote(capsys, tmp_path):
    lines, _ = compiled_lines(tmp_path, capsys, CIRCULANT, '-p', 'n=3', '-c', 'a=2', '-c', 'b=1', '-c', 'c=3')
    assert lines == ['n = 3: α = 6, T = 19, R = 15, qubits = 4, gates = 30 -> out/n=3.qasm']


@pytest.mark.parametrize('text, flags, labels', [
    (CIRCULANT, ['-p', 'n=3,6', '-c', 'a=2', '-c', 'b=1', '-c', 'c=3'], ['n = 3', 'n = 6']),
    (TWO_SIZES, ['-p', 'n=1', '-p', 'm=1,2'], ['m = 1, n = 1', 'm = 2, n = 1']),
    (NO_SIZE, [], ['']),
    ((CORPUS.parent.parent.parent / 'eval' / 'programs' / 'tfim_ring.mb').read_text(),
     ['-p', 'n=4,6', '-c', 'J=1', '-c', 'h=1/2'], ['n = 4', 'n = 6']),
])
def test_compile_prints_a_line_for_each_circuit_of_the_report(text, flags, labels, capsys, tmp_path):
    lines, report = compiled_lines(tmp_path, capsys, text, *flags)
    circuits = report['circuits']
    assert len(lines) == len(circuits) and all(c['file'] for c in circuits)
    several = len({c['headline'] for c in circuits}) > 1
    for circuit in circuits:
        label = labels[int(circuit['target'])] + (', ' if several and labels[0] else '') + \
            (circuit['headline'] if several else '')
        counts = circuit['afterPasses']
        ending = (f"T = {counts['t']}, R = {counts['r']}, qubits = {counts['qubits']}, gates = {counts['gates']} "
                  f"-> out/{circuit['file']}")
        mine = [line for line in lines if line.endswith(ending)]
        assert len(mine) == 1, (ending, lines)
        assert mine[0].startswith(label + (': ' if label else '') + 'α '), (label, mine[0])
        assert (tmp_path / 'out' / circuit['file']).is_file()


def test_compile_with_its_trace_prints_the_trace_alone(capsys, tmp_path):
    (tmp_path / 'program.mb').write_text(CIRCULANT)
    code, out, error = run(['compile', 'program.mb', '-p', 'n=3', '-c', 'a=2', '-c', 'b=1', '-c', 'c=3', '-o', 'out',
                            '--trace'], capsys, cwd=tmp_path)
    assert code == 0, error
    assert out == (tmp_path / 'out' / 'trace.txt').read_text() and '-> out/n=3.qasm' not in out


def test_compile_says_where_it_wrote_no_circuit(capsys, tmp_path):
    lines, report = compiled_lines(tmp_path, capsys, CIRCULANT, '-p', 'n=3', '-c', 'a=2', '-c', 'b=1', '-c', 'c=3',
                                   '--budget', 'circuit_gates=10')
    assert report['circuits'][0]['file'] is None
    assert lines == ['n = 3: α = 6, no circuit written (see the warning)']


def test_compile_says_an_alpha_that_is_no_whole_number_exactly_and_in_decimals(capsys, tmp_path):
    lines, _ = compiled_lines(tmp_path, capsys, '[| [i == j] / sqrt(2) + [i != j] / 3 | i, j : Range 2 |]\n')
    assert any(line.startswith('least α: α = 1/3 + 1/2 * sqrt(2) ≈ 1.040440115, T = ') for line in lines), lines


def test_the_usage_line_names_the_command_as_the_documents_do(capsys):
    with pytest.raises(SystemExit):
        main(['compile'])
    assert capsys.readouterr().err.startswith('usage: marble compile ')
    with pytest.raises(SystemExit):
        main(['--help'])
    assert capsys.readouterr().out.startswith('usage: marble ')
