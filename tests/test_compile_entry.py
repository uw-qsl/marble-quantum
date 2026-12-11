"""The compilation's entry points: `marble_quantum._native.compiler.compile`, `python -m marble_quantum compile`
and `marblec` give the same files from the same program and targets, in two runs and in two processes, and refuse a
malformed request in the same words."""
import filecmp
import json
import subprocess
from pathlib import Path

import pytest

import marble_quantum as marble
from selection_coverage import stage_step_limits
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir
from native_override import FRONT_END, FRONT_END_ENV, MARBLEC

ROOT = Path(__file__).resolve().parent.parent
needs_marblec = pytest.mark.skipif(not MARBLEC.exists(), reason=f'no marblec at {MARBLEC}')
DIAGONAL = 'param n >= 1\n[| [i == j] | i, j : Range n |]\n'
TWO = 'param n >= 1\nparam m >= 1\n[| [i == j] | i : Range n, j : Range m |]\n'
CONST = 'param n >= 1\nconst t\n[| exp(t) * [i == j] | i, j : Range n |]\n'


def core(source):
    return core_mlir.program(marble.check_source(source))


def front_end(tmp_path, source, *args, out='fe'):
    program = tmp_path / 'p.mb'
    program.write_text(source)
    run = subprocess.run([*FRONT_END, 'compile', str(program), '-o', str(tmp_path / out), *args],
                         capture_output=True, text=True, env=FRONT_END_ENV)
    return run, tmp_path / out


def marblec(tmp_path, source, *args, out='c'):
    program = tmp_path / 'p.mlir'
    program.write_text(core(source))
    run = subprocess.run([str(MARBLEC), str(program), '-o', str(tmp_path / out), *args], capture_output=True, text=True)
    return run, tmp_path / out


def same_directory(a: Path, b: Path):
    assert sorted(p.name for p in a.iterdir()) == sorted(p.name for p in b.iterdir())
    for p in a.iterdir():
        assert filecmp.cmp(p, b / p.name, shallow=False), p.name


def test_the_binding_gives_the_report_and_each_target_sizes_files():
    report, files, diagnostics, failed = compiler.compile(core(TWO), {'n': ['5', '6'], 'm': ['2']})
    assert [name for name, _ in files] == ['m=2,n=5.qasm', 'm=2,n=5.unitary.qasm', 'm=2,n=6.qasm',
                                           'm=2,n=6.unitary.qasm'] and failed is False
    assert all(text.startswith('OPENQASM 3.0;') for _, text in files)
    circuits = json.loads(report)['circuits']
    assert [(c['file'], c['unitaryFile']) for c in circuits] == [('m=2,n=5.qasm', 'm=2,n=5.unitary.qasm'),
                                                                 ('m=2,n=6.qasm', 'm=2,n=6.unitary.qasm')]
    assert json.loads(report)['targets'] == [{'m': '2', 'n': '5'}, {'m': '2', 'n': '6'}]
    assert isinstance(diagnostics, str)


@pytest.mark.parametrize('targets, message', [
    ({'n': ['6/2']}, 'a size is a natural number'), ({'n': ['-0']}, 'the target n = -0'), ({'n': []}, 'has no target size'),
])
def test_a_malformed_target_is_refused_by_the_binding(targets, message):
    with pytest.raises(compiler.CompilerError, match=message):
        compiler.compile(core(DIAGONAL), targets)


def test_a_text_that_is_no_program_is_refused_by_the_binding():
    with pytest.raises(compiler.CompilerError, match='error'):
        compiler.compile('module { nonsense')


POWERS = '''marble.program "" {
  %0 = marble.comp "i", "j" (#marble.scalar<"3 ^ (100 * $i * $j)">) : !marble.matrix<["16"], ["16"]>
  marble.return %0 : !marble.matrix<["16"], ["16"]>
}'''


def test_a_piece_past_the_budget_is_left_to_the_others_and_refused_by_name():
    """A construction past its limit leaves the piece to the others, never fails the compilation: dense's
    characteristic polynomial past the budget failed a block the entry loader builds. Swept over the work budget, a
    16 x 16 Vandermonde block with entries 3^(100·i·j) is refused by normalization's charges, then built by the entry
    loader. The entry loader is the fallback, so no budget leaves the piece unbuilt once normalization is through.
    The fallback's exact α must be priced. Its decimal can remain unfinished at a small pricing allowance, with a
    warning that names that allowance. If no result is priced, the compilation is refused by that name."""
    outcomes = []
    for work in range(100, 3000, 20):
        try:
            report, *_ = compiler.compile(POWERS, {}, {}, False, False, False, math.Budget(**stage_step_limits(work)))
            published = json.loads(report)
            head = published['frontier'][0]
            assert head['alpha']['at'][0] != 'unknown', work
            if head['alpha']['decimal'][0] == 'unknown':
                assert any(w['code'] == 'pricing' and 'Raise compilation_steps' in w['message']
                           for w in published['warnings']), (work, published['warnings'])
            outcomes.append(head['realization'])
        except compiler.CompilerError as e:
            first = str(e).splitlines()[0]
            if 'cannot normalize:' in first and 'steps of work (the budget)' in first:
                outcomes.append('normalization')
            elif 'cannot price any result' in first and '(the budget)' in first:
                outcomes.append('no result priced')
            elif 'no construction builds the piece' in first and 'within the budget: ' in first:
                outcomes.append('no construction')
            else:
                outcomes.append(first)
    runs = [k for i, k in enumerate(outcomes) if i == 0 or outcomes[i - 1] != k]
    assert runs[0] == 'normalization'
    assert set(runs[1:]) <= {'no result priced', 'entry loader⟨table⟩', 'entry loader⟨per-value loader⟩'}, runs
    # the entry loader's table and per-value loader cost alike here (α, T 0, R 256, 9 qubits);
    # an index used as a value is built by ExactExprs, its powers charged as the integer path charges them, and the
    # table is the one kept once both are priced
    head = json.loads(compiler.compile(POWERS, {}, {}, False, False, False)[0])['frontier'][0]
    assert head['realization'] == 'entry loader⟨table⟩' and head['alpha']['decimal'][0] != 'unknown'


def test_two_calls_give_the_same_bytes():
    args = (core(TWO), {'n': ['5', '6'], 'm': ['2', '3']}, {})
    assert compiler.compile(*args) == compiler.compile(*args)


def test_the_front_end_writes_the_report_and_names_the_targets(tmp_path):
    run, out = front_end(tmp_path, TWO, '-p', 'n=5,6', '-p', 'm=2')
    assert run.returncode == 0, run.stderr
    assert json.loads((out / 'report.json').read_text())['targets'] == [{'m': '2', 'n': '5'}, {'m': '2', 'n': '6'}]


@needs_marblec
@pytest.mark.parametrize('source, args', [
    (DIAGONAL, ['-p', 'n=5', '-p', 'n=6']), (TWO, ['-p', 'n=5,6', '-p', 'm=2,3']), (DIAGONAL, ['-p', 'n=2', '--no-lower']),
    (CONST, ['-p', 'n=2', '-c', 't=0.3']), (DIAGONAL, ['-p', 'n=1', '--strict', '--lenient']),
])
def test_marblec_and_marble_compile_give_the_same_bytes(tmp_path, source, args):
    fe, fe_out = front_end(tmp_path, source, *args)
    c, c_out = marblec(tmp_path, source, *args)
    assert fe.returncode == c.returncode, (fe.stderr, c.stderr)  # --strict: the identity's warning[fallback], an error
    same_directory(fe_out, c_out)


@needs_marblec
def test_two_processes_give_the_same_bytes(tmp_path):
    args = ['-p', 'n=5,6', '-p', 'm=2']
    first, first_out = marblec(tmp_path, TWO, *args, out='one')
    second, second_out = marblec(tmp_path, TWO, *args, out='two')
    assert first.returncode == second.returncode == 0
    same_directory(first_out, second_out)
    front, front_out = front_end(tmp_path, TWO, *args, out='three')
    again, again_out = front_end(tmp_path, TWO, *args, out='four')
    assert front.returncode == again.returncode == 0
    same_directory(front_out, again_out)


@pytest.mark.parametrize('args, message', [
    (['-p', 'x=5'], '`x` is not a parameter of the program'),
    (['-p', 'n=five'], '`five` is not a valid size'),
    (['-p', 'n'], 'expected NAME=VALUE'),
    (['-p', 'n=0'], 'outside the program'),
    (['-c', 't=1'], '`t` is not a const of the program'),
])
def test_the_front_end_refuses_a_request_it_can_check(tmp_path, args, message):
    run, out = front_end(tmp_path, DIAGONAL, *args)
    assert run.returncode == 1 and message in run.stderr, run.stderr
    assert not out.exists()


@needs_marblec
def test_marblec_and_the_front_end_refuse_a_target_that_is_no_natural_number_in_the_same_words(tmp_path):
    c, _ = marblec(tmp_path, DIAGONAL, '-p', 'n=6/2')
    assert c.returncode == 1 and 'a size is a natural number, in decimal digits' in c.stderr


@needs_marblec
def test_a_circuit_per_target_size_with_the_same_bytes_in_both_transports(tmp_path):
    args = ['-p', 'n=2,4']
    fe, fe_out = front_end(tmp_path, DIAGONAL, *args)
    c, c_out = marblec(tmp_path, DIAGONAL, *args)
    assert fe.returncode == c.returncode == 0
    same_directory(fe_out, c_out)
    assert (fe_out / 'n=2.qasm').read_text().startswith('OPENQASM 3.0;')
    report = json.loads((fe_out / 'report.json').read_text())
    assert report['frontier']
    assert [c['file'] for c in report['circuits']] == ['n=2.qasm', 'n=4.qasm']


def test_a_size_given_as_a_long_integer_is_written_under_a_bounded_name(tmp_path):
    """N = 2^1000 as its 302 digits: the circuit's file was named after them, past the file system's limit, and the
    compile failed writing it ("File name too long"); the name is bounded now, and the report names the file written."""
    run, out = front_end(tmp_path, DIAGONAL, '-p', f'n={2 ** 1000}')
    assert run.returncode == 0, run.stderr
    report = json.loads((out / 'report.json').read_text())
    [circuit] = report['circuits']
    assert circuit['file'].startswith('n=1.07150860718626e301-') and len(circuit['file']) <= 255
    assert (out / circuit['file']).read_text().startswith('OPENQASM 3.0;')
    assert (out / circuit['unitaryFile']).exists()


def test_no_lower_writes_no_circuit(tmp_path):
    run, out = front_end(tmp_path, DIAGONAL, '-p', 'n=2', '--no-lower')
    assert run.returncode == 0 and sorted(p.name for p in out.iterdir()) == ['report.json']


@needs_marblec
@pytest.mark.parametrize('source, targets, least, domain', [
    (DIAGONAL, ['n=2'], {'n': '2'}, None),
    (DIAGONAL, ['n=2,02'], {'n': '2'}, None),
    (DIAGONAL, ['n=2,10'], {'n': '2'}, 'n >= 2'),
    (DIAGONAL, ['n=10,2,02'], {'n': '2'}, 'n >= 2'),
    (TWO, ['n=5,4', 'm=3,7'], {'m': '3', 'n': '4'}, 'm >= 3, n >= 4'),
])
def test_commands_and_trace_describe_the_requested_family(tmp_path, source, targets, least, domain):
    args = [arg for target in targets for arg in ('-p', target)] + ['--no-lower']
    plain, out = front_end(tmp_path, source, *args)
    traced, trace_dir = front_end(tmp_path, source, *args, '--trace', out='traced')
    native, _ = marblec(tmp_path, source, *args)
    assert plain.returncode == traced.returncode == native.returncode == 0
    trace = (trace_dir / 'trace.txt').read_text()
    assert traced.stdout == trace
    expected = ([f'Compiled as one family for {domain}. A size compiled alone can get a smaller alpha or a '
                 'stronger certificate.'] if domain else [])
    for output in (plain.stdout, native.stdout, trace):
        assert [line for line in output.splitlines() if line.startswith('Compiled as one family')] == expected
    report = json.loads((out / 'report.json').read_text())
    assert report['leastRequestedSizes'] == least
    if targets == ['n=10,2,02']:
        assert report['targets'] == [{'n': '10'}, {'n': '2'}]


@pytest.mark.parametrize('unique, repeated', [(['2'], ['2', '02']), (['10', '2'], ['10', '2', '02', '10'])])
def test_repeating_a_size_keeps_the_same_family_and_every_value(unique, repeated):
    program = core(DIAGONAL)
    assert compiler.compile(program, {'n': repeated}) == compiler.compile(program, {'n': unique})


@pytest.mark.parametrize('parameters, sizes', [(5, 10), (8, 100)])
def test_the_target_product_is_charged_before_it_is_made(parameters, sizes):
    """k parameters of m sizes each make m^k targets: every size and every target is charged to the compilation's work
    budget before it is made, inside the compilation (where Ctrl-C and the memory net reach it too), so a product past
    the budget is refused while it is read (10^16 targets here could never be made)."""
    budget = math.Budget()
    budget.compilation_steps = 1
    targets = {f'p{d}': [str(v) for v in range(1, sizes + 1)] for d in range(parameters)}
    with pytest.raises(compiler.CompilerError) as refused:
        compiler.compile(core(DIAGONAL), targets, lower=False, budget=budget)
    assert 'during reading the target sizes' in str(refused.value) and 'compilation_steps' in str(refused.value)
