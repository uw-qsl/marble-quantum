"""The compiler's entry points through the bindings: parse and verify, unfold, and normalize
under a cut, each the text marble-opt prints; a compiler error reaches Python as an exception with the diagnostic; and
`marble reduce FILE --target N=8 --target N=16` prints the program under its domain cut down to the smallest
target sizes."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum._native import compiler, math
from marble_quantum.cli import main
from marble_quantum.compiler_errors import is_compiler_fault
from marble_quantum.syntax import core_mlir
from native_override import MARBLE_OPT, MARBLEC

ROOT = Path(__file__).resolve().parent.parent
L18 = ROOT / 'tests' / 'programs' / 'corpus' / 'L18.mb'  # a program with sums, dsums, scales and adjoints


@pytest.fixture(scope='module')
def text():
    return core_mlir.program(marble.check_file(L18))


@pytest.mark.skipif(not MARBLE_OPT.exists(), reason=f'no marble-opt at {MARBLE_OPT}')
@pytest.mark.parametrize('entry, passes', [(compiler.verify, []), (compiler.unfold, ['--marble-unfold'])])
def test_an_entry_prints_as_marble_opt(text, entry, passes):
    res = subprocess.run([str(MARBLE_OPT), *passes, '-'], input=text, capture_output=True, text=True, check=True)
    assert entry(text) == res.stdout


def test_a_compiler_error_is_an_exception_with_the_diagnostic():
    bad = 'module {\n  marble.program "N >= 1" {\n    marble.return %0 : !marble.matrix<["N"], ["N"]>\n  }\n}\n'
    with pytest.raises(compiler.CompilerError, match='use of undeclared SSA value'):
        compiler.verify(bad)


def test_a_formula_past_the_text_budget_is_refused_at_its_operation():
    """A formula's text is counted on its graph before printing, and one past the text budget is refused
    at its operation, with its tree's and its graph's sizes. MLIR's own print of the operation, which cannot fail, shows
    the marker that no reader takes."""
    body = '((N + 1) * (N + 1)) * ((N + 1) * (N + 1))'  # a product of four sums: a tree of 13 nodes on 4
    text = (f'module {{\n  marble.program "N >= 1" {{\n    %0 = marble.comp "x", "y" (#marble.scalar<"{body}">) : '
            f'!marble.matrix<["N"], ["N"]>\n    marble.return %0 : !marble.matrix<["N"], ["N"]>\n  }}\n}}\n')
    assert '(N + 1) * (N + 1) * (N + 1) * (N + 1)' in compiler.verify(text, math.Budget(text_size=13))
    with pytest.raises(compiler.CompilerError) as refused:
        compiler.unfold(text, math.Budget(text_size=12))
    message = str(refused.value)
    assert ("<marble>:3:10: error: a scalar formula's text would be a tree of at least 13 nodes on 4 distinct ones, "
            'past the text budget of 12') in message
    assert '#marble.scalar<"<not printed: a tree of at least 13 nodes' in message


def test_normalize_cuts_the_domain(text):
    out = compiler.normalize(text, {'L': '8'})
    assert 'marble.program "L >= 8"' in out
    assert 'marble.adjoint' not in out and 'marble.transpose' not in out


def test_a_target_is_a_natural_number_of_a_parameter_of_the_program(text):
    """A target past 2^63 must not be cast to a negative minimum, nor a name the program lacks added to its domain."""
    assert f'marble.program "L >= {2 ** 64}"' in compiler.normalize(text, {'L': str(2 ** 64)})
    for minima, message in (({'Q': '4'}, 'Q is not a parameter of the program'),
                            ({'L': '1/2'}, 'a size is a natural number'),
                            ({'L': '6/2'}, 'a size is a natural number'),
                            ({'L': '-0'}, 'a size is a natural number'),
                            ({'L': '-3'}, 'a size is a natural number')):
        with pytest.raises(compiler.CompilerError, match=message):
            compiler.normalize(text, minima)
    with pytest.raises(compiler.CompilerError, match='budget'):  # read under the compilation's budget
        compiler.normalize(text, {'L': '9' * 100}, math.Budget(number_bits=64))


def test_check_normal_takes_a_normal_form_and_names_a_rule_that_applies(text):
    """The fuzzer's normal-form checks in one process; a program a rule still applies to is an error naming
    the rule and its term."""
    normal = compiler.normalize(text, {})
    assert compiler.check_normal(normal) == normal
    with pytest.raises(compiler.CompilerError, match='is not a normal form: the rule `constant extraction` applies'):
        compiler.check_normal(compiler.unfold(text))
    entry = core_mlir.program(marble.check_source('param N >= 1\n[| i - j | i, j : Range N |]\n'))
    with pytest.raises(compiler.CompilerError, match='the rule `entry sum` applies to a comprehension of \\$i - \\$j'):
        compiler.check_normal(entry)
    normal = compiler.normalize(entry, {})
    assert compiler.check_normal(normal) == normal and 'marble.add' in normal


def test_a_module_holds_one_program(text):
    aliases, module = text.split('module {\n')
    program = module.rsplit('}', 1)[0]
    with pytest.raises(compiler.CompilerError, match='one marble.program'):
        compiler.verify(f'{aliases}module {{\n{program}{program}}}\n')


def test_the_command_normalizes_under_the_least_target(capsys):
    assert main(['reduce', str(L18), '--target', 'L=16', '--target', 'L=8']) == 0
    assert 'marble.program "L >= 8"' in capsys.readouterr().out


def test_a_target_outside_the_domain_is_a_domain_error(capsys):
    program = ROOT / 'tests' / 'programs' / 'corpus' / 'L27.mb'  # Range (n - 1): n >= 2
    assert main(['reduce', str(program), '--target', 'n=1']) == 1
    assert 'error[domain]' in capsys.readouterr().err


R1 = ROOT / 'tests' / 'programs' / 'r1'
THRESHOLD_PROGRAMS = sorted(R1.glob('*.mlir'))
DEV_NATIVE = MARBLE_OPT.resolve().parent.parent / 'bindings' / Path(marble._native.__file__).name


def normalization_boundary(text):
    """Find the least successful budget and check the refusal directly below it."""
    from marble_quantum._native import compiler, math

    def normalizes(steps):
        try:
            compiler.normalize(text, {}, math.Budget(compilation_steps=steps))
        except compiler.CompilerError as error:
            assert 'work' in str(error) and 'compilation_steps' in str(error), str(error)
            return False
        return True

    low, high = 0, math.Budget().compilation_steps
    assert not normalizes(low)
    assert normalizes(high)
    while low + 1 < high:
        middle = (low + high) // 2
        if normalizes(middle):
            high = middle
        else:
            low = middle
    return high


@pytest.mark.skipif(not DEV_NATIVE.exists(), reason=f'no dev extension at {DEV_NATIVE}')
@pytest.mark.parametrize('path', [*THRESHOLD_PROGRAMS, ROOT / 'compiler/test/redex-found.mlir'],
                         ids=lambda path: path.stem)
def test_the_dev_checks_have_a_meter_of_their_own(path):
    release = normalization_boundary(path.read_text())
    child = subprocess.run(
        [sys.executable, '-c',
         'import sys, native_override; from test_compiler_entry import normalization_boundary; '
         'print(normalization_boundary(sys.stdin.read()))'],
        input=path.read_text(), capture_output=True, text=True, timeout=30, check=True,
        env={**os.environ, 'MARBLE_NATIVE': str(DEV_NATIVE),
             'PYTHONPATH': os.pathsep.join(filter(None, [str(ROOT / 'tests'), os.environ.get('PYTHONPATH')]))},
    )
    assert int(child.stdout) == release


@pytest.mark.parametrize('name', [path.stem for path in THRESHOLD_PROGRAMS])
def test_the_threshold_programs_are_the_front_ends(name, monkeypatch):
    """Each .mlir is the front end's text of its corpus program, read from the repository's root by a relative path
    (its locations name no checkout), so the thresholds are the corpus's."""
    monkeypatch.chdir(ROOT)
    program = marble.check_file(Path('tests') / 'programs' / 'corpus' / f'{name}.mb')
    assert (R1 / f'{name}.mlir').read_text() == core_mlir.program(program)


BOUNDARY = ROOT / 'tests' / 'programs' / 'boundary'
FIXED_TARGET = (BOUNDARY / 'fixed-target.mlir').read_text()


def check_next_identity(core=FIXED_TARGET):
    """Every column of every circuit for the next, independent request is the corresponding basis vector."""
    columns = list(range(4))
    report, runs, _ = compiler.simulate_columns(core, {'N': ['4'], 'M': ['4']}, {}, columns)
    parsed = json.loads(report)
    identity = np.eye(len(columns))
    norm = np.linalg.svd(identity, compute_uv=False)[0]
    assert len(parsed['circuits']) == len(runs) > 0
    for circuit, (rows, cols, block, error, _) in zip(parsed['circuits'], runs, strict=True):
        assert not error and circuit.get('file')
        assert rows == cols == len(block) == len(columns)
        head = next(h for h in parsed['frontier'] if h['headline'] == circuit['headline'])
        alpha = float(head['alpha']['decimal'][circuit['target']])
        assert float(head['lo']['decimal'][circuit['target']]) <= norm <= alpha
        denotation = np.zeros_like(identity, dtype=complex)
        for column, entries in enumerate(block):
            for row, amplitude in entries:
                denotation[row, column] += alpha * amplitude
        np.testing.assert_allclose(denotation, identity, rtol=0, atol=1e-12)


@pytest.mark.parametrize('fixed', [('N',), ('M',), ('M', 'N'), ('absent',), ('N', 'absent'), ('absent', 'M')])
@pytest.mark.parametrize('constraint', [
    '{p} >= 4, 4 - {p} >= 0',
    '({p}) >= 4, 4 - {p} >= 0',
    'M + {p} >= 8',
    '{p} xor {p} >= 0',  # folding the expression must not hide a name in the input
])
def test_fixed_sizes_belong_to_the_verified_program(fixed, constraint):
    witness = (BOUNDARY / 'undeclared-given-expression.mlir').read_text()
    facts = ', '.join(constraint.format(p=name) for name in fixed)
    core = witness.replace('(absent) >= 4, 4 - absent >= 0', facts)
    if 'absent' not in fixed:
        assert compiler.verify(core)
        check_next_identity(core)
        return
    for operation in (lambda: compiler.verify(core),
                      lambda: compiler.compile(core, {'N': ['4'], 'M': ['4']}, lower=False)):
        with pytest.raises(compiler.CompilerError) as refused:
            operation()
        message = str(refused.value)
        assert '<marble>:4:' in message and 'absent' in message and 'parameter' in message
        assert 'declare' in message and not is_compiler_fault(message)
        check_next_identity()


@pytest.mark.parametrize('case,targets,subject,advice', [
    ('empty targets', {'N': [], 'M': ['4']}, 'N', r'(give|supply|provide|specify|pass|set|use).*size'),
    ('empty module', {}, 'marble.program', r'(add|include|supply|provide|insert|write).*marble.program'),
    ('bits', {'N': ['17'], 'M': ['1']}, '17', r'(increase|raise|larger|smaller|reduce|lower)'),
    ('negative', {'N': ['-1'], 'M': ['4']}, '-1', r'(nonnegative|non-negative|natural number|decimal digits)'),
])
def test_request_rejections_identify_what_to_correct(case, targets, subject, advice):
    core = (BOUNDARY / 'empty-module.mlir').read_text() if case == 'empty module' else FIXED_TARGET
    budget = math.Budget(number_bits=2) if case == 'bits' else None
    with pytest.raises(compiler.CompilerError) as refused:
        compiler.compile(core, targets, budget=budget, lower=False)
    check_next_identity()
    message = str(refused.value)
    assert subject in message and not is_compiler_fault(message)
    assert '<marble>:' in message or '--target' in message, message
    assert re.search(advice, message, re.IGNORECASE), message


@pytest.mark.skipif(not MARBLEC.exists(), reason=f'no marblec at {MARBLEC}')
@pytest.mark.parametrize('file,targets', [('empty-module.mlir', {}), ('fixed-target.mlir', {'N': ['-1'], 'M': ['4']})])
def test_native_request_diagnostics_agree_in_the_driver_and_python(file, targets, tmp_path):
    path = BOUNDARY / file
    options = [f'-p={name}={v}' for name, values in targets.items() for v in values]
    run = subprocess.run([str(MARBLEC), '--no-lower', '-o', str(tmp_path), *options, str(path)],
                         capture_output=True, text=True, timeout=30)
    with pytest.raises(compiler.CompilerError) as refused:
        compiler.compile(path.read_text(), targets, lower=False)
    assert run.returncode == 1
    assert run.stderr.rstrip() == str(refused.value).rstrip()
    assert not list(tmp_path.iterdir())
