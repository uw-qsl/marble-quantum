"""The interfaces beside the compile keep their contracts: the simulator a test reads circuits through, the Python math
API, marblec on MLIR text a person writes, marble-opt's printed text, the test-only reader of the core text, the names
of the circuits a report writes, and the front end's expansion called without the source text. Each check states what
is derived by hand (or by the interface's own documentation) and compares:

  tiny amplitude      the simulator keeps an amplitude of 1e-16 that a written circuit holds: at alpha 1e16 the entry 1
                      of tests/fault_cases/tiny-amplitude.mb (compiler/lib/Circuit/Simulate.cpp's kZero is absolute);
  support budget      simulate_columns with support=1 stops (an error) on a column whose state holds two basis states:
                      a Hadamard's column 0 (Simulate.cpp's "the support budget");
  foreign context     the math API refuses a symbol of another Context (bindings/MathContext.cpp, MathPoly.cpp);
  undeclared given    marblec on MLIR whose `given` names no parameter gives a diagnostic, not an abort
                      (compiler/lib/Compile/Targets.cpp), run in its own process;
  printed text        marble-opt's printing of a circuit whose output has no operand parses back (CircuitOps.cpp);
  core read back      the test-only reader keeps a domain's constraint: a size outside it is refused after the round
                      trip as before (frontend/marble_quantum/syntax/core_mlir_read.py);
  circuit names       two circuits a report writes have two file names (compiler/lib/Entry/CircuitFiles.cpp);
  expansion           a definition's bound variable is not captured when the front end's expand is called without the
                      program's source text (frontend/marble_quantum/expand/defs.py): sum i_1 < 3 of F(i + i_1) with
                      F(x) = sum i < 2 of (x + i) is 6i + 9 by hand.

What does not hold is listed in tests/ledger/interface_faults.tsv, one row per finding (the check, what does not
hold), each naming its fault (tests/ledger/faults.tsv), compared as multisets (tools/expected_failures.py): a finding
no row names fails, and a row no finding matches fails, so a fix removes its rows. Each check runs one small program
(well under a second; the abort and the printed text in a process of their own)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import native_override  # first: MARBLE_NATIVE
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum._native import math as marble_math
from marble_quantum.diagnostics import Sources
from marble_quantum.expand.defs import expand
from marble_quantum.syntax import core_mlir, core_mlir_read
from marble_quantum.syntax.parser import parse_program
from marble_quantum.types.check import check

import expected_failures as E

ROOT = Path(__file__).resolve().parent.parent

LEDGER = E.LEDGERS / 'interface_faults.tsv'
FAULTS = E.LEDGERS / 'faults.tsv'
FAULT_CASES = ROOT / 'tests' / 'fault_cases'
ABORTED = (-6, 134)  # SIGABRT, as a signal or as a shell's exit code


def core(source: str) -> str:
    return core_mlir.program(marble.check_source(source))


def tiny_amplitude() -> list[tuple]:
    report, runs, _ = compiler.simulate_columns(core_mlir.program(marble.check_file(FAULT_CASES /
                                                                                     'tiny-amplitude.mb')),
                                                {}, {}, [0, 1])
    head = json.loads(report)['frontier'][0]
    alpha = float(head['alpha']['decimal'][0])
    entry = alpha * sum((amplitude for row, amplitude in runs[0][2][1] if row == 0), 0j)
    return [] if abs(entry - 1) < 1e-6 else [('entry (0, 1) at alpha 1e16', f'{entry.real:g}, by hand 1')]


def support_budget() -> list[tuple]:
    _, runs, _ = compiler.simulate_columns(core('[| phase(parity(i & j), 2) | i, j : Qubits 1 |]\n'), columns=[0],
                                           support=1)
    held = len(runs[0][2][0]) if runs[0][2] else 0
    return [] if runs[0][3] else [('two basis states at support 1', f'{held} amplitudes and no error')]


def foreign_context() -> list[tuple]:
    one = marble_math.Context(marble_math.Domain.parse('n >= 1'))
    other = marble_math.Context(marble_math.Domain.parse('m >= 1'))
    n, m = one.param('n'), other.param('m')
    calls = {'power': lambda: one.power(m, one.constant(2)), 'substitute': lambda: one.substitute(n, {m: 3}),
             'evaluate': lambda: one.evaluate(n, {m: 4}), 'degree_in': lambda: n.degree_in(m)}
    out = []
    for name, call in calls.items():
        try:
            value = call()
        except (ValueError, TypeError):
            continue
        out.append((f'{name}: a symbol of another context accepted', f'gave {value}'))
    return out


UNDECLARED_GIVEN = r'''
import resource
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
import native_override
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir
core = core_mlir.program(marble.check_source("param N >= 1\n[| [i == j] | i, j : Range N |]\n"))
core = core.replace('marble.program "N >= 1" {', 'marble.program "N >= 1" attributes {given = "missing >= 1"} {')
for operation in (lambda: compiler.verify(core), lambda: compiler.compile(core, {"N": ["2"]}, lower=False)):
    try:
        operation()
    except compiler.CompilerError as err:
        assert "missing" in str(err) and "parameter" in str(err)
        print("refused:", str(err).splitlines()[0])
    else:
        raise AssertionError("undeclared fixed size accepted")
'''


def undeclared_given() -> list[tuple]:
    done = subprocess.run(['perl', '-e', 'alarm 60; exec @ARGV', '--', sys.executable, '-c', UNDECLARED_GIVEN],
                          capture_output=True, text=True, env=native_override.FRONT_END_ENV, cwd=ROOT)
    if done.returncode in ABORTED:
        return [('a given that names no parameter', f'the process aborts (exit {done.returncode})')]
    assert done.returncode == 0 and done.stdout.startswith('refused:'), (done.returncode, done.stdout, done.stderr)
    return []


ZERO_OUTPUT = '''module {
  circuit.circuit @empty {
    %r = circuit.input : !circuit.reg<0>
    "circuit.output"() <{bits = array<i64>}> : () -> ()
  }
}
'''


def printed_text(tmp: Path) -> list[tuple]:
    written = tmp / 'zero-output.mlir'
    written.write_text(ZERO_OUTPUT)
    run = ['perl', '-e', 'alarm 60; exec @ARGV', '--', str(native_override.MARBLE_OPT)]
    first = subprocess.run([*run, str(written)], capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    printed = tmp / 'printed.mlir'
    printed.write_text(first.stdout)
    second = subprocess.run([*run, str(printed)], capture_output=True, text=True)
    if second.returncode != 0:
        return [('a circuit.output of no operand: printed text does not parse back',
                 (second.stderr.strip().splitlines() or [''])[0].split(': error: ')[-1])]
    return []


def core_read_back() -> list[tuple]:
    source = 'param n, m\n[| [i == j] | i, j : Range (2 * 2^(n - m)) |]\n'
    outside = {'n': ['0'], 'm': ['1']}  # n - m = -1: the domain needs n - m >= 0
    out = []
    read_back = core_mlir.program(core_mlir_read.read(core(source)))
    for name, text in (('as written', core(source)), ('read back', read_back)):
        try:
            compiler.compile(text, outside, {}, False, False, False)
        except compiler.CompilerError:
            continue
        out.append((f'{name}: a size outside the domain compiles', 'n = 0, m = 1 (n - m >= 0 lost)'))
    return out


def circuit_names() -> list[tuple]:
    report, _, _ = compiler.simulate_columns(core('[| [i <= j] | i, j : Range 2 |]\n'), columns=[0, 1], frontier=' ')
    files = [c['file'] for c in json.loads(report)['circuits'] if c.get('file')]
    return [(f'{name}: two circuits share one file name', f'{files.count(name)} circuits') for name in
            sorted(set(files)) if files.count(name) > 1]


def expansion() -> list[tuple]:
    text = 'def F(x) = sum i : Range 2. x + i\n[| sum i_1 : Range 3. F(i + i_1) | i, j : Range 2 |]\n'
    want = np.array([[9, 9], [15, 15]], dtype=complex)  # 6i + 9 in every column
    public = marble.evaluate_with_doubles(marble.check_source(text), {}).matrix
    assert np.allclose(public, want), public
    internal = marble.evaluate_with_doubles(check(expand(parse_program(text), Sources())), {}).matrix
    if np.allclose(internal, want):
        return []
    return [('expand without the source text: a bound variable captured', f'{internal.real.tolist()}, by hand '
                                                                          f'{want.real.tolist()}')]


CHECKS = {'tiny amplitude': tiny_amplitude, 'support budget': support_budget, 'foreign context': foreign_context,
          'undeclared given': undeclared_given, 'printed text': printed_text, 'core read back': core_read_back,
          'circuit names': circuit_names, 'expansion': expansion}


@pytest.mark.parametrize('name', sorted(CHECKS))
def test_an_interface_keeps_its_contract_or_its_fault_is_listed(name, tmp_path):
    call = CHECKS[name]
    found = call(tmp_path) if name == 'printed text' else call()
    rows = [(row['check'], row['what does not hold']) for row in E.read_rows(LEDGER) if row['check'] == name]
    observed = [(name, what) for what, _ in found]
    unlisted, gone = E.differences(rows, observed)
    details = dict(((name, what), detail) for what, detail in found)
    message = E.described([(*u, details[u]) for u in unlisted], gone, LEDGER.name)
    assert not message, message


def test_each_row_names_a_check_and_a_known_fault():
    faults = {row['fault'] for row in E.read_rows(FAULTS)}
    for row in E.read_rows(LEDGER):
        assert row['check'] in CHECKS and row['what does not hold'] and row['fault'] in faults, row


def test_an_abort_is_told_from_a_diagnostic_in_a_process_of_its_own():
    done = subprocess.run(['perl', '-e', 'alarm 20; exec @ARGV', '--', sys.executable, '-c',
                           'import resource, os; resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); os.abort()'],
                          capture_output=True)
    assert done.returncode in ABORTED
