"""A budget's refusal is never a compiler fault, and every reader of a compile's failure text tells the two apart by one
predicate (marble.compiler_errors.is_compiler_fault).

A refusal (a budget, an undecided answer, a request outside a target) stops one candidate or one size with its advice;
the optional scope around it absorbs it and the compilation goes on with what remains. A fault the compiler finds in
itself stops the compilation and asks for a report. Calling a refusal a fault turns a compile that succeeds into one
that fails. The dense and table preparations for a 16 x 16 input both exceed the recipe at these settings,
leaving the per-value entry loader. Filing a fault as a refusal lets a wrong result through a test."""
import json
import re
from pathlib import Path

import pytest

from marble_quantum.cli import main
from marble_quantum.compiler_errors import is_compiler_fault

ROOT = Path(__file__).resolve().parent.parent
PERIOD = (-5, 5, -4, 1, -2, -2, 1, -4, 5, -5, -1)  # the table's values repeat with this period
TABLE = 'table t : Range 256 -> Value = ({})\n[| t[16 * i + j] | i, j : Range 16 |]\n'.format(
    ', '.join(str(PERIOD[k % len(PERIOD)]) for k in range(256)))


@pytest.mark.parametrize('recipe', [314, 316])
def test_a_dense_candidate_past_the_recipe_is_cut_and_the_loader_answers(recipe, tmp_path, capsys):
    source = tmp_path / 'dense16.mb'
    source.write_text(TABLE)
    out = tmp_path / 'out'
    code = main(['compile', str(source), '--no-lower', '--budget', f'attempt_steps={recipe}', '--budget', f'decision_steps={recipe}', '-o', str(out)])
    err = capsys.readouterr().err
    assert code == 0, err
    assert 'compiler fault' not in err and not is_compiler_fault(err), err
    report = json.loads((out / 'report.json').read_text())
    [headline] = [point for point in report['frontier'] if point.get('headline') == 'both']
    assert headline['realization'] == 'entry loader⟨per-value loader⟩'
    reasons = {(stop['attempt'], stop['reason']) for stop in report['selectionNotFinished']}
    assert {('dense', 'attempt_steps'), ('diagonal', 'attempt_steps')} <= reasons
    assert 'attempts stopped' in err and 'Raise attempt_steps' in err, err


# A fault as the compiler's one renderer writes it (Dialect/Marble/MarbleDialect.cpp's reportInternalError; its opening
# is pinned by compiler/unittests/CompilePolicyTest.cpp's OnlyAnImplementationErrorIsReportedAsAFault), raw as a
# CompilerError carries it and rendered as the command prints it; a dev build's fork check; and the
# texts that are no fault: a budget's refusal, an undecided answer, a rejected request.
RAW_FAULT = ("<marble>:9:5: error: error.internal: MARBLE found a compiler fault during checking circuit counts. "
             "broken invariant `The circuit keeps 4 qubits where its lemma counts 3` at Lower.cpp:118\n"
             "Your program is not at fault. Please report the smallest program that still shows the fault, its "
             "imports, and this diagnostic.\nMARBLE 0.1.0 (MLIR 23.1.2). Target sizes: N=8. Cost model: t+r.\n")
RENDERED_FAULT = ("error[compiler]: error.internal: MARBLE found a compiler fault during checking circuit counts. "
                  "broken invariant `The circuit keeps 4 qubits where its lemma counts 3` at Lower.cpp:118\n"
                  "Your program is not at fault. Please report the smallest program that still shows the fault, its "
                  "imports, and this diagnostic.\n  --> identity.mb:9:5\n")
DEV_CHECK = ("<marble>:4:9: error: error.internal: MARBLE found a compiler fault during checking normalization forks. "
             "broken invariant `two normal forms of one term, not ≈ (the fork check)` at DriverModes.cpp:148\n"
             "Your program is not at fault. Please report the smallest program that still shows the fault, its "
             "imports, and this diagnostic.\n")
NOT_FAULTS = [
    "<marble>:1:1: error: the work, 313 spent at an LDLᵀ, would pass 314 steps of work (the budget). Raise "
    "attempt_steps to at least 317. Use --budget attempt_steps=317. [out of a resource: attempt_steps: used 313, allowed 314]",
    "<marble>:3:3: error: 'marble.program' op cannot decide an obligation: the sign is not decided [undecided]",
    "<marble>:2:1: error: a second compilation in one MLIR context: compile each program in an MLIR context of its own",
    "error[domain]: a target outside the domain: n = 1 needs n >= 2",
]


@pytest.mark.parametrize('message', [RAW_FAULT, RENDERED_FAULT, DEV_CHECK])
def test_the_predicate_flags_every_form_of_a_fault(message):
    assert is_compiler_fault(message)
    assert is_compiler_fault(message.splitlines()[0])  # a reader that keeps the first line sees it too


@pytest.mark.parametrize('message', NOT_FAULTS)
def test_the_predicate_flags_no_refusal(message):
    assert not is_compiler_fault(message)


# A reader that tests a compile's failure text for the words of a fault by itself (`'internal error' in str(e)`,
# `.startswith('internal error')`, `'error.internal' not in first`) misses what the renderer writes, or files it as a
# refusal; every reader goes through the one predicate instead.
OWN_TEST = re.compile(r"""['"](?:internal error|error\.internal)['"]\s*(?:not\s+)?in\b|"""
                      r"""(?:startswith|find)\(\s*['"](?:internal error|error\.internal)""")
READERS = ['tests', 'tools', 'frontend/tools', 'eval']


def test_every_reader_of_a_failure_goes_through_the_one_predicate():
    own = []
    for folder in READERS:
        for path in sorted((ROOT / folder).rglob('*.py')):
            if path.name == Path(__file__).name:
                continue
            for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
                code = line.split('#', 1)[0]
                if OWN_TEST.search(code):
                    own.append(f'{path.relative_to(ROOT)}:{number}: {line.strip()}')
    assert not own, 'readers that test the words of a fault themselves:\n' + '\n'.join(own)
