"""Compiling a program written in Python (marble.python.program): the result's alpha, counts, bound and circuit, the
same as the compiler gives for the program's MARBLE text; lists of sizes; limits as keywords; a size with no circuit is
a refusal in the result; MARBLE's warnings are Python warnings."""
import json
import warnings
from fractions import Fraction
from pathlib import Path

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum._native.math import ExactExpressions
from marble_quantum.python.exact import Exact
from marble_quantum.python.printer_programs import program_text
from marble_quantum.syntax import core_mlir
from python_programs import library_of, load, program_of, refusal

ROOT = Path(__file__).resolve().parent.parent.parent
TFIM = ROOT / 'eval' / 'programs' / 'tfim_ring.mb'


@pytest.fixture(scope='module')
def tfim(tmp_path_factory):
    """The transverse-field Ising ring, printed as Python from its MARBLE text."""
    text = program_text(marble.parse_file(TFIM), 'tfim', library_of)
    return load(tmp_path_factory.mktemp('tfim'), text).tfim


def _written(path, targets, consts):
    """The least-alpha headline and its circuit, as the compiler gives them for the MARBLE text."""
    core = core_mlir.program(marble.check_file(path))
    report, files, _, failed = compiler.compile(core, targets, consts)
    assert not failed
    report = json.loads(report)
    head = next(r for r in report['frontier'] if r.get('headline') in ('least α', 'both'))
    circuit = next(c for c in report['circuits'] if c.get('headline') in ('least α', 'both'))
    return head, circuit, dict(files)


def test_the_python_form_compiles_as_the_marble_text_does(tfim):
    result = tfim.compile(n=8, J=1, h=Fraction(1, 2))
    head, circuit, files = _written(TFIM, {'n': ['8']}, {'J': '1', 'h': '1/2'})
    assert isinstance(result.alpha, Exact) and result.alpha == 4 * marble.sqrt(5)
    assert result.alpha == Exact(None, ExactExpressions().parse(head['alpha']['at'][0]))
    written = circuit['afterPasses']   # the counts of the file written
    assert (result.t_count, result.rotation_count, result.qubits, result.gate_count) == \
           (written['t'], written['r'], written['qubits'], written['gates'])
    assert result.alpha_lower_bound == Fraction(17, 2) and result.alpha_lower_bound <= result.alpha
    assert result.circuit().qasm() == files[circuit['file']]
    assert result.refusal is None


def test_the_circuit_is_openqasm_3_that_qiskit_reads(tfim):
    from qiskit import qasm3  # a test dependency: qiskit reads the OpenQASM 3 text
    text = tfim.compile(n=3, J=1, h=1).circuit().qasm()
    assert text.startswith('OPENQASM 3.0;')
    assert qasm3.loads(text).num_qubits > 0


def test_a_list_of_sizes_gives_a_list_of_results_in_order(tfim):
    results = tfim.compile(n=[4, 8], J=1, h=Fraction(1, 2))
    assert [r.alpha for r in results] == [2 * marble.sqrt(5), 4 * marble.sqrt(5)]
    single = tfim.compile(n=4, J=1, h=Fraction(1, 2))
    assert (results[0].t_count, results[0].gate_count) == (single.t_count, single.gate_count)


def test_a_value_that_depends_on_a_size_and_an_exact_value(tfim):
    result = tfim.compile(n=8, J=lambda n: 1 / n, h=marble.sqrt(2))
    assert result.alpha == 1 + 8 * marble.sqrt(2)


def test_a_limit_is_a_keyword_and_a_size_with_no_circuit_is_a_refusal_in_the_result(tfim):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        result = tfim.compile(n=8, J=1, h=Fraction(1, 2), circuit_gates=10)
    assert result.refusal is not None and 'circuit_gates' in result.refusal
    assert 'there is no circuit at this size' in refusal(result.circuit).message
    assert result.gate_count > 10                 # the counts of the realization are still reported
    assert any('circuit_gates' in str(w.message) for w in seen)   # MARBLE's warning, as a Python warning
    assert 'takes a nonnegative integer' in refusal(lambda: tfim.compile(n=8, J=1, h=1, circuit_gates=-1)).message


def test_counts_not_known_at_a_size_are_none_in_a_result_that_says_why(tmp_path):
    """Past the fixed precision of a count's power the compiler reports the counts at that size as unknown: the result
    holds None for each and its refusal says why, as for any size with no circuit; never a traceback."""
    p = program_of(tmp_path, 'return [[marble.sqrt(i + j + 1) for j in range(2 ** n)] for i in range(2 ** n)]')
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        result = p.compile(n=600)
    assert (result.t_count, result.rotation_count, result.qubits, result.gate_count) == (None, None, None, None)
    assert result.alpha is not None and result.alpha == result.alpha
    assert result.refusal is not None and 'no values at n = 600' in result.refusal
    assert 'there is no circuit at this size' in refusal(result.circuit).message
    assert 't_count=None' in repr(result) and 'no values at n = 600' in repr(result)
    assert any('no values at n = 600' in str(w.message) for w in seen)


def test_a_report_value_that_is_unknown_is_none_in_the_result():
    """Every value the report gives at a size (alpha, its lower bound, each count) may be `unknown` there."""
    from marble_quantum.python.result import Result
    unknown = {'at': ['unknown']}
    result = Result({'frontier': [{'headline': 'both', 'alpha': unknown, 'lo': unknown, 't': unknown, 'r': unknown,
                                   'qubits': unknown, 'gates': unknown}],
                     'circuits': [{'headline': 'both', 'file': None, 'refusal': 'no values at n = 9'}]}, {})
    assert (result.alpha, result.alpha_lower_bound, result.t_count, result.gate_count) == (None, None, None, None)
    assert result.refusal == 'no values at n = 9' and 'no values at n = 9' in repr(result)
    known = Result({'frontier': [{'headline': 'both', 'alpha': {'at': ['2']}, 't': {'at': ['3']}, 'r': {'at': ['0']},
                                  'qubits': {'at': ['5']}, 'gates': {'at': ['7']}}], 'circuits': []}, {})
    assert (known.alpha, known.t_count, known.rotation_count, known.qubits, known.gate_count) == (2, 3, 0, 5, 7)
    # no circuit was written (the report lists none): the printed result says so, its counts known or not
    assert repr(known) == ("Result(alpha=2, t_count=3, rotation_count=0, qubits=5, gate_count=7, "
                           "refusal='no circuit was written at this size')")


def test_a_result_with_no_circuit_prints_why_beside_its_counts(tfim):
    """A size with no circuit keeps its counts, and the printed result says why there is no circuit and how to get
    one: nobody has to know to ask for `.refusal`."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = tfim.compile(n=8, J=1, h=Fraction(1, 2), circuit_gates=10)
        written = tfim.compile(n=8, J=1, h=Fraction(1, 2))
    assert result.gate_count > 10 and result.refusal in repr(result) and 'compile(..., circuit_gates=' in repr(result)
    assert written.refusal is None and 'refusal' not in repr(written)


def test_a_warning_about_the_whole_program_points_at_its_name(tmp_path):
    """The compiler's warning that a size has no circuit is about the program, not about a line of it: it is shown at
    the program's name in its `def`, never at the module's first line."""
    p = program_of(tmp_path, 'return [[(i == j) * (i + 1) for j in range(2 ** n)] for i in range(2 ** n)]')
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        p.compile(n=3, circuit_gates=1)
    (shown,) = [str(w.message) for w in seen if 'no circuit at n = 3' in str(w.message)]
    lines = shown.splitlines()
    at = next(k for k, line in enumerate(lines) if line.lstrip().startswith('-->'))
    assert lines[at].endswith('.py:8:5')
    assert lines[at + 2].endswith('| def p(n: marble.Size):') and lines[at + 3].endswith('|     ^')


FACTORIAL = ('return [[(i == j) * math.prod(j + k for k in range(m)) + (i == math.prod(j + k for k in range(m)) % N) '
             'for j in range(N)] for i in range(N)]')


def test_the_selection_of_least_alpha_times_cost_is_the_results_cheapest(tmp_path):
    """The compiler selects two block encodings: of least alpha (the Result) and of least alpha times cost. Where they
    differ the second is the Result's `cheapest`, with its own counts and circuit, and the printed Result shows it."""
    p = program_of(tmp_path, FACTORIAL, 'N: marble.Size, m: marble.Size')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')   # the per-value loader's warnings: not this test's
        result = p.compile(N=2, m=2)
    cheapest = result.cheapest
    assert cheapest is not result and cheapest.cheapest is cheapest
    assert (result.alpha, cheapest.alpha) == (6, 10)
    assert cheapest.t_count + cheapest.rotation_count < result.t_count + result.rotation_count
    assert cheapest.alpha * (cheapest.t_count + cheapest.rotation_count) < \
        result.alpha * (result.t_count + result.rotation_count)
    assert cheapest.circuit().qasm() != result.circuit().qasm() and 'OPENQASM 3' in cheapest.circuit().qasm()
    assert repr(result) == (f'Result(alpha=6, t_count={result.t_count}, rotation_count={result.rotation_count}, '
                            f'qubits={result.qubits}, gate_count={result.gate_count}, cheapest={cheapest!r})')
    assert repr(cheapest) == (f'Result(alpha=10, t_count={cheapest.t_count}, rotation_count={cheapest.rotation_count}, '
                              f'qubits={cheapest.qubits}, gate_count={cheapest.gate_count})')
    one = program_of(tmp_path, 'return [[(i == j) * 1 for j in range(2 ** n)] for i in range(2 ** n)]').compile(n=3)
    assert one.cheapest is one and 'cheapest' not in repr(one)


def test_the_cheapest_result_is_read_from_the_reports_other_selected_row():
    from marble_quantum.python.result import Result

    def row(headline, alpha, t):
        return {'headline': headline, 'alpha': {'at': [alpha]}, 't': {'at': [t]}, 'r': {'at': ['0']},
                'qubits': {'at': ['5']}, 'gates': {'at': ['7']}}
    refused = {'headline': 'least α', 'file': None, 'refusal': 'no circuit at n = 9: too many gates'}
    counted = {'t': 2, 'r': 0, 'qubits': 4, 'gates': 6}
    result = Result({'frontier': [row('least α', '2', '900'), row(None, '3', '50'), row('least α·(T + R)', '4', '3')],
                     'circuits': [refused, {'headline': 'least α·(T + R)', 'file': 'c.qasm', 'afterPasses': counted}]},
                    {'c.qasm': 'OPENQASM 3.0;'})
    assert (result.alpha, result.t_count, result.refusal) == (2, 900, 'no circuit at n = 9: too many gates')
    assert (result.cheapest.alpha, result.cheapest.t_count, result.cheapest.refusal) == (4, 2, None)
    assert result.cheapest.circuit().qasm() == 'OPENQASM 3.0;'
    assert repr(result) == ("Result(alpha=2, t_count=900, rotation_count=0, qubits=5, gate_count=7, "
                            "refusal='no circuit at n = 9: too many gates', "
                            "cheapest=Result(alpha=4, t_count=2, rotation_count=0, qubits=4, gate_count=6))")
    both = Result({'frontier': [row('both', '2', '3')], 'circuits': []}, {})
    assert both.cheapest is both


def test_a_result_heading_both_ladders_reads_the_circuit_each_ladder_wrote_instead():
    """Under a gate budget the circuit of a result that heads both ladders may not be written at a size; each ladder
    then writes the next result of its own, and the report has two circuits, each named by its ladder, beside the one
    row headed by both. The Result is the least-alpha ladder's circuit and `cheapest` the other's, each with the alpha
    of the result it wrote. (Before, neither circuit was read: the Result said no circuit was written.)"""
    from marble_quantum.python.result import Result
    row = {'headline': 'both', 'alpha': {'at': ['3']}, 't': {'at': ['56']}, 'r': {'at': ['2']},
           'qubits': {'at': ['14']}, 'gates': {'at': ['94']}}

    def written(headline, file, alpha, gates):
        return {'headline': headline, 'file': file, 'refusal': None,
                'afterPasses': {'t': 0, 'r': 16, 'qubits': 5, 'gates': gates},
                'writtenInstead': {'realization': 'entry loader', 'alpha': alpha, 'alphaExact': alpha}}
    result = Result({'frontier': [row], 'circuits': [written('least α', 'a.qasm', '6', 69),
                                                    written('least α·(T + R)', 'c.qasm', '12', 56)]},
                    {'a.qasm': 'OPENQASM 3.0; // a', 'c.qasm': 'OPENQASM 3.0; // c'})
    assert (result.alpha, result.gate_count, result.refusal) == (6, 69, None)
    assert result.circuit().qasm() == 'OPENQASM 3.0; // a'
    cheapest = result.cheapest
    assert cheapest is not result and cheapest.cheapest is cheapest
    assert (cheapest.alpha, cheapest.gate_count, cheapest.refusal) == (12, 56, None)
    assert cheapest.circuit().qasm() == 'OPENQASM 3.0; // c'
    # one ladder writes a result and the other none: the Result is written, its cheapest is the refusal
    refused = {'headline': 'least α·(T + R)', 'file': None, 'refusal': 'no circuit at N = 4: too many gates'}
    one = Result({'frontier': [row], 'circuits': [written('least α', 'a.qasm', '6', 69), refused]},
                 {'a.qasm': 'OPENQASM 3.0; // a'})
    assert (one.alpha, one.refusal) == (6, None)
    assert one.cheapest.refusal == 'no circuit at N = 4: too many gates'


def test_an_integer_input_compiles_with_its_value(tmp_path):
    p = program_of(tmp_path, 'return [[(i == (j + shift) % 2 ** n) * 1 for j in range(2 ** n)] for i in range(2 ** n)]',
                   'n: marble.Size, shift: marble.Integer')
    result = p.compile(n=3, shift=-1)
    assert result.alpha == 1 and result.circuit().qasm().startswith('OPENQASM 3.0;')


def test_a_size_outside_the_domain_is_refused_at_the_require(tmp_path):
    p = program_of(tmp_path, 'marble.require(n >= 2)\nreturn [[(i == j) * 1 for j in range(2 ** n)] for i in '
                             'range(2 ** n)]')
    err = refusal(lambda: p.compile(n=1))
    assert err.code == 'domain' and err.located().line == 9


def test_a_value_that_makes_a_denominator_or_a_logarithm_zero_is_a_located_warning(tmp_path):
    """Where a passed value makes a denominator or a logarithm's argument 0, MARBLE's total arithmetic gives its value
    and the compile warns, located in the .py file: the value is the compiler's const, a case reached only with it."""
    p = program_of(tmp_path, 'return [[(i == j) / rate + marble.log(rate - 1/2) * (i == j) for j in range(2 ** n)] for '
                             'i in range(2 ** n)]', 'n: marble.Size, rate: marble.Number')
    for rate, convention in ((0, '"s / 0 = 0"'), (Fraction(1, 2), '"log 0 = 0"')):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter('always')
            result = p.compile(n=2, rate=rate)
        reached = [str(w.message) for w in seen if convention in str(w.message) and 'reaches' in str(w.message)]
        assert reached and 'with the values given' in reached[0], [str(w.message) for w in seen]
        assert f'{tmp_path}' in reached[0] and ':9:' in reached[0]       # the program's line in the .py file
        assert result.circuit().qasm().startswith('OPENQASM 3.0;')


@pytest.mark.parametrize('conditional, brackets', [
    ('2 if i == j else 1', '(i == j) * 2 + (i != j) * 1'),
    ('2 if i == j else (1 if i == (j + 1) % N else 0)', '(i == j) * 2 + (i != j) * (i == (j + 1) % N)'),
    ('(3 if i % 2 == 0 else 5) * (i == j)', '((i % 2 == 0) * 3 + (i % 2 != 0) * 5) * (i == j)'),
])
def test_a_conditional_entry_compiles_as_its_bracket_spelling_does(tmp_path, conditional, brackets):
    """`a if c else b` is `(c) * a + (not c) * b` to the compiler, as it is by MARBLE's definition: the same block
    encoding and counts, and no entry built value by value."""
    results = []
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        for entry in (conditional, brackets):
            p = program_of(tmp_path, f'N = 2 ** n\nreturn [[{entry} for j in range(N)] for i in range(N)]')
            results.append(p.compile(n=10))
    written, spelled = ((r.alpha, r.t_count, r.rotation_count, r.qubits, r.gate_count) for r in results)
    assert written == spelled
    assert not [str(w.message) for w in seen if 'per-value loader' in str(w.message)]
    assert results[0].refusal is None
