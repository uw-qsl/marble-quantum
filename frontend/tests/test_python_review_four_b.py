"""Decorator regression tests for exact values, budgets, source defaults and witnesses."""
import json
import os
import subprocess
import sys
import tracemalloc
import warnings
from decimal import Decimal

import pytest

import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError
from python_programs import load

MINIMA = dict(value_size=1, number_bits=1000, text_size=1, compilation_steps=1, unfolded_program_size=1)


def quietly(run):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return run()


def compiled(source: str, consts=None, **limits):
    """The command line's compile of a MARBLE text at n = 2 (test_cli._compiled): (report, diagnostics, failed)."""
    from marble_quantum._native import compiler
    from marble_quantum._native.math import Budget, _set_budget_option
    from marble_quantum.syntax import core_mlir
    budget = Budget()
    for name, limit in limits.items():
        _set_budget_option(budget, name, str(limit))
    core = core_mlir.program(marble.check_source(source))
    report, _, diagnostics, failed = compiler.compile(core, {'n': ['2']}, consts or {}, lower=False, budget=budget)
    return json.loads(report), diagnostics, failed



@pytest.mark.parametrize('door', ['input', 'module value', 'module table entry', 'compile', 'fraction text'])
def test_a_decimal_past_number_bits_is_refused_before_its_digits_are_made(tmp_path, door):
    # Decimal('1e1000000') is a few bytes; its exact value is 10^(10^6), 3.3 million bits, past number_bits = 1000.
    # Entered (value_entry), it must be refused naming number_bits before the integer is made: peak under 1 MB.
    # (Today: matrix answers, the Fraction and its 10^6-digit text made first; 1e7 takes 29 s, 1e8 does not finish.)
    module = load(tmp_path, 'import marble_quantum as marble\nfrom decimal import Decimal\nfrom fractions import '
                            'Fraction\n'
                            '\nC = Decimal("1e1000000")\n'
                            'W = [Decimal("1e1000000"), 1]\n\n@marble.program\ndef p(x: marble.Number):\n'
                            '    return x\n\n@marble.program\ndef q():\n    return C\n\n@marble.program\ndef r():\n'
                            '    return W[0]\n\n@marble.program\ndef s():\n    return Fraction("1e1000000")\n')
    run = {'input': lambda: module.p.matrix(x=Decimal('1e1000000'), **MINIMA),
           'module value': lambda: module.q.matrix(**MINIMA),
           'module table entry': lambda: module.r.matrix(**MINIMA),
           'compile': lambda: module.p.compile(x=Decimal('1e1000000'), **MINIMA),
           'fraction text': lambda: module.s.matrix(**MINIMA)}[door]
    module.p.matrix(x=1)  # the measured call enters a value after the frontend's lazy imports
    tracemalloc.start()
    try:
        with pytest.raises(MarbleError, match='number_bits'):
            quietly(run)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 1_000_000, peak


@pytest.mark.parametrize('exponent', ['1000000', '-1000000'])
def test_a_decimal_default_is_read_under_the_program_calls_budget(tmp_path, exponent):
    module = load(tmp_path, f'''
        from decimal import Decimal
        import marble_quantum as marble

        class UnconvertedDecimal(Decimal):
            def as_integer_ratio(self):
                raise AssertionError('the default was converted before its bits check')

        @marble.program
        def p(x: marble.Number = UnconvertedDecimal('1e{exponent}')):
            return x
    ''')
    with pytest.raises(MarbleError, match='number_bits'):
        module.p.matrix(number_bits=1000)
    assert module.p.matrix(x=7, number_bits=1000)[0][0] == 7



_DENEST = 'sqrt(3.0 + 2.0 * sqrt(2.0)) - 1.0 - sqrt(2.0)'   # exactly 0: sqrt(3 + 2 sqrt 2) = 1 + sqrt 2


def checked(source: str, **limits):
    """compile's decision of a MARBLE text's obligations (the binding matrix() uses), without compiling: (the site's
    diagnostics, whether one is an error)."""
    from marble_quantum._native import compiler
    from marble_quantum._native.math import Budget, _set_budget_option
    from marble_quantum.syntax import core_mlir
    budget = Budget()
    for name, limit in limits.items():
        _set_budget_option(budget, name, str(limit))
    core = core_mlir.program(marble.check_source(source))
    _, text, failed = compiler.obligations(core, {}, True, False, False, budget, True)
    return [line for line in text.splitlines() if 's / 0 = 0' in line], failed


@pytest.mark.parametrize('limit', [1, 3, 30])
def test_a_closed_zero_cut_by_decision_steps_is_refused_naming_it(limit):
    # [i == j] / (that) reaches s/0 at every point: with room it is an error ("reaches the convention"); with the
    # exact decision cut, the outcome is the budget's: an error naming decision_steps, never a warning "not proved"
    # (with which the program compiles: today, exit 0)
    source = f'param n >= 1\n[| [i == j] / ({_DENEST}) | i, j : Range n |]\n'
    site, failed = checked(source)
    assert failed and site and 'reaches the convention' in site[0], site
    site, failed = checked(source, decision_steps=limit)
    assert failed and site and all('decision_steps' in line for line in site), site


def test_a_const_whose_check_is_cut_by_decision_steps_names_it():
    # c = 0^(that) is 0^0 = 1, read with room; with decision_steps = 1 the const reader's refusal names the budget
    # (its `refused` branch), never "is not decided exactly" (its `undecided` branch, for a value no budget can decide)
    src = 'param n >= 1\nconst c\n[| [i == j] * c | i, j : Range n |]\n'
    value = '0^(sqrt(3 + 2*sqrt(2)) - 1 - sqrt(2))'
    _, diagnostics, failed = compiled(src, {'c': value})
    assert not failed, diagnostics
    with pytest.raises(Exception) as refused:
        _, diagnostics, failed = compiled(src, {'c': value}, decision_steps=1)
        assert not failed, diagnostics
    assert 'decision_steps' in str(refused.value) and 'not decided exactly' not in str(refused.value)


def test_an_undecided_const_reports_its_convention():
    src = 'param n >= 1\nconst c\n[| [i == j] * c | i, j : Range n |]\n'
    with pytest.raises(Exception, match='not decided exactly') as refused:
        compiled(src, {'c': '0^im'})
    assert 'decision_steps' not in str(refused.value)



_ZEROS = ['0', '1 - 1', 'exp(log(3)) - 3', 'phase(1, 2) + 1']


@pytest.mark.parametrize('zero', _ZEROS)
def test_a_const_denominator_that_is_exactly_zero_has_one_verdict_in_every_spelling(zero):
    # 1 / c with c's value exactly 0: the site reaches s/0 with the values given, whatever the spelling of 0
    _, diagnostics, _ = compiled('param n >= 1\nconst c\n[| [i == j] / c | i, j : Range n |]\n', {'c': zero})
    assert 'reaches the convention "s / 0 = 0"' in diagnostics, (zero, diagnostics)


@pytest.mark.parametrize('exponent, reached', [('0', False), ('exp(log(3)) - 3', False),
                                               ('-1', True), ('exp(log(3)) - 4', True)])
def test_a_const_exponent_of_zero_is_decided_by_its_exact_sign(exponent, reached):
    # 0^c: c exactly 0 (0^0 = 1) proves c >= 0, no diagnostic; c exactly negative reaches the negative power of 0
    _, diagnostics, _ = compiled('param n >= 1\nconst c\n[| [i == j] * 0^c | i, j : Range n |]\n', {'c': exponent})
    if reached:
        assert 'reaches the convention' in diagnostics, (exponent, diagnostics)
    else:
        assert 'negative power of 0' not in diagnostics, (exponent, diagnostics)



@pytest.mark.parametrize('body', [
    '[[(i == j) / (marble.root_of_unity(1, 2) + 1) for j in range(2)] for i in range(2)]',    # closed: refused today
    '[[(i == j) / (marble.root_of_unity(i, 2) + 1) for j in range(2)] for i in range(2)]',    # at i = 1
    '[[(i == j) / (marble.root_of_unity(i + j, 2) + 1) for j in range(2)] for i in range(2)]',  # at i + j = 1
])
def test_an_exactly_zero_denominator_has_one_verdict_whatever_reads_the_point(tmp_path, body):
    # phase(1, 2) = -1: each denominator is 0 at a point the program as written reaches (Python raises there):
    # compile and matrix refuse each alike, as they refuse the closed and the Size spellings
    p = load(tmp_path, f'import marble_quantum as marble\n\n@marble.program\ndef p():\n    return {body}\n').p
    for run in (p.compile, p.matrix):
        with pytest.raises(MarbleError, match='reaches the convention'):
            quietly(run)



def test_a_conditional_only_reads_the_denominator_in_its_selected_branch(tmp_path):
    p = load(tmp_path, """
        import marble_quantum as marble

        @marble.program
        def p():
            return [[1 / (marble.root_of_unity(i + j, 2) + 1) if i == j else 0
                     for j in range(2)] for i in range(2)]
    """).p
    p.compile()
    assert [[entry.value.rational() for entry in row] for row in p.matrix()] == [
        [Decimal("0.5"), 0], [0, Decimal("0.5")]]


@pytest.mark.parametrize('limits', [{}, {'compilation_steps': 1}, {'text_size': 1}])
@pytest.mark.parametrize('body, k', [('(2 ** k) % 3', -1), ('1 / (k - 1)', 1)])
def test_matrix_never_answers_where_python_does_not_whatever_the_budget(tmp_path, body, k, limits):
    # Python: 0.5 % 3 = 0.5, and 1/0 raises; MARBLE's conventions give 0. compile refuses at every budget; matrix
    # refuses too (the refusal may name the budget), and never returns MARBLE's 0 as the program's value
    p = load(tmp_path, 'import marble_quantum as marble\n\n@marble.program\ndef p(k: marble.Integer):\n    return '
                       f'{body}\n').p
    with pytest.raises(MarbleError):
        quietly(lambda: p.compile(k=k, **limits))
    with pytest.raises(MarbleError):
        quietly(lambda: p.matrix(k=k, **limits))



def test_a_default_is_never_read_from_a_text_newer_than_the_code_that_ran(tmp_path):
    # Python runs an unchecked-hash .pyc of text A (0.10000000000000000), the file now holding text B
    # (0.10000000000000001: the same float, the same length). A's default is 1/10 and 1 / (10 x - 1) is MARBLE's
    # 1/0 = 0; B's would be 10^16. The value read must be A's, or refused: never 10^16.
    import importlib.util
    import py_compile
    a = ('import marble_quantum as marble\n\n@marble.program\ndef p(x: marble.Number = 0.10000000000000000):\n'
         '    return 1 / (10 * x - 1)\n')
    path = tmp_path / 'stale_default.py'
    path.write_text(a)
    py_compile.compile(str(path), cfile=importlib.util.cache_from_source(str(path)),
                       invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
    path.write_text(a.replace('0.10000000000000000', '0.10000000000000001'))
    child = (f'import sys, warnings\nsys.path.insert(0, {str(tmp_path)!r})\n'
             'warnings.simplefilter("ignore")\n'
             'from marble_quantum.diagnostics import MarbleError\n'
             'try:\n    import stale_default\n    print(stale_default.p.matrix()[0][0])\nexcept MarbleError:\n    print("refused")\n')
    out = subprocess.run([sys.executable, '-c', child], capture_output=True, text=True, timeout=100,
                         env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    assert out.stdout.strip() in ('0', 'refused'), (out.stdout, out.stderr[-800:])



_IR = '''!m = !marble.matrix<["2"], ["2"]>
module {
  marble.program "n >= 1" {
    marble.table @w2 : scalar ["2"] = ["7","11"]
    %0 = marble.comp "i", "j" (#marble.scalar<"@w2{INDEX}">) : !m
    marble.return %0 : !m
  }
}
'''


@pytest.mark.parametrize('index', ['1 / 2', 'sqrt(2.0) / 2', 'sqrt(2.0) / 4 + 1 / 2'])
def test_a_lookup_at_an_index_that_is_no_integer_is_witnessed_in_every_spelling(index):
    # each index lies strictly between 0 and 2 and is no integer, so every point reaches "a lookup outside its table"
    # (reaches(): a fraction is no index): witnessed for each, as for 1/2; never "no point of the search reaches it"
    from marble_quantum._native import compiler
    report, _, _ = compiler.obligations(_IR.replace('INDEX', index), {}, False, False, True, None, False)
    lookup = next(o for o in json.loads(report)['obligations'] if o['code'] == 'lookup')
    assert lookup['state'] == 'witnessed', lookup


@pytest.mark.parametrize('exponent', [10 ** 7, -(10 ** 7)])
def test_exact_operations_check_a_decimal_before_making_its_digits(exponent):
    value = Decimal((0, (1,), exponent))
    tracemalloc.start()
    try:
        with pytest.raises(MarbleError, match='number_bits'):
            marble.pi + value
        assert tracemalloc.get_traced_memory()[1] < 1_000_000
    finally:
        tracemalloc.stop()


def test_a_factory_may_read_a_float_default_held_by_python_after_import(tmp_path):
    module = load(tmp_path, """
        import marble_quantum as marble

        def make():
            @marble.program
            def p(x: marble.Number = 1/4):
                return x
            return p
    """)
    from fractions import Fraction
    assert module.make().matrix()[0][0] == Fraction(1, 4)
