"""The compiler's and the bindings' soundness findings that the integration corpus
(tests/integration_cases) does not hold, each with its neighbours: Python ints past the bits budget converted
exactly both ways, and a Fraction's bad
denominator refused; a candidate a budget cut is recorded and warned of; a parameter is log-scale only
where N is decided at least 2^p (d^L at d = 1 must not be taken so, where α would be called bounded); a quotient is nonzero only where its
numerator and its denominator are (1/(1/(i - j)) must not be proved); an angle no file writes is a refusal at its size, not the
compilation's; an int64 literal's neighbours within int64."""
import json
import re
import sys
from fractions import Fraction

import pytest

from selection_coverage import stage_step_limits
import native_override  # noqa: F401  (MARBLE_NATIVE first)
import marble_quantum as marble
from marble_quantum._native import compiler, math as M
from marble_quantum.compiler_errors import is_compiler_fault
from marble_quantum.syntax import core_mlir


@pytest.mark.parametrize('x', [3 ** 100_000, -(3 ** 100_000), 1 << 20_000_000, (1 << 64) + 1, -(1 << 63) - 1])
def test_an_int_is_converted_exactly_both_ways(x):
    assert int(M.Integer(x)) == x
    assert M.Rational(Fraction(1, x)).as_fraction() == Fraction(1, x)


def test_a_fractions_bad_denominator_is_refused():
    class Bad(Fraction):
        @property
        def denominator(self):
            return 0
    with pytest.raises(ValueError):
        M.Rational(Bad(1, 2))


def compiled(source: str, targets: dict, budget=None, strict=False, lower=False) -> tuple[dict, bool]:
    prog = marble.check_source(source)
    args = [core_mlir.program(prog), {k: [str(v)] for k, v in targets.items()}, {}, strict, False, lower]
    report, _, _, failed = compiler.compile(*args, *([budget] if budget else []))
    return json.loads(report), failed


def test_a_candidate_a_budget_cut_is_warned_of():
    """A recipe stopped at its limit (Budget::attempt_steps, a sixteenth of the work the program spends at the default: no
    number of steps fixed for all programs) is recorded and warned of, an error under --strict, and the
    compilation goes on (the fallbacks are no recipes); the default budget stops none."""
    source = open(native_override._ROOT / 'tests' / 'programs' / 'corpus' / 'L11.mb').read()
    target = {'n': 2}
    default, failed = compiled(source, target, strict=True)
    assert not default['selectionNotFinished'] and not failed
    limit = max(1, default['work']['steps'] // 16)
    budget = M.Budget(attempt_steps=limit)
    report, failed = compiled(source, target, budget)
    assert any(entry['reason'] == 'attempt_steps' for entry in report['selectionNotFinished'])
    assert not failed
    assert any(w['code'] == 'selection' and 'attempts stopped' in w['message'] for w in report['warnings'])
    assert compiled(source, target, budget, strict=True)[1]  # an error under --strict


def test_a_value_priced_from_a_failed_part_is_no_value():
    """L05 at a work of 700 must not report an internal price mismatch: the Valuer must not memoize a value made with a failed
    part's 0 in it and price later candidates from it. At that budget it compiles or the guard refuses it, never an
    internal error (tests/test_meter_guard.py sweeps every program's budgets so)."""
    source = open(native_override._ROOT / 'tests' / 'programs' / 'corpus' / 'L05.mb').read()
    try:
        compiled(source, {'N': 4}, M.Budget(**stage_step_limits(700)))
    except compiler.CompilerError as e:
        assert not is_compiler_fault(str(e)) and 'of work (the budget)' in str(e), str(e)


@pytest.mark.parametrize('source, point', [
    ('param d\nparam L\n[| L * [i == j] | i, j : Range (d ^ L) |]\n', {'d': 1, 'L': 2}),
    ('param n\nparam m\n[| sqrt(i.1 + 1.0) * [i == j] | i, j : Range n * Qubits (n * m) |]\n', {'n': 5, 'm': 0}),
])
def test_a_parameter_is_log_scale_only_where_decided(source, point):
    head = compiled(source, point)[0]['frontier'][0]
    assert head['alphaPolylog']['verdict'] != 'yes' or not head['efficient']


def test_log_scale_where_decided():
    head = compiled('param d >= 2\nparam L\n[| L * [i == j] | i, j : Range (d ^ L) |]\n', {'d': 2, 'L': 2})[0]['frontier'][0]
    assert head['alphaPolylog']['verdict'] == 'yes'


@pytest.mark.parametrize('body, site, states', [
    ('1 / (1 / (i - j))', '1 / (1 / (i - j))', {'witnessed'}),
    ('log(1 / (i - j)) * [i == j]', 'log(1 / (i - j))', {'witnessed'}),
    ('[i != j] * (1 / (1 / (i - j)))', '1 / (1 / (i - j))', {'proved', 'undecided'}),  # the guard reads i - j alone
])
def test_a_quotient_is_nonzero_where_both_its_parts_are(body, site, states):
    prog = marble.check_source(f'param n\n[| {body} | i, j : Qubits n |]\n')
    report = json.loads(compiler.obligations(core_mlir.program(prog), {}, False, False, True)[0])
    found = [o['state'] for o in report['obligations'] if o['site'] == site]
    assert found and found[0] in states, report['obligations']


def test_an_unwritable_angle_is_refused_at_its_size():
    """A zero the exact decider does not decide, in an angle: refused at lowering, never written. The square roots'
    (sqrt((sqrt(2) + sqrt(3))^2 - 5 - 2 * sqrt(6)), the test's program) and a
    cube root's ((2^(1/3) + 1)^3 - ..., then (b^t)^k = b^(t·k)) are decided; an identity of logs of numbers that
    are no rationals, log(2π) = log 2 + log π, is not."""
    report, failed = compiled('[| sqrt(log(2 * pi) - log(2) - log(pi)) + [i == j] | i, j : Qubits 1 |]\n', {},
                              lower=True)
    assert not failed
    refused = [c for c in report['circuits'] if c['refusal']]
    assert refused and all('cannot write an exact angle' in c['refusal'] for c in refused)
    assert any(w['code'] == 'lowering' for w in report['warnings'])
    for decided in ('sqrt((sqrt(2) + sqrt(3))^2 - 5 - 2 * sqrt(6))', 'sqrt((2^(1/3) + 1)^3 - 3 * 2^(2/3) - 3 * 2^(1/3) - 3)'):
        report, failed = compiled(f'[| {decided} + [i == j] | i, j : Qubits 1 |]\n', {}, lower=True)
        assert not failed and not [c for c in report['circuits'] if c['refusal']], decided


def test_an_int64_literals_neighbours():
    prog = marble.check_source('param n\n[| [i != 9223372036854775807] * [j != -9223372036854775808] * (1 / (i - j)) '
                               '| i, j : Qubits n |]\n')
    report = json.loads(compiler.obligations(core_mlir.program(prog), {}, False, False, True)[0])
    assert report['obligations']


@pytest.mark.parametrize('n, refused', [(2, True), (3, True), (4, True), (5, False), (6, False)])
def test_a_formula_binders_extent_is_a_size_the_target_must_give(n, refused):
    """A Σ over Range (2^n − n²) inside a comprehension is a size the program writes: at n = 3 (−1) the closed form of
    the sum must not be extrapolated (α = −4 would be an internal error); every such size is checked at the target.
    """
    source = ('param n\n[| (sum k : Range (2^n - n * n). (i + k + 1)) * [i == j] + [i == j + 1] '
              '| i, j : Range (n + 1) |]\n')
    if refused:
        with pytest.raises(compiler.CompilerError, match='outside the program'):
            compiled(source, {'n': n})
    else:
        assert not compiled(source, {'n': n})[1]


@pytest.mark.parametrize('body, site', [
    ('(sum k : Range (n - m). k + 1) * (1 / (n - m)) * [i == j]', '1 / (n - m)'),
    ('(prod k : Range (n - m). 1 + 0 * k) * (1 / (n - m)) * [i == j]', '1 / (n - m)'),
])
def test_a_formula_binders_extent_bounds_the_witnesses(body, site):
    """n − m ≥ 1 on the domain (the Σ's extent): 1/(n − m) is never witnessed at n = m."""
    prog = marble.check_source(f'param n, m\n[| {body} | i, j : Range n |]\n')
    report = json.loads(compiler.obligations(core_mlir.program(prog), {}, False, False, True)[0])
    found = [o['state'] for o in report['obligations'] if o['site'] == site]
    assert found and found[0] != 'witnessed', report['obligations']


@pytest.mark.parametrize('entries, polylog', [('(1.0, 2.0)', True), ('(1/3, 5/7)', True), ('(1.0, 2.0^n)', False),
                                              ('(1.0, 1.0 * n)', False)])
def test_a_value_table_is_fixed_only_where_every_entry_is(entries, polylog):
    """A lookup of a Value table whose entries read no parameter is a fixed value (α polylog yes, as the eval's
    weights); one with an entry 2.0^n is not (α 2^n was called polylog and bounded)."""
    source = f'param n\ntable w : Range 2 -> Value = {entries}\n[| [i == j] * w[1] | i, j : Qubits n |]\n'
    head = compiled(source, {'n': 3})[0]['frontier'][0]
    assert (head['alphaPolylog']['verdict'] == 'yes') == polylog, head['alphaPolylog']


# ---- the domain's exponents, the size-scale parameters, the lowering's work, the fallback's wording

EXPONENT = 'param n, m\n[| (m + 1) * [i == j] | i, j : Qubits n |] kron [| [i == j] | i, j : Range (2^(n - m) + m) |]\n'
HAND = ('module {\n  marble.program "m >= 0, n >= 0" {\n    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : '
        '!marble.matrix<["2^(0 - m + n) + 1"], ["2^(0 - m + n) + 1"]>\n    marble.return %0 : '
        '!marble.matrix<["2^(0 - m + n) + 1"], ["2^(0 - m + n) + 1"]>\n  }\n}\n')


def test_the_core_domain_holds_the_constraints_the_minima_do_not_imply():
    """The front end writes each irregular constraint after the minima, as written: the core's canonical sizes can
    weaken one (2 * 2^(n - m) is 2^(n - m + 1)), so only the domain keeps it."""
    for source, constraint in [(EXPONENT, '0 - m + n >= 0'),
                               ('param n, m\n[| [i == j] | i, j : Range (2 * 2^(n - m)) |]\n', '0 - m + n >= 0'),
                               ('param n, m\n[| [i == j] | i, j : Range (n - m) |]\n', '0 - m + n >= 1')]:
        text = core_mlir.program(marble.check_source(source))
        assert f', {constraint}' in text.split('marble.program')[1].split('{')[0], text


@pytest.mark.parametrize('n, m, refused', [(1, 3, True), (2, 3, True), (3, 3, False), (4, 1, False)])
def test_a_target_past_a_powers_exponent_is_outside_the_domain(n, m, refused):
    """n - m >= 0 from 2^(n - m), whether the domain states it (the front end's) or only the sizes do (a program
    written in the dialect, HAND): n < m must not compile, nor a size of 2^(-2) + 1 read as 1."""
    for text in [core_mlir.program(marble.check_source(EXPONENT)), HAND]:
        args = [text, {'n': [str(n)], 'm': [str(m)]}, {}, False, False, False]
        if refused:
            with pytest.raises(compiler.CompilerError, match='outside the program'):
                compiler.compile(*args)
        else:
            assert not compiler.compile(*args)[3]


@pytest.mark.parametrize('order', [['100000', '4'], ['4', '100000']])
def test_a_size_that_runs_out_of_work_leaves_the_others_theirs(order):
    """M = 100000 spends the whole work left evaluating its loader's values; M = 4's circuit is written whichever
    target comes first (lowered after it, it had none left)."""
    source = 'param M\n[| (sum k : Range M. sqrt(i * k + 2)) * [i == j] | i, j : Range 4 |]\n'
    report, _, _, failed = compiler.compile(core_mlir.program(marble.check_source(source)), {'M': order}, {}, False,
                                            False, True, M.Budget(**stage_step_limits(200_000)))
    written = {json.loads(report)['targets'][c['target']]['M']: not c.get('refusal') for c in json.loads(report)['circuits']}
    assert written == {'4': True, '100000': False} and not failed, written


def test_a_size_past_the_work_in_its_layout_declines_it_alone():
    """The counts, passes and layout run in the lowering's scope: just past the work there, the size declines alone; a
    "cannot write a layout" refusal must not fail the whole compilation."""
    source = 'param n\n[| (((i * i * i) mod 7) + 1) * [i == j] | i, j : Qubits n |]\n'
    text = core_mlir.program(marble.check_source(source))
    for work in range(15_000, 26_000, 250):
        try:
            compiler.compile(text, {'n': ['2', '6']}, {}, False, False, True, M.Budget(**stage_step_limits(work)))
        except compiler.CompilerError as err:
            assert 'layout' not in str(err) and 'internal' not in str(err), (work, str(err))


@pytest.mark.parametrize('source, words', [
    # m <= n - 1 on the domain, so T + R = 2^w(m) < 2m <= 2 log2 N: only not proved polylog
    ('param n, m\n[| (((i * i * i) mod 7) + 1) * [i == j] | i, j : Range m |] kron [| [i == j] | i, j : Range (n - m) |] '
     'kron [| [i == j] | i, j : Qubits n |]\n', 'not proved polylog'),
    # 2^w(2^n) = N: not polylog
    ('param n\n[| (((i * i * i) mod 7) + 1) * [i == j] | i, j : Qubits n |]\n', ', not polylog'),
])
def test_a_fallbacks_warning_says_not_polylog_only_where_decided(source, words):
    """The fallback's "not polylog" is a claim: made where its T + R is decided superpolylog on the domain, else "not
    proved polylog"."""
    targets = {'n': 4, 'm': 2} if 'param n, m' in source else {'n': 4}
    report = compiled(source, targets)[0]
    messages = [w['message'] for w in report['warnings'] if w['code'] == 'fallback']
    assert messages and all(words in m for m in messages), messages
    # and what a fallback means: a route that is efficient, or that no rule or construction covers the piece yet
    assert all('an efficient route' in m or 'No rewrite rule or construction covers this piece yet' in m
               for m in messages), messages


# ---- every type the program writes constrains the domain, a table's and a library's too


def test_a_tables_index_type_constrains_the_domain(tmp_path):
    """Every type the program writes. A table's index type and a library's type argument must be checked with
    their constraints recorded: Range (1^(n - m) + 1) has the constant size 2, so n - m >= 0 comes from nowhere else,
    and check must not witness 1/(n - m + 1) at m = 1, n = 0, outside the domain."""
    (tmp_path / 'tl.mb').write_text('library tl(R)\ntable w : R -> Value = (1.0, 2.0)\n'
                                    'def D(c) = [| c * w[0] * [i == j] | i, j : Range 2 |]\n')
    program = tmp_path / 'p.mb'
    program.write_text('param n, m\nuse tl(Range (1^(n - m) + 1))\nD(1 / (n - m + 1))\n')
    checked = marble.check_file(str(program), lib_dirs=[str(tmp_path)])
    assert '0 - m + n >= 0' in checked.domain().describe()
    text = core_mlir.program(checked)
    assert ', 0 - m + n >= 0' in text.split('marble.program')[1].split('{')[0], text
    report = json.loads(compiler.obligations(text, {}, False, False, True)[0])
    assert all(o['state'] != 'witnessed' for o in report['obligations']), report['obligations']
    with pytest.raises(marble.MarbleError, match='domain'):
        checked.domain().check({'n': 0, 'm': 1})


@pytest.mark.parametrize('source, targets, most', [
    ('param n, m\n[| [i == j] | i, j : Range (n + m) |]\n', {'n': 2, 'm': 1}, 10_000),
    ('param n, m\n[| [i == j] | i, j : Range ((2 * n + n^m) * (m + n^((n + 3)^3))) |]\n', {'n': 2, 'm': 1}, 100_000),
    ('param n\n[| (n - 1) / 2 * [i == j] | i, j : Qubits n |]\n', {'n': 4}, 10_000),
    ('param N\n[| 2 * [i == j] - [i == (j + 1) mod 2^N] - [j == (i + 1) mod 2^N] | i, j : Qubits N |]\n', {'N': 2},
     100_000),
    ('param n\n[| [i == j] * (n - 2) * (4 * j + n - 1) | i, j : Qubits n |]\n', {'n': 4}, 50_000),
])
def test_a_pinned_sigma1_runs_no_witness_search(source, targets, most):
    """sigma_1 pinned by a lower bound equal to an upper bound (an identity's 1, a circulant's supremum, a diagonal's
    last entry) leaves the witnesses' Ritz bounds nothing to find: they must not run anyway (the identity on Range (n + m) is one),
    and a comparison of one size with itself, [2^n - 1 == 2^n - 1], must be folded so the diagonal's last entry is
    sigma_1. Work, not time."""
    report = compiled(source, targets)[0]
    head = report['frontier'][0]
    assert report['work']['steps'] < most, report['work']
    assert head['verdicts']['tight']['verdict'] == ['yes'], head['verdicts']


def test_a_target_written_twice_is_one_size():
    """-p n=2,02,002 names size 2 three times: targets are read once, so one file per size is written
    and kept by value."""
    text = core_mlir.program(marble.check_source('param n\n[| [i == j] | i, j : Qubits n |]\n'))
    report, files, _, failed = compiler.compile(text, {'n': ['2', '02', '002', '3']}, {}, False, False, True)
    assert [t['n'] for t in json.loads(report)['targets']] == ['2', '3'] and not failed
    assert sorted(name for name, _ in files if not name.endswith('.unitary.qasm')) == ['n=2.qasm', 'n=3.qasm']


@pytest.mark.parametrize('domain, message', [
    ('n >= 0, m >= 0, 0 - m + n >= 0', "the target m = 3, n = 1 is outside the program's domain: 0 - m + n is -2 there, and "
                                      "the domain needs 0 - m + n >= 0"),
])
def test_a_declared_constraint_names_itself_when_a_target_is_outside(domain, message):
    """A target outside a constraint the domain declares is refused naming it (every
    constraint read "cannot size a shape" where it could not be evaluated)."""
    text = ('module {\n  marble.program "' + domain + '" {\n    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : '
            '!marble.matrix<["2^n"], ["2^n"]>\n    marble.return %0 : !marble.matrix<["2^n"], ["2^n"]>\n  }\n}\n')
    with pytest.raises(compiler.CompilerError, match='outside the program'):
        compiler.compile(text, {'n': ['1'], 'm': ['3']}, {}, False, False, False)
    try:
        compiler.compile(text, {'n': ['1'], 'm': ['3']}, {}, False, False, False)
    except compiler.CompilerError as err:
        assert message in str(err), str(err)


# A phase diagonal's coefficient past the bits budget is read by its
# 2-adic form, so the angles at n = 2^25 and 2^100 are its odd part's residues, here 5·3^n mod 2^(5 − i) for bit i,
# checked against Python's pow; there must be no "no values" or lowering refusal.
@pytest.mark.parametrize('n', [2 ** 25, 2 ** 25 + 1, 2 ** 100 + 3])
def test_a_phase_coefficient_past_the_bits_budget_has_its_residues(n):
    source = 'param n\n[| phase(5 * 3^n * 2^n * i, 2^(n + 5)) * [i == j] | i, j : Qubits 3 |]\n'
    report, failed = compiled(source, {'n': n}, lower=True)
    assert not failed and report['circuits'][0]['refusal'] is None, report['circuits']
    def turns(text):  # a multiple of pi as written, 'pi*7/16', in turns of 2 pi
        parts = re.fullmatch(r'pi(?:\*(\d+))?(?:/(\d+))?', text)
        return Fraction(int(parts[1] or 1), 2 * int(parts[2] or 1))
    phases = [a for a in report['circuits'][0]['angles'] if a['gate'] == 'p']
    want = sorted(Fraction(5 * pow(3, n, 2 ** (5 - i)) % 2 ** (5 - i), 2 ** (5 - i)) for i in range(3))
    assert sorted(turns(a['written']) for a in phases) == want
