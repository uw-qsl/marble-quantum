"""The fuzzer's obligations oracle (tools/fuzzing/obligation_checks.py): each of its four checks on a hand-made
bad case, each with a finding of its own signature, and the same checks silent on the programs the pass gets right."""
import json
import sys

import pytest

import marble_quantum as marble
from helpers import ROOT
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

sys.path.insert(0, str(ROOT / 'tools'))
from fuzzing import obligation_checks as oc  # noqa: E402
from fuzzing.findings import describe, signature  # noqa: E402
from fuzzing.oracles import Choices, Finding, Report, run  # noqa: E402

DIV = 'param N >= 1\n[| 1 / (i - j) | i, j : Range N |]\n'          # witnessed at N = 1, hit at every size
GUARDED = 'param N >= 1\n[| [i != j] / (i - j) | i, j : Range N |]\n'  # proved, no hit
SHIFT = 'param n >= 0\n[| [i == (j << (1 - n))] | i, j : Range 2 |]\n'


PASS = compiler.obligations  # the pass itself, whatever a test has put in its place


def real(source: str) -> str:
    return PASS(core_mlir.program(marble.check_source(source, '<fuzz>')))[0]


def forged(monkeypatch, source: str, change):
    """The pass as it is, with `change` applied to each obligation of its report (a pass with one of the four bugs)."""
    data = json.loads(real(source))
    for o in data['obligations']:
        change(o)
    monkeypatch.setattr(compiler, 'obligations', lambda *a, **k: (json.dumps(data), '', False))


def check(source: str) -> Report:
    report = Report()
    oc.obligations(marble.check_source(source, '<fuzz>'), report)
    return report


def finding(source: str) -> Finding:
    with pytest.raises(Finding) as caught:
        check(source)
    return caught.value


# ---------------------------------------------------------------- the checks are silent when the pass is right

@pytest.mark.parametrize('source', [DIV, GUARDED, SHIFT, 'param N >= 1\n[| i * j | i, j : Range N |]\n',
                                    'param N >= 1\ntable st : Range 3 -> Value = (1, 2, 1)\n[| st[i - j + 1] | i, j : Range N |]\n'])
def test_the_real_pass_passes_every_check(source):
    assert check(source).reached.get('obligations', 0) >= 1


def test_the_oracle_is_part_of_a_run():
    report = Report()
    run(DIV, Choices(), report)
    assert report.reached.get('obligations', 0) >= 1 and report.outcome == 'checked'


# ---------------------------------------------------------------- (a) no crash, the same bytes twice

def test_a_report_that_changes_between_two_runs_is_a_finding(monkeypatch):
    answers = iter([('{"guards": [], "obligations": []}', '', False),
                    ('{"guards": [], "obligations": [ ]}', '', False)])
    monkeypatch.setattr(compiler, 'obligations', lambda *a, **k: next(answers))
    assert finding(DIV).head == 'the report is not the same bytes in two runs'


def test_a_pass_that_fails_on_a_checked_program_is_a_finding(monkeypatch):
    def fails(*a, **k):
        raise compiler.CompilerError('<marble>:1:1: error: something unexpected')
    monkeypatch.setattr(compiler, 'obligations', fails)
    assert finding(DIV).head.startswith('the obligations pass fails on a checked program')


def test_a_refusal_within_a_budget_is_not_a_finding(monkeypatch):
    def refuses(*a, **k):
        raise compiler.CompilerError('<marble>:1:1: error: a polynomial has 9 terms, more than 3 nodes (the budget)')
    monkeypatch.setattr(compiler, 'obligations', refuses)
    check(DIV)


# ---------------------------------------------------------------- (b) a site with hits is never proved

def test_a_site_the_evaluator_hits_that_the_pass_proves_is_a_finding(monkeypatch):
    forged(monkeypatch, DIV, lambda o: o.update(state='proved'))
    f = finding(DIV)
    assert f.head == 'a site the evaluator hits is proved: zero-denominator'


def test_a_hit_is_covered_by_a_position_when_the_shift_is_in_a_bit_pattern(monkeypatch):
    source = 'param n >= 0\n[| (j >> (n - 1)) & 1 | i, j : Range 2 |]\n'
    check(source)  # the real pass: the position site covers the negative shift
    forged(monkeypatch, source, lambda o: o.update(state='proved'))
    assert finding(source).head.startswith('a site the evaluator hits is proved')


def test_a_proved_site_without_hits_is_fine(monkeypatch):
    check(GUARDED)


# ---------------------------------------------------------------- (c) a witness is a point where the evaluator hits

def test_a_witness_outside_the_domain_is_a_finding(monkeypatch):
    forged(monkeypatch, DIV, lambda o: o.update(witness={'N': '0'}))
    assert finding(DIV).head == 'a witness is outside the domain'


def test_a_witnessed_site_the_evaluator_does_not_hit_is_a_finding(monkeypatch):
    forged(monkeypatch, GUARDED, lambda o: o.update(state='witnessed', witness={'N': '3'}))
    assert finding(GUARDED).head == 'a witnessed site is not hit by the evaluator at its witness'


@pytest.mark.parametrize(('operand', 'code'), [
    ('Y(n)', 'position'),
    ('X(n + 1)', 'position'),
    ('Z(0 - 1)', 'position'),
    ('[| i << (n - 2) | i, j : Qubits n |]', 'shift'),
    ('[| i >> (n - 2) | i, j : Qubits n |]', 'shift'),
])
@pytest.mark.parametrize('factor', ['0', 'n - 1', '[n >= 2] * [q >= 0]', '1'])
def test_a_scale_in_a_sum_guards_an_operand_defined_outside_the_sum(operand, code, factor):
    source = ('param n\nuse pauli(Qubits n)\n'
              f'sum p : Range n, q : Range n. ({factor}) * ({operand} @ Y(q))\n')
    report = json.loads(real(source))['obligations']
    sites = [o for o in report if o['code'] == code]
    assert sites
    at_one = [o for o in sites if o['state'] == 'witnessed' and o['witness'].get('n') == '1']
    assert bool(at_one) == (factor == '1'), report
    assert check(source).reached.get('obligations', 0) >= 1


def test_a_scale_in_an_inner_sum_can_read_an_outer_binder():
    source = ('param n\nuse pauli(Qubits n)\n'
              'sum p : Range n, q : Range n. [p >= 1] * ([| i << (p - 1) | i, j : Qubits n |] @ Y(q))\n')
    report = json.loads(real(source))['obligations']
    shifts = [o for o in report if o['code'] == 'shift']
    assert shifts and all(o['state'] == 'proved' for o in shifts), report
    assert check(source).reached.get('obligations', 0) >= 1


@pytest.mark.parametrize('factor', ['[p < q]', 'if p < q then n else 0',
                                    'if p < q then J0 else 0', 'if q <= p then 0 else J0',
                                    'if p < q then J0 else 0.0', 'if p < q then J0 else 0 / 2',
                                    'if q <= p then q - q else J0'])
def test_a_witness_must_reach_a_scale_that_reads_inner_binders(factor):
    source = ('param n\nconst J0\nuse pauli(Qubits n)\n'
              f'sum p : Range n, q : Range n. ({factor}) * X(n)\n')
    for data in ({}, {'J0': '1'}):
        prog = marble.check_source(source, '<fuzz>')
        report = json.loads(PASS(core_mlir.program(prog), data, bool(data))[0])['obligations']
        positions = [o for o in report if o['code'] == 'position']
        assert positions and all(o['state'] == 'witnessed' for o in positions), report
        for o in positions:
            witness = o['witness']
            n = int(witness['n'])
            assert n >= 2, report
            indices = {name.split('#')[0]: int(value) for name, value in witness.items() if '#' in name}
            assert 0 <= indices['p'] < indices['q'] < n, report
    assert check(source).reached.get('obligations', 0) >= 1


@pytest.mark.parametrize(('factor', 'holds'), [
    ('1 - [p < q]', lambda p, q: q <= p),
    ('2 - 2 * [p < q]', lambda p, q: q <= p),
    ('1 - [p == q]', lambda p, q: p != q),
])
def test_a_complemented_bracket_in_a_sum_guards_by_its_complement(factor, holds):
    # A guard support c - c·[b] (Brackets.h) whose bracket reads the sum's binders: the operand defined outside the sum
    # is reached only where the complement holds for some iteration, which the witness's binders show.
    source = ('param n\nuse pauli(Qubits n)\n'
              f'sum p : Range n, q : Range n. ({factor}) * X(n)\n')
    report = json.loads(real(source))['obligations']
    positions = [o for o in report if o['code'] == 'position']
    assert positions and all(o['state'] == 'witnessed' for o in positions), report
    for o in positions:
        witness = o['witness']
        n = int(witness['n'])
        indices = {name.split('#')[0]: int(value) for name, value in witness.items() if '#' in name}
        assert 0 <= indices['p'] < n and 0 <= indices['q'] < n and holds(indices['p'], indices['q']), report
    assert check(source).reached.get('obligations', 0) >= 1


@pytest.mark.parametrize('binder', ['sum', 'dsum'])
def test_a_scale_binder_is_distinct_from_a_hoisted_comprehensions_row(binder):
    source = ('param n\n'
              f'{binder} q : Range n. [q >= 1] * [| [q == j xor (1 << n)] | q, j : Qubits n |]\n')
    report = json.loads(real(source))['obligations']
    positions = [o for o in report if o['code'] == 'position']
    assert positions and all(o['state'] == 'witnessed' for o in positions), report
    assert all(int(o['witness']['n']) >= 2 for o in positions), report
    assert check(source).reached.get('obligations', 0) >= 1


def test_two_sums_with_the_same_binder_name_keep_their_own_guards():
    source = ('param n\nuse pauli(Qubits n)\n'
              'def A = sum q : Range n. [q == 0] * X(n)\n'
              'sum q : Range n. [q == 1] * (A @ Y(q))\n')
    report = json.loads(real(source))['obligations']
    witnessed = [o['witness'] for o in report if o['code'] == 'position' and o['state'] == 'witnessed']
    assert witnessed and all(int(witness['n']) >= 2 for witness in witnessed), report
    for witness in witnessed:
        assert {int(value) for name, value in witness.items() if name.startswith('q#')} == {0, 1}, report
    assert check(source).reached.get('obligations', 0) >= 1


@pytest.mark.parametrize('other_factor', ['0', '1'])
def test_a_shared_operand_is_reached_if_any_use_reaches_it(other_factor):
    source = ('param n\nuse pauli(Qubits n)\ndef A = X(n)\n'
              'sum q : Range n. 0 * (A @ Y(q))\n'
              f'+ (sum r : Range n. {other_factor} * (Y(r) @ A))\n')
    sites = json.loads(real(source))['obligations']
    positions = [o for o in sites if o['code'] == 'position']
    assert positions
    assert any(o['state'] == 'witnessed' for o in positions) == (other_factor == '1'), sites
    assert check(source).reached.get('obligations', 0) >= 1


# ---------------------------------------------------------------- (d) a refusal names a budget

def test_a_refused_site_that_names_no_budget_is_a_finding(monkeypatch):
    forged(monkeypatch, GUARDED, lambda o: o.update(state='refused', refusal={'kind': 'undecided'}))
    assert finding(GUARDED).head == 'a refused site does not name a budget'


def test_a_refused_site_with_its_budget_passes(monkeypatch):
    forged(monkeypatch, GUARDED, lambda o: o.update(
        state='refused', refusal={'kind': 'out of a resource', 'resource': 'compilation_steps', 'used': 39, 'allowed': 40}))
    check(GUARDED)


# ---------------------------------------------------------------- each failure has its own signature

def test_each_failure_has_its_own_signature(monkeypatch):
    heads = set()
    for source, change in [(DIV, lambda o: o.update(state='proved')),
                           (DIV, lambda o: o.update(witness={'N': '0'})),
                           (GUARDED, lambda o: o.update(state='witnessed', witness={'N': '3'})),
                           (GUARDED, lambda o: o.update(state='refused', refusal={}))]:
        forged(monkeypatch, source, change)
        heads.add(signature(describe(finding(source))))
    assert len(heads) == 4


# ---------------------------------------------------------------- the sizes family: irregular domain constraints

def test_the_sizes_family_checks_and_the_oracle_finds_nothing_on_it():
    """Sizes that are several parameters (Range (a - b)) make the domain more than minima; the oracle's check (c) tests
    each witness with the front end's domain, so a witness outside it is a finding (item 1)."""
    import random

    from fuzzing.families import sizes
    reached = 0
    for seed in range(120):
        report = Report()
        run(sizes(random.Random(seed)), Choices(), report)  # raises Finding on a witness outside the domain
        reached += report.reached.get('obligations', 0)
    assert reached >= 200


def test_a_witness_outside_the_front_ends_domain_is_a_finding(monkeypatch):
    source = 'param a, b\n[| 1 / ((a - b) div 2) | i, j : Range (a - b) |]\n'
    forged(monkeypatch, source, lambda o: o.update(witness={'a': '0', 'b': '0'}) if o['state'] == 'witnessed' else None)
    assert finding(source).head == 'a witness is outside the domain'
