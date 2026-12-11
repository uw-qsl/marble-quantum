"""The oracle counts hits: the evaluator counts each convention of the table that it applies, by
site and convention, at the points where the site's path condition holds; each corpus program records its hits in
tests/ledger/oracle_hits.tsv (frontend/tests/oracle_hits.py writes it), an eval-like program none. Fault `oracle-no-hits`
(the evaluator counts nothing) is caught by the comparison."""
from collections import Counter

import pytest

import marble_quantum as marble
from marble_quantum import faults
from oracle_hits import PROGRAMS, corpus_hits, recorded, rows


def hits(source: str, **params) -> Counter:
    """The hits of a program at the parameter values, by (line:column, convention); the file's name left out."""
    prog = marble.check_source(source, 'p.mb')
    point = params or {p: prog.domain().minima.get(p, 0) for p in prog.parameters}
    got = marble.evaluate_with_doubles(prog, point, {}).hits
    return Counter({(where.removeprefix('p.mb:'), convention): n for (where, convention), n in got.items()})


def only(source: str, **params) -> dict:
    return dict(hits(source, **params))


# ---------------------------------------------------------------- the record

def test_the_corpus_hits_are_the_recorded_ones():
    assert rows(corpus_hits()) == recorded()


def test_the_record_is_not_empty_and_covers_the_conventions_the_corpus_reaches():
    conventions = {line.split('\t')[2] for line in recorded()}
    assert {'zero-denominator', 'log-zero', 'div-zero', 'mod-zero', 'phase-zero', 'negative-shift', 'position',
            'zero-base-negative-power', 'lookup-outside'} <= conventions


def test_an_eval_like_program_reaches_no_convention():
    """E01 to E07 are evaluation-shaped blocks: they reach none."""
    reaching = {line.split('\t')[0] for line in recorded()}
    assert not any(name.startswith('revision4/E0') for name in reaching)
    assert len(list((PROGRAMS / 'revision4').glob('E0*.mb'))) == 7


# The other half, that a site with hits is never proved, is test_a_site_with_hits_is_never_proved in
# test_obligations_audit.py: it compares this record with the pass's report.


def test_the_evaluator_counts_nothing_under_the_fault(monkeypatch):
    """What the fault does, directly: the same program, counting nothing."""
    source = 'param N >= 1\n[| 1 / (i - j) | i, j : Range N |]\n'
    assert only(source, N=3) == {('2:4', 'zero-denominator'): 3}
    monkeypatch.setattr(faults, 'ACTIVE', frozenset({'oracle-no-hits'}))
    assert only(source, N=3) == {}


# ---------------------------------------------------------------- one test per convention

def test_a_division_by_zero_is_counted_at_its_points():
    assert only('param N >= 1\n[| 1 / (i - j) | i, j : Range N |]\n', N=3) == {('2:4', 'zero-denominator'): 3}
    assert only('param N >= 1\n[| 1 / (i + j + 1) | i, j : Range N |]\n', N=3) == {}
    assert only('param N >= 1\ntable w : Range 2 -> Value = (0.5, 0)\n[| 1 / w[i mod 2] | i, j : Range N |]\n',
                N=4) == {('3:4', 'zero-denominator'): 8}  # a Value denominator, a scalar table's entry
    assert only('param N >= 1\n[| 1 / sqrt(i) | i, j : Range N |]\n', N=2) == {('2:4', 'zero-denominator'): 2}


def test_log_zero():
    assert only('param N >= 1\n[| log(i) | i, j : Range N |]\n', N=3) == {('2:4', 'log-zero'): 3}
    assert only('param N >= 1\n[| log(i + 1) | i, j : Range N |]\n', N=3) == {}


def test_a_scalar_bases_negative_power():
    assert only('param N >= 1\ntable w : Range 2 -> Value = (0, 2)\n[| w[i mod 2] ^ (0 - 1) | i, j : Range N |]\n',
                N=2) == {('3:4', 'zero-base-negative-power'): 2}
    assert only('param N >= 1\ntable w : Range 2 -> Value = (1, 2)\n[| w[i mod 2] ^ (0 - 1) | i, j : Range N |]\n',
                N=2) == {}


def test_a_negative_exponent():
    """A negative exponent is the fraction: 2^(n - 3) on n >= 1 is 1/4 at n = 1, no convention; a base that is 0 there
    reaches 1/0 = 0, the zero convention."""
    assert only('param n >= 1\n[| 2 ^ (n - 3) | i, j : Range 2 |]\n', n=1) == {}
    assert only('param n >= 1\n[| (-1) ^ (n - 3) | i, j : Range 2 |]\n', n=1) == {}
    assert only('param n >= 1\n[| (n - 1) ^ (n - 3) | i, j : Range 2 |]\n', n=1) == {
        ('2:5', 'zero-base-negative-power'): 4}  # at the base, (n - 1)
    assert only('param n >= 1\n[| (n - 1) ^ (n - 3) | i, j : Range 2 |]\n', n=2) == {}


def test_div_and_mod_by_zero():
    source = 'param M >= 0\n[| (i div M) * (j mod M) | i, j : Range 2 |]\n'
    assert only(source, M=0) == {('2:5', 'div-zero'): 4, ('2:17', 'mod-zero'): 4}
    assert only(source, M=1) == {}


def test_phase_by_zero():
    assert only('param M >= 0\n[| phase(i, M) | i, j : Range 2 |]\n', M=0) == {('2:4', 'phase-zero'): 4}
    assert only('param M >= 0\n[| phase(i, M) | i, j : Range 2 |]\n', M=3) == {}


def test_a_negative_shift():
    assert only('param n >= 0\n[| [i == (j << (1 - n))] | i, j : Range 2 |]\n', n=2) == {('2:11', 'negative-shift'): 4}
    assert only('param n >= 0\n[| [i == (j >> (n - 1))] | i, j : Range 2 |]\n', n=0) == {('2:11', 'negative-shift'): 4}
    assert only('param n >= 0\n[| [i == (j << n)] | i, j : Range 2 |]\n', n=2) == {}


def test_a_bit_position_outside_the_operands_width():
    """bit(e, k) and a mask 1 << k with e: k past the width of the values e takes (here Range 4: 2 bits)."""
    assert only('[| bit(i, 2) | i, j : Range 4 |]\n') == {('1:4', 'position'): 16}
    assert only('[| bit(i, 1) | i, j : Range 4 |]\n') == {}
    assert only('[| [i == j xor (1 << 2)] | i, j : Range 4 |]\n') == {('1:10', 'position'): 16}
    assert only('[| [i == j xor (1 << 1)] | i, j : Range 4 |]\n') == {}


def test_a_lookup_outside_its_table():
    source = 'param N >= 1\ntable st : Range 3 -> Value = (1, 2, 3)\n[| st[i - j + 1] | i, j : Range N |]\n'
    assert only(source, N=3) == {('3:4', 'lookup-outside'): 2}  # i - j + 1 is -1 at (0, 2) and 3 at (2, 0)
    assert only(source, N=1) == {}


def test_parity_of_a_negative():
    assert only('param N >= 1\n[| parity(i - j) | i, j : Range N |]\n', N=3) == {('2:4', 'negative-parity'): 3}
    assert only('param N >= 1\n[| parity(i + j) | i, j : Range N |]\n', N=3) == {}


# ---------------------------------------------------------------- the path condition

def test_a_guarded_site_is_counted_only_where_its_guard_holds():
    """[i != j] / (i - j) is 0 on the diagonal and reaches no convention there; if p != q then log(q - p) else 0, the
    same. The unguarded forms reach them; the guarded and unguarded denotations differ only by the hits."""
    guarded = 'param N >= 1\n[| [i != j] / (i - j) | i, j : Range N |]\n'
    unguarded = 'param N >= 1\n[| 1 / (i - j) | i, j : Range N |]\n'
    assert only(guarded, N=3) == {}
    assert only(unguarded, N=3) == {('2:4', 'zero-denominator'): 3}
    assert only('param N >= 1\n[| if i != j then log(j - i) else 0 | i, j : Range N |]\n', N=3) == {}
    assert only('param N >= 1\n[| if i == j then 0 else log(j - i) | i, j : Range N |]\n', N=3) == {}
    assert only('param N >= 1\n[| if i == j then log(j - i) else 0 | i, j : Range N |]\n', N=3) == {
        ('2:19', 'log-zero'): 3}


def test_a_bracket_of_the_same_product_guards_a_factor_beside_it():
    assert only('param N >= 1\n[| 2 * [i != j] * (1 / (i - j)) * 3 | i, j : Range N |]\n', N=3) == {}
    assert only('param N >= 1\n[| 2 * [i < j] * (1 / (i - j)) | i, j : Range N |]\n', N=3) == {}
    assert only('param N >= 1\n[| [i <= j] * (1 / (i - j)) | i, j : Range N |]\n', N=3) == {('2:16', 'zero-denominator'): 3}
    # a bracket inside a sum is not in the product of the site
    assert only('param N >= 1\n[| [i != j] + 1 / (i - j) | i, j : Range N |]\n', N=3) == {('2:15', 'zero-denominator'): 3}


def test_a_stencil_reaches_the_zero_outside_its_table_unless_it_has_its_band():
    stencil = 'param N >= 1\ntable st : Range 3 -> Value = (1, 2, 1)\n[| st[i - j + 1] | i, j : Range N |]\n'
    banded = ('param N >= 1\ntable st : Range 3 -> Value = (1, 2, 1)\n'
              '[| [i - j + 1 >= 0 and i - j + 1 < 3] * st[i - j + 1] | i, j : Range N |]\n')
    assert sum(only(stencil, N=4).values()) > 0
    assert only(banded, N=4) == {}
