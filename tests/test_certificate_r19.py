"""The lo (eval ssh_chain_periodic): v·X₀ + w·P with P the exclusive-shifts permutation, every row and
column summing to v + w, so the uniform vector gives lo = |v + w| = σ₁ (Certify's `rowSum`/`colSum`, which the leaf of
the exclusive shifts construction sets to its scale, 1). At v = 1, w = 1/2: lo 3/2 at n = 1, 2 and 100, tight, r = 1."""
import json
from fractions import Fraction
from pathlib import Path

import pytest

import marble_quantum as marble
from certificate_check import check
from marble_quantum._native import compiler
from marble_quantum.report_certificate import certificate_at
from marble_quantum.syntax import core_mlir

ROOT = Path(__file__).resolve().parent.parent


def head(w, sizes):
    prog = marble.check_file(ROOT / 'eval' / 'programs' / 'ssh_chain_periodic.mb')
    text, _, _, _ = compiler.compile(core_mlir.program(prog), {'n': [str(n) for n in sizes]}, {'v': '1', 'w': w},
                                     False, False, False)
    return prog, json.loads(text)['frontier'][0]


@pytest.mark.parametrize('w', ['1/2', '1/4', '3/4'])
def test_the_uniform_vector_of_the_ssh_chain(w):
    sizes = [1, 2, 3]
    prog, best = head(w, sizes)
    check(prog, [{'n': n} for n in sizes], {'v': '1', 'w': w})  # lo ≤ σ₁ ≤ hi against the dense matrix
    want = 1 + float(Fraction(w))
    for value in best['lo']['decimal']:
        assert abs(float(value) - want) < 1e-9 * want, (w, value, want)
    assert best['verdicts']['tight']['verdict'] == ['yes'] * 3  # at each size
    assert best['ratio']['high'] == ['1.000000000'] * 3


def test_the_gate_of_the_ledger_at_n_100():
    _, best = head('1/2', [1, 2, 100])
    assert [float(v) for v in best['lo']['decimal']] == [1.5, 1.5, 1.5]
    assert best['lo']['rule'] == ['the uniform vector of a matrix with constant row and column sums'] * 3


def test_a_negative_weight_has_the_sum_v_plus_w():
    """w = −1/2: v + w = 1/2 whatever the sign, and every bound stays under the dense σ₁."""
    sizes = [1, 2, 3]
    prog, best = head('-1/2', sizes)
    check(prog, [{'n': n} for n in sizes], {'v': '1', 'w': '-1/2'})
    assert all(float(v) <= 0.5 + 1e-9 for v in best['lo']['decimal'])


def test_sums_that_cancel_give_the_bound_zero_not_an_undefined_one():
    """w = −v: the rows and the columns of v·X₀ + w·P sum to 0, and the rule's value is √(|0|·|0|) = 0, a number (the
    certificate keeps a bound only where it is positive, so the headline's lo here is another rule's: the entry's 1 at
    n = 2, 3, unknown at n = 1, where σ₁ = 0). No value of the report, the headline's or the other bounds', is not a
    number or unknown, and each is at most the dense σ₁."""
    sizes = [1, 2, 3]
    prog = marble.check_file(ROOT / 'eval' / 'programs' / 'ssh_chain_periodic.mb')
    check(prog, [{'n': n} for n in sizes], {'v': '1', 'w': '-1'})
    text, _, _, _ = compiler.compile(core_mlir.program(prog), {'n': ['1', '2', '3']}, {'v': '1', 'w': '-1'}, False, False,
                                     False)
    best = json.loads(text)['frontier'][0]
    for k in range(len(sizes)):
        certificate = certificate_at(best, k)
        for bound in [certificate['lo'], *certificate['lo']['also']]:
            value = bound['decimal']
            assert value == 'unknown' or (float(value) >= 0 and float(value) < float('inf')), (bound['rule'], value)
    assert best['lo']['decimal'][0] in ('unknown', '0.000000000')
