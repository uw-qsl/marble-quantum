"""A scale's formula as exact operations (marble_math's ExactScalarForm.cpp):
a finite geometric sum in closed form, its power kept symbolic past the bits budget, so that a target
past 2^64 has α and a decimal and is no refusal; and a scale's phase decided by its form (no gphase(0.0) in the QFT)."""
import json
import math
from fractions import Fraction

import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir


def headline(source, targets):
    prog = marble.check_source(source)
    report, *_ = compiler.compile(core_mlir.program(prog), {p: [str(v)] for p, v in targets.items()}, {}, False,
                                  False, False)
    report = json.loads(report)
    assert not report['refusals'], report['refusals']
    return report['frontier'][0]


def diagonal(scale):
    return f'param n >= 1\n[| [i == j] * ({scale}) | i, j : Range 2 |]\n'


@pytest.mark.parametrize('n', [1, 3, 10, 64, 100])
def test_a_geometric_sum_past_the_bits_budget(n):
    """Σ_{k < 2^n} 0.5^k = 2 − 2^(1 − 2^n): at n = 64 and 100 an expression with a decimal, not a refusal (the sum is
    not expanded term by term past the held budget)."""
    head = headline(diagonal('sum k : Range (2^n). 0.5^k'), {'n': n})
    assert 'sum' not in head['alpha']['expression']
    want = 2 - 2.0 ** (1 - 2 ** n) if n < 10 else 2.0
    assert float(head['alpha']['decimal'][0]) == pytest.approx(want, rel=1e-9)


# (scale, its value at n as an exact Fraction or a float): the closed forms and their neighbours
CASES = [
    ('sum k : Range n. 3 * 2^k', lambda n: Fraction(3 * (2 ** n - 1))),
    ('sum k : Range (n + 1). (1/3)^(2 * k + 1)', lambda n: sum(Fraction(1, 3) ** (2 * k + 1) for k in range(n + 1))),
    ('sum k : Range n. exp(-1.0 * k)', lambda n: sum(math.exp(-k) for k in range(n))),
    ('sum k : Range n. 1^k', lambda n: Fraction(n)),                                   # the ratio 1: a count
    ('sum k : Range n. 2 * exp(0.5 * k + 1)', lambda n: sum(2 * math.exp(0.5 * k + 1) for k in range(n))),
    ('sum k : Range n. k * 2^k', lambda n: Fraction(sum(k * 2 ** k for k in range(n)))),  # not geometric: kept
    # a base 0 (or one 0 at some n): 0^e is 1 at e = 0, else 0, no B^b·(B^a)^k (its closed form read 0)
    ('sum k : Range 3. 0.0^(2 - k)', lambda n: Fraction(1)),
    ('sum k : Range 2. 3 * 0.0^(1 - k)', lambda n: Fraction(3)),
    ('sum k : Range 3. (n - 1.0)^(2 - k)', lambda n: Fraction((n - 1) ** 2 + (n - 1) + 1)),
    # a digit over a growing power: the dividend is 1 at k = 0, 1 and 0 after (a count kept for one piece was
    # read on the next: the sum came out 0)
    ('1 + (sum k : Range 4. ((19 >> k) & 1) div (2 ^ k))', lambda n: Fraction(2)),
    ('1 + (sum k : Range 4. ((19 >> k) & 1) mod (2 ^ k))', lambda n: Fraction(1 + sum(((19 >> k) & 1) % 2 ** k for k in range(4)))),
    ('1 + (sum k : Range 5. ((21 >> k) & 3) div (2 ^ k))', lambda n: Fraction(1 + sum(((21 >> k) & 3) // 2 ** k for k in range(5)))),
]


@pytest.mark.parametrize('scale, value', CASES, ids=[c[0] for c in CASES])
@pytest.mark.parametrize('n', [1, 2, 5])
def test_closed_forms_have_the_sums_values(scale, value, n):
    head = headline(diagonal(scale), {'n': n})
    assert float(head['alpha']['decimal'][0]) == pytest.approx(float(abs(value(n))), rel=1e-9)


@pytest.mark.parametrize('scale', [c[0] for c in CASES[:5]])
def test_closed_forms_read_no_sum(scale):
    assert 'sum' not in headline(diagonal(scale), {'n': 3})['alpha']['expression']


@pytest.mark.parametrize('n', [3, 12, 30, 100])
def test_a_power_of_a_geometric_sum_closes_whatever_its_pairs(n):
    """Σ_{k < 2^n} (1 + 2^-k)^12 = 2^n + Σ_{j=1..12} C(12, j)·(1 − 2^(−j·2^n))/(1 − 2^−j): 13 ratios, the powers of 1/2
    its binomial terms share. alpha is that value and its lower bound the same (a limit on the PAIRS of ratios the
    squarings multiply left the sum to its 2^n points: alpha 4,096 times the sum's at n = 30, no lower bound)."""
    head = headline(diagonal('sum k : Range (2^n). (1 + 0.5^k)^12'), {'n': n})
    points = 2 ** n
    want = points + sum(Fraction(math.comb(12, j)) * (1 - Fraction(1, 2) ** (j * min(points, 4096))) / (1 - Fraction(1, 2) ** j)
                        for j in range(1, 13))
    assert float(head['alpha']['decimal'][0]) == pytest.approx(float(want), rel=1e-9)
    assert head['lo']['decimal'][0] == head['alpha']['decimal'][0]


def test_the_qft_writes_no_zero_phase():
    """arg(1/√(2^n)) is 0 by its form, the scale being exact operations: no gphase(0.0)."""
    prog = marble.check_source('param n\n[| phase(i * j, 2^n) / sqrt(2^n) | i, j : Qubits n |]\n')
    _, files, _, failed = compiler.compile(core_mlir.program(prog), {'n': ['3', '6']}, {}, False, False, True)
    assert not failed
    for name, text in files:
        assert 'gphase(0.0)' not in text, name


@pytest.mark.parametrize('order', [['3', '64'], ['64', '3']])
def test_a_value_past_a_budget_at_one_size(order):
    """Σ_{k < 2^n} 1/(k + 1) has no closed form, and at n = 64 more points than any budget visits: that size is
    reported as the lowering budget's are, its values unknown and no circuit, a warning; the other size's circuit is
    written, in either order (each size is priced in a meter scope of its own, so the first refusal does not spend the
    rest)."""
    prog = marble.check_source(diagonal('sum k : Range (2^n). 1 / (k + 1)'))
    report, files, _, failed = compiler.compile(core_mlir.program(prog), {'n': order}, {}, False, False, True)
    report = json.loads(report)
    assert not failed
    head = report['frontier'][0]
    at = [t['n'] for t in report['targets']]
    big, small = at.index('64'), at.index('3')
    assert head['alpha']['at'][big] == 'unknown' and head['alpha']['at'][small] == '761/280'
    circuits = {c['target']: c for c in report['circuits']}
    assert circuits[big]['file'] is None and 'past a budget' in circuits[big]['refusal']
    assert circuits[small]['file'] == 'n=3.qasm'
    assert [name for name, _ in files] == ['n=3.qasm', 'n=3.unitary.qasm']
    assert any(w['code'] == 'lowering' and 'past a budget' in w['message'] for w in report['warnings'])


@pytest.mark.parametrize('order', [['3', '64'], ['64', '3']])
def test_a_sum_with_a_closed_form_over_a_long_extent_is_that_form(order):
    """Σ_{k < 2^n} 2^k at n = 64 is 2^(2^64) − 1: its closed form, the power kept open, where its 2^64 points are
    past every budget. The size compiles as the small one does: α and its lower bound that value, a circuit, no
    warning."""
    prog = marble.check_source(diagonal('sum k : Range (2^n). 2^k'))
    report, files, _, failed = compiler.compile(core_mlir.program(prog), {'n': order}, {}, False, False, True)
    report = json.loads(report)
    assert not failed
    head = report['frontier'][0]
    at = [t['n'] for t in report['targets']]
    big, small = at.index('64'), at.index('3')
    assert head['alpha']['at'][small] == '255'
    assert head['alpha']['at'][big] == f'-1 + 2^{2**64}'
    assert head['lo']['at'][big] == head['alpha']['at'][big]
    assert sorted(name for name, _ in files) == ['n=3.qasm', 'n=3.unitary.qasm', 'n=64.qasm', 'n=64.unitary.qasm']
    assert report['warnings'] == []
