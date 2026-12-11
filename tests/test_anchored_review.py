"""Cases of the anchored routes:
`c << p` with a literal c of non-adjacent bits, a kron whose later operands carry a Jordan-Wigner string and a
kron of three operands, and Faulhaber totals whose weights are polynomials of degree 2 and 3 with a parameter in the
coefficients, each compiled and simulated against the dense denotation.

Run against a build of the extension with MARBLE_NATIVE=<build>/bindings/_native*.so (conftest)."""
import json

import pytest

import marble_quantum as marble
from circuit_compare import every_circuit_matches
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir


def best_of(text, params):
    prog = core_mlir.program(marble.check_source(text))
    report, _, _, _ = compiler.compile(prog, {k: [str(v)] for k, v in params.items()}, {}, False, False, False)
    return json.loads(report)['frontier'][0]


def matches(text, params, anchored=True):
    """Every circuit of the headline and of the anchored results against the denotation; returns the headline's report
    (`anchored`: some circuit of an anchored realization was simulated)."""
    report, _ = every_circuit_matches(text, params, require='anchored' if anchored else None)
    return report['frontier'][0]


@pytest.mark.parametrize('literal,shift,n', [(5, 'r', 2), (5, 'r', 3), (2, 'r', 3), (3, 'r', 3), (9, 'r', 2), (6, 'r', 3)])
def test_a_literal_of_several_bits_flips_each_bit(literal, shift, n):
    text = (f'param n >= 1\n[| sum r : Range n. [i == j xor ({literal} << {shift})] | i, j : Qubits (n + {literal.bit_length()}) |]\n')
    best = matches(text, {'n': n})
    assert abs(float(best['alpha']['decimal'][0]) - n) < 1e-9


def test_a_literal_of_far_apart_bits_is_read():
    """(2^20 + 1) << r flips r and r + 20: two bits, a window of two qubits, however far apart."""
    text = 'param n >= 1\n[| sum r : Range n. [i == j xor ((1048577) << r)] | i, j : Qubits (n + 20) |]\n'
    best = best_of(text, {'n': 3})
    assert 'anchored' in best['realization'], best['realization']
    assert abs(float(best['alpha']['decimal'][0]) - 3) < 1e-9


def test_a_literal_past_64_bits_is_declined():
    text = ('param n >= 1\n[| sum r : Range n. [i == j xor ((18446744073709551617) << r)] | i, j : Qubits (n + 65) |]\n')
    best = best_of(text, {'n': 2})
    assert 'anchored' not in best['realization'], best['realization']


def test_a_literal_at_the_edge_of_63_and_64_bits():
    """(2^62 + 1) << r (63 bits) flips r and r + 62: read, two qubits; (2^63 + 1) << r has 64 bits and is declined (the
    pattern is read as a signed 64-bit number); 2^63 alone is declined the same way."""
    base = 'param n >= 1\n[| sum r : Range n. [i == j xor (({literal}) << r)] | i, j : Qubits (n + {width}) |]\n'
    read = best_of(base.format(literal=2 ** 62 + 1, width=63), {'n': 3})
    assert 'anchored' in read['realization'], read['realization']
    for literal in (2 ** 63 + 1, 2 ** 63):
        declined = best_of(base.format(literal=literal, width=64), {'n': 3})
        assert 'anchored' not in declined['realization'], (literal, declined['realization'])


JW = '[| (-1)^parity(j & ((1 << {p}) - 1)) * bit(j, {p}) * [i == j xor (1 << {p})] | i, j : Qubits {w} |]'


def jw(p, w):
    return JW.format(p=p, w=w)


def test_a_kron_whose_second_operand_carries_a_string():
    """X on a register of n qubits tensored with a fermion operator c_1 on two: the string sits in the higher operand."""
    text = ('param n >= 1\nsum r : Range n. [| [i == j xor (1 << r)] | i, j : Qubits n |] kron ' + jw(1, 2) + '\n')
    matches(text, {'n': 2})
    matches(text, {'n': 3})


def test_a_kron_of_three_operands():
    text = ('param n >= 1\nsum r : Range n. [| [i == j xor (1 << r)] | i, j : Qubits n |] kron ' + jw(1, 2) + ' kron ' +
            jw(0, 1) + '\n')
    matches(text, {'n': 2}, anchored=False)
    matches(text, {'n': 3}, anchored=False)


@pytest.mark.parametrize('weight,params', [('p * p + n', {'n': 3}), ('p * p + n * p + 1', {'n': 4}),
                                           ('p * p * p + 2', {'n': 4}), ('n * p + 1', {'n': 5}),
                                           ('p * p + n * n', {'n': 2})])
def test_faulhaber_totals_of_polynomial_weights(weight, params):
    text = f'param n >= 1\nuse pauli(Qubits n)\nsum p : Range n. ({weight}) * Z(p)\n'
    n = params['n']
    best = matches(text, params)
    want = sum(eval(weight, {'p': p, 'n': n}) for p in range(n))
    assert abs(float(best['alpha']['decimal'][0]) - want) < 1e-9 * want
