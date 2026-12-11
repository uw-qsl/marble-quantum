"""A conditional chain over wrap-around shifts costs what the sum of its branches costs.

`if i == (j + c) mod N then a else (if i == j then b else 0)` is the sum a·[i = (j + c) mod N] + b·[i = j] wherever
its conditions exclude each other, which is where N does not divide c. As the sum of its branches under its conditions
the chain's second summand is b·[i ≠ (j + c) mod N]·[i = j]; under the pin [i = j] the other bracket is
[j ≠ (j + c) mod N], which is 1 exactly where no size the compile allows divides c. Two facts carry that, and neither
is a rewrite rule: marble_math decides an equality whose difference is a constant plus multiples of a divisor (here
N·((j + c) div N) − c), and the reader of an entry's factors reads each factor at a pin's value.

The class: chains of depth 2 and 3, shifts of both signs, on Range 2^n and on Range N, the program's own premise
making the conditions exclusive or not (a compile knows its sizes are at least the least one requested, so the premise
matters only below it). Each chain against two spellings of its sum. The entry spelled as a sum of brackets,
[| a·[c1] + b·[c2] + d·[i = j] |]: the same least α. The sum of its branches' matrices nested as the chain nests them,
A + (B + D): the same least α and no more T + R; that is the chain's own overhead, since a chain is the sum
a·[c1] + [not c1]·(b·[c2] + [not c2]·d·[i = j]) and its inner sum stays one operand of the outer one, where the entry
spelled as one sum gives selection all its terms at once (on Range N, where the shifts' circuits differ in cost, that
one sum is grouped more cheaply by a few T and has one more frontier point; on Range 2^n the three agree). At the small
sizes every circuit of the chain's frontier is checked against the matrix Python computes from the conditional.

Run against a build of the extension with MARBLE_NATIVE=<build>/bindings/_native*.so (conftest)."""
import json
from fractions import Fraction

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

A, B, C = Fraction(1, 2), Fraction(2), Fraction(1, 3)


def shift(c: int) -> str:
    return f'(j + {c}) mod N' if c >= 0 else f'(j - {-c}) mod N'


def valuation(c: int) -> int:
    """The exponent of 2 in c != 0."""
    return (c & -c).bit_length() - 1


# (id, the shifts of the chain's conditions in order, the least N and the least n (N = 2^n) at which no two of its
# conditions hold together: N divides no shift and no difference of two)
def chain_case(*shifts: int):
    apart = [c for c in shifts] + [a - b for k, a in enumerate(shifts) for b in shifts[k + 1:]]
    assert all(apart), shifts
    return pytest.param(shifts, max(abs(c) for c in apart) + 1, max(valuation(c) for c in apart) + 1,
                        id=' then '.join(f'{c:+d}' for c in shifts))


CHAINS = [chain_case(1), chain_case(-1), chain_case(2), chain_case(-3),
          chain_case(1, -1), chain_case(-1, 1), chain_case(2, -2), chain_case(1, 2), chain_case(-3, 1)]
WEIGHTS = [A, C]


def chain_entry(shifts) -> str:
    """if i == (j + c1) mod N then a1 else (if i == (j + c2) mod N then a2 else (if i == j then b else 0))"""
    entry = f'if i == j then {B} else 0'
    for c, w in reversed(list(zip(shifts, WEIGHTS))):
        entry = f'if i == {shift(c)} then {w} else ({entry})'
    return entry


def sum_entry(shifts) -> str:
    return ' + '.join([f'{w} * [i == {shift(c)}]' for c, w in zip(shifts, WEIGHTS)] + [f'{B} * [i == j]'])


def nested_matrices(shifts, register: str, least: int):
    """The branches' matrices added as the chain nests them: A + (B + D)."""
    terms = [f'{w} * [i == {shift(c)}]' for c, w in zip(shifts, WEIGHTS)] + [f'{B} * [i == j]']
    power = register == 'power of two'
    head = f'param n >= {least}\n' if power else f'param N >= {least}\n'
    over = 'Range (2^n)' if power else 'Range N'
    defs = ''.join(f'def M{k} = [| {t.replace("N", "(2^n)") if power else t} | i, j : {over} |]\n'
                   for k, t in enumerate(terms))
    body = f'M{len(terms) - 1}'
    for k in reversed(range(len(terms) - 1)):
        body = f'M{k} + ({body})'
    return marble.check_source(head + defs + body + '\n')


def chain_matrix(shifts, size: int) -> np.ndarray:
    """The conditional as Python evaluates it."""
    def entry(i, j):
        for c, w in zip(shifts, WEIGHTS):
            if i == (j + c) % size:
                return w
        return B if i == j else 0
    return np.array([[float(entry(i, j)) for j in range(size)] for i in range(size)])


def program(entry: str, register: str, least: int):
    """On Range 2^n with n >= least, or on Range N with N >= least."""
    if register == 'power of two':
        return marble.check_source(f'param n >= {least}\n[| {entry.replace("N", "(2^n)")} | i, j : Range (2^n) |]\n')
    return marble.check_source(f'param N >= {least}\n[| {entry} | i, j : Range N |]\n')


def least_alpha(prog, point: dict) -> dict:
    """The headline of least α at `point`: α exactly, T + R, whether it is efficient, the realization."""
    targets = {name: [str(value)] for name, value in point.items()}
    text, _, diagnostics, failed = compiler.compile(core_mlir.program(prog), targets, lower=False)
    assert not failed, diagnostics
    report = json.loads(text)
    head = min(report['frontier'], key=lambda m: (float(m['alpha']['decimal'][0]),
                                                  int(m['t']['at'][0]) + int(m['r']['at'][0])))
    return {'alpha': head['alpha']['at'][0], 'cost': int(head['t']['at'][0]) + int(head['r']['at'][0]),
            'efficient': head['efficient'], 'realization': head['realization'], 'warnings': report['warnings']}


def check_every_member(prog, point: dict, matrix: np.ndarray) -> None:
    from frontier_soundness import check_at
    seen = check_at(prog, point, {}, matrix)
    assert seen.status == 'compiled' and not seen.findings and not seen.unchecked, seen
    assert seen.compared == seen.members > 0


# The sizes: n for Range 2^n, N for Range N (the large ones need no matrix).
SIZES = {'power of two': (2, 3, 10, 100), 'any size': (5, 12, 1000, 2 ** 100 + 1)}
SMALL = {'power of two': (2, 3), 'any size': (5, 8)}
NAME = {'power of two': 'n', 'any size': 'N'}


@pytest.mark.parametrize('register', ['power of two', 'any size'])
@pytest.mark.parametrize('premise', ['exclusive by the premise', 'no premise'])
@pytest.mark.parametrize('shifts, least_size, least_exponent', CHAINS)
def test_a_chain_over_wrap_around_shifts_costs_what_its_sum_spelling_costs(shifts, least_size, least_exponent,
                                                                           premise, register):
    exclusive_from = least_exponent if register == 'power of two' else least_size
    least = exclusive_from if premise == 'exclusive by the premise' else (0 if register == 'power of two' else 1)
    chained = program(chain_entry(shifts), register, least)
    spelled = program(sum_entry(shifts), register, least)
    nested = nested_matrices(shifts, register, least)
    for size in SIZES[register]:
        if size < exclusive_from:
            continue  # the conditions overlap at this size: the chain is another matrix than the sum
        point = {NAME[register]: size}
        got, one_sum, as_nested = least_alpha(chained, point), least_alpha(spelled, point), least_alpha(nested, point)
        assert got['alpha'] == one_sum['alpha'] == as_nested['alpha'], (shifts, point, got, one_sum, as_nested)
        assert got['efficient'] and got['cost'] <= as_nested['cost'], (shifts, point, got, as_nested)
        if register == 'power of two':
            assert got['cost'] <= one_sum['cost'], (shifts, point, got, one_sum)


@pytest.mark.parametrize('register', ['power of two', 'any size'])
@pytest.mark.parametrize('shifts, least_size, least_exponent', CHAINS)
def test_a_chains_circuits_are_the_matrix_python_computes(shifts, least_size, least_exponent, register):
    least = 0 if register == 'power of two' else 1
    chained = program(chain_entry(shifts), register, least)
    # the sizes at which the conditions overlap too (N = 1, 2, 3): there the first condition that holds wins
    sizes = (0, 1, 2, 3) if register == 'power of two' else (1, 2, 3, 4, 5, 8)
    for size in sizes:
        extent = 2 ** size if register == 'power of two' else size
        check_every_member(chained, {NAME[register]: size}, chain_matrix(shifts, extent))


# A factor read at a pin's value: 1 is dropped, 0 makes the zero matrix, and a factor that still reads an index there
# stays. Each against the entry Python computes, and at the α of the matrix it is.
PINNED = [
    pytest.param('2 * [i == j] * [i != (j + 1) mod N]', lambda i, j, n: 2 * (i == j) * (i != (j + 1) % n), '2',
                 id='the complement of a wrap-around shift under the pin'),
    pytest.param('2 * [i == j] * [j != (j + 1) mod N]', lambda i, j, n: 2 * (i == j) * (j != (j + 1) % n), '2',
                 id='the pinned variable substituted by hand'),
    pytest.param('2 * [i == j] - 2 * [i == j] * [i == (j + 1) mod N]',
                 lambda i, j, n: 2 * (i == j) - 2 * (i == j) * (i == (j + 1) % n), '2',
                 id='a zero product subtracted'),
    pytest.param('2 * [i == j] * [i <= j]', lambda i, j, n: 2 * (i == j), '2', id='an order that holds at the pin'),
    pytest.param('2 * [i == j] * [i < j]', lambda i, j, n: 0, '0', id='an order that fails at the pin'),
    pytest.param('[i == j] * [i == (j + 1) mod N]', lambda i, j, n: int(i == j and i == (j + 1) % n), '0',
                 id='two pins apart'),
    pytest.param('3 * [i == (j + 1) mod N] * [i != (j - 1) mod N]',
                 lambda i, j, n: 3 * (i == (j + 1) % n) * (i != (j - 1) % n), '3',
                 id='a shift pinned, another excluded'),
    pytest.param('[i == j] * (i - j + 3)', lambda i, j, n: 3 * (i == j), '3', id='a number at the pin'),
    pytest.param('[i == j] * (i + j + 1)', lambda i, j, n: (i == j) * (i + j + 1), None,
                 id='a factor that reads the index at the pin stays'),
]


@pytest.mark.parametrize('register', ['power of two', 'any size'])
@pytest.mark.parametrize('entry, value, alpha', PINNED)
def test_a_factor_is_read_at_a_pins_value(entry, value, alpha, register):
    prog = program(entry, register, 2 if register == 'power of two' else 4)
    for size in SMALL[register]:
        extent = 2 ** size if register == 'power of two' else size
        matrix = np.array([[float(value(i, j, extent)) for j in range(extent)] for i in range(extent)])
        check_every_member(prog, {NAME[register]: size}, matrix)
    if alpha is not None:
        for size in SIZES[register]:
            head = least_alpha(prog, {NAME[register]: size})
            assert head['alpha'] == alpha, (entry, size, head)
            assert not any(w['code'] == 'fallback' for w in head['warnings']), (entry, size, head)
