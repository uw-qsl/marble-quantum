"""A register under a literal mask is its bits at the mask's places: `i & 12` reads bits 2 and 3 of i, whatever is made
of it (a parity, a comparison, a sign). The register diagonal read a bit only where it was written as one bit
(`bit(i, 2)`, `(i >> 2) & 1`), so `(-1)^parity(i & 12)` was built value by value, and with it every product of
brackets that compares i and j through a mask: no efficient circuit, where the same matrix written bit by bit had one.

Each spelling of one matrix gets an efficient member, and each circuit written is the matrix derived here from the
definition (a bit by shifting, a parity by counting)."""
import numpy as np
import pytest

from simulated import circuits_match, report

N = 6  # qubits: a 64 x 64 matrix


def bit(x, k):
    return (x >> k) & 1


def parity(x):
    return bin(x).count('1') % 2


# the entry at (i, j) written in the language, and the same in Python
DIAGONALS = [
    ('(-1)^parity(i & 12)', lambda i: (-1) ** parity(i & 12)),
    ('(-1)^parity(i & 4)', lambda i: (-1) ** parity(i & 4)),
    ('(-1)^parity(i & 41)', lambda i: (-1) ** parity(i & 41)),
    ('phase(parity(i & 12), 2)', lambda i: (-1) ** parity(i & 12)),
    ('[i & 12 == 4]', lambda i: 1 if i & 12 == 4 else 0),
    ('(1 + 2 * [i & 3 == 2]) * (-1)^parity(i & 48)', lambda i: (3 if i & 3 == 2 else 1) * (-1) ** parity(i & 48)),
    # beside a bit written as one bit: one part of four bits
    ('(-1)^(parity(i & 12) + bit(i, 0))', lambda i: (-1) ** (parity(i & 12) + bit(i, 0))),
]
BRACKETS = [
    ('[parity(i & 12) == parity(j & 12)]', lambda i, j: 1 if parity(i & 12) == parity(j & 12) else 0),
    ('[bit(i, 0) == bit(j, 0)] * [parity(i & 12) == parity(j & 12)]',
     lambda i, j: 1 if bit(i, 0) == bit(j, 0) and parity(i & 12) == parity(j & 12) else 0),
]


def efficient_members(source):
    return [m for m in report(source, {'n': N})['frontier'] if m['efficient']]


@pytest.mark.parametrize('entry, value', DIAGONALS, ids=[e for e, _ in DIAGONALS])
def test_a_diagonal_of_a_masked_register_is_efficient_and_its_matrix(entry, value):
    source = f'param n >= {N}\n[| [i == j] * {entry} | i, j : Qubits n |]'
    assert efficient_members(source), report(source, {'n': N})['frontier'][0]['realization']
    want = np.diag([complex(value(i)) for i in range(2 ** N)])
    assert circuits_match(source, {'n': N}, want)


@pytest.mark.parametrize('entry, value', BRACKETS, ids=[e for e, _ in BRACKETS])
def test_a_bracket_of_masked_registers_is_efficient_and_its_matrix(entry, value):
    source = f'param n >= {N}\n[| {entry} | i, j : Qubits n |]'
    assert efficient_members(source), report(source, {'n': N})['frontier'][0]['realization']
    want = np.array([[complex(value(i, j)) for j in range(2 ** N)] for i in range(2 ** N)])
    assert circuits_match(source, {'n': N}, want)
