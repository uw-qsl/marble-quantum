"""Family 2 of the oracle tests: brackets and index maps. A program is [| entry | i, j : R |] for R = Qubits n or
Range N, where the entry is a bracket, a product, sum or difference of two brackets, or a bracket times a weight. The
brackets are comparisons (==, !=, <, <=) of affine expressions of the row, the column and the size, modular maps,
masked reads of the register (i & m for the masks 5, which has a gap, 2, one bit, 7, 0, 255, wider than the register,
and D - 1, every bit), parities of masked reads, flips by xor, bits (bit(i, k), also past the register's width),
shifts, div and mod; products and sums of three; matrices that are not square, and vectors. Each program is checked at
n = 0, 1, 2, 3 or N = 1, 2, 3, 5, and the ones of a declared minimum from that minimum.

The expectation is the 0/1 (or weighted) matrix built by tests/oracle_matrices.py, which reads the entry with Python's
own integers and MARBLE's conventions; σ₁ is numpy's. Every frontier member is held to it (α a real number at least
σ₁, the lower bounds at most σ₁, hi at least σ₁, a tight claim's constant), every written circuit is read and
compared with it, and integration.check holds the rest of the report to the front end's denotation, the same matrix."""
import itertools

import pytest

import oracle_matrices as O

SIZE = {'Qubits n': 'n', 'Range N': 'N'}
DIMENSION = {'Qubits n': '2^n', 'Range N': 'N'}
REGISTERS = ('Qubits n', 'Range N')

AFFINE = ['[i == j]', '[i == j + 1]', '[i + 1 == j]', '[2 * i == j]', '[i == 2 * j]', '[2 * i + 1 == j]',
          '[i + j == {d} - 1]', '[i + j == 3]', '[i - j == 2]', '[3 * i == 2 * j + 1]', '[i == (j + 1) mod {d}]',
          '[i == (2 * j) mod {d}]', '[i == (j + 2) mod 3]', '[i != j]', '[i != j + 1]', '[i < j]', '[j < i]',
          '[i < j + 2]', '[2 * i < j]', '[i + j < {d}]', '[i <= j]', '[i <= 2 * j]', '[i + j <= 3]', '[j <= i + 1]',
          '[i - j <= -1]', '[{s} <= i + j]', '[i == {s}]', '[j < {s}]']
MASKS = ['5', '2', '7', '0', '255', '{d} - 1']
MASKED = ['[i & ({m}) == j & ({m})]', '[i & ({m}) == 0]', '[(i xor j) & ({m}) == 0]', '[parity(i & ({m})) == 0]',
          '[parity(i & ({m})) == parity(j & ({m}))]', '[i == j xor ({m})]', '[i & ({m}) == j]']
BITS = ['[bit(i, 0) == bit(j, 0)]', '[bit(i, 1) == bit(j, 0)]', '[bit(i, 3) == 0]',
        '[bit(i, 0) == 1] * [bit(j, 1) == 0]',
        '[bit(i + j, 1) == 1]', '[i >> 1 == j >> 1]', '[i == j >> 1]', '[i == j << 1]', '[i div 2 == j]',
        '[i mod 2 == j mod 2]', '[i mod 3 == j]', '[i xor j == 3]']
BRACKETS = AFFINE + [form.format(m=m) for form, m in itertools.product(MASKED, MASKS)] + BITS
WEIGHTS = ['(i + 1)', 'phase(i * j, 8)', '(-1)^parity(i)', '(2 * im)', 'sqrt(j + 1)', '(i - j)', '(-1)^parity(i & j)',
           '1 / (i + 1)', '(i - 2 + im)^2']
TWO = ['{a} * {b}', '{a} + {b}', '{a} - {b}']
THREE = ['{a} * {b} * {c}', '{a} + {b} - {c}', '({a} + {b}) * {c}']


def entries():
    """(entry, register): each bracket alone, times a partner by a stride, plus one, minus one, and times a weight; the
    register turns with the bracket and the form."""
    out = []
    for a, bracket in enumerate(BRACKETS):
        out.append((bracket, a % 2))
        for k, form in enumerate(TWO):
            partner = BRACKETS[(7 * a + 11 * k + 3) % len(BRACKETS)]
            out.append((form.format(a=bracket, b=partner), (a + k + 1) % 2))
        out.append((f'{bracket} * {WEIGHTS[a % len(WEIGHTS)]}', (a + 1) % 2))
        if a % 2 == 0:
            b, c = BRACKETS[(5 * a + 1) % len(BRACKETS)], BRACKETS[(3 * a + 7) % len(BRACKETS)]
            out.append((THREE[a // 2 % len(THREE)].format(a=bracket, b=b, c=c), a // 2 % 2))
    out += [('(-1)^parity(i & j)', 0), ('(-1)^parity(i & j & 5)', 0), ('[i == j] - [i == j]', 1),
            ('[i != j] + [i == j]', 1), ('[i < j] - [j < i]', 0), ('[i == j] + [i + j == {d} - 1]', 1)]
    return [(entry, REGISTERS[r]) for entry, r in out]


# a declared minimum: checked from it
AT_A_MINIMUM = [('param n >= 2', 'Qubits n', '[i & 2 == j & 2]', (2, 3)),
                ('param n >= 1', 'Qubits n', '[i == j xor 1]', (1, 2, 3)),
                ('param n >= 3', 'Qubits n', '[bit(i, 2) == bit(j, 0)] * [i >> 1 == j >> 1]', (3, 4)),
                ('param N >= 2', 'Range N', '[i == (j + 1) mod N] * (i - j)', (2, 3, 5)),
                ('param N >= 4', 'Range N', '[i + j == N - 1] + [i == j]', (4, 5)),
                ('param N >= 3', 'Range N', '[i < j] * [j < i + 2] * phase(i, N)', (3, 4))]


# matrices that are not square, and vectors: (entry, the rows' register, the columns' register, sizes)
NOT_SQUARE = [('[i == j div 2]', 'Qubits n', 'Qubits (n + 1)'),
              ('[i == j >> 1] * (-1)^bit(j, 0)', 'Qubits n', 'Qubits (n + 1)'),
              ('[2 * i == j]', 'Qubits n', 'Qubits (n + 1)'),
              ('[i & 3 == j & 3]', 'Qubits (n + 1)', 'Qubits n'),
              ('[i + 1 == j]', 'Range N', 'Range (N + 1)'),
              ('[i <= j] * (j - i)', 'Range (N + 1)', 'Range N'),
              ('(-1)^parity(i & 5)', 'Qubits n', None),
              ('[i < 3] * (i + im)', 'Range N', None),
              ('[j & 1 == 0] * phase(j, 3)', None, 'Qubits n')]


def extent(register, point: dict) -> int:
    """The number of values of `Qubits n`, `Qubits (n + 1)`, `Range N`, `Range (N + 1)`, or Unit (None)."""
    if register is None:
        return 1
    size = point['N' if 'N' in register else 'n'] + (1 if '+ 1' in register else 0)
    return 2 ** size if register.startswith('Qubits') else size


def binders(rows, columns) -> str:
    return ', '.join(f'{name} : {register or "Unit"}' for name, register in (('i', rows), ('j', columns)))


def program(declaration: str, entry: str, register: str) -> tuple[str, str]:
    body = entry.format(s=SIZE[register], d=DIMENSION[register])
    return f'{declaration}\n[| {body} | i, j : {register} |]\n', body


def check(declaration: str, entry: str, register: str, sizes: list[dict]):
    source, body = program(declaration, entry, register)

    def want(point):
        d = O.dimension(register, point)
        return O.matrix(body, d, d, **point)
    return O.check(source, sizes, want)


CASES = entries()


@pytest.mark.parametrize('entry, register', CASES, ids=[' '.join(c) for c in CASES])
def test_every_claim_is_held_to_the_matrix_of_the_brackets(entry, register):
    assert check(f'param {SIZE[register]}', entry, register, O.sizes_of(register)) == []


@pytest.mark.parametrize('declaration, register, entry, sizes', AT_A_MINIMUM, ids=[c[2] for c in AT_A_MINIMUM])
def test_a_program_of_a_declared_minimum_is_held_from_the_minimum(declaration, register, entry, sizes):
    assert check(declaration, entry, register, [{SIZE[register]: v} for v in sizes]) == []


@pytest.mark.parametrize('entry, rows, columns', NOT_SQUARE, ids=[c[0] for c in NOT_SQUARE])
def test_a_matrix_that_is_not_square_is_held_to_its_brackets(entry, rows, columns):
    size = 'N' if 'N' in (rows or columns) else 'n'
    source = f'param {size}\n[| {entry} | {binders(rows, columns)} |]\n'

    def want(point):
        return O.matrix(entry, extent(rows, point), extent(columns, point), **point)
    sizes = O.sizes_of('Qubits n' if size == 'n' else 'Range N')
    assert O.check(source, sizes, want) == []
