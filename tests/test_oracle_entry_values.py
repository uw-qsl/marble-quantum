"""Family 1 of the oracle tests: values in entries. A program is one entry f placed on a matrix of the size, written
[| f * placement | i, j : R |] for R = Qubits n or Range N and a placement that keeps one diagonal ([i == j]), one
shift ([i == j + 1]), the anti-diagonal ([i + j == D - 1]), every entry (the full matrix) or a band of half-width 1.
The entries are a grammar: an atom (the size, the row, the column or both, read through real, negative, zero-at-some-
size, complex, root-of-a-negative, phase, exponential, power, log, if-then-else and integer-operation forms: div, mod
(also by a negative), xor, &, shifts (also of a negative, and by one), bit, parity) under a form (integer, negative
and fractional powers, products with itself, conj, the modulus written as sqrt(conj(a) * a), roots of squares,
quotients, which are total (1 / 0 = 0), sums and differences that cancel), and products, quotients, sums and
differences of two atoms. Each program is checked at n = 0, 1, 2, 3 or N = 1, 2, 3, 5.

The expectation is the matrix built by tests/oracle_matrices.py, which reads the entry with Python's own numbers and
MARBLE's conventions; σ₁ is numpy's. Every frontier member is held to it (α a real number at least σ₁, the lower
bounds at most σ₁, hi at least σ₁, a tight claim's constant), every written circuit is read and compared with it,
and integration.check holds the rest of the report to the front end's denotation, which must be the same matrix.

The kind of fault this catches: a value, bound, verdict or circuit wrong for a class of entries no program happened to
write (e.g. (2^n + im)^2 read as a square of a real range, α = 15 + 8i with tight "yes")."""
import itertools

import pytest

import oracle_matrices as O

SIZE = {'Qubits n': 'n', 'Range N': 'N'}
DIMENSION = {'Qubits n': '2^n', 'Range N': 'N'}
REGISTERS = ('Qubits n', 'Range N')
PLACEMENTS = ('[i == j]', '[i == j + 1]', '[i + j == {d} - 1]', '', '[i <= j + 1] * [j <= i + 1]')

# atoms, {s} the size parameter and {d} the dimension
REAL = ['{s}', '{s} - 2', '2^{s}', '2^{s} - 5', '1 / ({s} + 1)',                    # the size: zero at a size, negative
        'i - 1', '2 * i - 3', 'j - 2', 'i - j', 'i + j - 3', 'i * j - 2',            # the row, the column, both
        '3', '-2', '0.5', '0']
INTEGER = ['(i - 3) div 2', '(i - j) mod 3', 'i xor j', 'i & 5', '(i + 1) >> 1', 'j << 1', 'bit(i + j, 1)',
           'parity(i & 6)', '(-1)^parity(i)', '(-1)^bit(j, 0)']
NOT_REAL = ['im', '1 - 2 * im', 'i + im', 'i - 2 + im', '{s} + im', 'i - j + im', 'im * j - 1', '2^{s} + im',
            'sqrt(-3)', 'sqrt(i - 2)', 'sqrt({s} - 3)', 'sqrt(j - i)', '(i - 2)^(1/2)',                # roots
            'phase(i, 8)', 'phase(i * j, 4)', 'phase({s}, 3)', 'phase(i - j, 5)',                      # phases
            'exp(im * pi * i / 4)', 'exp(-i)', 'exp(i - j)', 'exp(im * j)', 'exp(1 + im)']             # exponentials
MORE = ['2^(i - j)', 'im^(i + j)', '(-2)^i', '(1/2)^(i - 2)', '3^(-i)', '(1 + im)^j',                       # powers
        'log(i + 1)', 'log(j - 2)',                                                                         # logs
        'if i - 2 < 0 then 2 - i else i - 2', 'if i < j then i - j else im',                                # if
        'if i < 2 then sqrt(-2) else phase(i, 3)', 'if j < {s} then i else -j',
        '(i - 3) div (-2)', '(i + j) mod (-3)', '(i - 5) >> 1', 'i >> (j - 1)']        # negative divisors, shifts
PARTNERS = REAL + INTEGER + NOT_REAL
ATOMS = PARTNERS + MORE

ONE = ['{a}', '{a}^2', '{a}^3', '{a}^4', '{a}^(-1)', '{a}^(-2)', '{a}^(1/2)', '{a}^(3/2)', '{a} * {a}',
       '{a} * {a} * {a}', '{a} * {a} * {a} * {a}', 'conj({a})', 'conj({a}) * {a}', 'sqrt(conj({a}) * {a})',
       'sqrt({a} * {a})', 'sqrt({a}^2)', 'sqrt({a})', 'sqrt({a})^2', '1 / {a}', '{a} / {a}', '{a} - {a}', '{a} + {a}',
       '-{a}', '{a}^2 - {a} * {a}', '{a}^2 / {a}', '({a} + 1) * ({a} - 1)', 'conj({a})^2', '{a}^2 * conj({a})']
TWO = ['{a} * {b}', '{a} / {b}', '{a} + {b}', '{a} - {b}', '({a} * {b})^2', '{a}^2 * {b}', '{a} * {b} - {b} * {a}',
       '({a} + {b}) * ({a} - {b})', '{a} * {b} * {a}', '{a} * conj({b})']


def entries():
    """(entry, placement, register): every form of one atom on the atoms that are not real, every second on the
    powers, logs, ifs, negative divisors and shifts, every fourth on the real and integer ones; each form of two atoms
    on each atom that is not real with a partner taken by a stride. The placement and the register turn with the form
    and the atom, apart from the choice of forms, so each atom meets each of them."""
    out = []
    for (f, form), (a, operand) in itertools.product(enumerate(ONE), enumerate(ATOMS)):
        if operand in NOT_REAL or (operand in MORE and (f + a) % 2 == 0) or (f + a) % 4 == 0:
            out.append((form.format(a=f'({operand})'), (f + a) % len(PLACEMENTS), (f // 4 + a) % 2))
    for (k, form), (x, operand) in itertools.product(enumerate(TWO), enumerate(NOT_REAL)):
        partner = PARTNERS[(5 * x + 7 * k + 1) % len(PARTNERS)]
        if partner != operand:
            out.append((form.format(a=f'({operand})', b=f'({partner})'), (k + x) % len(PLACEMENTS), (k + 2 * x + 1) % 2))
    return [(entry, PLACEMENTS[p], REGISTERS[r]) for entry, p, r in out]


def program(entry: str, placement: str, register: str) -> tuple[str, str]:
    """(the source, the comprehension's body) with the register's size and dimension in place."""
    names = {'s': SIZE[register], 'd': DIMENSION[register]}
    body = f'({entry}) * {placement}' if placement else entry
    body = body.format(**names)
    return f'param {SIZE[register]}\n[| {body} | i, j : {register} |]\n', body


# programs that showed a finding, kept as cases whatever the enumeration draws (findings.jsonl: a written circuit's error
# bound in doubles printed unknown, the minimized ones first, and H1, a circuit written instead held to the headline's
# alpha, which was integration.check's, fixed there)
FOUND = [('((sqrt(j - i)) + 1) * ((sqrt(j - i)) - 1)', '[i <= j + 1] * [j <= i + 1]', 'Range N'),
         ('(i - j + im + 1) * (i - j + im - 1)', '[i == j]', 'Range N'),
         ('((i - j + im) + 1) * ((i - j + im) - 1)', '[i == j]', 'Range N'),
         ('((sqrt(j - i)) + 1) * ((sqrt(j - i)) - 1)', '[i == j + 1]', 'Range N'),
         ('sqrt(exp(im * j))', '[i == j + 1]', 'Qubits n')]
CASES = entries() + [case for case in FOUND if case not in entries()]
# a declared minimum (or one the sizes give), checked from it: a value zero or negative at the minimum
AT_A_MINIMUM = [('param n >= 2', 'Qubits n', '(n - 2 + im)^2 * [i == j]', (2, 3)),
                ('param N >= 3', 'Range N', '(N - 3 + im * i)^2 * [i == j + 1]', (3, 4, 5)),
                ('param n >= 1', 'Qubits n', 'sqrt(i - 2^(n - 1)) * [i == j]', (1, 2, 3)),
                ('param n >= 1', 'Qubits n', '(2^(n - 1) - i)^3 * [i + j == 2^n - 1]', (1, 2, 3)),
                ('param N >= 2', 'Range N', '(i - j + im)^(-2) * [i != j]', (2, 3, 5)),
                ('param N >= 2', 'Range N', '(N - 2) * (i - im)^2', (2, 3)),
                ('param n', 'Range n', '(i - n + 1)^4 * [i == j]', (1, 2, 3))]


def ident(entry: str, placement: str, register: str) -> str:
    return f'{program(entry, placement, register)[1]} on {register}'


# Refusals that name a limit, by case: the kind is asserted. The circuit of each needs an angle whose sign the compiler
# cannot decide (an arctan of exact values with cos(1), sin(1), exp, log, ...), so no file is written at that size. An
# angle of π and arccos, arctan and arg of algebraic values is decided exactly (ExactExprs::pi_multiple_of), so
# (i - j + im)^3, (i - 2 + im)^(3/2), (i - j + im)^2 * conj(i - j + im) and ((2^N + im) * (i xor j))^2 are written.
ANGLE = 'cannot write an exact angle'
REFUSES = {'((exp(im * j))^(3/2)) * [i + j == 2^n - 1] on Qubits n': ANGLE,
           '(sqrt((exp(im * j))^2)) * [i == j] on Qubits n': ANGLE,
           '(sqrt((i - j + im))^2) * [i + j == 2^n - 1] on Qubits n': ANGLE,
           '(((i - 2 + im) * (exp(i - j)))^2) * [i + j == N - 1] on Range N': ANGLE,
           '(conj((log(j - 2))) * (log(j - 2))) * [i == j + 1] on Range N': ANGLE}
# Held at one size (n = 2, N = 3): each compilation of these takes seconds at every size, though the matrix is small
# (findings of work: a product of copies of exp(i - j), or of exp(1 + im) on a band, where one exp of the sum is
# immediate; an if whose condition reads the size, where the same entry written with brackets is immediate), so the
# four sizes and integration's joint compilation would pass the 20 s a case may take.
ONE_SIZE = {'((exp(1 + im)) * (exp(1 + im))) * [i <= j + 1] * [j <= i + 1] on Qubits n',
            '(conj((exp(i - j))) * (exp(i - j))) * [i == j + 1] on Range N',
            '(exp(i - j)) * (exp(i - j)) * (exp(i - j)) on Qubits n',
            '((exp(i - j)) - ((-1)^parity(i))) * [i + j == 2^n - 1] on Qubits n',
            '((exp(1 + im)) * (bit(i + j, 1)) * (exp(1 + im))) * [i <= j + 1] * [j <= i + 1] on Range N',
            '((sqrt(-3)) * (2^N - 5) * (sqrt(-3))) * [i == j + 1] on Range N',
            '((exp(i - j)) * (exp(i - j)) * (exp(i - j)) * (exp(i - j))) * [i <= j + 1] * [j <= i + 1] on Qubits n',
            '(((exp(i - j)) + (1 / (n + 1))) * ((exp(i - j)) - (1 / (n + 1)))) * [i == j + 1] on Qubits n',
            '(if j < n then i else -j) on Qubits n',
            '(if j < n then i else -j) * (if j < n then i else -j) * (if j < n then i else -j) * '
            '(if j < n then i else -j) on Qubits n'}


def check(entry: str, placement: str, register: str, refuses: str | None = None):
    source, body = program(entry, placement, register)

    def want(point):
        d = O.dimension(register, point)
        return O.matrix(body, d, d, **point)
    sizes = O.sizes_of(register)
    if ident(entry, placement, register) in ONE_SIZE:
        sizes = sizes[2:3]
    return O.check(source, sizes, want, refuses)


def test_the_lists_name_cases():
    names = {ident(*case) for case in CASES}
    assert set(REFUSES) | ONE_SIZE <= names


@pytest.mark.parametrize('entry, placement, register', [pytest.param(*c, id=ident(*c)) for c in CASES])
def test_every_claim_is_held_to_the_matrix_of_the_entry(entry, placement, register):
    name = ident(entry, placement, register)
    refused = check(entry, placement, register, REFUSES.get(name))
    assert bool(refused) == (name in REFUSES), refused


@pytest.mark.parametrize('declaration, register, entry, sizes', AT_A_MINIMUM, ids=[c[2] for c in AT_A_MINIMUM])
def test_an_entry_is_held_from_the_declared_minimum(declaration, register, entry, sizes):
    size = declaration.split()[1]
    source = f'{declaration}\n[| {entry} | i, j : {register} |]\n'

    def want(point):
        d = 2 ** point[size] if register.startswith('Qubits') else point[size]
        return O.matrix(entry, d, d, **point)
    assert O.check(source, [{size: v} for v in sizes], want) == []
