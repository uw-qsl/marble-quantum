"""A map's mirror adding a register, by hand against the compiler. Two root causes:

- the adjoint of a table-controlled shift must not fall to the entry loader: the adjoint reads the register on the row, and a map
  adds only a column's. Under a pin [x.k = y.m] the two are one value, so the row's is read as the column's, whatever
  the spelling (Planner::readOnColumns);
- a wrong circuit, silently: the inverse of a step adding T[t] must take the range of y − T[t], not of y − t (inverseOf). In a
  mirror the register must not come out too narrow, nor a value below 0 wrap into the row: sum t : Range 2. [| [i == j + f[t]] |
  i, j : Qubits n |]' at n = 1 must have no entry where the matrix is 0. In a written forward map a row's second track must judge
  its column inside its extent (confined) and keep the padding's flag, so a padded column has no entry.

Every expected matrix here is written from the program's meaning, not from the compiler's or the evaluator's."""
import itertools

import numpy as np
import pytest

import integration
import marble_quantum as marble

C = (1, -1, 0)
HEAD = 'param n >= 1\ntype D = Range 3\ntype W = Qubits n * D\ntable c : D -> Index = (1, -1, 0)\n'
SHAPE = lambda n: [2 ** n, 3]  # noqa: E731


def by_hand(entry, rows, cols, n):
    points = lambda shape: list(itertools.product(*[range(e) for e in shape]))  # noqa: E731
    return np.array([[complex(entry(a, b, n)) for b in points(cols)] for a in points(rows)])


def compare(text, entry, rows, cols, sizes):
    """The denotation is the matrix by hand, and every circuit at each size is the denotation (counts and layout too)."""
    prog = marble.check_source(text)
    for n in sizes:
        got = marble.evaluate_with_doubles(prog, {'n': n}, {}).matrix
        assert np.array_equal(got, by_hand(entry, rows(n), cols(n), n)), n
    integration.check(text, [{'n': n} for n in sizes])


def counts(result):
    return tuple(result[k]['at'][0] for k in ('t', 'r', 'qubits'))


def kept(value, mirror=False):
    """The register kept: a.2 == b.2 and a.1 == value(b.1, b.2, n); in a mirror's spelling, b.1 == value(a.1, a.2, n)."""
    def entry(a, b, n):
        pinned, read = (b, a) if mirror else (a, b)
        return a[1] == b[1] and pinned[0] == value(read[0], read[1], n)
    return entry


# The adjoints: a.1 = (b.1 + f(b.2)) mod M and a.2 = b.2, adjoint; each with its inverse written out.
fw = kept(lambda y, z, n: (y + C[z]) % 2 ** n)
inv = kept(lambda y, z, n: (y - C[z]) % 2 ** n)
P = '[| [a.2 == b.2 and a.1 == (b.1 + c[b.2]) mod 2^n] | a, b : W |]'
Q = '[| [a.2 == b.2 and a.1 == (b.1 - c[b.2]) mod 2^n] | a, b : W |]'
ADJOINTS = {
    "P'": (P + "'", Q, inv),
    "Q'": (Q + "'", P, fw),
    'transpose': (f'transpose({P})', Q, inv),
    'factors swapped': ("[| [a.1 == (b.1 + c[b.2]) mod 2^n and a.2 == b.2] | a, b : W |]'", Q, inv),
    'sides swapped': ("[| [(b.1 + c[b.2]) mod 2^n == a.1 and b.2 == a.2] | a, b : W |]'", Q, inv),
    'plain register': ("[| [a.2 == b.2 and a.1 == (b.1 + b.2) mod 2^n] | a, b : W |]'",
                       '[| [a.2 == b.2 and a.1 == (b.1 - b.2) mod 2^n] | a, b : W |]',
                       kept(lambda y, z, n: (y - z) % 2 ** n)),
    'function': ("[| [a.2 == b.2 and a.1 == (b.1 + b.2 * b.2) mod 2^n] | a, b : W |]'",
                 '[| [a.2 == b.2 and a.1 == (b.1 - b.2 * b.2) mod 2^n] | a, b : W |]',
                 kept(lambda y, z, n: (y - z ** 2) % 2 ** n)),
    'table and constant': ("[| [a.2 == b.2 and a.1 == (b.1 + c[b.2] + 5) mod 2^n] | a, b : W |]'",
                           '[| [a.2 == b.2 and a.1 == (b.1 - c[b.2] - 5) mod 2^n] | a, b : W |]',
                           kept(lambda y, z, n: (y - C[z] - 5) % 2 ** n)),
    'no modulus': ("[| [a.2 == b.2 and a.1 == b.1 + c[b.2]] | a, b : W |]'",
                   '[| [a.2 == b.2 and a.1 == b.1 - c[b.2]] | a, b : W |]',
                   kept(lambda y, z, n: y - C[z])),
    'xor': ("[| [a.2 == b.2 and a.1 == b.1 xor b.2] | a, b : W |]'",
            '[| [a.2 == b.2 and a.1 == b.1 xor b.2] | a, b : W |]',
            kept(lambda y, z, n: y ^ z)),
}


@pytest.mark.parametrize('name', ADJOINTS)
def test_an_adjoint_is_the_map_of_its_inverse(name):
    adjoint, written, entry = ADJOINTS[name]
    compare(HEAD + adjoint + '\n', entry, SHAPE, SHAPE, (1, 2, 3))
    assert counts(integration.the_map(HEAD + adjoint + '\n')) == counts(integration.the_map(HEAD + written + '\n'))


# One matrix, the register read from either side, a map whichever is written.
SPELLINGS = {
    'forward, column': P,
    'forward, row': '[| [a.2 == b.2 and a.1 == (b.1 + c[a.2]) mod 2^n] | a, b : W |]',
    'mirror, row': '[| [a.2 == b.2 and b.1 == (a.1 - c[a.2]) mod 2^n] | a, b : W |]',
    'mirror, column': '[| [a.2 == b.2 and b.1 == (a.1 - c[b.2]) mod 2^n] | a, b : W |]',
}


@pytest.mark.parametrize('name', SPELLINGS)
def test_a_register_reads_alike_from_either_side(name):
    text = HEAD + SPELLINGS[name] + '\n'
    compare(text, fw, SHAPE, SHAPE, (1, 2, 3))
    assert counts(integration.the_map(text)) == counts(integration.the_map(HEAD + P + '\n'))


def test_a_register_on_other_shapes():
    # the register first; a modulus no power of 2; the component kept across positions; two tracks that read it
    first = 'param n >= 1\ntable c : Range 3 -> Index = (1, -1, 0)\ntype W = Range 3 * Qubits n\n'
    compare(first + "[| [a.1 == b.1 and a.2 == (b.2 + c[b.1]) mod 2^n] | a, b : W |]'\n",
            lambda a, b, n: a[0] == b[0] and a[1] == (b[1] - C[b[0]]) % 2 ** n,
            lambda n: [3, 2 ** n], lambda n: [3, 2 ** n], (1, 2, 3))
    integration.the_map(first + "[| [a.1 == b.1 and a.2 == (b.2 + c[b.1]) mod 2^n] | a, b : W |]'\n")

    odd = "param n >= 1\ntable c : Range 3 -> Index = (1, -1, 0)\ntype W = Range (2^n + 1) * Range 3\n"
    compare(odd + "[| [a.2 == b.2 and a.1 == (b.1 + c[b.2]) mod (2^n + 1)] | a, b : W |]'\n",
            kept(lambda y, z, n: (y - C[z]) % (2 ** n + 1)),
            lambda n: [2 ** n + 1, 3], lambda n: [2 ** n + 1, 3], (1, 2))
    integration.the_map(odd + "[| [a.2 == b.2 and a.1 == (b.1 + c[b.2]) mod (2^n + 1)] | a, b : W |]'\n")

    across = 'param n >= 1\ntable c : Range 3 -> Index = (1, -1, 0)\n'
    text = across + ('[| [b.2 == a.1 and b.1 == (a.2 + c[a.1]) mod 2^n] '
                     '| a : Range 3 * Qubits n, b : Qubits n * Range 3 |]\n')
    compare(text, lambda a, b, n: b[1] == a[0] and b[0] == (a[1] + C[a[0]]) % 2 ** n,
            lambda n: [3, 2 ** n], lambda n: [2 ** n, 3], (1, 2, 3))
    integration.the_map(text)

    two = HEAD + ('type T = Qubits n * Qubits n * D\n[| [a.3 == b.3 and a.2 == (b.2 + c[b.3]) mod 2^n and '
                  "a.1 == (b.1 + b.3) mod 2^n] | a, b : T |]'\n")
    compare(two, lambda a, b, n: a[2] == b[2] and a[1] == (b[1] - C[b[2]]) % 2 ** n and a[0] == (b[0] - b[2]) % 2 ** n,
            lambda n: [2 ** n, 2 ** n, 3], lambda n: [2 ** n, 2 ** n, 3], (1, 2))
    integration.the_map(two)


# Registers a map must not read this way: whatever the compiler picks, its circuit is the matrix.
NOT_KEPT = {
    'no pin': ("[| [a.1 == (b.1 + c[b.2]) mod 2^n] | a, b : W |]'",
               lambda a, b, n: b[0] == (a[0] + C[a[1]]) % 2 ** n),
    'the register shifted': ("[| [a.2 == (b.2 + 1) mod 3 and a.1 == (b.1 + c[b.2]) mod 2^n] | a, b : W |]'",
                             lambda a, b, n: b[1] == (a[1] + 1) % 3 and b[0] == (a[0] + C[a[1]]) % 2 ** n),
    'reflected': ("[| [a.2 == b.2 and a.1 == (c[b.2] - b.1) mod 2^n] | a, b : W |]'",
                  kept(lambda y, z, n: (C[z] - y) % 2 ** n, mirror=True)),
    'the register twice': ("[| [a.2 == b.2 and a.1 == (b.1 + c[b.2] + b.2) mod 2^n] | a, b : W |]'",
                           kept(lambda y, z, n: (y + C[z] + z) % 2 ** n, mirror=True)),
    'the track as its own register': ("[| [a.2 == b.2 and a.1 == (b.1 + b.1) mod 2^n] | a, b : W |]'",
                                      kept(lambda y, z, n: (2 * y) % 2 ** n, mirror=True)),
}


@pytest.mark.parametrize('name', NOT_KEPT)
def test_a_register_not_kept_is_still_the_matrix(name):
    text, entry = NOT_KEPT[name]
    compare(HEAD + text + '\n', entry, SHAPE, SHAPE, (1, 2))


def test_a_column_equal_to_two_rows_keeps_neither():
    # b.1 = a.1 = a.2: the equated columns are read once more by the track, and no register stays: no one map, a product
    text = ("param n >= 1\ntable c : Range 2 -> Index = (1, 0)\n[| [b.1 == a.1 and b.1 == a.2 and "
            "b.2 == (a.3 + c[a.1]) mod 2^n] | a : Range 2 * Range 2 * Qubits n, b : Range 2 * Qubits n |]\n")
    compare(text, lambda a, b, n: b[0] == a[0] == a[1] and b[1] == (a[2] + (1, 0)[a[0]]) % 2 ** n,
            lambda n: [2, 2, 2 ** n], lambda n: [2, 2 ** n], (1, 2))
    first = integration.head(text)[0]
    assert not first['realization'].startswith('map⟨') and 'map⟨' in first['realization'], first['realization']
    assert first['efficient'] and first['alpha']['expression'] == '1'


def test_the_kept_component_of_another_extent():
    # the rows' D larger than the columns': the table covers what is read, the map
    wide = ('param n >= 1\ntable c : Range 5 -> Index = (1, -1, 0, 2, 3)\n[| [a.2 == b.2 and a.1 == (b.1 + c[a.2]) mod '
            '2^n] | a : Qubits n * Range 5, b : Qubits n * Range 3 |]\n')
    compare(wide, kept(lambda y, z, n: (y + (1, -1, 0, 2, 3)[z]) % 2 ** n), lambda n: [2 ** n, 5], lambda n: [2 ** n, 3],
            (1, 2))
    integration.the_map(wide)
    # smaller: the pin holds on the smaller, but no map reads a table short of the column's extent yet
    narrow = ('param n >= 1\ntable c : Range 3 -> Index = (1, -1, 0)\n[| [a.2 == b.2 and a.1 == (b.1 + c[a.2]) mod 2^n] '
              '| a : Qubits n * Range 3, b : Qubits n * Range 5 |]\n')
    compare(narrow, fw, lambda n: [2 ** n, 3], lambda n: [2 ** n, 5], (1, 2))
    first = integration.head(narrow)[0]
    assert not first['realization'].startswith('map⟨'), first['realization']


# A track goes on from the next candidate where the first gives none, the register kept in the one that does.
CANDIDATES = {
    # a.1 first: a.2 is on the row, equal to no column, no register; so a.2 is the track, a.1 its register b.1
    'a register of the row': ('[| [a.1 == b.1 and b.2 == (a.2 + a.1) mod 2^n] | a, b : Range 3 * Qubits n |]',
                              lambda a, b, n: a[0] == b[0] and b[1] == (a[1] + a[0]) % 2 ** n,
                              lambda n: [3, 2 ** n], lambda n: [3, 2 ** n], (1, 2)),
    # a.1 first: mod 4 is not one-to-one on Range 8; so a.2, on Range 4, is the track, a.1 its register b.3
    'not one-to-one': ('[| [b.1 == (a.1 + a.2) mod 4 and a.1 == b.3 and a.2 == b.2] '
                       '| a : Range 8 * Range 4, b : Range 4 * Range 4 * Range 8 |]',
                       lambda a, b, n: b[0] == (a[0] + a[1]) % 4 and a[0] == b[2] and a[1] == b[1],
                       lambda n: [8, 4], lambda n: [4, 4, 8], (1,)),
}


@pytest.mark.parametrize('name', CANDIDATES)
def test_a_track_goes_on_from_the_next_candidate(name):
    body, entry, rows, cols, sizes = CANDIDATES[name]
    text = 'param n >= 1\n' + body + '\n'
    compare(text, entry, rows, cols, sizes)
    integration.the_map(text)


def equal_rows(body, rows='Qubits n * Qubits n', cols='Qubits n'):
    return f'param n >= 1\n[| [{body}] | a : {rows}, b : {cols} |]\n'


# A forward map's image reading a row component equal to a column's: its candidates see that column.
EQUAL_ROWS = {
    'a shift of it': (equal_rows('a.1 == a.2 + 1 and a.2 == b'),
                      lambda a, b, n: a[0] == b[0] + 1 and a[1] == b[0],
                      lambda n: [2 ** n, 2 ** n], lambda n: [2 ** n]),
    'the factors swapped': (equal_rows('a.2 == b and a.1 == a.2 + 1'),
                            lambda a, b, n: a[0] == b[0] + 1 and a[1] == b[0],
                            lambda n: [2 ** n, 2 ** n], lambda n: [2 ** n]),
    'below 0': (equal_rows('a.1 == a.2 - 1 and a.2 == b'),
                lambda a, b, n: a[0] == b[0] - 1 and a[1] == b[0],
                lambda n: [2 ** n, 2 ** n], lambda n: [2 ** n]),
    'itself': (equal_rows('a.1 == a.2 and a.2 == b'),
               lambda a, b, n: a[0] == b[0] and a[1] == b[0],
               lambda n: [2 ** n, 2 ** n], lambda n: [2 ** n]),
    'a doubling': (equal_rows('a.1 == 2 * a.2 and a.2 == b', 'Qubits (n + 1) * Qubits n'),
                   lambda a, b, n: a[0] == 2 * b[0] and a[1] == b[0],
                   lambda n: [2 ** (n + 1), 2 ** n], lambda n: [2 ** n]),
    'beside a column, the column first': (equal_rows('a.1 == (a.2 + b.2) mod 2^n and a.2 == b.1', cols='Qubits n * Qubits n'),
                                          lambda a, b, n: a[0] == (b[0] + b[1]) % 2 ** n and a[1] == b[0],
                                          lambda n: [2 ** n, 2 ** n], lambda n: [2 ** n, 2 ** n]),
    'beside a column, the pin first': (equal_rows('a.2 == b.1 and a.1 == (a.2 + b.2) mod 2^n', cols='Qubits n * Qubits n'),
                                       lambda a, b, n: a[0] == (b[0] + b[1]) % 2 ** n and a[1] == b[0],
                                       lambda n: [2 ** n, 2 ** n], lambda n: [2 ** n, 2 ** n]),
    'two of them': (equal_rows('a.1 == (a.2 + a.3) mod 2^n and a.2 == b.1 and a.3 == b.2', 'Qubits n * Qubits n * Qubits n',
                               'Qubits n * Qubits n'),
                    lambda a, b, n: a[0] == (b[0] + b[1]) % 2 ** n and a[1] == b[0] and a[2] == b[1],
                    lambda n: [2 ** n] * 3, lambda n: [2 ** n, 2 ** n]),
    'the row narrower than the column': (equal_rows('a.1 == a.2 + 1 and a.2 == b', 'Range 2 * Range 3', 'Range 7'),
                                         lambda a, b, n: a[0] == b[0] + 1 and a[1] == b[0],
                                         lambda n: [2, 3], lambda n: [7]),
    'the row wider than the column': (equal_rows('a.1 == a.2 + 1 and a.2 == b', 'Range 6 * Range 7', 'Range 3'),
                                      lambda a, b, n: a[0] == b[0] + 1 and a[1] == b[0],
                                      lambda n: [6, 7], lambda n: [3]),
}


@pytest.mark.parametrize('name', EQUAL_ROWS)
def test_a_row_equal_to_a_column_is_read_on_it(name):
    text, entry, rows, cols = EQUAL_ROWS[name]
    compare(text, entry, rows, cols, (1, 2))
    integration.the_map(text)


# Where the column read twice leaves no step (b.1 + b.1, b.1 xor b.1), or the rows read each other: whatever the
# compiler picks, its circuit is the matrix.
NOT_A_READ = {
    'a sum with itself': (equal_rows('a.1 == (a.2 + b) mod 2^n and a.2 == b'),
                          lambda a, b, n: a[0] == 2 * b[0] % 2 ** n and a[1] == b[0],
                          lambda n: [2 ** n, 2 ** n], lambda n: [2 ** n]),
    'an xor with itself': (equal_rows('a.1 == (a.2 xor b) and a.2 == b'),
                           lambda a, b, n: a[0] == 0 and a[1] == b[0],
                           lambda n: [2 ** n, 2 ** n], lambda n: [2 ** n]),
    'a chain': (equal_rows('a.1 == a.2 + 1 and a.2 == a.3 + 1 and a.3 == b', 'Qubits n * Qubits n * Qubits n'),
                lambda a, b, n: a[0] == b[0] + 2 and a[1] == b[0] + 1 and a[2] == b[0],
                lambda n: [2 ** n] * 3, lambda n: [2 ** n]),
    'each through the other': (equal_rows('a.1 == (a.2 + b.2) mod 2^n and a.2 == (a.1 + b.1) mod 2^n',
                                          cols='Qubits n * Qubits n'),
                               lambda a, b, n: a[0] == (a[1] + b[1]) % 2 ** n and a[1] == (a[0] + b[0]) % 2 ** n,
                               lambda n: [2 ** n, 2 ** n], lambda n: [2 ** n, 2 ** n]),
}


@pytest.mark.parametrize('name', NOT_A_READ)
def test_a_row_read_no_map_takes_is_still_the_matrix(name):
    text, entry, rows, cols = NOT_A_READ[name]
    compare(text, entry, rows, cols, (1, 2))


# A mirror adding a function of a family's index, no modulus: the range is read off y − T[t], not y − t.
TABLES = {'f': (3, 2), 'g': (0, 5), 'h': (-3, -2), 'large': (9, 0), 'one sign down': (-1, -4), 'mixed': (5, -5)}


def family(values, form='sum', extra=0):
    """The program: the family's adjoint."""
    entries = ', '.join(str(v) for v in values)
    plus = f' + {extra}' if extra else ''
    return (f'param n >= 1\ntable f : Range {len(values)} -> Index = ({entries})\n({form} t : Range {len(values)}. '
            f"[| [i == j + f[t]{plus}] | i, j : Qubits n |])'\n")


@pytest.mark.parametrize('name', TABLES)
@pytest.mark.parametrize('extra', (0, 1))
def test_a_familys_function_in_a_mirror_is_the_matrix(name, extra):
    values = TABLES[name]
    text = family(values, extra=extra)
    entry = lambda a, b, n: sum(b[0] == a[0] + v + extra for v in values)  # noqa: E731
    compare(text, entry, lambda n: [2 ** n], lambda n: [2 ** n], (1, 2, 3, 4))


@pytest.mark.parametrize('name', TABLES)
def test_a_direct_sum_of_a_familys_function_in_a_mirror_is_the_matrix(name):
    values = TABLES[name]
    text = family(values, form='dsum')
    k = len(values)

    def entry(a, b, n):
        return a[0] == b[0] and b[1] == a[1] + values[a[0]]

    compare(text, entry, lambda n: [k, 2 ** n], lambda n: [k, 2 ** n], (1, 2, 3))


@pytest.mark.parametrize('body,value', [('t * t', lambda t: t * t), ('t', lambda t: t), ('2 * t + 3', lambda t: 2 * t + 3)])
def test_a_formula_of_a_familys_index_in_a_mirror_is_the_matrix(body, value):
    text = f"(sum t : Range 3. [| [i == j + {body}] | i, j : Qubits n |])'\n"
    entry = lambda a, b, n: sum(b[0] == a[0] + value(t) for t in range(3))  # noqa: E731
    compare('param n >= 1\n' + text, entry, lambda n: [2 ** n], lambda n: [2 ** n], (1, 2, 3))


@pytest.mark.parametrize('name', TABLES)
def test_a_familys_function_written_as_its_inverse_is_the_matrix(name):
    values = TABLES[name]
    entries = ', '.join(str(v) for v in values)
    text = (f'param n >= 1\ntable f : Range {len(values)} -> Index = ({entries})\n'
            f'sum t : Range {len(values)}. [| [i == j - f[t]] | i, j : Qubits n |]\n')
    entry = lambda a, b, n: sum(a[0] == b[0] - v for v in values)  # noqa: E731
    compare(text, entry, lambda n: [2 ** n], lambda n: [2 ** n], (1, 2, 3))


# A written row with two tracks, a.1 == b.1 and a.1 == A(b.2, c[b.3]), b.3 kept: the second reads the value the first
# confined, so b.2 needs no flag of its own where A's inverse stays inside its extent. Read off y + b.3, not y + c[b.3],
# it would say so wrongly, the padding's flag would go, and a padded column would have an entry.
SUBTRACT = ('b.2 - c[b.3]', lambda y, z, c: y - c[z])
EQUATIONS = {
    'the entry past the extent': (SUBTRACT, 3, (0, 3)),
    'the entry reaching the padding': (SUBTRACT, 3, (0, 2)),
    'the large entry first': (SUBTRACT, 3, (3, 0)),
    'one past 4': (SUBTRACT, 5, (0, 4)),
    'one past 5': (SUBTRACT, 6, (0, 5)),
    'a function of the register': (('b.2 - 2 * b.3', lambda y, z, c: y - 2 * z), 3, (0, 0)),
    'inside the extent': (SUBTRACT, 3, (0, 1)),
    'one value': (SUBTRACT, 3, (2, 2)),
    'three entries': (SUBTRACT, 3, (0, 3, 1)),
    'added': (('b.2 + c[b.3]', lambda y, z, c: y + c[z]), 3, (0, -2)),
}


def two_tracks(formula, extent, table):
    k = len(table)
    return (f"param n >= 1\ntable c : Range {k} -> Index = ({', '.join(str(v) for v in table)})\n"
            f'[| [a.1 == b.1 and a.1 == {formula} and a.2 == b.3] | a : Range 2 * Range {k}, '
            f'b : Range 2 * Range {extent} * Range {k} |]\n')


@pytest.mark.parametrize('name', EQUATIONS)
def test_a_second_track_keeps_the_flag_of_its_padding(name):
    (formula, value), extent, table = EQUATIONS[name]
    text = two_tracks(formula, extent, table)
    entry = lambda a, b, n: a[0] == b[0] and a[0] == value(b[1], b[2], table) and a[1] == b[2]  # noqa: E731
    compare(text, entry, lambda n: [2, len(table)], lambda n: [2, extent, len(table)], (1,))
    integration.the_map(text)


def test_a_second_track_keeps_the_flag_of_a_padding_in_n():
    # b.2 = y + c[b.3] reaches past 2^n + 1 at n = 1, 2, where y + b.3 stays inside it
    text = two_tracks(SUBTRACT[0], '(2^n + 1)', (0, 3))
    entry = lambda a, b, n: a[0] == b[0] and a[0] == b[1] - (0, 3)[b[2]] and a[1] == b[2]  # noqa: E731
    compare(text, entry, lambda n: [2, 2], lambda n: [2, 2 ** n + 1, 2], (1, 2))
    integration.the_map(text)


# Products: the adjoint's shift under composition.
T = '[| [a == b and a.1 < 2^(n - 1)] | a, b : W |]'
PRODUCTS = {
    "P @ T @ P'": (f"{P} @ {T} @ {P}'", lambda a, b, n: a == b and (a[0] - C[a[1]]) % 2 ** n < 2 ** (n - 1)),
    "P @ P'": (f"{P} @ {P}'", lambda a, b, n: a == b),
    "P' @ P": (f"{P}' @ {P}", lambda a, b, n: a == b),
}


@pytest.mark.parametrize('name', PRODUCTS)
def test_products_with_the_adjoint_are_efficient(name):
    body, entry = PRODUCTS[name]
    compare(HEAD + body + '\n', entry, SHAPE, SHAPE, (1, 2, 3))
    first = integration.head(HEAD + body + '\n')[0]
    assert first['efficient'], first['realization']
    assert first['alpha']['expression'] == '1'
