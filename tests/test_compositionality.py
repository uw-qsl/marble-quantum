"""Compositionality: basic structures, each under the language's operators, compile to an efficient circuit
with no fallback. A census runs each basic structure under every operator; this is its regression subset,
one case per root cause fixed:

- the adjoint and the conjugate, of a matrix and of an entry: conj was kept around a whole entry, so that
  conj((-1)^parity(i & j) / sqrt(2^n)) hid the Walsh–Hadamard transform from its reader, and
  conj([i < N - 1]·[i == j]) a real diagonal from its loading class. math::formula pushes conj to the leaves
  (FormulaReal.cpp);
- an equation spelled other than [row = image of the column]: [i + j == N - 1] fell back where [i == N - 1 - j] did
  not, [i xor j == 1] where [i == j xor 1] did not, (j + N - 1) mod N where (N - 1 + j) mod N did not. Every factor is
  read with its equation solved for an axis it determines (isolatedPin, Queries::factors), and a map's modular
  step reads the sum under the mod in any spelling, a family's index among its terms (MapSteps.cpp)."""
import json

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

QUBITS = ('param n >= 1', 'Qubits n', {'n': [3, 100]})
RANGE = ('param N >= 2', 'Range N', {'N': [5, 2 ** 100]})
BASICS = {
    'hadamard': (QUBITS, '(-1)^parity(i & j) / sqrt(2^n)'),
    'qft2': (QUBITS, 'phase(i * j, 2^n) / sqrt(2^n)'),
    'phase2': (QUBITS, 'phase(i, 2^n) * [i == j]'),
    'bitflip': (QUBITS, '(prod k : Range n. (if bit(i, k) == bit(j, k) then 3/4 else 1/4))'),
    'popdiag': (QUBITS, '(1/2)^(sum k : Range n. bit(i, k)) * [i == j]'),
    'cmpdiag': (RANGE, '[i < N - 1] * [i == j]'),
    'geomdiag': (RANGE, '(1/2)^i * [i == j]'),
    'lindiag': (RANGE, 'i * [i == j]'),
}
CONJUGATES = {
    'adjoint': "A'",
    'conjugate': 'conj(A)',
    'entry adjoint': '[| conj(a(j, i)) | i, j : REG |]',
    'entry conjugate': '[| conj(a(i, j)) | i, j : REG |]',
}


def program(basic: str, body: str) -> tuple[str, dict]:
    (head, reg, sizes), entry = BASICS[basic]
    text = f'{head}\ndef a(i, j) = {entry}\ndef A = [| a(i, j) | i, j : {reg} |]\n{body.replace("REG", reg)}'
    return text, sizes


def head(text: str, sizes: dict) -> dict:
    """The least-α headline at the targets, without lowering."""
    core = core_mlir.program(marble.check_source(text))
    report, *_ = compiler.compile(core, {p: [str(v) for v in s] for p, s in sizes.items()}, {}, False, False, False)
    return next(r for r in json.loads(report)['frontier'] if r['headline'] in ('least α', 'both'))


def assert_efficient(text: str, sizes: dict) -> dict:
    result = head(text, sizes)
    assert result['efficient'], result['realization']
    assert result['blockers'] == [], result['realization']
    assert 'per-value' not in result['realization'], result['realization']
    return result


def assert_exact(text: str, param: str, sizes: list, consts: dict | None = None) -> None:
    """The headline circuit at each size, every column against the denotation (tests/corpus_compile.compare)."""
    import numpy as np
    import corpus_compile

    checked = marble.check_source(text)
    for size in sizes:
        out, blocks, _, _ = compiler.simulate(core_mlir.program(checked), {param: [str(size)]}, consts or {},
                                                 False, False)
        rows, cols, entries, error, _ = blocks[0]
        assert not error, (size, error)
        alpha = float(json.loads(out)['frontier'][0]['alpha']['decimal'][0])
        block = np.array(entries, dtype=complex).reshape(rows, cols)
        values = {k: str(v) for k, v in (consts or {}).items()}
        assert corpus_compile.compare(checked, {param: size}, values, block, alpha) is None, (text, size)


@pytest.mark.parametrize('basic', BASICS)
@pytest.mark.parametrize('form', CONJUGATES)
def test_a_conjugate_is_built_as_its_structure_is(basic, form):
    """The conjugate of a basic structure has its construction and its α (σ₁ is invariant under conj and †), and its
    circuit is the conjugate's, simulated."""
    alone = assert_efficient(*program(basic, '[| a(i, j) | i, j : REG |]'))
    text, sizes = program(basic, CONJUGATES[form])
    conjugated = assert_efficient(text, sizes)
    assert conjugated['alpha']['decimal'] == alone['alpha']['decimal']
    param = next(iter(sizes))
    assert_exact(text, param, [1, 2, 3] if param == 'n' else [2, 3, 5, 6])




# The SSH chain T + T' (corpus L13) with complex hoppings: with conj pushed, two mirror realizations (the structured
# half in T, or in T') tie at every size, and the targets' order chose which the frontier kept; and a sum of diagonals
# whose α cross between sizes, whose cost headline the targets' order chose. The targets are
# put in the order of their values when the request is read (Compile/Targets.cpp), so neither the frontier nor a
# headline reads the order they were asked in.
MIRRORS = [
    ('param N\nconst v, w\ndef T = [| (if j mod 2 == 0 then v else w) * [i == j + 1] | i, j : Range N |]\nT + T\'',
     {'v': '1/2', 'w': '1/3'}, [1, 2, 3]),
    ('param N\nconst v\ndef T = [| v^j * [i == j + 1] | i, j : Range N |]\nT + T\'', {'v': '1/2'}, [1, 2, 3]),
    ('param N >= 2\ndef S = [| (i + 1) * [i == j] + (N - i) * [i == j] + (i * i) * [i == j] | i, j : Range N |]\nS',
     {}, [2, 6, 9]),
]


@pytest.mark.parametrize('text, consts, sizes', MIRRORS)
def test_a_frontier_does_not_depend_on_the_targets_order(text, consts, sizes):
    core = core_mlir.program(marble.check_source(text))

    def members(order):
        report, *_ = compiler.compile(core, {'N': [str(s) for s in order]}, consts, False, False, False)
        report = json.loads(report)
        at = [t['N'] for t in report['targets']]
        return {(m['realization'], m['headline'], tuple(sorted(zip(at, m['alpha']['decimal']))))
                for m in report['frontier']}

    assert members(sizes) == members(sizes[::-1]) == members(sizes[1:] + sizes[:1])
    assert_exact(text, 'N', sizes, consts)


# Each matrix in several spellings, the first the one that compiled before: all efficient at the first's α.
SPELLINGS = {
    'shift by -1': (RANGE, ['[i == (N - 1 + j) mod N]', '[i == (j + N - 1) mod N]', '[i == (j - 1 + N) mod N]',
                           '[i == ((j + N) - 1) mod N]', '[(i + 1) mod N == j]', '[(i - j) mod N == N - 1]',
                           '[(j - i) mod N == 1]', '[i == (N - 1 - (N - 1 - j)) mod N]']),
    'shift by +1': (RANGE, ['[i == (j + 1) mod N]', '[i == (1 + j) mod N]', '[(i - j) mod N == 1]',
                           '[(i + N - j) mod N == 1]', '[(N - 1 - i + j) mod N == N - 2]']),
    'reflection': (RANGE, ['[i == N - 1 - j]', '[i + j == N - 1]', '[N - 1 == i + j]', '[j == N - 1 - i]',
                          '[j + i + 1 == N]', '[i - (N - 1) == -j]']),
    'identity': (RANGE, ['[i == j]', '[i - j == 0]', '[(i + N - j) mod N == 0]', '[j - i == 0]',
                        '[-i == -j]', '[i + 3 == j + 3]']),
    'flip bit 0': (QUBITS, ['[i == j xor 1]', '[i xor j == 1]', '[j xor i == 1]', '[1 == i xor j]',
                           '[i xor 1 == j]', '[(i xor 1) xor j == 0]']),
    'complement': (QUBITS, ['[i == 2^n - 1 - j]', '[i + j == 2^n - 1]', '[i == j xor (2^n - 1)]',
                           '[i xor j == 2^n - 1]']),
}


@pytest.mark.parametrize('matrix', SPELLINGS)
def test_every_spelling_of_a_map_is_built(matrix):
    (head_, reg, sizes), spellings = SPELLINGS[matrix]
    alphas = []
    for entry in spellings:
        result = assert_efficient(f'{head_}\n[| {entry} | i, j : {reg} |]', sizes)
        alphas.append(result['alpha']['decimal'])
        param = next(iter(sizes))
        assert_exact(f'{head_}\n[| {entry} | i, j : {reg} |]', param, [1, 2, 3] if param == 'n' else [2, 3, 4, 5, 6])
    assert all(a == alphas[0] for a in alphas), dict(zip(spellings, alphas))


# A diagonal whose weight is a product of factors each built (i·i, i^2, i·(1/2)^i, an interval times a linear weight, a
# phase times a linear weight): the product of the factors' diagonals (the rule `diagonal factors`, Normalize/Splits.cpp); each fell back.
PRODUCTS = {
    'i times i': ('param N >= 2', 'Range N', 'i * i', {'N': [5, 2 ** 100]}),
    'i squared': ('param N >= 2', 'Range N', 'i^2', {'N': [5, 2 ** 100]}),
    'i times a geometric weight': ('param N >= 2', 'Range N', 'i * (1/2)^i', {'N': [5, 2 ** 100]}),
    'an interval times a linear weight': ('param N >= 2', 'Range N', '[i < N - 1] * (i + 1)', {'N': [5, 2 ** 100]}),
    'a phase times a linear weight': ('param n >= 1', 'Qubits n', 'phase(i, 2^n) * i', {'n': [3, 100]}),
}


@pytest.mark.parametrize('name', PRODUCTS)
def test_a_product_of_built_weights_is_built(name):
    head_, reg, weight, sizes = PRODUCTS[name]
    result = assert_efficient(f'{head_}\n[| {weight} * [i == j] | i, j : {reg} |]', sizes)
    assert ' @ ' in result['realization'], result['realization']


# A family whose weights have signs, read at the matrix or in the entry (the table's band (−1, 2, −1): the Toeplitz
# tridiagonal), and a family weight read inside the body (Saturate/FamilyWeights.cpp): the weighted LCU at α = Σ|w|.
SIGNED = {
    'signed weights': 'sum d : Range 3. c[d] * [| [i == (j + N + d - 1) mod N] | i, j : Range N |]',
    'signed weights in the entry': '[| sum d : Range 3. c[d] * [i == (j + N + d - 1) mod N] | i, j : Range N |]',
}


@pytest.mark.parametrize('name', SIGNED)
def test_a_signed_family_is_one_lcu(name):
    text = f'param N >= 2\ntable c : Range 3 -> Value = (-1, 2, -1)\n{SIGNED[name]}'
    result = assert_efficient(text, {'N': [5, 2 ** 100]})
    assert set(result['alpha']['decimal']) == {'4.000000000'}, result['alpha']


@pytest.mark.parametrize('name', SIGNED)
@pytest.mark.parametrize('size', [3, 4, 5])
def test_a_signed_family_is_exact(name, size):
    """The signed band's circuit, every column against the denotation: the amplitudes sgn(w)·√|w| forward, √|w| back."""
    import numpy as np
    import corpus_compile

    checked = marble.check_source(f'param N >= 2\ntable c : Range 3 -> Value = (-1, 2, -1)\n{SIGNED[name]}')
    text, blocks, _, _ = compiler.simulate(core_mlir.program(checked), {'N': [str(size)]}, {}, False, False)
    rows, cols, entries, error, _ = blocks[0]
    assert not error, error
    alpha = float(json.loads(text)['frontier'][0]['alpha']['decimal'][0])
    block = np.array(entries, dtype=complex).reshape(rows, cols)
    assert corpus_compile.compare(checked, {'N': size}, {}, block, alpha) is None


# An equation whose variable is on both sides is no pin of it: [j == (i + j) mod N] is [i == 0], [i xor j == i] is
# [j == 0] (each fell to the per-value loader).
BOTH_SIDES = {
    'the column on both sides, mod N': ('param N >= 2', 'Range N', '[j == (i + j) mod N]', [2, 3, 5]),
    'the same reversed': ('param N >= 2', 'Range N', '[(i + j) mod N == j]', [2, 3, 5]),
    'xor, the row on both sides': ('param n >= 1', 'Qubits n', '[i xor j == i]', [1, 2, 3]),
    'xor, cancelled': ('param n >= 1', 'Qubits n', '[i == i xor j xor 1]', [1, 2, 3]),
}


@pytest.mark.parametrize('name', BOTH_SIDES)
def test_an_equation_with_its_variable_on_both_sides_is_solved(name):
    head_, reg, entry, sizes = BOTH_SIDES[name]
    text = f'{head_}\n[| {entry} | i, j : {reg} |]'
    param = head_.split()[1]
    assert_efficient(text, {param: [3, 100] if param == 'n' else [5, 2 ** 100]})
    assert_exact(text, param, sizes)


# A map that reads a column component twice: |y⟩ → |y, f(y)⟩, the copy by CNOTs from the kept column, then f's steps
# (MapMatch.cpp's copies: each fell to the per-value entry loader, the plain copy too); and y ⊕ R, a CNOT from another
# kept component into one.
FANOUT = {
    'a copy': ('param n >= 1', 'Qubits n * Qubits n', 'Qubits n', '[x.1 == y] * [x.2 == y]', 'n', [1, 2, 3]),
    'a copy flipped': ('param n >= 1', 'Qubits n * Qubits n', 'Qubits n', '[x.1 == y] * [x.2 == y xor 1]', 'n', [1, 2, 3]),
    'the flip first': ('param n >= 1', 'Qubits n * Qubits n', 'Qubits n', '[x.2 == y xor 1] * [x.1 == y]', 'n', [1, 2, 3]),
    'a copy shifted mod N': ('param N >= 2', 'Range N * Range N', 'Range N', '[x.1 == y] * [x.2 == (y + 1) mod N]', 'N',
                             [2, 3, 5]),
    'a CNOT between components': ('param n >= 1', 'Qubits n * Qubits n', 'Qubits n * Qubits n',
                                  '[x.1 == y.1] * [x.2 == y.2 xor y.1]', 'n', [1, 2]),
}


@pytest.mark.parametrize('name', FANOUT)
def test_a_column_read_twice_is_a_map(name):
    head_, rows, cols, entry, param, sizes = FANOUT[name]
    text = f'{head_}\n[| {entry} | x : {rows}, y : {cols} |]'
    result = assert_efficient(text, {param: [3, 100] if param == 'n' else [5, 2 ** 100]})
    assert result['realization'].startswith('map'), result['realization']
    assert set(result['alpha']['decimal']) == {'1.000000000'}
    assert_exact(text, param, sizes)


# The exponential split (Products.cpp) on a phase as on an exp, phase(a + b, m) = phase(a, m)·phase(b, m) at every m,
# and on a negated or scaled sum, whose summands the summands view reads by distributivity (math/lib/Views.cpp): each
# fell to the per-value entry loader.
SPLITS = {
    'a 2D circulant, negated': ('param N >= 2', 'Range N * Range N',
                                'exp(-(((x.1 - y.1) mod N) + ((x.2 - y.2) mod N)))', 'N', [2, 3]),
    'a 2D transform': ('param n >= 1', 'Range (2^n) * Range (2^n)', 'phase(x.1 * y.1 + x.2 * y.2, 2^n) / 2^n', 'n',
                       [1, 2]),
    'its adjoint, negated': ('param n >= 1', 'Range (2^n) * Range (2^n)', 'phase(-(x.1 * y.1 + x.2 * y.2), 2^n) / 2^n',
                             'n', [1, 2]),
    'a rank-one phase': ('param N >= 2', 'Range N', 'phase(x + N - y, N) / N', 'N', [2, 3, 5]),
    'a rank-one phase, scaled': ('param n >= 1', 'Range (2^n)', 'phase(-2 * (x + y), 2^n) / 2^n', 'n', [1, 2, 3]),
    'a rank-one phase, shifted': ('param N >= 2', 'Range N', 'phase(x - y + 1, N) / N', 'N', [2, 3, 5]),
    'a phase of a sum, diagonal': ('param n >= 1', 'Range (2^n) * Range (2^n)', 'phase(x.1 + x.2, 2^n) * [x == y]', 'n',
                                   [1, 2]),
    'a geometric rank one, negated': ('param N >= 2', 'Range N', '2^(-(x + y))', 'N', [2, 3, 5]),
}


@pytest.mark.parametrize('name', SPLITS)
def test_an_exponential_of_a_negated_sum_or_a_phase_splits(name):
    head_, reg, entry, param, sizes = SPLITS[name]
    text = f'{head_}\n[| {entry} | x, y : {reg} |]'
    assert_efficient(text, {param: [3, 100] if param == 'n' else [5, 2 ** 100]})
    assert_exact(text, param, sizes)


# A diagonal of an exponential of a multiple of the index: exp(a·x) is (exp a)^x, and s^(a·x) is (s^a)^x, for a closed
# and real (s positive where a is no integer), so a bit product as s^x is (BitExponential.h); each was a per-value
# diagonal, its gates linear in N.
EXPONENTIALS = {
    'exp(-x)': ('Range N', 'exp(-x)', [2, 3, 5]),
    'exp(-2x)': ('Range N', 'exp(-2 * x)', [2, 3, 5]),
    'exp(-x / N)': ('Range N', 'exp(-x / N)', [2, 3, 5]),
    '2^(x / N)': ('Range N', '2^(x / N)', [2, 3, 5]),
    'on two axes': ('Range N * Range N', 'exp(-(x.1 + 2 * x.2))', [2, 3]),
}


@pytest.mark.parametrize('name', EXPONENTIALS)
def test_an_exponential_diagonal_is_a_bit_product(name):
    reg, weight, sizes = EXPONENTIALS[name]
    text = f'param N >= 2\n[| {weight} * [x == y] | x, y : {reg} |]'
    result = assert_efficient(text, {'N': [5, 2 ** 100]})
    assert 'bit product' in result['realization'], result['realization']
    assert_exact(text, 'N', sizes)


# A negative base to a power that is no integer has complex values at odd x: no bit product, built as it may be, exact.
def test_a_negative_base_to_a_fraction_is_no_bit_product():
    text = 'param N >= 2\n[| (-2.0)^(x / 2) * [x == y] | x, y : Range N |]'
    assert 'bit product' not in head(text, {'N': [5]})['realization']
    assert_exact(text, 'N', [2, 3, 5])


# A diagonal of a function of one bit, the bit in any spelling (x mod 2, (x div 2) mod 2, (x >> 1) mod 2): the
# register's diagonal of one bit (bitOf, RegisterDiagonal.h), its small diagonal the table's; each was a per-value
# diagonal.
ONE_BIT = {
    'even': '[x mod 2 == 0]',
    'one minus odd': '1 - (x mod 2)',
    'a digit': '(x div 2) mod 2',
    'a shifted digit': '(x >> 1) mod 2',
    'an if of the bit': 'if x mod 2 == 1 then 1/2 else -2',
    'the bit itself': 'bit(x, 1)',
}


@pytest.mark.parametrize('name', ONE_BIT)
def test_a_diagonal_of_one_bit_is_a_register_diagonal(name):
    text = f'param N >= 2\n[| ({ONE_BIT[name]}) * [x == y] | x, y : Range N |]'
    result = assert_efficient(text, {'N': [5, 2 ** 100]})
    assert 'diagonal⟨bits⟨' in result['realization'], result['realization']
    assert_exact(text, 'N', [4, 5, 7])


# A product by an odd number is a map's step (MapSteps.cpp, circuit::multiplyOdd): (u·j + k) mod 2^n in any spelling,
# and c·j in the ring, c = ±2^s·u; each fell to the per-value entry loader.
PRODUCTS_MAPS = {
    '3j mod 2^n': ('param n >= 1', 'Qubits n', '[i == (3 * j) mod 2^n]', 'n', [1, 2, 3]),
    '5j + 3 mod 2^n': ('param n >= 1', 'Qubits n', '[i == (j * 5 + 3) mod 2^n]', 'n', [1, 2, 3]),
    '(j + 1)·3 + 2 mod 2^n': ('param n >= 1', 'Qubits n', '[i == ((j + 1) * 3 + 2) mod 2^n]', 'n', [1, 2, 3]),
    '1 − 3j mod 2^n': ('param n >= 1', 'Qubits n', '[i == (1 - 3 * j) mod 2^n]', 'n', [1, 2, 3]),
    '3j in the ring': ('param N >= 2', 'Range N', '[i == 3 * j]', 'N', [2, 5, 7]),
    '6j + 1 in the ring': ('param N >= 2', 'Range N', '[i == 6 * j + 1]', 'N', [2, 7, 13]),
    'N − 3j in the ring': ('param N >= 2', 'Range N', '[i == N - 3 * j]', 'N', [2, 5, 7]),
}


@pytest.mark.parametrize('name', PRODUCTS_MAPS)
def test_a_product_by_an_odd_number_is_a_map(name):
    head_, reg, entry, param, sizes = PRODUCTS_MAPS[name]
    text = f'{head_}\n[| {entry} | i, j : {reg} |]'
    result = assert_efficient(text, {param: [3, 100] if param == 'n' else [5, 2 ** 100]})
    assert result['realization'].startswith('map'), result['realization']
    assert_exact(text, param, sizes)


# A diagonal of a function of a few bits at closed places, of x's low bits (a residue mod 2^m), or of a residue mod M
# computed into fresh qubits (28 October): each a per-value diagonal, gates linear in N; now the small register's
# diagonal by a loading class, on Range N (padded) and Qubits n.
REGISTERS = {
    'cz': '(-1)^(bit(x, 0) * bit(x, 1))',
    'cz far': '(-1)^(bit(x, 0) * bit(x, 2))',
    'bits equal': '[bit(x, 0) == bit(x, 1)]',
    'an if of two bits': 'if bit(x, 0) == 1 and bit(x, 1) == 0 then 2 else 1/2',
    'a residue mod 4': '[x mod 4 == 1]',
    'its value': 'x mod 4',
    'a residue mod 3': 'x mod 3',
    'a table of it': 't[x mod 3]',
    'a bracket of it': '[x mod 3 == 0]',
    'a sum of brackets': 'sum k : Range 3. k * [x mod 3 == k]',
    'a phase of it': 'phase(x mod 3, 3)',
    'an affine residue': '(2 * x + 1) mod 6',
}


@pytest.mark.parametrize('name', REGISTERS)
def test_a_diagonal_of_a_small_register(name):
    weight = REGISTERS[name]
    table = 'table t : Range 3 -> Value = (1, -2, 3)\n' if 't[' in weight else ''
    for shape, param, sizes, exact in (('Range N', 'N >= 8', {'N': [9, 2 ** 100]}, [8, 9, 11]),
                                        ('Qubits n', 'n >= 3', {'n': [3, 100]}, [3, 4])):
        text = f'param {param}\n{table}[| ({weight}) * [x == y] | x, y : {shape} |]'
        result = assert_efficient(text, sizes)
        assert 'diagonal⟨' in result['realization'], result['realization']
        assert_exact(text, param.split()[0], exact)


# A family's index read in its body's weight (28 October): each fell back to a per-value loader; now the index is a
# whole component of the small register, its qubits the family's own (a direct sum's index, an LCU's select), beside a
# few bits of x or alone, and a product over the bits whose body carries the pin [i == j] (Π_k [c] = [c] over a bit
# at least).
FAMILY_REGISTERS = {
    'a sign by the index': ('param n >= 2\ndsum t : Range 2. [| (-1)^(t * bit(i, 0)) * [i == j] | i, j : Qubits n |]',
                            'n', [2, 3, 4], 'diagonal⟨bits⟨'),
    'a scale by the index': ('param N >= 2\ndsum t : Range 3. (t + 1) * [| [i == j] | i, j : Range N |]', 'N',
                             [2, 3, 5], 'diagonal⟨family⟨'),
    'a phase by the index': ('param N >= 2\nsum t : Range 3. phase(t, 3) * [| [i == (j + t) mod N] | i, j : Range N |]',
                             'N', [2, 3, 5], 'diagonal⟨family⟨'),
    'the pin in the product': ('param n >= 2\n[| prod k : Range n. (if bit(i, k) == 1 then -1 else 1) * [i == j] '
                               '| i, j : Qubits n |]', 'n', [2, 3, 4], 'bit product'),
}


@pytest.mark.parametrize('name', FAMILY_REGISTERS)
def test_a_family_index_is_a_register(name):
    text, param, sizes, word = FAMILY_REGISTERS[name]
    result = assert_efficient(text, {param: [3, 100] if param == 'n' else [5, 2 ** 100]})
    assert word in result['realization'], result['realization']
    assert_exact(text, param, sizes)


# A conditional with a branch 0 is its condition's bracket times the other branch (its definition), the condition
# negated where the then branch is 0 (≠ as =, < as ≥): math/lib/Views.cpp's factors. Each fell back.
CONDITIONALS = {
    'a diagonal by if': 'if i == j then i else 0',
    'one bit by if': 'if i == j then (i mod 2) else 0',
    'the else branch': 'if i != j then 0 else (1/2)^i',
    'a shift by if': 'if i == j + 1 then 2 else 0',
}


@pytest.mark.parametrize('name', CONDITIONALS)
def test_a_conditional_with_a_branch_zero_is_a_bracket(name):
    text = f'param N >= 2\n[| {CONDITIONALS[name]} | i, j : Range N |]'
    assert_efficient(text, {'N': [5, 2 ** 100]})
    assert_exact(text, 'N', [2, 3, 5])


# A diagonal of a phase of degree 2 in the index, phase(q·x² + a·x + b, M): the phase polynomial class's phases on x's
# bits under their pairs' (PhasePolynomial.h); each fell to the per-value loader.
DEGREE_2 = {
    'a chirp': ('param N >= 2', 'Range N', 'phase(i * i, N)', 'N', [2, 3, 5]),
    'over 2N': ('param N >= 2', 'Range N', 'phase(i * (i + 1), 2 * N)', 'N', [2, 3, 5]),
    'on 2^n': ('param n >= 1', 'Qubits n', 'phase(i * i, 2^n)', 'n', [1, 2, 3]),
    'half-integers': ('param N >= 2', 'Range N', 'phase(i * (i + 1) / 2, N)', 'N', [2, 3, 5]),
    'a literal modulus': ('param N >= 2', 'Range N', 'phase(-3 * i * i + i, 7)', 'N', [2, 3, 5]),
}


@pytest.mark.parametrize('name', DEGREE_2)
def test_a_phase_of_degree_2_is_a_phase_polynomial(name):
    head_, reg, weight, param, sizes = DEGREE_2[name]
    text = f'{head_}\n[| {weight} * [i == j] | i, j : {reg} |]'
    result = assert_efficient(text, {param: [3, 100] if param == 'n' else [5, 2 ** 100]})
    assert 'phase polynomial' in result['realization'], result['realization']


# The sign view reads bit and sign comparisons as a parity check. At width
# 100 the mixed comparisons have α = 2^100 and use only Clifford gates.
# The diagonal and bitwise bracket examples keep their specialized circuits.
BRACKET_SIGNS = {
    'the checkerboard': ('param N >= 2\n[| [(i + j) mod 2 == 0] | i, j : Range N |]', 'N', [2, 3, 5]),
    'a parity of xor': ('param n >= 2\n[| [parity(i xor j) == 0] | i, j : Qubits n |]', 'n', [2, 3]),
    'equal parities': ('param n >= 2\n[| [parity(i) == parity(j)] | i, j : Qubits n |]', 'n', [2, 3]),
    'unequal parities': ('param N >= 2\n[| [parity(i) != parity(j)] | i, j : Range N |]', 'N', [2, 3, 5]),
    'equal signs': ('param n >= 2\n[| [(-1)^parity(i) == (-1)^parity(j)] | i, j : Qubits n |]', 'n', [2, 3]),
    'an even diagonal': ('param N >= 2\n[| [i == j] * [parity(i) == 0] | i, j : Range N |]', 'N', [2, 3, 5]),
    'disjoint pairs': ('param n >= 2\n[| [(i & j) == 0] | i, j : Qubits n |]', 'n', [2, 3]),
}


@pytest.mark.parametrize('name', BRACKET_SIGNS)
def test_a_comparison_of_bits_is_signs(name):
    text, param, sizes = BRACKET_SIGNS[name]
    result = assert_efficient(text, {param: [3, 100] if param == 'n' else [5, 2 ** 100]})
    if name in ('an even diagonal', 'disjoint pairs'):
        assert 'loader' not in result['realization'], result['realization']
    else:
        costs = tuple(int(result[field]['at'][-1]) for field in ('alpha', 't', 'r', 'qubits'))
        assert costs == (2 ** 100, 0, 0, 202), result['realization']
    assert_exact(text, param, sizes)


# A map step that adds a function of a register (28 October): Σ t. ⟦[i = (j + t·t) mod N]⟧ fell to the entry loader,
# a step read only a register itself or a table's entry at it, and a table's entries mod 2^m only; now any formula of
# the register alone over a parameter-free extent, its values tabulated and each reduced mod M (the modular register
# adder's addend where M is no power of 2).
MAP_FUNCTIONS = {
    'shifts by squares': ('param N >= 2\nsum t : Range 3. [| [i == (j + t * t) mod N] | i, j : Range N |]', 'N',
                          [5, 6, 7]),
    'a direct sum of odd shifts': ('param n >= 2\ndsum t : Range 3. [| [i == (j + 2 * t + 1) mod 2^n] | i, j : Qubits n |]',
                                   'n', [2, 3]),
}


@pytest.mark.parametrize('name', MAP_FUNCTIONS)
def test_a_map_adds_a_function_of_a_register(name):
    text, param, sizes = MAP_FUNCTIONS[name]
    result = assert_efficient(text, {param: [3, 100] if param == 'n' else [5, 2 ** 100]})
    assert 'map⟨' in result['realization'] and 'loader' not in result['realization'], result['realization']
    assert_exact(text, param, sizes)
