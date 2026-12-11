"""The evaluator of the denotation: conventions, exactness, limits and speed."""

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError
from helpers import corpus_path


def scalar(body: str, decls: str = '', params=None, consts=None) -> complex:
    """The value of a Value expression, as the single entry of a Unit <- Unit matrix (its double where an irrational
    value reaches it: compared within a tolerance)."""
    prog = marble.check_source(f'{decls}[| {body} | i, j : Unit |]\n')
    m = marble.evaluate_with_doubles(prog, params or {}, consts or {}).matrix
    assert m.shape == (1, 1)
    return complex(m[0, 0])


@pytest.mark.parametrize('body,want', [
    # Index arithmetic
    ('7 mod 3', 1), ('-7 mod 3', 2), ('7 mod -3', -2), ('-7 mod -3', -1), ('5 mod 0', 5), ('-5 mod 0', -5),
    ('(0 - 1) >> 1', -1), ('-5 >> 1', -3), ('5 >> -1', 10), ('5 << -1', 2), ('-5 << -1', -3), ('1 << 3', 8),
    ('parity(7)', 1), ('parity(-1)', 1), ('parity(-3)', 0), ('parity(0)', 0),
    # a negative exponent is the fraction
    ('2^3', 8), ('0^0', 1), ('2^-1', 0.5), ('1^-5', 1), ('(-1)^-3', -1), ('(-1)^-2', 1), ('0^-1', 0), ('(-2)^-1', -0.5),
    ('2^0.5', np.sqrt(2)), ('4^(1/2)', 2), ('(-4)^0.5', 2j), ('0^0.5', 0),
    ('-7 xor 2', -5), ('-8 & 7', 0), ('-1 & 5', 5), ('3 xor 5', 6),
    # Value arithmetic
    ('1 / 0', 0), ('0.5 / 0', 0), ('2^1^2', 2), ('-1^2', -1), ('0.5^2', 0.25), ('0.5^-2', 4), ('0.0^-1', 0),
    ('0.0^0', 1), ('(1/2)^3', 0.125), ('(0 - 2.0)^3', -8),
    ('sqrt(4)', 2), ('sqrt(-1)', 1j), ('sqrt(0 - 1.0)', 1j), ('sqrt(-(1.0))', 1j), ('exp(0)', 1),
    ('phase(1, 4)', 1j), ('phase(5, 4)', 1j), ('phase(-1, 4)', -1j), ('phase(3, 0)', 1), ('phase(0, 0)', 1),
    ('phase(1, -4)', -1j),
    ('[1 < 2]', 1), ('[2 <= 1]', 0), ('[(1, 2) == (1, 2)]', 1), ('[(1, 2) == (2, 1)]', 0), ('[not 1 == 1]', 0),
    ('if 1 == 1 then 2 else 3', 2), ('if 1 == 2 then 2 else 3', 3),
    ('1e-1 * 10', 1), ('0.25 + 0.75', 1), ('im * im', -1), ('pi', np.pi),
])
def test_conventions(body, want):
    assert abs(scalar(body) - want) < 1e-12


def test_sums_and_products_of_values():
    assert scalar('sum k : Range 5. k') == 10
    assert scalar('prod k : Range 4. k + 1') == 24
    assert scalar('sum a : Range 2 * Range 3. a.1 * 3 + a.2') == 15
    assert scalar('sum k : Range 3. sum l : Range 3. [k < l]') == 3
    assert scalar('sum k : {x : Range 6 | x mod 2 == 0}. k') == 6
    assert scalar('prod k : {x : Range 6 | x mod 2 == 0}. k + 1') == 15


def test_lookups_outside_the_table_are_zero():
    decls = 'table v : Range 3 -> Index = (5, 6, 7)\ntable w : Range 2 * Range 2 -> Value = (1, 2, 3, 4)\n'
    assert scalar('v[1]', decls) == 6
    assert scalar('v[3]', decls) == 0
    assert scalar('v[-1]', decls) == 0
    assert scalar('w[1, 0]', decls) == 3
    assert scalar('w[1, 2]', decls) == 0


def test_tables_with_parameters_and_consts():
    decls = 'param n\nconst t\ntable v : Range 2 -> Index = (n, n * n)\ntable w : Range 2 -> Value = (t, 2 * t)\n'
    assert scalar('v[1] + w[1]', decls, {'n': 3}, {'t': 0.5}) == 10


# An Index power is made where its value fits MAX_BITS (2^16) bits, refused where it does not: by its exact size, never
# by an estimate (10^19000 has 63,117 bits; 4 bits a digit would say 76,000).
POWERS_WITHIN = [('(10^19000) mod 7', pow(10, 19000, 7)), ('(10^19728) mod 7', pow(10, 19728, 7)),
                 ('(3^41348) mod 7', pow(3, 41348, 7)), ('(2^65535) mod 3', pow(2, 65535, 3)),
                 ('((0 - 10)^19727) mod 7', pow(-10, 19727, 7))]


@pytest.mark.parametrize('body, want', POWERS_WITHIN, ids=[p[0] for p in POWERS_WITHIN])
def test_an_index_power_within_max_bits_is_made(body, want):
    assert scalar(body) == want


@pytest.mark.parametrize('body', ['(10^19729) mod 7', '(3^41349) mod 7', '(2^65536) mod 3', '((0 - 10)^19729) mod 7'])
def test_an_index_power_past_max_bits_is_refused(body):
    with pytest.raises(MarbleError) as err:
        scalar(body)
    assert err.value.site == 'fe.bits'


def test_an_index_power_over_a_grid_is_sized_entry_by_entry():
    """Each entry by its own base and exponent: 1^100000 beside 2^2 is no large power, and 10^19727 beside 10^19728
    both fit; 10^19729 beside them does not."""
    m = marble.evaluate_with_doubles(marble.check_source('[| ((i + 1)^((1 - i) * 100000 + i * 2)) mod 5 | i, j : Range 2 |]\n'),
                        {}).matrix
    assert m.tolist() == [[1, 1], [4, 4]]
    m = marble.evaluate_with_doubles(marble.check_source('[| (10^(19727 + i)) mod 7 | i, j : Range 2 |]\n'), {}).matrix
    assert m.tolist() == [[pow(10, 19727, 7)] * 2, [pow(10, 19728, 7)] * 2]
    with pytest.raises(MarbleError) as err:
        marble.evaluate_with_doubles(marble.check_source('[| (10^(19727 + i)) mod 7 | i, j : Range 3 |]\n'), {})
    assert err.value.site == 'fe.bits'


# An Index product, by the same rule: refused by the size of the products it makes, never by an estimate from its
# largest factor (65,536 factors, one 2 and the rest 1, are 2: the estimate said 131,072 bits).
PRODUCTS_WITHIN = [('(prod k : Range 65536. (if k == 0 then 2 else 1)) mod 7', 2),
                   ('(prod k : Range 65536. (if k < 3 then 0 - 3 else 1)) mod 7', pow(-3, 3, 7)),
                   ('(prod k : Range 65535. 2) mod 7', pow(2, 65535, 7)),
                   ('(prod k : Range 8. 2^8191) mod 7', pow(2, 8 * 8191, 7))]
PRODUCTS_PAST = ['(prod k : Range 65536. 2) mod 7', '(prod k : Range 8. 2^8192) mod 7',
                 '(prod k : Range 2. 2^40000) mod 7']


@pytest.mark.parametrize('body, want', PRODUCTS_WITHIN, ids=[p[0] for p in PRODUCTS_WITHIN])
def test_an_index_product_within_max_bits_is_made(body, want):
    assert scalar(body) == want


@pytest.mark.parametrize('body', PRODUCTS_PAST)
def test_an_index_product_past_max_bits_is_refused(body):
    with pytest.raises(MarbleError) as err:
        scalar(body)
    assert err.value.site == 'fe.bits'


def test_an_index_product_over_a_grid_and_by_the_loop_is_sized_alike(monkeypatch):
    m = marble.evaluate_with_doubles(marble.check_source('[| (prod k : Range 65536. (if k == i then 3 else 1)) mod 7 '
                                            '| i, j : Range 2 |]\n'), {}).matrix
    assert m.tolist() == [[3, 3], [3, 3]]
    from marble_quantum.semantics import denotation_value
    monkeypatch.setattr(denotation_value, 'VECTOR_LIMIT', 1)  # the loop: a binder's values one at a time
    assert scalar('(prod k : Range 8. 2^8191) mod 7') == pow(2, 8 * 8191, 7)
    with pytest.raises(MarbleError) as err:
        scalar('(prod k : Range 8. 2^8192) mod 7')
    assert err.value.site == 'fe.bits'


def test_exact_beyond_int64():
    # values far beyond 2^62 must be exact (Python integers), never wrap around
    assert scalar('((1 << 70) + 1) mod 7') == ((1 << 70) + 1) % 7
    assert scalar('(3^50) mod 1000') == (3 ** 50) % 1000
    assert scalar('(2^62 + 2^62 + 2^62) >> 62') == 3
    assert scalar('[2^63 * 2^63 == 2^126]') == 1
    prog = marble.check_source('param n\n[| ((i + 1) << (60 + n)) >> (58 + n) | i, j : Range 4 |]\n')
    m = marble.evaluate_with_doubles(prog, {'n': 10}).matrix
    assert np.array_equal(m[:, 0].real, [4, 8, 12, 16])
    prog = marble.check_source('[| (i * 2^62 + 2^62 * j) mod 5 | i, j : Range 3 |]\n')
    m = marble.evaluate_with_doubles(prog, {}).matrix
    want = np.array([[(i * 2 ** 62 + 2 ** 62 * j) % 5 for j in range(3)] for i in range(3)])
    assert np.array_equal(m.real, want)


def test_an_index_sum_past_int64_does_not_wrap():
    """An Index sum too large to vectorize (65 values over a grid of 65536) is a loop whose total passes 2^63: Python
    integers, not int64's wrap. By hand: 65 * (65536 * 2^61 + 65536 * 65535 / 2) mod 17 = 6."""
    text = '[| ((sum t : Range 65536. sum k : Range 65. (2^61 + t)) mod 17) | i, j : Range 1 |]\n'
    m = marble.evaluate_with_doubles(marble.check_source(text), {}).matrix
    assert m.tolist() == [[(65 * (65536 * 2 ** 61 + 65536 * 65535 // 2)) % 17]]


@pytest.mark.parametrize('kind, want', [('sum', lambda i: sum(2 ** 61 + i + k for k in range(8))),
                                        ('prod', lambda i: (2 ** 61 + i) * (2 ** 61 + i + 1) * (2 ** 61 + i + 2))])
def test_an_index_loop_past_int64_does_not_wrap(monkeypatch, kind, want):
    """The loop over a binder's values (past VECTOR_LIMIT) adds or multiplies int64 grids: Python integers once a total
    could pass int64's safe range."""
    from marble_quantum.semantics import denotation_value
    monkeypatch.setattr(denotation_value, 'VECTOR_LIMIT', 1)
    count = 8 if kind == 'sum' else 3
    text = f'[| ({kind} k : Range {count}. 2^61 + i + k) mod 7 | i, j : Range 2 |]\n'
    m = marble.evaluate_with_doubles(marble.check_source(text), {}).matrix
    assert m.tolist() == [[want(i) % 7] * 2 for i in range(2)]


def test_matrix_forms():
    two = '[| i * 2 + j + 1 | i, j : Range 2 |]'
    a = np.array([[1, 2], [3, 4]])
    ev = lambda text: marble.evaluate_with_doubles(marble.check_source(text + '\n'), {}).matrix
    assert np.array_equal(ev(two), a)
    assert np.array_equal(ev(f'{two} + {two}'), 2 * a)
    assert np.array_equal(ev(f'{two} @ {two}'), a @ a)
    assert np.array_equal(ev(f'{two} kron {two}'), np.kron(a, a))
    assert np.array_equal(ev(f"(im * {two})'"), (1j * a).conj().T)
    assert np.array_equal(ev(f'dsum t : Range 2. (t + 1) * {two}'), np.block([[a, 0 * a], [0 * a, 2 * a]]))
    assert np.array_equal(ev(f'sum c : Range 3. c * {two}'), 3 * a)
    assert np.array_equal(ev(f'-{two} - {two} * 2'), -3 * a)


def test_rows_and_columns_in_order():
    """Unit's one value is the empty tuple (Unit is the empty product)."""
    prog = marble.check_source('[| 1 | i : Range 2 * Range 3, j : Unit |]\n')
    res = marble.evaluate_with_doubles(prog, {})
    assert res.rows == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    assert res.columns == [()]


def test_too_large():
    prog = marble.check_source('param n\n[| 1 | i, j : Qubits n |]\n')
    assert marble.evaluate_with_doubles(prog, {'n': 8}).matrix.shape == (256, 256)
    with pytest.raises(MarbleError) as e:
        marble.evaluate_with_doubles(prog, {'n': 9})
    assert e.value.code == 'too-large'
    # an intermediate matrix that is too large is refused too, even when the result is small
    prog = marble.check_source('param n\n[| 1 | i : Unit, j : Qubits n |] @ [| 1 | i : Qubits n, j : Unit |]\n')
    with pytest.raises(MarbleError) as e:
        marble.evaluate_with_doubles(prog, {'n': 9})
    assert e.value.code == 'too-large'


def test_usage_errors():
    prog = marble.check_file(corpus_path('L13'))
    for params, consts in [({}, {'v': 1, 'w': 1}), ({'N': 2}, {'v': 1}), ({'N': 2, 'M': 1}, {'v': 1, 'w': 1}),
                           ({'N': 2}, {'v': 1, 'w': 1, 'x': 0})]:
        with pytest.raises(MarbleError) as e:
            marble.evaluate_with_doubles(prog, params, consts)
        assert e.value.code == 'usage'


def test_l18_is_hermitian():
    prog = marble.check_file(corpus_path('L18'))
    m = marble.evaluate_with_doubles(prog, {'L': 2}, {'t': 1.0, 'u': 4.0}).matrix
    assert m.shape == (256, 256)
    assert np.allclose(m, m.conj().T)


def test_grid_refuses_a_huge_grid():
    # a grid of 2^200 values is refused as too large, not left to numpy's ValueError
    from marble_quantum.semantics.denotation import Evaluator
    p = marble.check_source('[| (-1)^parity(i & j) | i, j : Qubits 100 |]\n')
    ev = Evaluator(p, {}, {})
    ev.setup()
    with pytest.raises(MarbleError) as e:
        ev.grid(p.result.body.operand, {'i': p.result.row_type, 'j': p.result.col_type})
    assert e.value.code == 'too-large'


def test_a_long_sum_of_matrices():
    # a sum written out term by term is a tree as deep as it is long: 1,500 terms must not exceed Python's default
    # recursion limit in expansion, checking and the denotation
    text = 'param N\n' + ' + '.join(['[| [i == j] | i, j : Range N |]'] * 1500) + '\n'
    prog = marble.check_source(text)
    assert marble.evaluate_with_doubles(prog, {'N': 2}, {}).matrix[0, 0] == 1500


@pytest.mark.parametrize('body', ['2 * i + 1', 'phase(i, 8)', '[i < 3] - i', 'sum k : Range 3. k * i'])
def test_a_comprehension_of_its_row_alone_is_the_column_vector(body):
    """`[| e | i : t |]` denotes the |t| x 1 matrix of e's values."""
    one = marble.evaluate_with_doubles(marble.check_source(f'param N >= 1\n[| {body} | i : Range N |]\n'), {'N': 5})
    two = marble.evaluate_with_doubles(marble.check_source(f'param N >= 1\n[| {body} | i : Range N, u : Unit |]\n'),
                                       {'N': 5})
    assert one.matrix.shape == (5, 1) and one.columns == [()]
    assert np.array_equal(one.matrix, two.matrix) and one.rows == two.rows


def test_rows_alone_compose():
    """A column times a row is the outer product; a row times a column is the inner one."""
    col = '[| i + 1 | i : Range 3 |]'
    outer = marble.evaluate_with_doubles(marble.check_source(f"{col} @ {col}'\n"), {}).matrix
    inner = marble.evaluate_with_doubles(marble.check_source(f"{col}' @ {col}\n"), {}).matrix
    v = np.array([[1], [2], [3]])
    assert np.array_equal(outer, v @ v.T) and np.array_equal(inner, v.T @ v)
