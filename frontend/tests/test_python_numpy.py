"""numpy in a program: a numpy spelling is translated to the MARBLE form of what it means (tutorials/README.md lists
the spellings read). An accepted program's matrix is numpy's, held to numpy run as plain Python at small sizes
(`p._function`); anything the translation does not read is refused with one statement, never another message and never
a crash. Kronecker products and block matrices are kept over pairs of indices, and numbers are exact."""
import inspect
import itertools
import random

import pytest

import marble_quantum as marble
from marble_quantum.python import numpy_models
from marble_quantum.diagnostics import MarbleError
from python_programs import program_of, refusal

np = pytest.importorskip('numpy')
scipy = pytest.importorskip('scipy')
import scipy.linalg   # noqa: E402
import scipy.sparse   # noqa: E402

HEADER = 'import numpy as np\nimport functools\nimport scipy.linalg\nimport scipy.sparse\n'
STATEMENT = 'this numpy translation is not available. Write the program directly in a `.mb` file, or file a bug ' \
            'asking for this numpy spelling to be supported.'


def numpy_of(p, **values):
    """The body run as plain Python with numpy, as a matrix (a vector as its column). `marble.require(...)` is
    Python's assertion of the sizes there."""
    def require(condition):
        assert condition
    saved, marble.require = marble.require, require
    try:
        out = np.asarray(p._function(**values))
    finally:
        marble.require = saved
    return out[:, None] if out.ndim == 1 else out


def marble_of(p, **values):
    return np.array([[complex(x) for x in row] for row in p.matrix(**values)])


def agrees(tmp_path, body, signature='n: marble.Size', header=HEADER, sizes=(1, 2), **values):
    p = program_of(tmp_path, body, signature, header)
    for n in sizes:
        expected, got = numpy_of(p, n=n, **values), marble_of(p, n=n, **values)
        assert got.shape == expected.shape, (body, n, got, expected)
        assert np.allclose(got, expected.astype(complex)), (body, n, got, expected)
    return p


def text(p) -> str:
    from marble_quantum.syntax import printer
    return printer.program(p._surface()[0])


def is_unavailable(err: MarbleError, written: str | None = None) -> bool:
    return STATEMENT in err.message and (written is None or err.message.startswith(f'`{written}`'))


def unavailable(tmp_path, body, signature='n: marble.Size', header=HEADER, n=1):
    p = program_of(tmp_path, body, signature, header)
    err = refusal(lambda: p.matrix(n=n))
    assert is_unavailable(err), (body, err.message)
    return err


def counts(tmp_path, body, signature, header, **values):
    p = program_of(tmp_path, body, signature, header)
    r = p.compile(**values)
    r = r[0] if isinstance(r, list) else r
    return r.alpha, r.t_count, r.rotation_count, r.qubits


# ---------------------------------------------------------------- 1. the core: each spelling's MARBLE form

N = 'N = 2 ** n\n'
CORE = [
    (N + 'return np.eye(N)', '[| [i == j] | i : Range N, j : Range N |]'),
    (N + 'return np.eye(N, k=1) + np.eye(N, k=-1)', '[| [j == i + 1] + [i == j + 1] | i : Range N, j : Range N |]'),
    (N + 'return np.identity(N)', '[| [i == j] | i : Range N, j : Range N |]'),
    (N + 'return np.eye(N, 2 * N) @ np.eye(2 * N, N)', '[| [i == j] | i : Range N, j : Range (2 * N) |] @'),
    (N + 'return 3 * np.ones((N, N)) + np.zeros((N, N))', '3 * 1 + 0'),
    (N + 'i = np.arange(N)\nreturn i[:, None] + i[None, :]', 'i_1 + j'),
    (N + 'return np.diag(np.arange(1, N + 1))', '[i == j] * (1 + i)'),
    (N + 'return np.diag(np.arange(N))', '[i == j] * i'),
    (N + 'return np.diag(np.arange(N - 1), k=1)', '[j == i + 1] * i'),
    (N + 'A = np.eye(N, k=1) + 2 * np.eye(N)\nreturn np.diag(np.diag(A))', '[i == j] * ([i == i + 1] + 2 * [i == i])'),
    ('return np.array([[1, 2], [3, 4]]) * 5', 'table_1[i, j] * 5'),
    ('return X + 2 * Z', 'X_1[i, j] + 2 * Z_1[i, j]'),
    (N + 'i = np.arange(N)\nreturn np.diag(np.exp(2j * np.pi * i / N))', 'exp(2 * im * pi * i_1 / N)'),
    (N + 'i = np.arange(N)\nreturn np.diag(np.sqrt(i + 1) + np.abs(i - 2))', 'sqrt(i_1 + 1)'),
    (N + 'i = np.arange(N)\nreturn np.diag(np.cos(np.pi * i) + np.sin(np.pi * i / 2))', 'exp(im * (pi * i_1))'),
    (N + 'A = np.eye(N, k=1) + 2 * np.eye(N)\nreturn A @ A.T + np.matmul(A, A) + np.dot(A, A)', ' @ '),
    (N + 'T = np.eye(N, k=1) + np.eye(N, k=-1)\nI = np.eye(N)\nreturn np.kron(T, I) + np.kron(I, T)', ' kron '),
    ('return functools.reduce(np.kron, [X, Z, X])', 'X_1[i, j] | i : Range 2, j : Range 2 |] kron'),
    (N + 'i = np.arange(N)\nreturn np.outer(i, i + 1)', 'i_1 * (j + 1)'),
    (N + 'A = np.eye(N, k=1) + np.eye(N)\nreturn np.linalg.matrix_power(A, 3)', '] @ [|'),
    (N + 'return np.roll(np.eye(N), 1, axis=1)', '[i == (j - 1) mod N]'),
    (N + 'return np.roll(np.eye(N), -1, axis=0)', '[(i + 1) mod N == j]'),
    (N + 'A = np.eye(N, k=1) + 1j * np.eye(N)\nreturn A.T', '[i == j + 1] + im * [j == i]'),
    (N + 'i = np.arange(N)\nreturn np.where(i[:, None] > i[None, :], 1, -1)', '[not i_1 > j] * -1'),
    (N + 'i = np.arange(N)\nreturn np.where(i[None, :] % 2 == 1, np.eye(N, k=1), np.eye(N, k=-1))',
     '[j mod 2 == 1] * [j == i_1 + 1] + [not j mod 2 == 1] * [i_1 == j + 1]'),
    (N + 'A = np.eye(N, k=1) if n > 1 else np.eye(N)\nreturn A', '[| [n > 1] * [j == i + 1] + [not n > 1] * [i == j]'),
    (N + 'A = np.eye(N, k=1)\nI = np.eye(N)\nreturn np.block([[A, I], [I, A.T]])',
     '[| [i == 0] * [j == 1] | i : Range 2, j : Range 2 |] kron [| [i == j] | i : Range N, j : Range N |]'),
    (N + 'A = np.eye(N, k=1) + 2 * np.eye(N)\nreturn [[A[i, j] + A[j, i] for j in range(N)] for i in range(N)]',
     '[j == i + 1] + 2 * [i == j] + ([i == j + 1] + 2 * [j == i])'),
    (N + 'v = np.arange(N)\nreturn v[:, None] * v[None, :]', 'i * j'),
    (N + 'A = np.eye(N, k=1) + np.eye(N, k=-1)\nreturn np.diag(A.sum(axis=1)) - A', 'sum k_1 : Range N.'),
    (N + 'A = np.eye(N, k=1) + np.eye(N)\nreturn np.sum(A) * np.eye(2)', 'sum k_1 : Range N, k_2 : Range N.'),
    ('return scipy.linalg.toeplitz(COL)', 'if i >= j then COL_1[i - j] else conj(COL_1[j - i])'),
    (N + 'return sum(np.eye(N, k=d) for d in range(3))', 'sum d : Range 3.'),
]
MODULE = 'X = np.array([[0, 1], [1, 0]])\nZ = np.array([[1, 0], [0, -1]])\nCOL = [2, -1, 0, 0]\n'


@pytest.mark.parametrize('body, form', CORE)
def test_a_core_spelling_is_the_marble_form_of_what_it_means_and_numpy_s_matrix(tmp_path, body, form):
    p = agrees(tmp_path, body, header=HEADER + MODULE)
    assert form in text(p), text(p)


# ---------------------------------------------------------------- 2. combinations of the core

FLAT = ['np.eye(N)', 'np.eye(N, k=1)', 'np.ones((N, N))', 'np.diag(np.arange(N))',
        'np.outer(np.arange(N), np.arange(N) + 1)', 'np.roll(np.eye(N), 1, axis=1)',
        '(np.arange(N)[:, None] + 2 * np.arange(N)[None, :])', '(np.eye(N, k=1) @ np.eye(N, k=-1))']
BOOLEAN = ['(np.arange(N)[:, None] < np.arange(N)[None, :])']
BINARY = ['X + Y', 'X - Y', 'X * Y', 'X @ Y', 'np.where(np.arange(N)[:, None] > np.arange(N)[None, :], X, Y)',
          'np.kron(X, Y)', 'np.block([[X, Y], [Y, X]])']
UNARY = ['Z.T', '2 * Z - 1', 'np.roll(Z, -1, axis=0)', 'np.diag(np.diag(Z))', 'np.diag(Z.sum(axis=1))',
         'np.abs(Z)', 'np.linalg.matrix_power(Z, 2)']


def held(tmp_path, body, must_accept: bool):
    """numpy's matrix, or the statement (never another refusal, never a crash); `must_accept`: numpy's matrix."""
    p = program_of(tmp_path, body, 'n: marble.Size', HEADER)
    for n in (1, 2):
        try:
            expected = numpy_of(p, n=n)
        except Exception:   # numpy raises: so does the translation, with its statement
            err = refusal(lambda: p.matrix(n=n))
            assert is_unavailable(err), (body, err.message)
            return
        try:
            got = marble_of(p, n=n)
        except MarbleError as err:
            assert is_unavailable(err) and not must_accept, (body, err.message)
            return
        assert got.shape == expected.shape and np.allclose(got, expected.astype(complex)), (body, n, got, expected)


@pytest.mark.parametrize('x, y', list(itertools.product(FLAT + BOOLEAN, repeat=2)))
@pytest.mark.parametrize('op', BINARY)
def test_two_core_arrays_combine_as_numpy_or_get_the_statement(tmp_path, x, y, op):
    numeric = x in FLAT and y in FLAT
    held(tmp_path, N + f'X = {x}\nY = {y}\nreturn {op}', must_accept=numeric)


_TRIPLES = random.Random(15).sample(list(itertools.product(FLAT[:5], FLAT[:5], BINARY, UNARY)), 120)


@pytest.mark.parametrize('x, y, op, then', _TRIPLES)
def test_three_core_spellings_combine_as_numpy_or_get_the_statement(tmp_path, x, y, op, then):
    flat = op not in ('np.kron(X, Y)', 'np.block([[X, Y], [Y, X]])')
    held(tmp_path, N + f'X = {x}\nY = {y}\nZ = {op}\nreturn {then}', must_accept=flat)


KRON = ['np.kron(np.eye(N, k=1), np.eye(N))', 'np.kron(np.eye(N), np.diag(np.arange(N)))']
FOLLOWERS = ['np.eye(N * N)', 'np.zeros((N * N, N * N))', '3 * np.ones((N * N, N * N))']
FLAT_OF_N2 = ['np.eye(N * N, k=1)', 'np.roll(np.eye(N * N), 1, axis=0)', 'np.diag(np.arange(N * N))']


@pytest.mark.parametrize('k', KRON)
@pytest.mark.parametrize('other', KRON + FOLLOWERS + FLAT_OF_N2)
@pytest.mark.parametrize('op', ['K + O', 'O - K', 'K @ O', 'O @ K', 'K * O', '2 * K + O'])
def test_a_kronecker_product_combines_with_its_kind_and_identities_or_gets_the_statement(tmp_path, k, other, op):
    must = other not in FLAT_OF_N2 and op != 'K * O'
    held(tmp_path, N + f'K = {k}\nO = {other}\nreturn {op}', must_accept=must)


MASKS = (N + 'v = np.arange(N)\nb1 = v[:, None] <= v[None, :]\nb2 = v[:, None] >= v[None, :]\n'
         'c = (v[:, None] + v[None, :]) % 2 == 0\ns = v % 2 == 0\nA = np.eye(N, k=1) + 2 * np.eye(N)\n')
MASK_MAKERS = {   # each spelling makes a mask, written twice so that each holds somewhere
    'where': ('np.where(c, b1, b2)', 'np.where(c, b2, b1)'),
    'choice': ('(b1 if n > 0 else b2)', '(b2 if n > 0 else b1)'),
    'kron': ('np.kron(b1, b2)', 'np.kron(b2, b1)'),
    'reduce kron': ('functools.reduce(np.kron, [b1, b2])', 'functools.reduce(np.kron, [b2, b1])'),
    'np.abs': ('np.abs(b1)', 'np.abs(b2)'),
    'abs': ('abs(b1)', 'abs(b2)'),
    'toeplitz': ('scipy.linalg.toeplitz(s)', 'scipy.linalg.toeplitz(s).T'),
    'array of a list': ('np.array([[b1[i, j] for j in range(N)] for i in range(N)])',
                        'np.array([[b2[i, j] for j in range(N)] for i in range(N)])'),
    'block': ('np.block([[b1, b2], [b2, b1]])', 'np.block([[b2, b1], [b1, b2]])'),
    'comparison': ('b1', 'b2'),
}
MASK_USES = ['X + Y', 'X - Y', 'X @ Y', 'np.dot(X, Y)', 'np.matmul(X, Y)', '-X', 'X & Y', '~X | Y', '3 * X + Y * 1',
             '[[X[i, j] + Y[i, j] for j in range(len(X))] for i in range(len(X))]']


@pytest.mark.parametrize('made', list(MASK_MAKERS))
@pytest.mark.parametrize('use', MASK_USES)
def test_a_mask_stays_a_mask_through_every_spelling_that_makes_one(tmp_path, made, use):
    """A spelling whose result says where something holds makes a mask, so that what is ambiguous on masks (`+` and
    `@`: numpy's or and any, arithmetic's count; `-`: numpy's old not) is refused after it as after a comparison."""
    x, y = MASK_MAKERS[made]
    pairs = made in ('kron', 'reduce kron', 'block')   # entry by entry, a Kronecker product is not read (yet)
    must = use == '3 * X + Y * 1' or use in ('X & Y', '~X | Y') and not pairs
    held(tmp_path, MASKS + f'X = {x}\nY = {y}\nreturn {use}', must_accept=must)


@pytest.mark.parametrize('body', ['return b1 @ A', 'return A @ b1', 'return np.kron(b1, A) + np.kron(A, b1)',
                                  'return np.where(c, b1, A)', 'return b1 + A'])
def test_a_mask_beside_numbers_is_numbers(tmp_path, body):
    held(tmp_path, MASKS + body, must_accept=True)


@pytest.mark.parametrize('body', ['return np.diag(np.arange(2) * V)', 'return np.eye(2) + np.array(V)[:, None]',
                                  'return np.eye(2) + V'])
def test_a_module_list_beside_an_array_is_read_as_an_array(tmp_path, body):
    agrees(tmp_path, body, header=HEADER + 'V = [3, 5]\n', sizes=(1,))


@pytest.mark.parametrize('body', [
    N + 'A = np.eye(N, k=1) + np.eye(N)\nreturn np.linalg.matrix_power(A, 3) + 1',
    N + 'K = np.kron(np.eye(N, k=1), np.eye(2))\nreturn K + 2',
    N + 'K = np.kron(np.eye(N, k=1), np.eye(2))\nreturn 2 - 3 * K',
])
def test_a_number_beside_a_product_or_a_kronecker_product_keeps_it_as_written(tmp_path, body):
    p = agrees(tmp_path, body)
    assert ' @ ' in text(p) or ' kron ' in text(p), text(p)


def _deep_products():
    for k in (31, 32, 40, 64, 70):
        yield f'return np.linalg.matrix_power(A, {k}) + 1'
        yield f'return np.linalg.matrix_power(A, {k})[0, 0] * np.eye(1)'
    for k in (31, 40):
        yield 'x = A\n' + 'x = x @ A + 0\n' * k + 'return x'
        yield 'x = A\n' + 'x = sum(x for d in range(2))\n' * (2 * k) + 'return x'


@pytest.mark.parametrize('body', list(_deep_products()))
def test_the_matrix_of_a_deep_product_is_given_or_refused_never_a_raw_exception(tmp_path, body):
    """Reading an entry of a product of k factors nests k - 1 sums, and the denotation evaluates each on an axis of
    its own: past numpy's axes it is refused, as MarbleError."""
    p = program_of(tmp_path, N + 'A = np.eye(N, k=1) + np.eye(N)\n' + body, 'n: marble.Size', HEADER)
    try:
        p.matrix(n=1)
    except MarbleError:
        pass


# ---------------------------------------------------------------- 3. what the translation does not read

CORE_NAMES = {'eye', 'identity', 'zeros', 'ones', 'arange', 'array', 'diag', 'roll', 'outer', 'where', 'matmul', 'dot',
              'kron', 'exp', 'sqrt', 'cos', 'sin', 'abs', 'absolute', 'block', 'sum'}


def _outside(module, prefix, kept=frozenset()):
    for name in sorted(dir(module)):
        obj = getattr(module, name, None)
        if name.startswith('_') or name in kept or not callable(obj) or inspect.ismodule(obj):
            continue
        yield f'{prefix}.{name}'


OUTSIDE = list(_outside(np, 'np', CORE_NAMES)) + list(_outside(np.linalg, 'np.linalg', {'matrix_power'})) + \
    list(_outside(scipy.linalg, 'scipy.linalg', {'toeplitz'})) + list(_outside(scipy.sparse, 'scipy.sparse'))


@pytest.mark.parametrize('written', OUTSIDE)
def test_a_numpy_or_scipy_function_outside_the_core_gets_the_statement(tmp_path, written):
    p = program_of(tmp_path, f'return {written}(np.eye(2)) * np.eye(2)', 'n: marble.Size', HEADER)
    err = refusal(lambda: p._surface())
    assert is_unavailable(err, f'{written}(np.eye(2))'), err.message


CALLS = {'eye': 'np.eye(2', 'identity': 'np.identity(2', 'zeros': 'np.zeros((2, 2)', 'ones': 'np.ones((2, 2)',
         'arange': 'np.arange(2', 'array': 'np.array([[1, 2], [3, 4]]', 'diag': 'np.diag(np.arange(2)',
         'roll': 'np.roll(np.eye(2), 1, axis=1', 'outer': 'np.outer(np.arange(2), np.arange(2)',
         'where': 'np.where(np.eye(2) > 0, 1, 0', 'matmul': 'np.matmul(np.eye(2), np.eye(2)',
         'dot': 'np.dot(np.eye(2), np.eye(2)', 'kron': 'np.kron(np.eye(2), np.eye(2)', 'exp': 'np.exp(np.eye(2)',
         'sqrt': 'np.sqrt(np.eye(2)', 'cos': 'np.cos(np.eye(2)', 'sin': 'np.sin(np.eye(2)', 'abs': 'np.abs(np.eye(2)',
         'absolute': 'np.absolute(np.eye(2)', 'block': 'np.block([[np.eye(2)]]', 'sum': 'np.sum(np.eye(2)'}
UFUNC_KEYWORDS = ['out', 'where', 'casting', 'order', 'dtype', 'subok']


def _unread_keywords():
    for name, opened in CALLS.items():
        ours = set(inspect.signature(numpy_models.MODELS[name]).parameters)
        theirs = UFUNC_KEYWORDS
        if not isinstance(getattr(np, name), np.ufunc):
            try:
                theirs = [p.name for p in inspect.signature(getattr(np, name)).parameters.values()
                          if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
            except (TypeError, ValueError):
                pass
        for keyword in theirs:
            if keyword not in ours:
                yield f'{opened}, {keyword}=None)'


@pytest.mark.parametrize('call', list(_unread_keywords()))
def test_a_keyword_a_core_function_does_not_read_gets_the_statement(tmp_path, call):
    p = program_of(tmp_path, f'return {call} * np.eye(2)', 'n: marble.Size', HEADER)
    err = refusal(lambda: p._surface())
    assert is_unavailable(err), (call, err.message)


@pytest.mark.parametrize('body', [
    N + 'v = np.arange(N) > 0\nreturn np.diag(v + v)',                          # + of Bools: or, or a count?
    N + 'v = np.arange(N) > 0\nreturn np.diag(v - v)',
    N + 'B = np.eye(N) > 0\nreturn B @ B',                                      # @ of Bools: any, or a count?
    N + 'B = np.eye(N) > 0\nreturn np.diag(B[0] + B[1])',
    N + 'B = np.eye(N) > 0\nreturn [[B[i, j] + B[j, i] for j in range(N)] for i in range(N)]',  # a Bool read off one
    N + 'return np.roll(np.eye(N), 1)',                                         # a matrix rolled flat
    N + 'return np.eye(N, dtype=int)',
    N + 'return np.zeros((N, N), dtype=bool)',
    N + 'return np.eye(N)[1:]',
    N + 'return np.eye(N)[::-1]',
    'return np.eye(4)[[0, 2]]',
    N + 'return np.eye(N).astype(int)',
    N + 'return np.eye(N).shape[0] * np.eye(N)',
    N + 'return np.eye(N).conj()',
    N + 'return np.arange(0, N, 2)[:, None] * np.ones((1, 2))',
    N + 'return np.sum(np.eye(N), axis=0, keepdims=True)',
    N + 'K = np.kron(np.eye(2), np.eye(N))\nreturn K * K',
    N + 'K = np.kron(np.eye(2), np.eye(N))\nreturn K + np.eye(2 * N, k=1)',
    N + 'K = np.kron(np.eye(2), np.eye(N))\nreturn np.roll(K, 1, axis=0)',
    N + 'K = np.kron(np.eye(2), np.eye(N))\nreturn K @ np.arange(2 * N)',
    N + 'K = np.kron(np.eye(2), np.eye(N))\nreturn [[K[i, j] for j in range(2 * N)] for i in range(2 * N)]',
    'return np.block([[np.eye(2), np.zeros((2, 3))]])',
    N + 'return np.linspace(0, 1, N)[:, None] * np.ones((1, N))',
    N + 'return scipy.sparse.eye(N).toarray()',
    N + 'return np.linalg.inv(2 * np.eye(N))',
    N + 'return np.random.rand(N, N)',
    N + 'return np.kron(np.arange(N), np.arange(N))[:, None] * np.ones((1, 2))',
    N + 'v = np.arange(N)\nreturn ~v * np.eye(N)',
    N + 'return np.eye(N) if np.eye(N)[0, 0] else np.zeros((N, N))',
    N + 'i, j = np.indices((N, N))\nreturn (i == j) * 1',                    # a numpy call's parts unpacked
    N + 'w, v = np.linalg.eigh(np.eye(N))\nreturn v',
    N + 'def f(m):\n    i, j = np.indices((m, m))\n    return (i == j) * 1\nreturn f(N)',
    N + 'return functools.reduce(np.kron, [np.eye(2)] * n)',                  # a list of no written length
    'return functools.reduce(np.add, [np.eye(2), np.eye(2)])',
])
def test_what_the_core_does_not_read_gets_the_statement_and_nothing_else(tmp_path, body):
    unavailable(tmp_path, body)


LIBRARY = ('\nclass Lib(marble.Library):\n    def __init__(self, R):\n        self.R = R\n'
           '    def A(self):\n        return np.eye(2)\n')
REFUSED_ELSEWHERE = {   # numpy programs refused by MARBLE's checks, by a numpy value, or by Python given an array
    'domain': N + 'return np.arange(3, N)[:, None] * 1',
    'zero': N + 'return np.diag(1 / np.arange(N))',
    'div': N + 'v = np.arange(N)\nreturn np.diag(v // (v - 1))',
    'mod': N + 'v = np.arange(N)\nreturn np.diag(v % (v - v))',
    'power': N + 'v = np.arange(N)\nreturn np.diag((v - 1) ** -1)',
    'shift': N + 'v = np.arange(N)\nreturn np.diag(v << (v - 2))',
    'a module float array': 'return np.eye(2) * TF',
    'np.inf': N + 'return np.eye(N) * np.inf',
    'np.nan': N + 'return np.eye(N) * np.nan',
    'np.euler_gamma': N + 'return np.eye(N) * np.euler_gamma',
    'np.float64 as a value': N + 'return np.eye(N) * np.float64',
    'np.linalg as a value': N + 'return np.eye(N) * np.linalg',
    'np.add.outer': N + 'return np.add.outer(np.arange(N), np.arange(N))',
    'np.multiply.outer': N + 'return np.multiply.outer(np.arange(N), np.arange(N))',
    'np.add.reduce': N + 'return np.add.reduce(np.eye(N))[:, None]',
    'sum(A)': N + 'return sum(np.eye(N))[:, None]',
    'max(A)': N + 'return np.eye(N) * max(np.arange(N))',
    'min(A)': N + 'return np.eye(N) * min(np.arange(N))',
    'math.prod(A)': N + 'return math.prod(np.eye(N))',
    'pow(A, 2)': N + 'return pow(np.eye(N), 2)',
    'for row in A': N + 'return np.array([row for row in np.eye(N)])',
    'reduce(np.kron, [])': 'return functools.reduce(np.kron, [])',
    'a library method': 'q = Lib(range(2))\nreturn q.A() * np.eye(2)',
    'np.where(condition=...)': N + 'return np.where(condition=np.eye(N) > 0, x=1, y=0)',
    'np.matmul(x1=...)': N + 'return np.matmul(x1=np.eye(N), x2=np.eye(N))',
    'np.exp(x=...)': N + 'return np.exp(x=np.eye(N))',
}


@pytest.mark.parametrize('name', list(REFUSED_ELSEWHERE))
def test_a_numpy_program_refused_anywhere_gets_the_statement(tmp_path, name):
    """Whatever refuses a numpy program (MARBLE's checks at the sizes asked for, a numpy value the translation does
    not read, a Python function given an array), the refusal is the statement, the check's reason after it."""
    p = program_of(tmp_path, REFUSED_ELSEWHERE[name], 'n: marble.Size',
                   HEADER + 'import math\nimport cmath\nTF = np.array([0.5, 0.25])\n' + LIBRARY)
    err = refusal(lambda: p.matrix(n=1))
    assert is_unavailable(err), (name, err.code, err.message)


def test_np_newaxis_is_the_axis_none_adds(tmp_path):
    agrees(tmp_path, N + 'v = np.arange(N)\nreturn v[:, np.newaxis] + v[np.newaxis, :]')


def test_a_cmath_function_of_an_entry_read_off_an_array_is_read(tmp_path):
    p = program_of(tmp_path, 'A = np.eye(2) * 4\nreturn cmath.sqrt(A[0, 0]) * A', 'n: marble.Size',
                   HEADER + 'import cmath\n')
    assert np.allclose(marble_of(p, n=1), 2 * 4 * np.eye(2))


def test_a_numpy_program_marble_s_check_refuses_gets_the_statement_and_the_check_s_reason(tmp_path):
    err = unavailable(tmp_path, N + 'i = np.arange(N)\nreturn np.diag(np.where(i / N > 0.5, 1, 0))')
    assert 'Value' in err.message, err.message   # the check's reason: a Value is never compared


def test_a_fault_inside_the_translation_gets_the_statement_and_says_it_is_a_fault(tmp_path, monkeypatch):
    def broken(at, N, M=None, k=0, dtype=None):
        raise ZeroDivisionError('a planted fault')
    monkeypatch.setitem(numpy_models.MODELS, 'eye', broken)
    p = program_of(tmp_path, N + 'return np.eye(N)', 'n: marble.Size', HEADER)
    err = refusal(lambda: p.matrix(n=1))
    assert is_unavailable(err) and 'fault' in err.message and 'ZeroDivisionError' in err.message, err.message


# ---------------------------------------------------------------- what is read, and how

def test_float_and_complex_dtypes_change_nothing(tmp_path):
    agrees(tmp_path, N + 'return np.eye(N, dtype=float) + np.zeros((N, N), dtype=complex) + '
                         'np.ones((N, N), dtype=np.float64)')


def test_bools_are_and_or_not_and_a_mask_times_a_number(tmp_path):
    agrees(tmp_path, N + 'v = np.arange(N)\nB = (v[:, None] < v[None, :]) & (v[:, None] > 0)\n'
                         'C = (v[:, None] == v[None, :]) | B\nreturn 3 * B + ~C + (B * C)')


def test_numbers_are_exact_so_a_negative_power_of_whole_numbers_is_the_fraction(tmp_path):
    p = program_of(tmp_path, N + 'v = np.arange(1, N + 1)\nreturn np.diag(v ** -1)', 'n: marble.Size', HEADER)
    for n in (1, 2):
        assert np.allclose(marble_of(p, n=n), np.diag(1 / np.arange(1, 2 ** n + 1)))


def test_a_python_tuple_used_as_an_index_is_one_position_for_each_axis(tmp_path):
    agrees(tmp_path, 'M = np.outer(np.arange(3), np.arange(3) + 1)\nreturn M[P] * np.eye(2)',
           header=HEADER + 'P = (2, 1)\n')


def test_a_module_numpy_scalar_is_read_as_its_number(tmp_path):
    agrees(tmp_path, N + 'return np.arange(N)[:, None] * K + Q * np.eye(N)',
           header=HEADER + 'K = np.int64(3)\nQ = np.array(2)\n')


def test_a_number_read_off_an_array_is_read_where_a_number_is(tmp_path):
    agrees(tmp_path, N + 'A = np.eye(N, k=1) + 2 * np.eye(N)\nv = np.arange(N)\n'
                         'return [[A[i, j] * (v @ v) + np.sum(A) for j in range(N)] for i in range(N)]')


def test_a_marble_matrix_and_an_array_add_as_matrices(tmp_path):
    p = program_of(tmp_path, N + 'return marble.Matrix(np.eye(N)) + np.eye(N, k=1)', 'n: marble.Size', HEADER)
    for n in (1, 2):
        assert np.allclose(marble_of(p, n=n), np.eye(2 ** n) + np.eye(2 ** n, k=1))


def test_the_statement_names_the_expression_written(tmp_path):
    err = unavailable(tmp_path, N + 'return np.eye(N, dtype=int)')
    assert is_unavailable(err, 'np.eye(N, dtype=int)'), err.message


# ---------------------------------------------------------------- 4. issue 14's cliffs, in numpy

TANDEM = ('b: marble.Size, lam: marble.Number, mu1: marble.Number, mu2: marble.Number', dict(b=2, lam=1, mu1=2, mu2=3))


def test_a_tandem_queue_written_with_np_kron_costs_what_marble_kron_does(tmp_path):
    (tmp_path / 'np').mkdir()
    (tmp_path / 'marble').mkdir()
    numpy_body = ('N = 2 ** b\nfull = N - 1\nq = np.arange(N)\nI = np.eye(N)\nup = np.eye(N, k=-1)\n'
                  'down = np.eye(N, k=1)\nnot_full = np.diag((q < full) * 1)\nbusy = np.diag((q > 0) * 1)\n'
                  'moves = lam * np.kron(up, I) + mu1 * np.kron(down, up) + mu2 * np.kron(I, down)\n'
                  'leaving = lam * np.kron(not_full, I) + mu1 * np.kron(busy, not_full) + mu2 * np.kron(I, busy)\n'
                  'return moves - leaving')
    marble_body = ('N = 2 ** b\nfull = N - 1\nI = Matrix([[i == j for j in range(N)] for i in range(N)])\n'
                   'up = Matrix([[i == j + 1 for j in range(N)] for i in range(N)])\n'
                   'down = Matrix([[i == j - 1 for j in range(N)] for i in range(N)])\n'
                   'not_full = Matrix([[(i == j) * (j < full) for j in range(N)] for i in range(N)])\n'
                   'busy = Matrix([[(i == j) * (j > 0) for j in range(N)] for i in range(N)])\n'
                   'moves = lam * kron(up, I) + mu1 * kron(down, up) + mu2 * kron(I, down)\n'
                   'leaving = lam * kron(not_full, I) + mu1 * kron(busy, not_full) + mu2 * kron(I, busy)\n'
                   'return moves - leaving')
    header = HEADER + 'from marble_quantum import Matrix, kron\n'
    assert counts(tmp_path / 'np', numpy_body, TANDEM[0], header, **TANDEM[1]) == \
        counts(tmp_path / 'marble', marble_body, TANDEM[0], header, **TANDEM[1])


def test_a_stencil_written_with_np_roll_costs_what_its_terms_written_out_do(tmp_path):
    (tmp_path / 'np').mkdir()
    (tmp_path / 'written').mkdir()
    numpy_body = (N + 'I = np.eye(N)\nreturn (2/3) * (np.roll(I, 1, axis=1) - np.roll(I, -1, axis=1)) - '
                  '(1/12) * (np.roll(I, 2, axis=1) - np.roll(I, -2, axis=1))')
    written = ('return [[2 / 3 * ((j == (i + 1) % 2 ** n) - (j == (i - 1) % 2 ** n)) - 1 / 12 * ((j == (i + 2) % 2 ** n)'
               ' - (j == (i - 2) % 2 ** n)) for j in range(2 ** n)] for i in range(2 ** n)]')
    assert counts(tmp_path / 'np', numpy_body, 'n: marble.Size', HEADER, n=4) == \
        counts(tmp_path / 'written', written, 'n: marble.Size', HEADER, n=4)


def test_np_where_costs_what_the_choice_written_as_brackets_does(tmp_path):
    (tmp_path / 'np').mkdir()
    (tmp_path / 'written').mkdir()
    signature = 'n: marble.Size, v: marble.Number, w: marble.Number'
    numpy_body = (N + 'i = np.arange(N)\nI = i[:, None]\nJ = i[None, :]\n'
                  'return v * (I == (J ^ 1)) + w * np.where(J % 2 == 1, I == (J + 1) % N, I == (J - 1) % N)')
    written = (N + 'return [[v * (i == j ^ 1) + w * ((j % 2 == 1) * (i == (j + 1) % N) + '
               '(not (j % 2 == 1)) * (i == (j - 1) % N)) for j in range(N)] for i in range(N)]')
    assert counts(tmp_path / 'np', numpy_body, signature, HEADER, n=3, v=1, w=2) == \
        counts(tmp_path / 'written', written, signature, HEADER, n=3, v=1, w=2)


BLOCKS = (N + 'h = np.eye(N, k=1) + np.eye(N, k=-1) - 2 * np.eye(N)\nD = np.eye(N, k=1) - np.eye(N, k=-1)\n'
          'Z = np.array([[1, 0], [0, -1]])\nX = np.array([[0, 1], [1, 0]])\nJ = np.array([[0, 1], [-1, 0]])\n')


@pytest.mark.parametrize('blocks, kronecker', [
    (BLOCKS + 'return np.block([[h, D], [-D, -h]])', BLOCKS + 'return np.kron(Z, h) + np.kron(J, D)'),
    (BLOCKS + 'return np.block([[h, np.eye(N)], [np.eye(N), h]])',
     BLOCKS + 'return np.kron(np.eye(2), h) + np.kron(X, np.eye(N))'),
])
def test_a_block_matrix_is_its_blocks_beside_their_places_and_has_its_kronecker_spelling_s_alpha(tmp_path, blocks,
                                                                                                kronecker):
    (tmp_path / 'blocks').mkdir()
    (tmp_path / 'kronecker').mkdir()
    p = agrees(tmp_path / 'blocks', blocks)
    agrees(tmp_path / 'kronecker', kronecker)
    assert ' kron ' in text(p) and ' @ ' not in text(p), text(p)
    alphas = [counts(tmp_path / d, body, 'n: marble.Size', HEADER, n=4)[0]
              for d, body in (('blocks', blocks), ('kronecker', kronecker))]
    assert alphas[0] == alphas[1], alphas


# ---------------------------------------------------------------- 5. work linear in the program

ONE_READ = ['x = 2 * x + 1\n', 'x = np.eye(N) + x\n', 'x = np.ones((N, N)) * x\n',
            'x = np.where(np.eye(N) > 0, x, 1)\n', 'x = x.sum(axis=0)[None, :] + np.eye(N)\n',
            'x = x[0][None, :] + np.eye(N)\n', 'x = x @ np.eye(N, k=1) + 1\n']


def _chain_work(tmp_path, line, lengths=(50, 100, 200, 400)):
    from helpers import steps
    from math import log2
    work = []
    for k in lengths:
        (tmp_path / str(k)).mkdir()
        p = program_of(tmp_path / str(k), N + 'x = np.arange(N)[:, None] + np.eye(N)\n' + line * k + 'return x',
                       'n: marble.Size', HEADER)
        work.append(steps(lambda: p._translation(), cap=50_000_000))
    return log2(work[-1] / work[-3]) / 2, work


@pytest.mark.parametrize('line', ONE_READ)
def test_a_chain_of_lines_each_reading_the_array_once_translates_in_linear_work(tmp_path, line):
    """Each axis keeps the index variable of the largest operand along it, and a variable read as itself is not
    rewritten: a line rewrites a few nodes, whatever the chain's length."""
    slope, work = _chain_work(tmp_path, line)
    assert slope <= 1.15, (line, work)


def test_a_chain_of_rolls_along_one_axis_is_at_most_quadratic_and_never_refused(tmp_path):
    """Each roll wraps the axis's index in one more `mod`, which every later roll rewrites (a known limit: composing
    the rolls would be a rewrite of the program)."""
    slope, work = _chain_work(tmp_path, 'x = np.roll(x, 1, axis=0)\n')
    assert slope <= 2.15, work


@pytest.mark.parametrize('k', [150, 400])
@pytest.mark.parametrize('pair', [('x = x + np.eye(N)\n', 'x = np.eye(N) + x\n'),
                                  ('x = x * np.ones((N, N))\n', 'x = np.ones((N, N)) * x\n')])
def test_the_text_size_charge_treats_both_orders_of_a_sum_alike(tmp_path, pair, k):
    """The charge is the formula's text, as MARBLE's check counts it, not what the translation happened to copy."""
    outcomes = []
    for m, line in enumerate(pair):
        (tmp_path / str(m)).mkdir()
        p = program_of(tmp_path / str(m), N + 'x = np.arange(N)[:, None] + np.eye(N)\n' + line * k + 'return x',
                       'n: marble.Size', HEADER)
        outcomes.append([str(e) for e in p.matrix(n=1)[0]])
    assert outcomes[0] == outcomes[1], (pair, k, outcomes)


@pytest.mark.parametrize('body', ['return np.linalg.matrix_power(A, 100000)',
                                  'return np.linalg.matrix_power(A, 100001)',
                                  'return functools.reduce(np.kron, [A] * 20000)',
                                  'return functools.reduce(np.kron, [A] * 10 ** 9)'])
def test_a_literal_count_is_translated_in_bounded_work_or_refused_past_text_size(tmp_path, body):
    """A count is a value of the program, not its length: past the text_size limit it is refused before anything is
    built, and below it the work is a few calls a repetition."""
    from helpers import steps
    p = program_of(tmp_path, N + 'A = np.eye(2, k=1) + np.eye(2)\n' + body.replace('10 ** 9', '1000000000'),
                   'n: marble.Size', HEADER)
    try:
        steps(lambda: p._translation(), cap=5_000_000)
    except MarbleError as err:
        assert 'text_size' in err.message, err.message


@pytest.mark.parametrize('body', [
    'A = np.eye(2, k=1) + np.eye(2)\nreturn np.linalg.matrix_power(A, 3000) @ np.ones((2, 1))',
    'A = np.eye(2, k=1) + np.eye(2)\nB = A\n' + 'B = B + A @ A\n' * 3000 + 'return B[0, :][:, None]',
])
def test_a_deep_product_is_read_without_native_recursion(tmp_path, body):
    program_of(tmp_path, body, 'n: marble.Size', HEADER)._surface()


# ---------------------------------------------------------------- 6. kept: the tutorials' programs, and numpy never runs

NUMBERS = 'n: marble.Size, a: marble.Number, b: marble.Number, c: marble.Number'
VALUES = {'a': 2, 'b': -1, 'c': 3}
TOEPLITZ = 'N = 2 ** n\nreturn a * np.eye(N) + c * np.eye(N, k=1) + b * np.eye(N, k=-1)'
CIRCULANT = ('N = 2 ** n\nreturn a * np.eye(N) + c * np.roll(np.eye(N), 1, axis=1) + '
             'b * np.roll(np.eye(N), -1, axis=1)')


def test_the_numpy_toeplitz_is_the_hand_written_program(tmp_path):
    numpy = agrees(tmp_path, TOEPLITZ, NUMBERS, **VALUES)
    written = program_of(tmp_path, 'N = 2 ** n\nreturn [[a * (i == j) + c * (j == i + 1) + b * (i == j + 1) '
                                   'for j in range(N)] for i in range(N)]', NUMBERS)
    assert text(numpy) == text(written)


def test_the_numpy_circulant_is_a_hand_written_program(tmp_path):
    numpy = agrees(tmp_path, CIRCULANT, NUMBERS, **VALUES)
    written = program_of(tmp_path, 'N = 2 ** n\nreturn [[a * (i == j) + c * (i == (j - 1) % N) + '
                                   'b * (i == (j + 1) % N) for j in range(N)] for i in range(N)]', NUMBERS)
    assert text(numpy) == text(written)


LAPLACIAN = ('N = 2 ** n\nD = np.roll(np.eye(N), 1, axis=1) + np.roll(np.eye(N), -1, axis=1) - 2 * np.eye(N)\n'
             'I = np.eye(N)\nreturn np.kron(D, I) + np.kron(I, D) + c * np.eye(N * N)')


def test_an_identity_added_to_a_kronecker_product_is_written_over_its_pairs(tmp_path):
    p = agrees(tmp_path, LAPLACIAN, 'n: marble.Size, c: marble.Number', c=3)
    assert '[| c * [i == j] | i : Range N * Range N, j : Range N * Range N |]' in text(p)


def test_a_numpy_laplacian_compiles_to_the_hand_written_program_s_counts(tmp_path):
    (tmp_path / 'numpy').mkdir()
    (tmp_path / 'written').mkdir()
    written = ('N = 2 ** n\nD = marble.Matrix([[(i == (j - 1) % N) + (i == (j + 1) % N) - 2 * (i == j) '
               'for j in range(N)] for i in range(N)])\nI = marble.Matrix([[(i == j) * 1 for j in range(N)] '
               'for i in range(N)])\nreturn marble.kron(D, I) + marble.kron(I, D) + c * marble.kron(I, I)')
    for n in (2, 3):
        assert counts(tmp_path / 'numpy', LAPLACIAN, 'n: marble.Size, c: marble.Number', HEADER, n=n, c=3) == \
            counts(tmp_path / 'written', written, 'n: marble.Size, c: marble.Number', HEADER, n=n, c=3)


def test_no_numpy_function_runs_while_a_program_is_read(tmp_path, monkeypatch):
    programs = [program_of(tmp_path, body, header=HEADER + MODULE) for body, _ in CORE]

    def raising(name):
        def run(*args, **kwargs):
            raise AssertionError(f'np.{name} ran while a program was read')
        return run
    for name in numpy_models.MODELS:
        if hasattr(np, name):
            monkeypatch.setattr(np, name, raising(name))
    for p in programs:
        p._surface()


def test_every_model_s_signature_is_numpy_s():
    """A model binds its arguments by numpy's own names: a keyword the program writes means what it means in numpy."""
    for name, model in numpy_models.MODELS.items():
        theirs = numpy_models.attribute(np, name)
        try:
            numpy_parameters = list(inspect.signature(theirs).parameters)
        except (TypeError, ValueError):   # a ufunc: positional operands
            continue
        for parameter in list(inspect.signature(model).parameters)[1:]:
            assert parameter in numpy_parameters or parameter.startswith('x') or \
                (name, parameter) in {('arange', 'start')}, (name, parameter, numpy_parameters)


# ---------------------------------------------------------------- #22: a read outside a Python list

H = 'from fractions import Fraction\nH = [Fraction(1, 3), Fraction(2, 7)]\n'


@pytest.mark.parametrize('body, n', [
    ('return [[sum(H[k] for k in range(n)) * (i == j) for j in range(2)] for i in range(2)]', 3),
    ('return [[H[i + j] for j in range(2)] for i in range(2)]', 1),
])
def test_a_read_past_a_python_list_is_refused_as_python_raises_index_error(tmp_path, body, n):
    p = program_of(tmp_path, body, header=H)
    with pytest.raises(IndexError):
        p._function(n=n)
    for ask in (p.matrix, p.compile):
        err = refusal(lambda: ask(n=n))
        assert err.code == 'table-size' and 'IndexError' in err.message and '`H` has 2 entries' in err.message, \
            err.message


def test_a_read_inside_a_python_list_and_a_read_python_guards_are_not_refused(tmp_path):
    p = program_of(tmp_path, 'return [[sum(H[k] for k in range(n)) * (i == j) for j in range(2)] for i in range(2)]',
                   header=H)
    assert [[str(x) for x in row] for row in p.matrix(n=2)] == [['13/21', '0'], ['0', '13/21']]
    guarded = program_of(tmp_path, 'return [[H[i + j] if i + j < 2 else 0 for j in range(2)] for i in range(2)]',
                         header=H)
    assert [[str(x) for x in row] for row in guarded.matrix(n=1)] == [['1/3', '2/7'], ['2/7', '0']]


GUARDS = ['H[i] * (i + j == 0)', '(i + j == 0) * H[i]', 'H[i] if i + j == 0 else 0', '0 if i + j != 0 else H[i]',
          '1 if (i + j == 0 and H[i] > 0) else 0', '1 if (H[i] > 0 and i + j == 0) else 0',
          '1 if (i + j != 0 or H[i] > 0) else 0', '1 if (H[i] > 0 or i + j != 0) else 0', 'H[i - 1] * (i == j)']


@pytest.mark.parametrize('read', GUARDS)
def test_a_list_read_is_refused_exactly_where_its_value_reaches_the_matrix(tmp_path, read):
    """MARBLE's rule for a read outside a Python list: refused where the value read would reach the matrix, read
    otherwise. The oracle is Python with the list padded by zeros and by ones: the read reaches the matrix exactly
    where the two differ."""
    body = f'N = 2 ** n\nreturn [[{read} for j in range(N)] for i in range(N)]'
    for n in (1, 2):
        results = []
        for pad in (0, 1):
            d = tmp_path / f'{n}-{pad}'
            d.mkdir()
            q = program_of(d, body, 'n: marble.Size', f'H = [1, 2, 3] + [{pad}] * 8\n')
            results.append(numpy_of(q, n=n))
        d = tmp_path / f'{n}'
        d.mkdir()
        p = program_of(d, body, 'n: marble.Size', 'H = [1, 2, 3]\n')
        reaches = not np.array_equal(results[0], results[1])
        try:
            got = marble_of(p, n=n)
        except MarbleError as err:
            assert reaches or 'H' not in err.message and 'outside' not in err.message, (read, n, err.message)
            continue
        assert not reaches and np.allclose(got, results[0]), (read, n, got, results[0])
