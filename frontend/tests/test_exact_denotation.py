"""Hand-derived scalar and matrix denotations. Strict evaluation returns closed exact expressions."""
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

import marble_quantum as marble
from helpers import PROGRAMS
from marble_quantum.semantics import exact_evaluation
from marble_quantum.semantics.denotation import Evaluator
from marble_quantum.syntax import core as C

DEFINE_A = 'def A = [| 2 * i + j + 1 | i, j : Range 2 |]\n'  # [[1, 2], [3, 4]]
DEFINE_C = 'def C = [| i - j | i, j : Range 2 |]\n'  # [[0, -1], [1, 0]]
DEFINE_I = 'def I = [| [i == j] | i, j : Range 2 |]\n'
DEFINE_ACI = DEFINE_A + DEFINE_C + DEFINE_I
A_VALUES = [[1, 2], [3, 4]]
C_VALUES = [[0, -1], [1, 0]]


def denoted(text: str, params=None, consts=None) -> np.ndarray:
    return marble.evaluate(marble.check_source(text), params or {}, consts or {}).matrix


def assert_exactly(got: np.ndarray, rows) -> None:
    assert got.shape == (len(rows), len(rows[0]))
    for expected_row, actual_row in zip(rows, got):
        for expected, actual in zip(expected_row, actual_row):
            re, im = expected if isinstance(expected, tuple) else (expected, 0)
            real, imaginary = actual.parts()
            for component, expected_part in ((real, re), (imaginary, im)):
                exact = component.rational()
                assert (component.as_integer() if exact is None else exact) == expected_part, actual.text()


# (name, a Value expression, its declarations, its consts, its value by hand)
SCALARS = [
    ('a difference of large terms', '(1e17 + 1) - 1e17', '', {}, 1),
    ('a small term beside a large one', '1e-17 + 1 - 1', '', {}, Fraction(1, 10 ** 17)),
    ('2^-60 beside 1', '2^(-60) + 1 - 1', '', {}, Fraction(1, 2 ** 60)),
    ('an index past 2^53', '1.0 * (2^53 + 1) - 2^53', '', {}, 1),
    ('a product of large terms', '(1e17 + 1) * (1e17 - 1) - 1e34', '', {}, -1),
    ('a square of a large term', '(1e17 + 1)^2 - 1e34 - 2e17', '', {}, 1),
    ('a negative power of a large term', '(1e17 + 1)^(-1) * 1e17 - 1', '', {}, Fraction(-1, 10 ** 17 + 1)),
    ('tenths that total 0', '0.1 + 0.2 - 0.3', '', {}, 0),
    ('large numerators and denominators', '123456789012345678901 / 123456789012345678900 - 1', '', {},
     Fraction(1, 123456789012345678900)),
    ('a quotient of values past a double', '2^1100 / 2^1099', '', {}, 2),
    ('a difference of values past a double', '(2^1100 * 1.0) - (2^1100 * 1.0) + 1', '', {}, 1),
    ('a division by tenths that total 0', '1 / (0.1 + 0.2 - 0.3)', '', {}, 0),  # s / 0 = 0
    ('a sum over a binder', 'sum k : Range 3. [k == 0] * 1e17 + [k == 1] - [k == 2] * 1e17', '', {}, 1),
    ('a product over a binder', '(prod k : Range 2. 1e17 + 1 - 2 * k) - 1e34', '', {}, -1),
    ('a table of values', 'w[0] + w[1] - w[0]', 'table w : Range 2 -> Value = (1e17, 1)\n', {}, 1),
    ('a const', '(1 + t) - 1', 'const t\n', {'t': Fraction(1, 10 ** 20)}, Fraction(1, 10 ** 20)),
    ('a complex value', '(1e17 + 1 + im) * (1e17 - 1 - im) - 1e34', '', {}, (0, -2)),  # 10^34 - (1 + i)^2
    # rational values written with a function
    ('phase at a quarter turn, squared', 'phase(1, 4) * phase(1, 4) + 1', '', {}, 0),
    ('sqrt of a square', 'sqrt(4) * 1e17 + 1 - 2e17', '', {}, 1),
    ('exp of 0', 'exp(0) * 1e17 + 1 - 1e17', '', {}, 1),
]


@pytest.mark.parametrize('body, decls, consts, want', [s[1:] for s in SCALARS], ids=[s[0] for s in SCALARS])
def test_a_scalar_is_exact(body, decls, consts, want):
    assert_exactly(denoted(f'{decls}[| {body} | i, j : Unit |]\n', {}, consts), [[want]])


def value(text: str) -> C.Core:
    """A number written as text: a sum and differences of decimal literals (`1e17 + 1/2`)."""
    out = None
    for sign, term in zip(['+'] + text.split()[1::2], text.split()[0::2]):
        literal = C.DecLit(Fraction(term), ty=C.VALUE)
        out = literal if out is None else C.VBin(sign, out, literal, ty=C.VALUE)
    return out


# (name, a core term reading numbers where an integer or a truth value is read, which only core text writes; its
# value by hand)
POSITIONS = [
    ('a tiny positive compared with 0', C.Bracket(C.Lt(value('0'), value('1e-14')), ty=C.VALUE), 1),
    ('near values compared', C.Bracket(C.Lt(value('1e17'), value('1e17 + 1')), ty=C.VALUE), 1),
    ('near values equal', C.Bracket(C.Eq(value('1e17'), value('1e17 + 1')), ty=C.VALUE), 0),
    ('a number reduced mod 1', C.VBin('mod', value('1e17 + 1/2'), value('1'), ty=C.VALUE), Fraction(1, 2)),
    ('the floor of a number', C.IBin('div', value('1e17 - 1/2'), value('1'), ty=C.SCALAR_INDEX), 10 ** 17 - 1),
]


@pytest.mark.parametrize('term, want', [p[1:] for p in POSITIONS], ids=[p[0] for p in POSITIONS])
def test_a_number_read_as_an_integer_or_a_truth_value_is_exact(term, want):
    ev = Evaluator(SimpleNamespace(tables=[]), {}, {})
    got = ev.scalar(term, {})
    if isinstance(want, int) and isinstance(term.ty, C.IndexT):
        assert int(got) == want
    else:
        assert complex(got) == complex(float(want))


def test_the_cancel_program_is_b():
    """tests/programs/exactness/cancel.mb: 1e17 * A + B - 1e17 * A."""
    got = marble.evaluate(marble.check_file(PROGRAMS / 'exactness' / 'cancel.mb'), {}, {}).matrix
    assert_exactly(got, [[1, -1], [Fraction(1, 2), 2]])


def matmul(x, y):
    return [[sum(x[r][k] * y[k][c] for k in range(len(y))) for c in range(len(y[0]))] for r in range(len(x))]


def kron(x, y):
    return [[x[r // len(y)][c // len(y[0])] * y[r % len(y)][c % len(y[0])] for c in range(len(x[0]) * len(y[0]))]
            for r in range(len(x) * len(y))]


# (name, a program, its matrix by hand)
MATRICES = [
    ('a comprehension', '[| 1e17 * [i == j] + (i + 1) - 1e17 * [i == j] | i, j : Range 3 |]',
     [[1, 1, 1], [2, 2, 2], [3, 3, 3]]),
    ('a comprehension past int64', '[| 1.0 * (2^62 * 4 * (i + 1) + j) - 2^64 * (i + 1) | i, j : Range 2 |]',
     [[0, 1], [0, 1]]),
    ('a sum in a comprehension', '[| sum k : Range 3. [k == i] * 1e17 + [k == j] - [k == i] * 1e17 | i, j : Range 2 |]',
     [[1, 1], [1, 1]]),
    ('a power in a comprehension', '[| (1e17 + i)^(j + 1) - 1e17^(j + 1) | i, j : Range 2 |]',
     [[0, 0], [1, 2 * 10 ** 17 + 1]]),
    ('a quotient in a comprehension', '[| (1e17 + 1) / (i + 1) - 1e17 / (i + 1) | i, j : Range 2 |]',
     [[1, 1], [Fraction(1, 2), Fraction(1, 2)]]),
    ('a product', f'{DEFINE_ACI}(1e17 * I + A) @ C - 1e17 * C', matmul(A_VALUES, C_VALUES)),
    ('a Kronecker product', f'{DEFINE_ACI}(1e17 * I + A) kron C - 1e17 * (I kron C)', kron(A_VALUES, C_VALUES)),
    ('a sum of matrices over a binder',
     f'{DEFINE_A}sum c : Range 3. ([c == 0] * 1e17 + [c == 1] - [c == 2] * 1e17) * A', A_VALUES),
    ('a direct sum', f'{DEFINE_A}dsum t : Range 2. (1e17 + t - 1e17) * A',
     [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 2], [0, 0, 3, 4]]),
    ('an adjoint', f"{DEFINE_A}((1e17 + 1) * A)' - 1e17 * A'", [[1, 3], [2, 4]]),
    ('a transpose', f'{DEFINE_A}transpose((1e17 + 1) * A) - 1e17 * transpose(A)', [[1, 3], [2, 4]]),
    ('a scale by tenths that total 0', f'{DEFINE_A}(0.1 + 0.2 - 0.3) * A', [[0, 0], [0, 0]]),
    ('phases of half turns', '[| phase(i * j, 2) * 1e17 + 1 - 1e17 * phase(i * j, 2) | i, j : Range 2 |]',
     [[1, 1], [1, 1]]),
]


@pytest.mark.parametrize('text, want', [m[1:] for m in MATRICES], ids=[m[0] for m in MATRICES])
def test_a_matrix_is_exact(text, want):
    assert_exactly(denoted(text + '\n'), want)


def test_a_sum_too_large_to_vectorize_is_exact(monkeypatch):
    """A Value sum over more grid points than VECTOR_LIMIT is a loop over the binder's values: exact too."""
    monkeypatch.setattr(exact_evaluation, 'VECTOR_LIMIT', 1)
    text = '[| sum k : Range 3. [k == i] * 1e17 + [k == j] - [k == i] * 1e17 | i, j : Range 2 |]\n'
    assert_exactly(denoted(text), [[1, 1], [1, 1]])
    assert_exactly(denoted('[| (prod k : Range 2. 1e17 + 1 - 2 * k) - 1e34 | i, j : Unit |]\n'), [[-1]])


def test_a_value_past_a_double_at_the_end_is_refused():
    """Exact on the way, a value no double holds is refused where it is made a double: at the end."""
    from marble_quantum.diagnostics import MarbleError
    with pytest.raises(MarbleError) as err:
        marble.evaluate_with_doubles(marble.check_source('[| 2^1100 * 1.0 * [i == j] | i, j : Range 2 |]\n'), {})
    assert 'float-range' in str(err.value)
