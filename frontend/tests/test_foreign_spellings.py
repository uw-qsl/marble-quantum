"""Apply each diagnostic's quoted advice in its original context and evaluate every entry."""
import math
import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest

import marble_quantum as marble
from helpers import CORPUS


ENTRY = '[| ... | i, j : Range 3 |]'
PREDICATE = '[| [...] | i, j : Range 3 |]'
MATRICES = 'def A = [| im * (i + 2 * j) | i, j : Range 3 |]\n...'


@dataclass(frozen=True)
class Spelling:
    construct: str
    written: str
    entry: Callable[[int, int], complex]
    context: str = ENTRY
    # When a diagnostic describes an individual character, replace just that character.
    fragment: str | None = None
    shape: tuple[int, int] = (3, 3)


SPELLINGS = [
    Spelling('remainder', 'mod(i*j, 3)', lambda i, j: 1 / (1 + (i*j) % 3),
             '[| 1 / (1 + ...) | i,j : Range 3 |]'),
    Spelling('floor quotient', 'div(i - j, 2)', lambda i, j: 2 - (i - j) // 2,
             '[| 2 - ... | i, j : Range 3 |]'),
    Spelling('nested infix calls', 'mod(div(i + j, 2), j + 1)', lambda i, j: ((i+j)//2) % (j+1)),
    Spelling('nested infix calls', 'div(i, mod(j, 2) + 1)', lambda i, j: i // ((j % 2) + 1)),
    Spelling('power', 'i ** 2', lambda i, j: i**2),
    Spelling('scalar power', 'i .^ 2', lambda i, j: i**2),
    Spelling('scalar multiplication', 'i .* j', lambda i, j: i*j),
    Spelling('scalar division', 'i ./ (j+1)', lambda i, j: i/(j+1)),
    Spelling('transpose (non-ASCII)', 'Xᵀ', lambda i, j: 1j*(j+2*i), MATRICES.replace('A', 'X')),
    Spelling('transpose (non-ASCII)', '(A + A)ᵀ', lambda i, j: 2j*(j+2*i), MATRICES),
    Spelling('conditional expression', 'i if i < j else j', lambda i, j: min(i,j)),
    Spelling('conditional expression', 'i < j ? i : j', lambda i, j: min(i, j)),
    Spelling('floor quotient', '(i-j) // 2', lambda i, j: 1 + (i-j)//2, '[| 1 + ... | i,j : Range 3 |]'),
    Spelling('conjunction', 'i == 0 && j == 1', lambda i, j: i == 0 and j == 1, PREDICATE),
    Spelling('disjunction', 'i == 0 || j == 1', lambda i, j: i == 0 or j == 1, PREDICATE),
    Spelling('inequality', 'i <> j', lambda i, j: i != j, PREDICATE),
    Spelling('inequality', 'i ~= j', lambda i, j: i != j, PREDICATE, '~='),
    Spelling('equality', 'i = j', lambda i, j: i == j, PREDICATE),
    Spelling('boolean negation', '!(i == j)', lambda i, j: i != j, PREDICATE, '!'),
    Spelling('boolean negation', '~(i == j)', lambda i, j: i != j, PREDICATE, '~'),
    Spelling('remainder', 'i % 2', lambda i, j: i % 2, ENTRY, '%'),
    Spelling('absolute value', 'abs(i - j)', lambda i, j: abs(i-j)),
    Spelling('absolute value of a complex number', 'abs(im + i)', lambda i, j: abs(1j+i)),
    Spelling('minimum', 'min(i, j+1)', lambda i, j: min(i, j+1)),
    Spelling('maximum', 'max(i, j-1)', lambda i, j: max(i, j-1)),
    Spelling('floor', 'floor((i - j) / 2)', lambda i, j: math.floor((i-j)/2)),
    Spelling('ceiling', 'ceil((i - j) / 2)', lambda i, j: math.ceil((i-j)/2)),
    *(Spelling('round a scalar Index', f'{name}(i - j)', lambda i, j: i-j) for name in ('floor', 'ceil')),
    *(Spelling(name, f'{name}(i + j)', lambda i, j, f=getattr(math, name): f(i+j))
      for name in ('sin', 'cos', 'tan')),
    Spelling('power', 'pow(i - j, 2)', lambda i, j: (i-j)**2),
    Spelling('bitwise XOR', 'xor(i, j + 1)', lambda i, j: i ^ (j+1)),
    Spelling('conjunction', 'and(i == 0, j == 1)', lambda i, j: i == 0 and j == 1, PREDICATE),
    Spelling('disjunction', 'or(i == 0, j == 1)', lambda i, j: i == 0 or j == 1, PREDICATE),
    Spelling('Kronecker product', 'kron(A, A)', lambda i, j: -(i//3+2*(j//3))*(i%3+2*(j%3)), MATRICES, shape=(9, 9)),
    Spelling('matrix product', 'matmul(A, A)', lambda i, j: -sum((i+2*k)*(k+2*j) for k in range(3)), MATRICES),
    Spelling('natural logarithm', 'ln(i + 1)', lambda i, j: math.log(i+1)),
    Spelling('complex conjugate', 'conjugate(im * i)', lambda i, j: -1j*i),
    Spelling('adjoint', 'adjoint(A)', lambda i, j: -1j*(j+2*i), MATRICES),
    Spelling('table lookup', 'weights(i)', lambda i, j: 3 - i,
             'table weights : Range 3 -> Index = (3, 2, 1)\n' + ENTRY),
    Spelling('defined function', 'square[i + j]', lambda i, j: (i + j)**2,
             'def square(x) = x^2\n' + ENTRY),
    Spelling('square root', 'sqrt[i + 1]', lambda i, j: math.sqrt(i+1)),
    Spelling('root of unity', 'phase[i + 1, 2]', lambda i, j: (-1)**(i+1)),
    Spelling('imaginary unit', '1j', lambda i, j: 1j),
    Spelling('imaginary coefficient', '2.5i', lambda i, j: 2.5j),
    *(Spelling('unbound imaginary unit', n, lambda i, j: 1j, '[| ... | row, col : Range 3 |]') for n in ('i', 'j')),
    Spelling('Euler’s number', 'e^(i - j)', lambda i, j: math.exp(i-j)),
    Spelling('pi', 'π', lambda i, j: math.pi),
    Spelling('transpose', 'A.T', lambda i, j: 1j*(j+2*i), MATRICES),
    Spelling('transpose', '(A + A).T', lambda i, j: 2j*(j+2*i), MATRICES),
    Spelling('transpose', "A.'", lambda i, j: 1j*(j+2*i), MATRICES),
    Spelling('sum binder', 'sum(k in Range 3, k * i)', lambda i, j: 3*i),
    Spelling('product generator', 'prod(k + 1 for k in range(3))', lambda i, j: 6),
    Spelling('sum binder membership', 'sum k in Range 3. k * j', lambda i, j: 3*j, ENTRY, 'in'),
    Spelling('column comprehension', '[k + 1 for k in range(3)]', lambda i, j: i+1, '...', shape=(3, 1)),
    Spelling('column comprehension', '[| k + 1 for k in Range 3 |]', lambda i, j: i+1, '...', shape=(3, 1)),
    Spelling('inclusive range', '0:2', lambda i, j: i+j, '[| i + j | i, j : ... |]'),
    Spelling('zero-based range', 'range(3)', lambda i, j: i+j, '[| i + j | i, j : ... |]'),
]


@pytest.mark.parametrize('case', SPELLINGS, ids=[s.written for s in SPELLINGS])
def test_spelling_advice_denotes_the_intended_matrix(case):
    source = case.context.replace('...', case.written)
    with pytest.raises(marble.MarbleError) as failure:
        marble.check_source(source)
    assert failure.value.code in ('parse', 'def', 'type')
    message = failure.value.message
    assert 'expected one of' not in message, message
    if case.construct in ('absolute value', 'minimum', 'maximum'):
        assert 'if ' in message and 'Index' in message
    fragment = case.fragment or case.written
    for suggestion in re.findall(r'`([^`]+)`', message):
        replacement = case.written.replace(fragment, suggestion, 1)
        try:
            checked = marble.check_source(case.context.replace('...', replacement))
        except marble.MarbleError:
            continue
        matrix = marble.evaluate_with_doubles(checked, {}).matrix
        rows, columns = case.shape
        expected = [[case.entry(i, j) for j in range(columns)] for i in range(rows)]
        if matrix.shape == case.shape and np.allclose(matrix, expected):
            break
    else:
        pytest.fail(f'no quoted replacement for {fragment!r} has its denotation: {message}')


@pytest.mark.parametrize('name', ['floor', 'ceil'])
def test_rounding_a_general_value_explains_the_limit(name):
    with pytest.raises(marble.MarbleError) as failure:
        marble.check_source(f'const x\n[| {name}(x) | i : Range 2 |]')
    assert 'general Value' in failure.value.message and 'div' in failure.value.message


def test_the_original_denominator():
    path = CORPUS / 'mod-as-call.mb'
    with pytest.raises(marble.MarbleError) as failure:
        marble.check_file(path)
    assert '`((i * j) mod N)`' in failure.value.message
    fixed = path.read_text().replace('mod(i*j, N)', '((i * j) mod N)')
    got = marble.evaluate_with_doubles(marble.check_source(fixed), {'N': 4}).matrix
    assert np.allclose(got, [[1 / (1 + i*j % 4) for j in range(4)] for i in range(4)])


@pytest.mark.parametrize('name', ['abs', 'min', 'max', 'floor', 'ceil', 'sin', 'cos', 'tan', 'pow',
                                  'matmul', 'ln', 'adjoint', 'conjugate', 'range', 'e', 'for'])
def test_a_declared_name_keeps_its_meaning(name):
    prog = marble.check_source(f'def {name}(x) = x + 2\n[| {name}(i) | i : Range 2 |]')
    assert np.array_equal(marble.evaluate_with_doubles(prog, {}).matrix, [[2], [3]])


def test_native_spellings_with_foreign_meanings_remain_valid(tmp_path):
    (tmp_path / 'lib.mb').write_text('library lib()\ndef T = 4\n')
    text = ('use lib() as A\ndef e = 2\n[| im * e^j + (i & j) + A.T | i, j : Range 2 |]\'')
    matrix = marble.evaluate_with_doubles(marble.check_source(text, path=tmp_path / 'p.mb'), {}).matrix
    assert np.array_equal(matrix, [[4-1j, 4-1j], [4-2j, 5-2j]])


@pytest.mark.parametrize('form', ['not(i == j)', 'phase(i, 3)', 'parity(i)', 'sqrt(i)', 'conj(i)',
                                  'exp(i)', 'log(i+1)', 'bit(i, 1)', 'transpose(A)'])
def test_native_operator_and_builtin_calls_parse_as_written(form):
    from marble_quantum.syntax.parser import parse_expr
    parse_expr(form)


def test_misplaced_native_conditional_keeps_the_grouping_advice():
    with pytest.raises(marble.MarbleError) as failure:
        marble.check_source(ENTRY.replace('...', '1 + if i < j then i else j'))
    assert 'without parentheses' in marble.render(failure.value)


def test_unrecognized_syntax_still_reports_the_expected_tokens():
    with pytest.raises(marble.MarbleError, match='expected one of'):
        marble.check_source('[| 1 + | i : Range 2 |]')


def test_no_native_builtin_is_listed_as_a_foreign_call():
    from marble_quantum.syntax.parser import ARITY
    from marble_quantum.syntax.spellings import CALL_SPELLINGS
    assert CALL_SPELLINGS.keys().isdisjoint({*ARITY, 'not'})
