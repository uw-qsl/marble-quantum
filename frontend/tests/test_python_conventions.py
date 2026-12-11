"""matrix() and compile() read one program and decide its conventions by one path: the same program (Integers written
where they are used, Numbers the compiler's consts), the same obligations under compile's policy, reported alike. Where
compile refuses (a case the program as written reaches, where Python would raise or give another number), matrix
refuses too; where compile warns (a case only the values given reach), matrix warns and gives MARBLE's total value.
Both refuse where a budget prevents the conventions check."""
import warnings

import pytest

import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError
from python_programs import load


def program(tmp_path, signature: str, body: str):
    return load(tmp_path, f'import marble_quantum as marble\n\n@marble.program\ndef p({signature}):\n    return '
                          f'{body}\n').p


def caught(run):
    """run()'s value and the texts of the warnings it gave."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        out = run()
    return out, sorted({str(w.message) for w in seen})


@pytest.mark.parametrize('signature, body, values', [
    ('k: marble.Integer', '(2 ** k) % 3', {'k': -1}),     # Python: 0.5 % 3 = 0.5; MARBLE's Index power at -1
    ('', '2 ** (0 - 1) % 3', {}),                          # the same, closed
    ('k: marble.Integer', '1 / (k - 1)', {'k': 1}),       # Python raises; MARBLE's 1/0 = 0
    ('n: marble.Size', '[[1 / (n - 2) for j in range(n)] for i in range(n)]', {'n': 2}),
])
def test_matrix_refuses_where_compile_refuses(tmp_path, signature, body, values):
    p = program(tmp_path, signature, body)
    with pytest.raises(MarbleError) as by_compile:
        caught(lambda: p.compile(**values))
    with pytest.raises(MarbleError) as by_matrix:
        caught(lambda: p.matrix(**values))
    assert by_matrix.value.message == by_compile.value.message


def test_matrix_warns_where_compile_warns(tmp_path):
    # x = 0 reaches 1/x only by the value given: compile warns and compiles; matrix warns alike and gives MARBLE's 0
    p = program(tmp_path, 'x: marble.Number', '[[(i == j) / x for j in range(2)] for i in range(2)]')
    _, by_compile = caught(lambda: p.compile(x=0))
    rows, by_matrix = caught(lambda: p.matrix(x=0))
    assert by_compile and by_matrix == by_compile
    assert [[e == 0 for e in row] for row in rows] == [[True, True], [True, True]]


def test_a_number_is_its_exact_value_in_both(tmp_path):
    # x = sqrt(2) / 3: matrix's entry is x, compile's alpha is |x|
    p = program(tmp_path, 'x: marble.Number', '[[(i == j) * x for j in range(2)] for i in range(2)]')
    x = marble.sqrt(2) / 3
    assert p.matrix(x=x)[0][0] == x
    assert p.compile(x=x).alpha == x


def test_matrix_refuses_when_its_conventions_cannot_be_checked_within_the_budget(tmp_path):
    # The same shared expression cannot be written within the text budget for either check.
    value = marble.Exact.of(1)
    for _ in range(20):
        value = value + value
    p = program(tmp_path, 'k: marble.Integer', '[[(i == j) * k for j in range(2)] for i in range(2)]')
    for read in (p.compile, p.matrix):
        with pytest.raises(MarbleError, match='text_size'):
            read(k=value)


def test_native_budget_advice_in_a_python_refusal_names_the_keyword_argument(tmp_path):
    p = program(tmp_path, '', '[[(i + 1) * j for j in range(2)] for i in range(2)]')
    with pytest.raises(MarbleError, match=r'compile\(\.\.\., compilation_steps=\d+\)') as refused:
        p.compile(compilation_steps=1)
    assert 'checking obligations' in refused.value.message


@pytest.mark.parametrize('signature, expression, values', [
    ('', 'marble.root_of_unity(1, 2)', {}),
    ('k: marble.Integer', 'marble.root_of_unity(k, 2)', {'k': 1}),
    ('n: marble.Size', 'marble.root_of_unity(n, 2)', {'n': 1}),
])
def test_an_exactly_zero_denominator_has_one_verdict_in_every_spelling(tmp_path, signature, expression, values):
    # 1 / (phase(1, 2) + 1) + 1: the denominator is exactly 0 (e^(i pi) = -1), closed, written from an Integer, or from
    # a Size whose domain holds 1: the program reaches the convention in each, and compile and matrix refuse it alike
    p = program(tmp_path, signature, f'1 / ({expression} + 1) + 1')
    for run in (p.compile, p.matrix):
        with pytest.raises(MarbleError, match='reaches the convention'):
            caught(lambda: run(**values))
