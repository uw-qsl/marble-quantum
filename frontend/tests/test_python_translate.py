"""The translator's Python (marble.python.translate): names resolved by what they refer to, every rebinding and reused
name renamed, helpers translated with the bindings current where they are called (late binding), values read from the
module when the program is compiled, libraries written as classes, names MARBLE cannot spell, and the refusals."""
from fractions import Fraction

import pytest

import marble_quantum as marble
from marble_quantum.python.python_form import canonical_library
from marble_quantum.syntax.parser import parse_library
from python_programs import entries, load, marble_program, program_of, refusal, translated


def column(*values):
    return [[Fraction(v)] for v in values]


# ---------------------------------------------------------------- names, by what they refer to

def test_names_are_resolved_by_binding_not_spelling(tmp_path):
    m = load(tmp_path, '''
        import marble_quantum as mb
        from marble_quantum import kron, Matrix as M
        k = kron

        @mb.program
        def p(n: mb.Size):
            A = M([[i + j for j in range(2)] for i in range(2)])
            return k(A, A) + kron(A, A)
    ''')
    assert translated(m.p) == marble_program('param n\ndef A = [| i + j | i, j : Range 2 |]\nA kron A + A kron A')


def test_a_local_function_called_sum_is_the_user_s(tmp_path):
    p = program_of(tmp_path, 'def sum(k):\n    return k + 1\nreturn [sum(i) for i in range(n)]')
    assert translated(p) == marble_program('param n\ndef sum_1(k) = k + 1\n[| sum_1(i) | i : Range n |]')
    assert entries(p.matrix(n=2)) == column(1, 2)


def test_every_rebinding_and_reused_name_is_renamed(tmp_path):
    p = program_of(tmp_path, 'x = 1\nx = x + 1\nreturn [x + sum(n for n in range(n)) for i in range(1)]')
    assert entries(p.matrix(n=3)) == column(2 + 3)
    p = program_of(tmp_path, 'return [[_ + 2 * i for _ in range(3)] for i in range(2)]', '')
    rows = p.matrix()
    assert [[x.value.rational() for x in row] for row in rows] == [[0, 1, 2], [2, 3, 4]]
    p = program_of(tmp_path, 'return [[1 for i in range(3)] for i in range(2)]', '')  # the inner i shadows the outer
    assert len(p.matrix()) == 2 and len(p.matrix()[0]) == 3
    p = program_of(tmp_path, 'return [c for c in range(n)]', 'n: marble.Size, c: marble.Number')  # named like an input
    assert entries(p.matrix(n=2, c=lambda n: 1 / n)) == column(0, 1)


def test_a_name_that_is_not_ascii_is_given_an_ascii_name(tmp_path):
    p = program_of(tmp_path, 'β = α + 1\nreturn [β * i for i in range(α)]', 'α: marble.Size')
    assert entries(p.matrix(α=2)) == column(0, 3)


def test_a_local_read_before_it_is_assigned_is_refused(tmp_path):
    p = program_of(tmp_path, 'x = scale * 3\nscale = 5\nreturn [x for i in range(1)]', '', 'scale = 2\n')
    assert refusal(p.matrix).message == '`scale` is read before it is assigned'


# ---------------------------------------------------------------- helpers, with Python's late binding

def test_a_helper_reads_the_bindings_current_where_it_is_called(tmp_path):
    p = program_of(tmp_path, 'scale = 2\nf = lambda i: scale * i\nscale = 3\nreturn [f(i) for i in range(3)]', '')
    assert entries(p.matrix()) == column(0, 3, 6)
    p = program_of(tmp_path, 'scale = 2\nf = lambda i: scale * i\na = f(1)\nscale = 3\n'
                             'return [a + f(i) for i in range(2)]', '')
    assert entries(p.matrix()) == column(2, 5)         # f(1) with scale 2, f(i) with scale 3: two definitions
    p = program_of(tmp_path, 'def f(i):\n    return g(i) + 1\ndef g(i):\n    return 2 * i\n'
                             'return [f(i) for i in range(2)]', '')  # g defined after f, before f's call
    assert entries(p.matrix()) == column(1, 3)


def test_a_helper_with_local_names_and_a_module_level_helper(tmp_path):
    m = load(tmp_path, '''
        import marble_quantum as marble

        @marble.program
        def p(n: marble.Size):
            def f(k):
                twice = 2 * k
                return twice + offset(k)
            return [f(i) for i in range(n)]

        def offset(k):
            return k * k + base
        base = 10
    ''')
    assert entries(m.p.matrix(n=3)) == column(10, 13, 18)


def test_a_helper_returning_a_condition_is_expanded_where_it_is_a_condition(tmp_path):
    p = program_of(tmp_path, 'def even(k):\n    return k % 2 == 0\nreturn [1 if even(i) else even(i) * 5 for i in '
                             'range(3)]', '')
    assert entries(p.matrix()) == column(1, 0, 1)


def test_a_recursive_helper_is_refused(tmp_path):
    p = program_of(tmp_path, 'def f(k):\n    return f(k - 1)\nreturn [f(i) for i in range(2)]', '')
    assert 'calls itself, directly or through other helpers' in refusal(p.matrix).message


def test_a_helper_size_argument_is_the_size_it_is_called_with(tmp_path):
    p = program_of(tmp_path, 'def ones(M):\n    return marble.Matrix([1 for i in range(M)])\nreturn ones(3)', '')
    assert entries(p.matrix()) == column(1, 1, 1)


# ---------------------------------------------------------------- values of the module, read when compiled

def test_module_values_are_read_when_the_program_runs(tmp_path):
    m = load(tmp_path, '''
        from fractions import Fraction
        import numpy as np
        import marble_quantum as marble
        K = 2
        w = [1, Fraction(1, 2), marble.sqrt(4)]
        v = np.array([[1, 2], [3, 4]])
        R = range(3)

        @marble.program
        def p():
            return [K * w[r] + v[1][r % 2] for r in R]
    ''')
    assert entries(m.p.matrix()) == column(5, 5, 7)
    m.K = 3                                             # Python's late binding: the value when compiled
    assert entries(m.p.matrix()) == column(6, Fraction(11, 2), 9)


@pytest.mark.parametrize('value, message', [
    ('0.5', 'is a float, and a program reads exact numbers, not floats'), ('2j', 'is a Python complex'),
    ('np.array([0.5, 1.0])', 'this numpy translation is not available'),   # a numpy array: the translation's
    ('np.zeros((2, 2, 2), dtype=int)', 'this numpy translation is not available'), ('[0.5]', 'is a float'),
])
def test_an_inexact_module_value_is_refused(tmp_path, value, message):
    p = program_of(tmp_path, 'return [X for i in range(1)]' if '[' not in value and 'array' not in value and
                   'zeros' not in value else 'return [X[0] for i in range(1)]', '',
                   f'import numpy as np\nX = {value}\n')
    assert message in refusal(p.matrix).message


def test_math_s_constants_are_read_and_its_other_floats_refused(tmp_path):
    p = program_of(tmp_path, 'return [math.pi for i in range(1)]', '')
    assert str(p.matrix()[0][0]) == 'pi'
    p = program_of(tmp_path, 'return [math.inf for i in range(1)]', '')
    assert refusal(p.matrix).message == '`math.inf` is a float, not exact'


def test_a_factory_reads_its_closure_when_compiled(tmp_path):
    m = load(tmp_path, '''
        import marble_quantum as marble

        def make(k):
            @marble.program
            def p(n: marble.Size):
                return [k * i for i in range(n)]
            return p
    ''')
    assert entries(m.make(3).matrix(n=2)) == column(0, 3)
    assert entries(m.make(5).matrix(n=2)) == column(0, 5)


# ---------------------------------------------------------------- libraries as classes

PAULI = '''
import marble_quantum as marble

class Pauli(marble.Library):
    """Pauli matrices on bit p of R's values."""
    def __init__(self, R):
        self.R = R

    def Z(self, p):
        return marble.Matrix([[(-1) ** ((j >> p) & 1) * (i == j) for j in self.R] for i in self.R])

    def X(self, p):
        return marble.Matrix([[i == (j ^ (1 << p)) for j in self.R] for i in self.R])

    def ZX(self, p):
        return self.Z(p) @ self.X(p)
'''


def test_a_library_class_is_a_marble_library(tmp_path):
    m = load(tmp_path, PAULI + '''

@marble.program
def p(n: marble.Size):
    q = Pauli(range(2 ** n))
    return sum(q.Z(k) @ q.X(k) for k in range(n)) + q.ZX(0)
''')
    library = m.p._surface()[1]['Pauli']
    written = parse_library('library Pauli(R)\n'
                            'def Z(p) = [| (-1)^bit(j, p) * [i == j] | i : R, j : R |]\n'
                            'def X(p) = [| [i == j xor (1 << p)] | i : R, j : R |]\n'
                            'def ZX(p) = Z(p) @ X(p)\n')
    assert translated(m.p) == marble_program(
        'param n\nuse Pauli(Qubits n) as q\n(sum k : Range n. q.Z(k) @ q.X(k)) + q.ZX(0)',
        libraries={written.name: written},
    )
    assert canonical_library(library).decls == canonical_library(written).decls
    assert library.params == ('R',)
    z = m.p.matrix(n=1)
    assert [[x.value.rational() for x in row] for row in z] == [[0, 2], [-2, 0]]  # 2 Z(0) X(0)


def test_a_library_class_holds_init_and_methods_only(tmp_path):
    m = load(tmp_path, '''
        import marble_quantum as marble

        class Bad(marble.Library):
            scale = 2

            def __init__(self, R):
                self.R = R

        @marble.program
        def p(n: marble.Size):
            q = Bad(range(n))
            return [1 for i in range(n)]
    ''')
    assert 'a library class holds `__init__(self, ...)`' in refusal(lambda: m.p.matrix(n=1)).message


# ---------------------------------------------------------------- refusals

@pytest.mark.parametrize('body, message', [
    ('A = [[1 for j in range(2)] for i in range(2)]\nreturn A + A',
     '`A + A` joins two lists, as Python\'s `+` of lists does, which a program does not read'),
    ('A = [1 for i in range(2)]\nreturn 2 * A', '`2 * A` repeats a list'),
    ('A = [1 for i in range(2)]\nreturn 2.5 * A', 'a number that is not whole, which Python refuses'),
    ('A = [[1 for j in range(2)] for i in range(2)]\nreturn A - A', 'wrap them in `marble.Matrix(...)`'),
    ('return sum([1 for i in range(2)] for k in range(2))', 'adds lists of rows, which Python concatenates'),
    ('W = itertools.product(range(2), range(2))\nreturn [1 for w in W]', 'names an iterator, which Python uses up in '
                                                                         'its first loop'),
    ('return [1 for i in range(2)]\nx = 1', 'this statement follows the program\'s `return` and never runs'),
    ('x = 1', 'a program returns its matrix: end its body with `return ...`'),
    ('return [f(i) for i in range(2)]', '`f` is not defined'),
    ('return [marble.nothing for i in range(2)]', '`marble` has no attribute `nothing`'),
    ('return [range(2) for i in range(2)]', '`range` cannot be called inside a @marble.program'),
    ('return [i for i in 3]', '`3` is number, not an index set'),
])
def test_what_python_reads_differently_is_refused_with_what_to_write(tmp_path, body, message):
    p = program_of(tmp_path, body, '')
    assert message in refusal(p.matrix).message


@pytest.mark.parametrize('body, what_to_write', [
    ('while True:\n    pass\nreturn [1 for i in range(2)]',
     ': a loop in a program runs over a range that is known before it starts: write what the loop accumulates as one '
     'expression: `total = sum(f(k) for k in range(n))`, or `math.prod(...)` for a product'),
    ('global x\nreturn [1 for i in range(2)]',
     ': a program reads the values of its module and of the function around it by their names, and binds only its '
     'own: remove this line'),
    ('with open("f") as f:\n    pass\nreturn [1 for i in range(2)]',
     ': write the program directly in a `.mb` file '
     '(https://github.com/uw-qsl/marble-quantum/blob/main/docs/LANGUAGE.md)'),   # no other spelling
    ('return [(x := 1) for i in range(2)]',
     ': name the value in a statement of its own, `x = 1`, before the line that reads it, or in a helper `def` where '
     'it depends on a loop variable'),
    ('class C:\n    pass\nreturn [1 for i in range(2)]',
     ': define the class at the top of the module: a `marble.Library` subclass is used in a program as '
     '`q = Name(range(...))`'),
    ('return [{1} for i in range(2)]', ': write a list, `[...]`, or a tuple, `(...)`'),
])
def test_what_a_program_can_never_be_is_refused_when_decorated(tmp_path, body, what_to_write):
    err = refusal(lambda: program_of(tmp_path, body, ''))
    assert err.message.endswith('is not part of the Python that a @marble.program reads' + what_to_write)
    assert err.span is not None


def test_a_shape_that_depends_on_a_loop_variable_is_refused_when_decorated(tmp_path):
    err = refusal(lambda: program_of(tmp_path, 'return [[1 for j in range(i)] for i in range(n)]'))
    assert err.message == 'the size of a loop here depends on an earlier loop variable, and a shape is fixed: loop over ' \
                          'the whole range and write a bracket, `(j < i) * ...`'
    assert (err.span.line, err.span.col) == (9, 25)  # at `range(i)`


def test_errors_are_located_in_the_python_file(tmp_path):
    p = program_of(tmp_path, 'A = marble.Matrix([1 for i in range(n)])\nB = marble.Matrix([1 for i in range(n + 1)])\n'
                             'return A + B')
    err = refusal(lambda: p.matrix(n=2))
    assert err.located().file.endswith('.py') and err.located().line == 11


def test_a_module_level_lambda_is_a_helper(tmp_path):
    p = program_of(tmp_path, 'return [square(i) + 1 for i in range(3)]', '', 'square = lambda k: k * k\n')
    assert entries(p.matrix()) == column(1, 2, 5)


def test_a_literal_past_marble_s_limit_is_refused_by_that_limit(tmp_path):
    p = program_of(tmp_path, 'return [1e1000000000 for i in range(1)]', '')
    err = refusal(p.matrix)
    assert err.code == 'too-large' and err.resource == 'number_bits' and 'number_bits' in err.message


def test_deep_expressions_are_walked_without_python_s_recursion(tmp_path):
    p = program_of(tmp_path, 'return [' + ' + '.join(['i'] * 5000) + ' for i in range(2)]', '')
    assert entries(p.matrix()) == column(0, 5000)


def test_a_module_python_cannot_parse_is_a_located_diagnostic(monkeypatch):
    from marble_quantum.python import source
    err = refusal(lambda: source.module_source('<bad>', 'def f(:\n'))
    assert err.code == 'parse' and err.span.line == 1 and 'Python cannot read this module' in err.message

    def deep(*args, **kwargs):
        raise RecursionError('maximum recursion depth exceeded')
    monkeypatch.setattr(source.ast, 'parse', deep)
    at = marble.diagnostics.Span('<deep>', 3, 1, 3, 2, 0, 0)
    err = refusal(lambda: source.module_source('<deep>', 'x = 1\n', at))
    assert err.message == "this module nests deeper than Python's own parser can read" and err.span == at


def test_a_helper_put_off_to_its_call_declares_what_it_reads_there(tmp_path):
    p = program_of(tmp_path, 'def f(k):\n    return W[k] + later\nlater = 10\nreturn [f(i) for i in range(2)]', '',
                   'W = [1, 2]\n')
    assert entries(p.matrix()) == column(11, 12)   # W's table is declared at the call, as f is
