"""The inputs of a program (marble.python): their three kinds, read from the source's annotations; defaults read
exactly; `marble.require`; the values `compile` and `matrix` accept, the refusals of the rest with what to write; lists
of sizes; values that are functions of other inputs' names; the check of each input as its kind before its value is
written; and the substitution, which equals writing the value as a literal."""
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

import marble_quantum as marble
from python_programs import entries, load, program_of, refusal


def column(*values):
    return [[Fraction(v)] for v in values]


# ---------------------------------------------------------------- kinds

def test_kinds_are_resolved_by_what_the_annotation_names(tmp_path):
    m = load(tmp_path, '''
        import marble_quantum as mb
        from marble_quantum import Size
        import marble_quantum as marble
        S = marble.Size

        @mb.program
        def p(a: mb.Size, b: Size, c: S, d: 'marble.Size', e: marble.Number, f: marble.Integer):
            return [a + b + c + d + e + f for i in range(1)]
    ''')
    read = [i.kind for i in m.p._signature.inputs]
    assert read == [marble.python.names.SIZE] * 4 + [marble.python.names.NUMBER, marble.python.names.INTEGER]
    assert entries(m.p.matrix(a=1, b=2, c=3, d=4, e=Fraction(1, 2), f=-1)) == column(Fraction(19, 2))


def test_kinds_read_from_the_source_under_postponed_annotations(tmp_path):
    m = load(tmp_path, '''
        from __future__ import annotations
        import marble_quantum as marble

        @marble.program
        def p(n: marble.Size, rate: marble.Number):
            return [rate * i for i in range(n)]
    ''')
    assert entries(m.p.matrix(n=3, rate=Fraction(1, 3))) == column(0, Fraction(1, 3), Fraction(2, 3))


@pytest.mark.parametrize('signature, message', [
    ('n: int', 'the input `n` is annotated `int`, but every input of a program is a Size, an Integer or a Number: '
               'write `n: marble.Size` or `n: marble.Integer`'),
    ('n', 'the input `n` has no annotation, but every input of a program is a Size, an Integer or a Number: write '
          '`n: marble.Size` or `n: marble.Integer`'),
    ('rate: float', 'write `rate: marble.Number`'),
    ('rate: Fraction', 'write `rate: marble.Number`'),
    ('*sizes: marble.Size', 'a program takes named inputs, not `*args` or `**kwargs`'),
    ('circuit_gates: marble.Size', 'the input `circuit_gates` is named like a limit of `compile`: give it another '
                                   'name'),
])
def test_an_input_without_its_kind_is_refused_when_decorated(tmp_path, signature, message):
    err = refusal(lambda: program_of(tmp_path, 'return [1 for i in range(2)]', signature))
    assert message in err.message
    assert err.span is not None and err.span.line == 8  # the `def` line


def test_calling_a_program_is_refused(tmp_path):
    p = program_of(tmp_path, 'return [1 for i in range(n)]')
    assert refusal(lambda: p(3)).message == '`p` is a MARBLE program, not a Python function: use `.compile(...)` or ' \
                                            '`.matrix(...)`'


# ---------------------------------------------------------------- require

@pytest.mark.parametrize('statement, least', [
    ('marble.require(n >= 2)', 2), ('marble.require(2 <= n)', 2), ('marble.require(n > 1)', 2),
    ('marble.require(n >= 2 and n >= 3)', 3), ('if n < 2:\n    raise ValueError("n")', 2),
    ('if n <= 2:\n    raise ValueError("n")', 3), ('if 3 > n:\n    raise ValueError("n")', 3),
])
def test_a_require_states_a_minimum(tmp_path, statement, least):
    p = program_of(tmp_path, f'{statement}\nreturn [1 for i in range(n)]')
    assert p._signature.minima['n'][0] == least
    assert len(p.matrix(n=least)) == least
    err = refusal(lambda: p.matrix(n=least - 1))
    assert err.code == "domain" and err.located().line == 9  # the require statement's line


def test_two_sizes_required_at_once(tmp_path):
    p = program_of(tmp_path, 'marble.require(n >= 2 and L >= 3)\nreturn [1 for i in range(n * L)]',
                   'n: marble.Size, L: marble.Size')
    assert p._signature.minima == {'n': (2, p._signature.minima['n'][1]), 'L': (3, p._signature.minima['L'][1])}
    assert refusal(lambda: p.matrix(n=2, L=2)).code == 'domain'


@pytest.mark.parametrize('statement', [
    'marble.require(L >= n)', 'marble.require(n % 2 == 0)', 'marble.require(n <= 10)', 'marble.require(rate >= 1)',
    'marble.require(n >= 2 or n >= 3)', 'if n < 2 and n > 0:\n    raise ValueError("n")',
])
def test_a_require_that_states_no_minimum_is_refused(tmp_path, statement):
    err = refusal(lambda: program_of(tmp_path, f'{statement}\nreturn [1 for i in range(n)]',
                                     'n: marble.Size, L: marble.Size, rate: marble.Number'))
    assert err.message == 'MARBLE can only require a size to be at least a number, as `marble.require(n >= 2)`'


def test_a_require_inside_a_helper_or_an_assert_is_refused(tmp_path):
    p = program_of(tmp_path, 'def f(k):\n    marble.require(n >= 2)\n    return k\nreturn [f(1) for i in range(n)]')
    assert 'MARBLE can only require a size to be at least a number' in refusal(lambda: p.matrix(n=2)).message
    p = program_of(tmp_path, 'assert n >= 2\nreturn [1 for i in range(n)]')
    assert refusal(lambda: p.matrix(n=2)).message.endswith('write `marble.require(...)`')


# ---------------------------------------------------------------- defaults

@pytest.mark.parametrize('default, value', [
    ('1/4', Fraction(1, 4)), ('0.1', Fraction(1, 10)), ('1e-3', Fraction(1, 1000)), ('2**-2', Fraction(1, 4)),
    ('Fraction(1, 6)', Fraction(1, 6)), ('-3', -3),
])
def test_a_default_is_read_exactly_from_the_source(tmp_path, default, value):
    p = program_of(tmp_path, 'return [c for i in range(1)]', f'c: marble.Number = {default}')
    assert entries(p.matrix()) == column(value)


def test_an_irrational_default_and_a_default_bound_when_defined(tmp_path):
    p = program_of(tmp_path, 'return [c * c for i in range(1)]', 'c: marble.Number = marble.sqrt(2) * 2 * marble.i')
    assert entries(p.matrix()) == column(-8)
    p = program_of(tmp_path, 'return [c * c for i in range(1)]', 'c: marble.Number = 2j')  # read as 2i, not a complex
    assert entries(p.matrix()) == column(-4)
    m = load(tmp_path, '''
        from fractions import Fraction
        import marble_quantum as marble
        C = Fraction(1, 3)

        @marble.program
        def p(c: marble.Number = C):
            return [c for i in range(1)]
        C = Fraction(1, 2)
    ''')
    assert entries(m.p.matrix()) == column(Fraction(1, 3))   # Python binds a default when the function is defined


def test_a_function_default_and_an_inexact_default_are_refused(tmp_path):
    err = refusal(lambda: program_of(tmp_path, 'return [c for i in range(n)]',
                                     'n: marble.Size, c: marble.Number = lambda n: 1 / n'))
    assert 'a value that depends on the sizes is given to `compile`' in err.message
    m = 'X = 0.5\n'
    err = refusal(lambda: program_of(tmp_path, 'return [c for i in range(1)]', 'c: marble.Number = X', m))
    assert 'is a float, and a program reads exact numbers, not floats' in err.message


# ---------------------------------------------------------------- values given to compile and matrix

@pytest.fixture
def scaled(tmp_path):
    return program_of(tmp_path, 'return [rate * i + shift for i in range(n)]',
                      'n: marble.Size, shift: marble.Integer, rate: marble.Number')


@pytest.mark.parametrize('rate', [Fraction(1, 2), Decimal('0.5'), marble.sqrt(Fraction(1, 4)), np.int64(1) / 2
                                  if False else Fraction(1, 2)])
def test_exact_values_are_accepted(scaled, rate):
    assert entries(scaled.matrix(n=3, shift=np.int64(-1), rate=rate)) == column(-1, Fraction(-1, 2), 0)


@pytest.mark.parametrize('values, message', [
    ({'n': 3, 'shift': 0, 'rate': 1, 'size': 2}, '`p` has no input `size`; its inputs are `n`, `shift`, `rate`'),
    ({'n': 3, 'shift': 0}, '`p` needs a value for `rate`; its inputs are `n`, `shift`, `rate`'),
    ({'n': 3, 'shift': 0, 'rate': 0.1}, '`0.1` for `rate` is a float, which is not exact (0.1 is '
                                        '0.10000000000000000555111...): write `fractions.Fraction("0.1")`'),
    ({'n': 3, 'shift': 0, 'rate': np.float64(0.25)}, 'is a float, and a program reads exact numbers, not floats'),
    ({'n': 3, 'shift': 0, 'rate': 2j}, '`2j` for `rate` is a Python complex, a pair of floats: write the imaginary unit '
                                       'as `marble.i`, as in `2 * marble.i`'),
    ({'n': 3, 'shift': 0, 'rate': '0.1'}, '`\'0.1\'` for `rate` is a string, not a number (`"1" + "2"` is `"12"`): '
                                          'write `fractions.Fraction(\'0.1\')`'),
    ({'n': True, 'shift': 0, 'rate': 1}, '`True` for `n` is a bool, not an integer: write 1'),
    ({'n': 3, 'shift': False, 'rate': 1}, '`False` for `shift` is a bool, not an integer: write 0'),
    ({'n': 3, 'shift': 0, 'rate': Decimal('NaN')}, 'is a Decimal with no exact value (NaN or infinite)'),
    ({'n': 3, 'shift': Fraction(1, 2), 'rate': 1}, 'for `shift` is not an integer, but `shift` is an Integer'),
    ({'n': 2.0, 'shift': 0, 'rate': 1}, '`2.0` for `n` is a float'),
    # where an integer is expected the advice names an int, never a Fraction (which a Size or an Integer then refuses)
    ({'n': 3.0, 'shift': 0, 'rate': 1}, '`3.0` for `n` is a float, not an integer: write `3`'),
    ({'n': 2.5, 'shift': 0, 'rate': 1}, '`2.5` for `n` is a float, not an integer: a Size takes an integer'),
    ({'n': [3, 2.5], 'shift': 0, 'rate': 1}, '`2.5` in the list for `n` is a float, not an integer: a Size takes an '
                                             'integer'),
    ({'n': np.float64(4.0), 'shift': 0, 'rate': 1}, 'for `n` is a float, not an integer: write `4`'),
    ({'n': float('inf'), 'shift': 0, 'rate': 1}, '`inf` for `n` is a float with no exact value: a Size takes an '
                                                 'integer'),
    ({'n': '3', 'shift': 0, 'rate': 1}, '`\'3\'` for `n` is a string, not an integer: write `3`'),
    ({'n': 'three', 'shift': 0, 'rate': 1}, '`\'three\'` for `n` is a string, not an integer: a Size takes an '
                                            'integer'),
    ({'n': 3 + 0j, 'shift': 0, 'rate': 1}, '`(3+0j)` for `n` is a Python complex, not an integer: write `3`'),
    ({'n': 2j, 'shift': 0, 'rate': 1}, '`2j` for `n` is a Python complex, not an integer: a Size takes an integer'),
    ({'n': Fraction(3, 1), 'shift': 0, 'rate': 1}, '`Fraction(3, 1)` for `n` is a Fraction, not an integer: write '
                                                   '`3`'),
    ({'n': Decimal('3.0'), 'shift': 0, 'rate': 1}, '`Decimal(\'3.0\')` for `n` is a Decimal, not an integer: write '
                                                   '`3`'),
    ({'n': Fraction(5, 2), 'shift': 0, 'rate': 1}, '`Fraction(5, 2)` for `n` is not an integer: a Size takes an '
                                                   'integer'),
    ({'n': 3, 'shift': 1.0, 'rate': 1}, '`1.0` for `shift` is a float, not an integer: write `1`'),
    ({'n': 3, 'shift': -2.5, 'rate': 1}, '`-2.5` for `shift` is a float, not an integer: an Integer takes an '
                                         'integer'),
    ({'n': 3, 'shift': '-1', 'rate': 1}, '`\'-1\'` for `shift` is a string, not an integer: write `-1`'),
    ({'n': [], 'shift': 0, 'rate': 1}, 'the list for `n` is empty: give at least one size'),
    ({'n': 3, 'shift': [0, 1], 'rate': 1}, '`shift` takes one value per compile: compile once per value'),
    ({'n': 3, 'shift': 0, 'rate': [1, 2]}, '`rate` takes one value per compile: compile once per value'),
    ({'n': lambda: 3, 'shift': 0, 'rate': 1}, 'the Size `n` is given a function: a Size takes an integer, or a list of '
                                              'integers'),
    ({'n': 3, 'shift': 0, 'rate': object()}, 'for `rate` is a object, not an exact number'),
])
def test_a_value_that_is_no_exact_number_is_refused_saying_what_to_write(scaled, values, message):
    err = refusal(lambda: scaled.matrix(**values))
    assert message in err.message and err.code == 'usage'


def test_lists_of_sizes_are_read_position_by_position(tmp_path):
    p = program_of(tmp_path, 'return [i + L for i in range(n)]', 'n: marble.Size, L: marble.Size')
    assert [entries(m) for m in p.matrix(n=[1, 2], L=[10, 20])] == [column(10), column(20, 21)]
    assert [entries(m) for m in p.matrix(n=[1, 2], L=5)] == [column(5), column(5, 6)]  # one value, every position
    assert 'the lists of sizes have different lengths (2 for `n`, 3 for `L`): they are read position by position' in \
        refusal(lambda: p.matrix(n=[1, 2], L=[1, 2, 3])).message
    assert not isinstance(p.matrix(n=2, L=1)[0][0], list)


# ---------------------------------------------------------------- values that depend on other inputs

def test_a_function_of_names_is_called_with_symbols(tmp_path):
    p = program_of(tmp_path, 'return [coupling for i in range(n)]',
                   'L: marble.Size, n: marble.Size, hopping: marble.Number, coupling: marble.Number')
    m = p.matrix(L=3, n=2, hopping=Fraction(1, 2), coupling=lambda L, n, hopping: 8 * hopping / (L * n))
    assert entries(m) == column(Fraction(2, 3), Fraction(2, 3))
    m = p.matrix(L=[1, 2], n=1, hopping=1, coupling=lambda L: 1 / L)  # the same expression at each size
    assert [entries(x) for x in m] == [column(1), column(Fraction(1, 2))]
    m = p.matrix(L=2, n=1, hopping=2, coupling=lambda L, hopping: marble.sqrt(hopping * L))
    assert entries(m) == column(2)


def test_values_depending_on_each_other_are_written_in_order_and_a_cycle_is_refused(tmp_path):
    p = program_of(tmp_path, 'return [a + b + c for i in range(1)]',
                   'a: marble.Number, b: marble.Number, c: marble.Number')
    assert entries(p.matrix(a=1, b=lambda a: 2 * a, c=lambda a, b: a + b)) == column(6)
    err = refusal(lambda: p.matrix(a=lambda b: b, b=lambda c: c, c=lambda a: a))
    assert 'the values given for `a`, `b`, `c` depend on each other (a -> b -> c -> a): give one of them as a number' \
        in err.message


@pytest.mark.parametrize('function', [
    lambda L: 0.5 * L, lambda L: 1 if L > 2 else 2, lambda L: Fraction(1, L), lambda L: list(range(L)),
    lambda L: __import__('math').sqrt(L),
])
def test_what_a_symbol_cannot_take_inside_a_function_is_refused(tmp_path, function):
    p = program_of(tmp_path, 'return [c for i in range(L)]', 'L: marble.Size, c: marble.Number')
    err = refusal(lambda: p.matrix(L=2, c=function))
    assert ('stands for every value of its input' in err.message and 'as `1 / L`' in err.message) or \
        'is a float' in err.message


def test_a_function_naming_no_input_or_an_integer_from_a_number_is_refused(tmp_path):
    p = program_of(tmp_path, 'return [c + s for i in range(L)]',
                   'L: marble.Size, s: marble.Integer, c: marble.Number')
    err = refusal(lambda: p.matrix(L=2, s=0, c=lambda size: size))
    assert 'takes `size`, which is not an input of `p`' in err.message
    err = refusal(lambda: p.matrix(L=2, s=lambda c: c, c=1))
    assert 'depends on a Number, and a Number never becomes an integer' in err.message
    assert entries(p.matrix(L=2, s=lambda L: L - 3, c=0)) == column(-1, -1)


# ---------------------------------------------------------------- checked as kinds before the values are written

def test_an_integer_is_checked_as_an_integer_of_unknown_sign(tmp_path):
    # 2 ** shift is an int in Python only where shift >= 0, which the program cannot know: the list is a list of
    # numbers, read alike at every shift (Python's 8 at shift = 3, its 0.5 at shift = -1, exactly).
    p = program_of(tmp_path, 'w = [2 ** shift, 1]\nreturn [w[i] for i in range(2)]', 'shift: marble.Integer')
    assert entries(p.matrix(shift=3)) == column(8, 1)
    assert entries(p.matrix(shift=-1)) == column(Fraction(1, 2), 1)
    p = program_of(tmp_path, 'return [(j + shift) % 2 ** n for j in range(2 ** n)]', 'n: marble.Size, '
                   'shift: marble.Integer')
    assert entries(p.matrix(n=2, shift=-1)) == column(3, 0, 1, 2)


@pytest.mark.parametrize('body', [
    'return [1 for i in range(shift + 2)]',
    'm = shift + 2\nreturn [1 for i in range(m)]',
    'def size(k):\n    return k + 1\nreturn [1 for i in range(size(shift))]',
    'return [1 for i in range(rate)]',
])
def test_a_shape_that_mentions_an_integer_or_a_number_is_refused_whatever_its_value(tmp_path, body):
    p = program_of(tmp_path, body, 'shift: marble.Integer, rate: marble.Number')
    err = refusal(lambda: p.matrix(shift=2, rate=4))
    assert 'a shape here depends on the' in err.message or err.code == 'type'


def test_a_number_s_whole_value_is_written_as_a_number(tmp_path):
    p = program_of(tmp_path, 'return [2 ** rate for i in range(1)]', 'rate: marble.Number')
    assert entries(p.matrix(rate=-1)) == column(Fraction(1, 2))   # a Value power, not an integer one (0)
    p = program_of(tmp_path, 'return [2 ** rate for i in range(L)]', 'L: marble.Size, rate: marble.Number')
    assert entries(p.matrix(L=1, rate=lambda L: L - 2)) == column(Fraction(1, 2))


# ---------------------------------------------------------------- compiling with an input equals writing its value

VALUES = [
    ('marble.sqrt(2) / 3', marble.sqrt(2) / 3), ('marble.exp(1)', marble.exp(1)), ('marble.log(2)', marble.log(2)),
    ('marble.conjugate(1 + 2j)', marble.conjugate(1 + 2 * marble.i)), ('marble.pi', marble.pi),
    ('marble.root_of_unity(1, 8)', marble.root_of_unity(1, 8)), ('Fraction(1, 10) + 2j', Fraction(1, 10) + 2 * marble.i),
    ('3', 3), ('-2', -2),
]


@pytest.mark.parametrize('literal, value', VALUES, ids=[v[0] for v in VALUES])
def test_compiling_with_an_input_equals_writing_its_value(tmp_path, literal, value):
    body = 'return [[(i == j) * c + i * j * c * c for j in range(2)] for i in range(2)]'
    with_input = program_of(tmp_path, body, 'c: marble.Number')
    written = program_of(tmp_path, body.replace(' c', f' ({literal})'), '')
    assert [[repr(x) for x in row] for row in with_input.matrix(c=value)] == \
           [[repr(x) for x in row] for row in written.matrix()]


# ---------------------------------------------------------------- reading the source

def test_a_function_without_source_and_a_changed_source_are_refused(tmp_path):
    namespace = {}
    exec('import marble_quantum as marble\ndef p(n: marble.Size):\n    return [1 for i in range(n)]\n', namespace)
    err = refusal(lambda: marble.program(namespace['p']))
    assert 'has no source to read (a function made by `exec`, or typed at a plain interactive prompt)' in err.message
    # q is decorated after its module was loaded and its file changed: the text read is not the code that runs. (A
    # program decorated as its module runs keeps that module's text: test_python_binding.)
    m = load(tmp_path, 'import marble_quantum as marble\n\ndef q(n: marble.Size):\n    return [1 for i in range(n)]\n')
    path = tmp_path / (m.__name__ + '.py')
    path.write_text('\n\n\n' + path.read_text())
    err = refusal(lambda: marble.program(m.q))
    assert 'has changed since it was imported: re-import the module' in err.message


def test_a_function_that_reads_an_input_twice(tmp_path):
    """The expression it builds shares the input's symbol: each node is read after its operands, a shared one once."""
    p = program_of(tmp_path, 'return [c for i in range(1)]', 'L: marble.Size, c: marble.Number')
    assert entries(p.matrix(L=2, c=lambda L: (L + 1) * (L + 1) - marble.sqrt(L + 2))) == column(7)
