"""A name in a @marble.program means what Python binds it to: two library classes are two libraries whatever their
names, a helper's parameter is the helper's own whatever an input is called, and an input's value written where the
input is used is never captured by a name bound around the use. Each expected matrix is derived by hand."""
import itertools
import sys
from fractions import Fraction

import pytest

from marble_quantum.diagnostics import MarbleError
from python_programs import entries, load, program_of, refusal


def diagonal(*values):
    return [[Fraction(values[i]) if i == j else 0 for j in range(len(values))] for i in range(len(values))]


# ---------------------------------------------------------------- two library classes of one name

def _weights_module(tmp_path, name, number):
    load(tmp_path, f'''
        import marble_quantum as marble

        class Weights(marble.Library):
            def __init__(self, R):
                self.R = R

            def weight(self):
                return {number}

            def scaled(self):
                return marble.Matrix([[(i == j) * {number} for j in self.R] for i in self.R])
    ''', name)


@pytest.mark.parametrize('first, second', [('left', 'right'), ('right', 'left')])
@pytest.mark.parametrize('size', [1, 3])
def test_two_library_classes_of_one_name_keep_their_own_methods(tmp_path, monkeypatch, first, second, size):
    # left's weight is 2 and right's 7: 10 * first + second is 27 one way and 72 the other, on the diagonal only.
    for name, number in (('binding_left', 2), ('binding_right', 7)):
        monkeypatch.delitem(sys.modules, name, raising=False)
        _weights_module(tmp_path, name, number)
    p = load(tmp_path, f'''
        import marble_quantum as marble
        from binding_{first} import Weights as First
        from binding_{second} import Weights as Second

        @marble.program
        def p(N: marble.Size):
            a = First(range(N))
            b = Second(range(N))
            return [[(i == j) * (10 * a.weight() + b.weight()) for j in range(N)] for i in range(N)]
    ''').p
    number = 27 if first == 'left' else 72
    assert entries(p.matrix(N=size)) == diagonal(*[number] * size)


@pytest.mark.parametrize('reverse', [False, True])
def test_two_library_classes_of_one_name_add_as_two_matrices(tmp_path, monkeypatch, reverse):
    # 2 I + 7 I is 9 I in either order of construction.
    for name, number in (('binding_two_a', 2), ('binding_two_b', 7)):
        monkeypatch.delitem(sys.modules, name, raising=False)
        _weights_module(tmp_path, name, number)
    lines = ['a = A(range(2))', 'b = B(range(2))']
    body = '\n'.join(lines[::-1] if reverse else lines) + '\nreturn a.scaled() + b.scaled()'
    p = program_of(tmp_path, body, '', 'from binding_two_a import Weights as A\nfrom binding_two_b import Weights as B\n')
    assert entries(p.matrix()) == diagonal(9, 9)


# ---------------------------------------------------------------- a helper's parameter is the helper's

@pytest.mark.parametrize('kind', ['Integer', 'Number'])
@pytest.mark.parametrize('given', [7, -3])
def test_a_helper_parameter_named_like_an_input_is_the_helper_s(tmp_path, kind, given):
    # helper(2) is 3 whatever x is; x itself is the second diagonal entry.
    p = program_of(tmp_path, '''
        def helper(x):
            return x + 1
        return [[(i == j) * (helper(2) if i == 0 else x) for j in range(2)] for i in range(2)]
    ''', f'x: marble.{kind}')
    assert entries(p.matrix(x=given)) == diagonal(3, given)


@pytest.mark.parametrize('kind', ['Integer', 'Number'])
def test_an_input_s_value_is_not_captured_by_a_helper_parameter(tmp_path, kind):
    # x is the size n = 5; the helper's own n is 2: 5 + 2.
    p = program_of(tmp_path, '''
        def helper(n):
            return x + n
        return [[helper(2)] for i in range(1)]
    ''', f'n: marble.Size, x: marble.{kind}')
    assert entries(p.matrix(n=5, x=lambda n: n)) == [[7]]


def test_a_lambda_parameter_named_like_a_size_is_the_lambda_s(tmp_path):
    # twice(3) is 6 at every n; the column has n entries.
    p = program_of(tmp_path, 'twice = lambda n: 2 * n\nreturn [twice(3) + 0 * n for i in range(n)]')
    assert entries(p.matrix(n=2)) == [[6], [6]]


def test_a_module_function_parameter_named_like_an_input_is_the_function_s(tmp_path):
    # offset(1) is 1 + 10 = 11, and c = 1/2 is added: 23/2.
    p = program_of(tmp_path, 'return [[offset(1) + c] for i in range(1)]', 'c: marble.Number',
                   'def offset(c):\n    return c + 10\n')
    assert entries(p.matrix(c=Fraction(1, 2))) == [[Fraction(23, 2)]]


def test_an_input_named_like_a_comprehension_variable_elsewhere_keeps_its_value(tmp_path):
    # the inner sum's k runs over 0, 1, 2 and the input k is 10: 3 * 10 + (0 + 1 + 2) = 33.
    p = program_of(tmp_path, '''
        def total(m):
            return sum(m + k for k in range(3))
        return [[total(k)] for i in range(1)]
    ''', 'k: marble.Integer')
    assert entries(p.matrix(k=10)) == [[33]]


# ---------------------------------------------------------------- Python's scopes: a closure cell with no value

@pytest.mark.parametrize('fallback', ['global', 'builtin'])
def test_an_empty_closure_cell_is_refused_where_it_is_read(tmp_path, fallback):
    # Python raises NameError: the enclosing function's variable was deleted; neither the module's `shift` nor the
    # builtin `range` stands in for it.
    name, read = ('shift', 'shift') if fallback == 'global' else ('range', '0')
    module_binding = f'{name} = 5' if fallback == 'global' else ''
    m = load(tmp_path, f'''
        import marble_quantum as marble
        {module_binding}

        def make():
            {name} = 7

            @marble.program
            def p():
                return [[{read} for j in range(1)] for i in range(1)]
            del {name}
            return p
    ''')
    p = m.make()
    with pytest.raises(NameError):
        p.__wrapped__()
    err = refusal(p.matrix)
    assert err.span is not None and err.span.line == 10 and f'`{name}`' in err.message


def test_a_closure_cell_assigned_only_after_the_program_is_refused(tmp_path):
    m = load(tmp_path, '''
        import marble_quantum as marble
        coefficient = 9

        def make():
            @marble.program
            def p():
                return [[coefficient] for i in range(1)]
            return p
            coefficient = 3
    ''')
    p = m.make()
    with pytest.raises(NameError):
        p.__wrapped__()
    err = refusal(p.matrix)
    assert '`coefficient`' in err.message and err.span.line == 8


def test_an_empty_closure_cell_of_a_module_function_is_refused(tmp_path):
    # f's `k` was deleted from its factory: calling f raises NameError, whatever the module's `k`.
    m = load(tmp_path, '''
        import marble_quantum as marble
        k = 100

        def make():
            k = 1

            def f(x):
                return x + k
            del k
            return f
        f = make()

        @marble.program
        def p():
            return [[f(2)] for i in range(1)]
    ''')
    with pytest.raises(NameError):
        m.f(2)
    err = refusal(m.p.matrix)
    assert '`k`' in err.message and err.span is not None


def test_a_closure_cell_rebound_after_the_program_is_read_at_its_new_value(tmp_path):
    # Python reads the cell when the body runs: v = 3 + 2, so [[5], [6]].
    m = load(tmp_path, '''
        import marble_quantum as marble

        def make(v):
            @marble.program
            def p(n: marble.Size):
                return [v + k for k in range(n)]
            v = v + 2
            return p
    ''')
    p = m.make(3)
    assert p.__wrapped__(2) == [5, 6]
    assert entries(p.matrix(n=2)) == [[5], [6]]


# ---------------------------------------------------------------- annotations and defaults, in the defining scope

@pytest.mark.parametrize('alias', ['S', 'D'])
def test_an_annotation_alias_local_to_a_factory_is_its_object(tmp_path, alias):
    # n: S with S = marble.Size in the factory; at n = 2 and v = 3 the column is 3, 4.
    m = load(tmp_path, f'''
        import marble_quantum as marble

        def make(v):
            {alias} = marble.Size

            @marble.program
            def p(n: {alias}):
                return [v + k for k in range(n)]
            return p
    ''')
    assert entries(m.make(3).matrix(n=2)) == [[3], [4]]


def test_a_default_is_the_value_python_bound_not_a_replay_of_its_source(tmp_path):
    # The factory's own sqrt returns 7, and Python bound x = 7; the module's marble.sqrt(9) would be 3.
    m = load(tmp_path, '''
        import marble_quantum as marble
        from marble_quantum import sqrt

        def make():
            def sqrt(n):
                return 7

            @marble.program
            def p(x: marble.Number = sqrt(9)):
                return [[x] for i in range(1)]
            return p
    ''')
    assert entries(m.make().matrix()) == [[7]]


def test_an_exact_default_made_from_a_factory_local_is_python_s_value(tmp_path):
    # half is 1/2 in the factory (the module's half is 5): Python bound x = 1/2 * 2 = 1.
    m = load(tmp_path, '''
        from fractions import Fraction
        import marble_quantum as marble
        half = 5

        def make():
            half = Fraction(1, 2)

            @marble.program
            def p(x: marble.Number = half * 2):
                return [[x] for i in range(1)]
            return p
    ''')
    assert entries(m.make().matrix()) == [[1]]


def test_a_float_default_whose_source_reads_a_factory_local_is_refused(tmp_path):
    # Python bound the float 1.0 from the factory's scale = 2; the module's scale = 10 must not be read instead.
    with pytest.raises(MarbleError, match='float'):
        load(tmp_path, '''
            import marble_quantum as marble
            scale = 10

            def make():
                scale = 2

                @marble.program
                def p(x: marble.Number = scale * 0.5):
                    return [[x] for i in range(1)]
                return p
            make()
        ''')


# ---------------------------------------------------------------- require, read where it is bound and at the top

@pytest.mark.parametrize('spelling', ['literal', 'alias'])
def test_require_through_a_local_name_is_not_a_minimum(tmp_path, spelling):
    # The body's `marble` (or `require`) is a local bound to another function: Python requires nothing, so N = 1 is
    # either accepted ([[2]]) or refused as Python MARBLE does not read, never as a minimum.
    call = 'marble.require' if spelling == 'literal' else 'require'
    shadow = 'marble = wrong' if spelling == 'literal' else 'require = ignore'
    m = load(tmp_path, f'''
        import marble_quantum as marble
        from marble_quantum import require
        from types import SimpleNamespace

        def ignore(c):
            return 0
        wrong = SimpleNamespace(require=ignore)

        @marble.program
        def p(N: marble.Size):
            {shadow}
            {call}(N >= 3)
            return [[(i == j) * 2 for j in range(N)] for i in range(N)]
    ''')
    assert m.p.__wrapped__(1) == [[2]]
    try:
        result = m.p.matrix(N=1)
    except MarbleError as err:
        assert err.code != 'domain' and err.span is not None and err.span.line == 13
    else:
        assert entries(result) == [[2]]


@pytest.mark.parametrize('first', ['n = 2', 'x = 1'])
def test_require_after_another_statement_is_refused_as_not_at_the_top(tmp_path, first):
    p = program_of(tmp_path, f'{first}\nmarble.require(n >= 3)\nreturn [n for i in range(1)]')
    err = refusal(lambda: p.matrix(n=3))
    assert 'top' in err.message and err.span is not None


# ---------------------------------------------------------------- the source read is the code that runs

@pytest.mark.parametrize('helper', ['def f():\n    return 3\n', 'f = lambda: 3\n'])
def test_a_helper_edited_in_place_since_import_is_read_as_loaded_or_refused(tmp_path, monkeypatch, helper):
    # Same name, arguments and lines, another literal: the live f still returns 3, the file says 8. Beside the program
    # (whose module's text was kept as it ran) f is read as loaded, 3; in a module of its own, read after it was
    # loaded, the edit is refused.
    text = ('import marble_quantum as marble\n' + helper
            + '\n\n@marble.program\ndef p():\n    return [[f()] for i in range(1)]\n')
    m = load(tmp_path, text)
    assert m.f() == 3
    (tmp_path / (m.__name__ + '.py')).write_text(text.replace('3', '8'))
    assert entries(m.p.matrix()) == [[3]]
    monkeypatch.delitem(sys.modules, 'edited_helper', raising=False)
    load(tmp_path, 'import marble_quantum as marble\n' + helper, 'edited_helper')
    m = load(tmp_path, 'import marble_quantum as marble\nfrom edited_helper import f\n\n\n@marble.program\ndef p():\n'
                       '    return [[f()] for i in range(1)]\n')
    (tmp_path / 'edited_helper.py').write_text('import marble_quantum as marble\n' + helper.replace('3', '8'))
    err = refusal(m.p.matrix)
    assert 're-import the module' in err.message and err.span is not None and err.span.line == 2


def test_a_module_function_edited_in_place_is_refused_and_an_unedited_one_is_read(tmp_path, monkeypatch):
    # f(2) is 3 as imported; editing g (not f) changes nothing f reads. f's module holds no program, so its text is
    # read when the program is compiled.
    monkeypatch.delitem(sys.modules, 'edited_functions', raising=False)
    text = 'import marble_quantum as marble\n\n\ndef f(x):\n    return x + 1\n\n\ndef g(x):\n    return x\n'
    load(tmp_path, text, 'edited_functions')
    m = load(tmp_path, 'import marble_quantum as marble\nfrom edited_functions import f\n\n\n@marble.program\ndef '
                       'p():\n'
                       '    return [[f(2)] for i in range(1)]\n')
    path = tmp_path / 'edited_functions.py'
    path.write_text(text.replace('return x\n', 'return x * 2\n'))
    assert entries(m.p.matrix()) == [[3]]
    path.write_text(text.replace('x + 1', 'x + 8'))
    assert 're-import the module' in refusal(m.p.matrix).message


def test_a_program_defined_in_a_test_function_is_read(tmp_path):
    import marble_quantum as marble

    @marble.program
    def p(n: marble.Size):
        return [[(i == j) * 2 for j in range(n)] for i in range(n)]
    assert entries(p.matrix(n=2)) == diagonal(2, 2)


@pytest.mark.parametrize('separator', [' ', ' ', '\v', '\f', '\x1c', '\x85'])
def test_a_line_separator_inside_a_string_is_no_line_of_python(tmp_path, separator):
    # Python's lines end only at \n, \r\n or \r: the literal 0.5 after the string is read where Python wrote it.
    m = load(tmp_path, f'import marble_quantum as marble\nMARKER = "a{separator}b"\n\n\n@marble.program\ndef p():\n'
                       f'    b = 1\n    return [[b * 0.5 for j in range(1)] for i in range(1)]\n')
    assert entries(m.p.matrix()) == [[Fraction(1, 2)]]
    err = refusal(lambda: load(tmp_path, 'import marble_quantum as marble\nMARKER = '
                                         f'"a{separator}b"\n\n\n@marble.program\ndef p():\n'
                                         f'    return [[undefined for j in range(1)] for i in range(1)]\n').p.matrix())
    assert err.span.line == 7 and err.span.col == 14


# ---------------------------------------------------------------- one allocator for every name given out

_NAMED = ('Weights', 'Weights_1', 'Weights')


@pytest.mark.parametrize('values', [(2, 7, 3), (2, 7, 2)])
@pytest.mark.parametrize('order', list(itertools.permutations(range(3))))
def test_a_class_named_like_another_class_s_fresh_name_is_a_library_of_its_own(tmp_path, monkeypatch, values, order):
    # Three modules hold classes named Weights, Weights_1 and Weights, of weights values[0], values[1], values[2]:
    # used as a, b, c in `order`, the diagonal is 100 a + 10 b + c (at values (2, 7, 3) and order (0, 1, 2): 273).
    for k, (name, number) in enumerate(zip(_NAMED, values)):
        monkeypatch.delitem(sys.modules, f'allocator_{k}', raising=False)
        load(tmp_path, f'''
            import marble_quantum as marble

            class {name}(marble.Library):
                def __init__(self, R):
                    self.R = R

                def weight(self):
                    return {number}
        ''', f'allocator_{k}')
    imports = '\n'.join(f'from allocator_{k} import {_NAMED[k]} as L{k}' for k in range(3))
    a, b, c = order
    p = program_of(tmp_path, f'''
        a = L{a}(range(2))
        b = L{b}(range(2))
        c = L{c}(range(2))
        return [[(i == j) * (100 * a.weight() + 10 * b.weight() + c.weight()) for j in range(2)] for i in range(2)]
    ''', '', imports)
    number = 100 * values[a] + 10 * values[b] + values[c]
    assert entries(p.matrix()) == diagonal(number, number)


@pytest.mark.parametrize('term, number', [('10 * self.W() + W', 27), ('10 * W + self.W()', 72)])
def test_a_method_parameter_named_like_a_method_is_the_parameter(tmp_path, term, number):
    # self.W() is 2 and the parameter W is 7: 10 * 2 + 7 = 27, or 10 * 7 + 2 = 72.
    p = program_of(tmp_path, '''
        q = Weights(range(2))
        return [[(i == j) * q.evaluate(7) for j in range(2)] for i in range(2)]
    ''', '', f'''
class Weights(marble.Library):
    def __init__(self, R):
        self.R = R

    def W(self):
        return 2

    def evaluate(self, W):
        return {term}
''')
    assert entries(p.matrix()) == diagonal(number, number)


def test_a_loop_variable_named_like_a_method_is_the_loop_s(tmp_path):
    # sum over W = 0, 1, 2 of self.W() * W, with self.W() = 2: 6.
    p = program_of(tmp_path, '''
        q = Weights(range(2))
        return [[(i == j) * q.total() for j in range(2)] for i in range(2)]
    ''', '', '''
class Weights(marble.Library):
    def __init__(self, R):
        self.R = R

    def W(self):
        return 2

    def total(self):
        return sum(self.W() * W for W in range(3))
''')
    assert entries(p.matrix()) == diagonal(6, 6)


@pytest.mark.parametrize('first', ['sum', 'sum_1'])
def test_a_method_renamed_from_a_keyword_never_takes_another_method_s_name(tmp_path, monkeypatch, first):
    # `sum` is a MARBLE keyword, so its method is renamed; the method `sum_1` keeps its own: 10 * 3 + 5 = 35. The class
    # is in a module of its own, whose names the program's module does not write.
    second = 'sum_1' if first == 'sum' else 'sum'
    numbers = {'sum': 3, 'sum_1': 5}
    monkeypatch.delitem(sys.modules, 'keyword_methods', raising=False)
    load(tmp_path, f'''
        import marble_quantum as marble

        class Weights(marble.Library):
            def __init__(self, R):
                self.R = R

            def {first}(self):
                return {numbers[first]}

            def {second}(self):
                return {numbers[second]}
    ''', 'keyword_methods')
    p = program_of(tmp_path, '''
        q = Weights(range(2))
        return [[(i == j) * (10 * q.sum() + q.sum_1()) for j in range(2)] for i in range(2)]
    ''', '', 'from keyword_methods import Weights\n')
    assert entries(p.matrix()) == diagonal(35, 35)


@pytest.mark.parametrize('name', ['p', 'row'])
def test_substitution_keeps_the_free_names_of_the_value_written(name):
    # x + p with x = p + p_1, written into a definition whose parameter is p: the parameter is renamed, and both p and
    # p_1 of the value stay free (none is taken by a renamed parameter).
    from marble_quantum.expand.scope import free_set
    from marble_quantum.python.substitution import substituted
    from marble_quantum.syntax import ast as A
    body = A.BinOp('+', A.Name('x'), A.Name(name))
    value = A.BinOp('+', A.Name(name), A.Name(name + '_1'))
    made = substituted(A.DefDecl('helper', (name,), body), {'x': value})
    assert free_set(made.body) - set(made.params) == {name, name + '_1'}
    assert len(made.params) == 1 and made.params[0] not in (name, name + '_1')


# ---------------------------------------------------------------- a library method is the live one, read as Python reads it

@pytest.mark.parametrize('weights', [(2, 7), (7, 2)])
def test_library_methods_read_their_own_closures(tmp_path, weights):
    # Two classes from one factory capture weight 2 and 7 (the module's weight is 11): 10 * left + right.
    left, right = weights
    m = load(tmp_path, f'''
        import marble_quantum as marble
        weight = 11

        def make(weight):
            class Weights(marble.Library):
                def __init__(self, R):
                    self.R = R

                def value(self):
                    return weight
            return Weights
        Left, Right = make({left}), make({right})

        @marble.program
        def p():
            a = Left(range(2))
            b = Right(range(2))
            return [[(i == j) * (10 * a.value() + b.value()) for j in range(2)] for i in range(2)]
    ''')
    number = 10 * left + right
    assert entries(m.p.matrix()) == diagonal(number, number)


def test_a_library_method_reads_its_own_module_s_globals(tmp_path, monkeypatch):
    # The method `scale` of the class is rebound to `doubled` of another module, whose `factor` is 5 (the class's
    # module has factor 3): 5 * 2 = 10.
    monkeypatch.delitem(sys.modules, 'live_other', raising=False)
    load(tmp_path, 'factor = 5\n\ndef doubled(self):\n    return factor * 2\n', 'live_other')
    m = load(tmp_path, '''
        import marble_quantum as marble
        import live_other
        factor = 3

        class Weights(marble.Library):
            def __init__(self, R):
                self.R = R

            def scale(self):
                return factor
        Weights.scale = live_other.doubled

        @marble.program
        def p():
            w = Weights(range(2))
            return [[(i == j) * w.scale() for j in range(2)] for i in range(2)]
    ''')
    assert entries(m.p.matrix()) == diagonal(10, 10)


@pytest.mark.parametrize('how', ['def', 'lambda'])
def test_a_rebound_library_method_is_read_from_its_own_definition(tmp_path, how):
    # The class body's weight returns 2; the method Python calls returns 5.
    other = 'def other(self):\n    return 5\n' if how == 'def' else 'other = lambda self: 5\n'
    m = load(tmp_path, f'''
import marble_quantum as marble


class Weights(marble.Library):
    def __init__(self, R):
        self.R = R

    def weight(self):
        return 2
{other}
Weights.weight = other


@marble.program
def p():
    w = Weights(range(2))
    return [[(i == j) * w.weight() for j in range(2)] for i in range(2)]
''')
    assert entries(m.p.matrix()) == diagonal(5, 5)


def test_a_deleted_library_method_is_refused_where_it_is_called(tmp_path):
    m = load(tmp_path, '''
        import marble_quantum as marble

        class Weights(marble.Library):
            def __init__(self, R):
                self.R = R

            def weight(self):
                return 2
        del Weights.weight

        @marble.program
        def p():
            w = Weights(range(1))
            return [[w.weight() for j in range(1)] for i in range(1)]
    ''')
    err = refusal(m.p.matrix)
    assert 'no method `weight`' in err.message and err.span is not None and err.span.line == 15


# ---------------------------------------------------------------- a decimal's exact value, from the text that runs

def _decimal_modules(tmp_path, helper_literal: str, entry: str):
    """A helper module (no program in it) returning a literal, and a program that reads it."""
    load(tmp_path, 'import marble_quantum as marble\n\n\ndef helper():\n    return '
                   f'{helper_literal}\n', 'decimal_helper')
    return load(tmp_path, 'import marble_quantum as marble\nfrom decimal_helper import '
                          'helper\n\n\n@marble.program\ndef p():\n'
                          f'    return [[{entry} for j in range(1)] for i in range(1)]\n')


@pytest.mark.parametrize('before, after', [('0.100000000000000001', '0.100000000000000002'),
                                           ('0.999999999999999991', '0.999999999999999992')])
def test_a_decimal_of_a_program_s_own_module_keeps_the_text_that_was_loaded(tmp_path, before, after):
    # Both spellings are one float, so the edited module compiles to the code that runs: the decimal read is the one
    # loaded, exactly, before and after the edit.
    text = (f'import marble_quantum as marble\n\n\ndef helper():\n    return {before}\n\n\n@marble.program\ndef p():\n'
            f'    return [[helper() for j in range(1)] for i in range(1)]\n')
    m = load(tmp_path, text)
    assert float(before) == float(after)
    assert entries(m.p.matrix()) == [[Fraction(before)]]
    (tmp_path / (m.__name__ + '.py')).write_text(text.replace(before, after))
    assert entries(m.p.matrix()) == [[Fraction(before)]]


@pytest.mark.parametrize('literal', ['0.100000000000000001', '0.50000000000000001', '1e-400', '1e400'])
def test_a_decimal_beyond_a_float_in_a_module_read_after_it_was_loaded_is_refused(tmp_path, monkeypatch, literal):
    # The helper's module holds no program, so its source is read when the program is compiled, after the module was
    # loaded: a decimal with more digits than its float has its value in that text alone, which may have changed.
    monkeypatch.delitem(sys.modules, 'decimal_helper', raising=False)
    m = _decimal_modules(tmp_path, literal, 'helper()')
    err = refusal(m.p.matrix)
    assert err.span is not None and err.span.line == 5 and 'decimal_helper' in err.span.file
    assert f'Fraction("{literal}")' in err.message


@pytest.mark.parametrize('literal, value', [('0.1', Fraction(1, 10)), ('0.100', Fraction(1, 10)), ('2.5e-3', Fraction(1, 400)),
                                            ('1_000.5', Fraction(2001, 2))])
def test_a_decimal_its_float_holds_is_read_from_any_module(tmp_path, monkeypatch, literal, value):
    monkeypatch.delitem(sys.modules, 'decimal_helper', raising=False)
    m = _decimal_modules(tmp_path, literal, 'helper()')
    assert entries(m.p.matrix()) == [[value]]


def test_an_edit_to_one_float_s_other_spelling_is_refused_in_a_module_read_late(tmp_path, monkeypatch):
    # 1/10 as loaded; the file now says 0.10000000000000001, of the same length and the same float (so the same code):
    # refused rather than read as written.
    monkeypatch.delitem(sys.modules, 'decimal_helper', raising=False)
    m = _decimal_modules(tmp_path, '0.10000000000000000', 'helper()')
    assert entries(m.p.matrix()) == [[Fraction(1, 10)]]
    (tmp_path / 'decimal_helper.py').write_text('import marble_quantum as marble\n\n\ndef helper():\n    return '
                                                '0.10000000000000001\n')
    err = refusal(m.p.matrix)
    assert err.span is not None and err.span.line == 5


def test_a_decimal_beyond_a_float_in_a_program_decorated_late_is_refused(tmp_path):
    # marble.program applied after the module was loaded: its own source is read then.
    import marble_quantum as marble
    m = load(tmp_path, 'import marble_quantum as marble\n\n\ndef f():\n    return [[0.100000000000000001 for j in range(1)] for i in range(1)]\n')
    err = refusal(lambda: marble.program(m.f).matrix())
    assert err.span is not None and err.span.line == 5 and 'Fraction("0.100000000000000001")' in err.message


# ---------------------------------------------------------------- a default's operands, as Python evaluated them

@pytest.mark.parametrize('bound', ['7.0', '8.5'])
@pytest.mark.parametrize('callee', ['def scalar(x):\n    return {}\n', 'scalar = lambda x: {}\n'])
def test_a_float_default_whose_callee_was_rebound_is_refused(tmp_path, bound, callee):
    # Python bound x = 7.0 (or 8.5) from the first `scalar`; `scalar` is marble.sqrt now, whose sqrt(9) is 3.
    import marble_quantum as marble
    text = ('import marble_quantum as marble\n' + callee.format(bound) + '\n\ndef f(x: marble.Number = scalar(9)):\n'
            '    return [[x for j in range(1)] for i in range(1)]\nscalar = marble.sqrt\n')
    m = load(tmp_path, text)
    assert m.f() == [[float(bound)]]
    err = refusal(lambda: marble.program(m.f))
    assert 'float' in err.message and err.span is not None
    assert err.span.line == text.splitlines().index('def f(x: marble.Number = scalar(9)):') + 1


def test_a_float_default_whose_source_was_edited_is_refused(tmp_path):
    # Python bound 1/3 as a float; the file says 1/4 now.
    import marble_quantum as marble
    text = ('import marble_quantum as marble\n\n\ndef f(x: marble.Number = 1 / 3):\n'
            '    return [[x for j in range(1)] for i in range(1)]\n')
    m = load(tmp_path, text)
    (tmp_path / (m.__name__ + '.py')).write_text(text.replace('1 / 3', '1 / 4'))
    err = refusal(lambda: marble.program(m.f))
    assert 'float' in err.message and err.span is not None and err.span.line == 4


@pytest.mark.parametrize('default, value', [('0.1 + 0.2', Fraction(3, 10)), ('1 / 3', Fraction(1, 3)),
                                            ('Fraction(1, 3) * 0.5', Fraction(1, 6)), ('2 ** -1', Fraction(1, 2))])
def test_a_float_default_python_computed_from_its_source_is_its_exact_value(tmp_path, default, value):
    # Python's float of each (0.30000000000000004 for 0.1 + 0.2) is what its source computes, so the exact value read
    # from that source is the input's.
    p = program_of(tmp_path, 'return [[x for j in range(1)] for i in range(1)]', f'x: marble.Number = {default}')
    assert entries(p.matrix()) == [[value]]


@pytest.mark.parametrize('rebound', ['def require(condition):\n    pass\n',
                                     'def require(ok):\n    if ok:\n        raise ValueError("input excluded")\n'])
def test_a_require_rebound_after_decoration_is_not_read_as_a_minimum(tmp_path, rebound):
    # `require` was marble.require when p was decorated, and is another function when it is compiled: Python then runs
    # that function (a no-op at N = 1, or raising at N = 2), so neither MARBLE's minimum N >= 2 nor an accepted N = 2
    # holds. The statement is refused as Python a program does not read.
    m = load(tmp_path, 'import marble_quantum as marble\nfrom marble_quantum import require\n\n\n@marble.program\ndef '
                       'p(N: marble.Size):\n'
                       '    require(N >= 2)\n    return [[2 * (i == j) for j in range(N)] for i in range(N)]\n'
                       + rebound)
    for n in (1, 2):
        err = refusal(lambda: m.p.matrix(N=n))
        assert err.code != 'domain' and 'N >= 2' not in err.message and err.span.line == 7
        assert 'not part of the Python' in err.message


def test_a_require_still_marble_s_at_compile_is_a_minimum(tmp_path):
    p = program_of(tmp_path, 'marble.require(n >= 2)\nreturn [[2 * (i == j) for j in range(n)] for i in range(n)]')
    assert entries(p.matrix(n=2)) == diagonal(2, 2)
    assert refusal(lambda: p.matrix(n=1)).code == 'domain'


# ---------------------------------------------------------------- a default's text: the one that ran

def test_a_float_default_is_read_only_from_the_text_that_ran(tmp_path):
    # make() was compiled from `1/3`; the file now says 0.3333333333333333 (the same float). The default 1/3 makes
    # 1 / (3 x - 1) MARBLE's 1/0 = 0; the edited text would give -1e16. A text read after the code that holds the
    # default ran is not trusted for a float's exact value: refused, with the exact spelling to write.
    import linecache
    import os
    from marble_quantum.diagnostics import MarbleError
    text = ('import marble_quantum as marble\nfrom fractions import Fraction\n\ndef make():\n    @marble.program\n'
            '    def p(x: marble.Number = 1/3):\n        return 1 / (3 * x - 1)\n    return p\n')
    module = load(tmp_path, text, 'default_text_that_ran')
    path = tmp_path / 'default_text_that_ran.py'
    path.write_text(text.replace('1/3)', '0.3333333333333333)'))
    os.utime(path, (os.stat(path).st_atime + 10, os.stat(path).st_mtime + 10))
    linecache.checkcache(str(path))
    with pytest.raises(MarbleError, match='Fraction') as refused:
        module.make()
    assert refused.value.span is not None and refused.value.span.line == 6


@pytest.mark.parametrize('default, want', [('Fraction(1, 3)', Fraction(1, 3)), ('2', 2)])
def test_an_exact_default_in_a_factory_is_python_s_value(tmp_path, default, want):
    # an exact default is the value Python bound: no text is read for it, wherever the program is decorated
    module = load(tmp_path, 'import marble_quantum as marble\nfrom fractions import Fraction\n\ndef make():\n    '
                            '@marble.program\n'
                            f'    def p(x: marble.Number = {default}):\n        return x\n    return p\n')
    assert module.make().matrix()[0][0] == want


def test_a_float_default_at_the_top_of_its_module_is_its_exact_decimal(tmp_path):
    # decorated while its module runs: the text that ran is kept, and 0.1 is 1/10
    p = load(tmp_path, 'import marble_quantum as marble\n\n@marble.program\ndef p(x: marble.Number = 0.1):\n    return '
                       'x\n').p
    assert p.matrix()[0][0] == Fraction(1, 10)
