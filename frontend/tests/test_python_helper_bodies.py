"""A helper as a first-time user writes it (marble.python.translate_helpers): default arguments and arguments given by
name, read as Python reads them (a default is its value when the helper was defined); `if ...: return ...` chains, read
as Python's choice between the branch's value and the value of what follows; and what a helper cannot hold (a loop, a
branch that binds a name), refused with exactly what to write. Each helper that is read is checked against Python
running the same function."""
import textwrap

import pytest

import marble_quantum as marble
from marble_quantum.python.advice import NOT_READ
from python_programs import entries, load, program_of, refusal

PROGRAM = '''
import marble_quantum as marble


{helper}


@marble.program
def p(N: marble.Size):
    return [[{call} for j in range(N)] for i in range(N)]
'''


def agrees_with_python(tmp_path, helper: str, call: str, name: str = 'f', size: int = 4):
    """The program's matrix is what Python computes by calling the helper at each (i, j)."""
    module = load(tmp_path, PROGRAM.format(helper=textwrap.dedent(helper).strip('\n'), call=call))
    f = getattr(module, name)
    expected = [[eval(call, {name: f, 'i': i, 'j': j, 'N': size}) * 1 for j in range(size)] for i in range(size)]
    assert entries(module.p.matrix(N=size)) == expected


# ---------------------------------------------------------------- arguments: defaults, and by name

@pytest.mark.parametrize('helper, call', [
    ('def f(i, k=1):\n    return i + k', 'f(i)'),
    ('def f(i, k=1):\n    return i + k', 'f(i, 5)'),
    ('def f(i, k=1):\n    return i + k', 'f(i, k=j)'),
    ('def f(i, k=1):\n    return 10 * i + k', 'f(k=j, i=i)'),
    ('def f(i, j=0, k=2):\n    return 100 * i + 10 * j + k', 'f(i, k=j)'),
    ('def f(i=3, j=4):\n    return 10 * i + j', 'f()'),
    ('step = 2\ndef f(i, k=step + 1):\n    return i * k\nstep = 50', 'f(i)'),   # the default's value at the `def`
    ('f = lambda i, k=2: i * k', 'f(j)'),
    ('f = lambda i, k=2: i * k', 'f(j, k=i)'),
])
def test_a_helpers_default_and_named_arguments_are_read_as_python_reads_them(tmp_path, helper, call):
    agrees_with_python(tmp_path, helper, call)


def test_a_default_of_a_helper_defined_in_the_program_is_its_value_at_the_def(tmp_path):
    p = program_of(tmp_path, '''
        step = 2
        def f(i, k=step + 1):
            return i * k
        step = 50
        g = lambda i, k=step: i + k
        return [[f(i) + g(j) for j in range(2)] for i in range(2)]
    ''')
    assert entries(p.matrix(n=1)) == [[50, 51], [53, 54]]


@pytest.mark.parametrize('call, message', [
    ('f(i, j, 3)', '`f` takes 2 arguments (`i`, `k`), but 3 are given'),
    ('f(k=2)', '`f` is called without its argument `i`'),
    ('f(i, m=2)', '`f` has no argument `m`: its arguments are `i`, `k`'),
    ('f(i, i=2)', '`f` is given its argument `i` twice'),
])
def test_a_call_python_would_refuse_is_refused_at_the_call(tmp_path, call, message):
    module = load(tmp_path, PROGRAM.format(helper='def f(i, k=1):\n    return i + k', call=call))
    err = refusal(lambda: module.p.matrix(N=2))
    assert err.message == message and err.span.line == 11


@pytest.mark.parametrize('helper, write', [
    ('def f(i, *rest):\n    return i', 'write each argument by its name, as `def f(i, a, b):`'),
    ('def f(i, *, k=1):\n    return i + k', 'write each argument by its name, as `def f(i, k=1):`'),
    ('def f(i, **options):\n    return i', 'write each argument by its name, as `def f(i, a, b):`'),
])
def test_a_helper_python_calls_another_way_is_refused_with_its_plain_def(tmp_path, helper, write):
    module = load(tmp_path, PROGRAM.format(helper=helper, call='f(i)'))
    assert refusal(lambda: module.p.matrix(N=2)).message == \
        f'the arguments of `f` (a helper names each of its arguments) {NOT_READ}: {write}'


def test_a_default_that_is_no_number_is_refused_where_it_is_needed(tmp_path):
    module = load(tmp_path, PROGRAM.format(helper='def f(i, k="one"):\n    return i', call='f(i)'))
    assert refusal(lambda: module.p.matrix(N=2)).message == \
        "the default `k='one'` of `f` is no number a program reads: give `k` at each call, as `f(i, k)`"
    given = load(tmp_path, PROGRAM.format(helper='def f(i, k="one"):\n    return i + k', call='f(i, 2)'))
    assert entries(given.p.matrix(N=2)) == [[2, 2], [3, 3]]


# ---------------------------------------------------------------- `if ...: return ...`

@pytest.mark.parametrize('helper, call', [
    ('''
     def f(i, j):
         if i == j:
             return -2
         return 1
     ''', 'f(i, j)'),
    ('''
     def f(i, j, N):
         """The periodic second difference."""
         if i == j:
             return -2
         if i == (j + 1) % N or j == (i + 1) % N:
             return 1
         return 0
     ''', 'f(i, j, N)'),
    ('''
     def f(i, j):
         if i < j:
             return i + 1
         elif i == j:
             return 7
         else:
             return j - i
     ''', 'f(i, j)'),
    ('''
     def f(i, j):
         d = i - j
         if d > 0:
             if d > 1:
                 return 5
             else:
                 return d + 10
         far = d * d
         if far > 3:
             return far
         return 0
     ''', 'f(i, j)'),
    ('''
     def f(i, j):
         if i < j:
             near = j - i
             return near * near
         near = 100
         return near + i
     ''', 'f(i, j)'),   # a name bound in one branch is that branch's
    ('''
     def f(i, j):
         if i == 0:
             return i == j
         return i < j
     ''', '(2 if f(i, j) else 3)'),   # a helper whose value is a condition stays one
    ('''
     def f(i, j):
         if i == 0:
             return i == j
         return i < j
     ''', 'f(i, j) * 5'),
    ('''
     def f(i, j):
         if i == 0:
             return i == j
         return i + j
     ''', 'f(i, j) * 1'),   # a condition beside a number is 1 or 0, as in Python
])
def test_a_helper_that_returns_under_an_if_is_pythons_choice(tmp_path, helper, call):
    agrees_with_python(tmp_path, helper, call)


def test_a_helper_that_chooses_between_matrices_is_read(tmp_path):
    p = program_of(tmp_path, '''
        A = marble.Matrix([[1, 2], [3, 4]])
        B = marble.Matrix([[5, 6], [7, 8]])
        def block(k):
            if k == 0:
                return A
            return B
        return marble.block_diag(block(k) for k in range(2))
    ''')
    assert entries(p.matrix(n=1)) == [[1, 2, 0, 0], [3, 4, 0, 0], [0, 0, 5, 6], [0, 0, 7, 8]]
    chosen = program_of(tmp_path, '''
        A = marble.Matrix([[1, 2], [3, 4]])
        B = marble.Matrix([[5, 6], [7, 8]])
        return A if n > 1 else B
    ''')
    assert entries(chosen.matrix(n=1)) == [[5, 6], [7, 8]] and entries(chosen.matrix(n=2)) == [[1, 2], [3, 4]]
    rows = program_of(tmp_path, 'return [[1, 2]] if n > 1 else [[3, 4]]')
    assert refusal(lambda: rows.matrix(n=1)).message == \
        '`[[1, 2]] if n > 1 else [[3, 4]]` chooses between lists of rows: wrap each in `marble.Matrix(...)`'


# ---------------------------------------------------------------- what a helper cannot hold, with what to write

IN_A_HELPER = '(a helper binds names and returns, or returns under an `if`) ' + NOT_READ


@pytest.mark.parametrize('helper, message, advised', [
    ('''
     def f(i, j):
         total = 0
         for k in range(4):
             total += k * j + i
         return total
     ''', '`for k in range(4):` in a helper ' + IN_A_HELPER +
          ': write `total = total + sum((k * j + i) for k in range(4))`',
     '''
     def f(i, j):
         total = 0
         total = total + sum((k * j + i) for k in range(4))
         return total
     '''),
    ('''
     def f(i, j):
         x = 1
         if i < j:
             x = 2
         return x + i
     ''', '`if i < j:` in a helper ' + IN_A_HELPER + ': write `x = 2 if i < j else x` (of matrices `A` and `B`, '
          '`x = (i < j) * A + (not (i < j)) * B`)',
     '''
     def f(i, j):
         x = 1
         x = 2 if i < j else x
         return x + i
     '''),
    ('''
     def f(i, j):
         x = i
         x += j
         return x
     ''', '`x += j` in a helper ' + IN_A_HELPER + ': write `x = x + j`',
     '''
     def f(i, j):
         x = i
         x = x + j
         return x
     '''),
    ('''
     def f(i, j):
         if i < j:
             return 1
     ''', 'a helper returns its value on every path: after this `if`, end its body with `return ...`', None),
    ('''
     def f(i, j):
         if i < j:
             return 1
         else:
             return 2
         return 3
     ''', 'this statement follows the helper\'s `return` on every path and never runs', None),
])
def test_what_a_helper_cannot_hold_is_refused_with_exactly_what_to_write(tmp_path, helper, message, advised):
    module = load(tmp_path, PROGRAM.format(helper=textwrap.dedent(helper).strip('\n'), call='f(i, j)'))
    assert refusal(lambda: module.p.matrix(N=3)).message == message
    if advised is not None:
        agrees_with_python(tmp_path, advised, 'f(i, j)')
