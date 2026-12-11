"""A helper's body is read as the program's body is: where Python's value depends on whether a number is whole (`abs`
of an int is an int, which a program compares, divides with `//` and uses in an index), a helper's parameter is a whole
number where the call's argument is, and a helper's local where what it was bound to is. One helper called with whole
numbers and with a number that is not whole is read each way; a helper whose body never asks is translated once.

Every program here is also left to Python: its matrix is Python's own value of the same lines. The last test writes
its helpers at random (hypothesis gives the seeds)."""
import random
import textwrap
from fractions import Fraction

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from python_programs import entries, load, translated

# entries of i, j (indices of range(N)) and N whose value needs `abs` of whole numbers to be whole
ENTRIES = [
    '(abs(i - j) == 1) * 1',
    '(abs(i - j) <= 1) * 1',
    '(abs(i - j) % 2 == 0) * 1',
    'abs(i - j) // 2',
    '(j == abs(i - 1)) * 1',
    '2 ** abs(i - j)',
    'abs(i - j)',
    'abs(i - j) * (i < j)',
    'abs(i - j) + abs(i + j - N)',
]

FORMS = {
    'helper': '''
        def f(i, j, N):
            return {entry}

        @marble.program
        def p(n: marble.Size):
            N = 2 ** n
            return [[f(i, j, N) for j in range(N)] for i in range(N)]
        ''',
    'two helpers': '''
        def g(i, j, N):
            return {entry}

        def f(a, b, N):
            return g(a, b, N)

        @marble.program
        def p(n: marble.Size):
            N = 2 ** n
            return [[f(i, j, N) for j in range(N)] for i in range(N)]
        ''',
    'by name': '''
        def f(i, j, N):
            return {entry}

        @marble.program
        def p(n: marble.Size):
            N = 2 ** n
            return [[f(N=N, j=j, i=i) for j in range(N)] for i in range(N)]
        ''',
    'in the body': '''
        @marble.program
        def p(n: marble.Size):
            N = 2 ** n
            def f(i, j):
                return {entry}
            return [[f(i, j) for j in range(N)] for i in range(N)]
        ''',
    'lambda': '''
        @marble.program
        def p(n: marble.Size):
            N = 2 ** n
            f = lambda i, j: {entry}
            return [[f(i, j) for j in range(N)] for i in range(N)]
        ''',
}
BODY = '''
    @marble.program
    def p(n: marble.Size):
        N = 2 ** n
        return [[{entry} for j in range(N)] for i in range(N)]
    '''


def program(tmp_path, template: str, entry: str):
    return load(tmp_path, 'import marble_quantum as marble\n' + textwrap.dedent(template).format(entry=entry)).p


def python_value(entry: str, n: int) -> list:
    size = 2 ** n
    return [[Fraction(eval(entry, {'i': i, 'j': j, 'N': size, 'abs': abs})) for j in range(size)] for i in range(size)]


@pytest.mark.parametrize('entry', ENTRIES)
def test_the_body_s_matrix_is_python_s_value(tmp_path, entry):
    body = program(tmp_path, BODY, entry)
    for n in (1, 2):
        assert entries(body.matrix(n=n)) == python_value(entry, n)


@pytest.mark.parametrize('form', list(FORMS))
@pytest.mark.parametrize('entry', ENTRIES)
def test_a_helper_given_whole_numbers_means_what_its_body_means(tmp_path, entry, form):
    made = program(tmp_path, FORMS[form], entry)
    for n in (1, 2):
        assert entries(made.matrix(n=n)) == python_value(entry, n)
    body, helper = program(tmp_path, BODY, entry).compile(n=2), made.compile(n=2)
    assert (helper.alpha, helper.t_count, helper.rotation_count, helper.qubits, helper.gate_count) == \
        (body.alpha, body.t_count, body.rotation_count, body.qubits, body.gate_count)


# ---------------------------------------------------------------- the same lines, left to Python

def both(tmp_path, helpers: str, body: str):
    """A program of n and c with these helpers and this body, and the same body as a plain function Python runs."""
    lines = textwrap.indent(textwrap.dedent(body).strip('\n'), '    ')
    module = load(tmp_path, 'import marble_quantum as marble\nfrom fractions import '
                            'Fraction\n\n' + textwrap.dedent(helpers)
                  + f'\n@marble.program\ndef p(n: marble.Size, c: marble.Number):\n{lines}\n'
                  + f'\ndef plain(n, c):\n{lines}\n')
    return module.p, module.plain


def agrees_with_python(tmp_path, helpers: str, body: str, c=Fraction(-1, 2)):
    made, plain = both(tmp_path, helpers, body)
    for n in (1, 2):
        assert entries(made.matrix(n=n, c=c)) == [[Fraction(e) for e in row] for row in plain(n, c)]
    return made


def helper_names(made) -> list:
    return sorted(d.name for d in translated(made).decls if getattr(d, 'params', None))


# a helper f(i, j, c) of two indices and a number that is not whole: its locals, and what it returns
LOCALS = {
    'a local of the parameters': '''
        d = i - j
        return (abs(d) <= 1) * 1 + 0 * c
        ''',
    'a local of a local': '''
        d = i - j
        e = 2 * d - 1
        return (abs(e) <= 1) * 1 + 0 * c
        ''',
    'a local bound again from itself': '''
        d = i - j
        d = d + 1
        d = 2 * d
        return (abs(d) <= 2) * 1 + 0 * c
        ''',
    'a parameter bound again from itself': '''
        i = i + 1
        return (abs(i - j) <= 1) * 1 + 0 * c
        ''',
    'what it was bound to is bound again, to a number that is not whole': '''
        a = i
        d = a - j
        a = c
        return (abs(d) <= 1) * 1 + abs(a)
        ''',
    'what it was bound to is bound again, to a whole number': '''
        a = c
        d = a * (i - j)
        a = 1
        return abs(d) + (abs(a - i) <= 1) * 1
        ''',
    'a local that is not whole': '''
        d = c * (i - j)
        return abs(d) + (abs(i - j) == 1) * 1
        ''',
    'a local of each path': '''
        d = i - j
        if i < j:
            e = d + 1
            return (abs(e) <= 1) * 1 + 0 * c
        e = d - 1
        return (abs(e) <= 1) * 2 + 0 * c
        ''',
    'a whole number written in the helper': '''
        k = 2
        return (abs(i - j - k) <= 1) * 1 + 0 * c
        ''',
}


@pytest.mark.parametrize('name', list(LOCALS))
def test_a_helper_s_local_is_whole_where_what_it_was_bound_to_is(tmp_path, name):
    helper = 'def f(i, j, c):\n' + textwrap.indent(textwrap.dedent(LOCALS[name]).strip('\n'), '    ') + '\n'
    agrees_with_python(tmp_path, helper, '''
        N = 2 ** n
        return [[f(i, j, c) for j in range(N)] for i in range(N)]
        ''')


def test_one_helper_is_read_for_whole_numbers_and_for_numbers_that_are_not(tmp_path):
    made = agrees_with_python(tmp_path, '''
        def size(x):
            return abs(x)
        ''', '''
        N = 2 ** n
        return [[(size(i - j) == 1) * 1 + size(c * (i - j)) + size(Fraction(i - j, 3)) + (size(j - i) <= 2) * 1
                 for j in range(N)] for i in range(N)]
        ''')
    assert len(helper_names(made)) == 2   # one for a whole number, one for another number, however many calls


def test_a_helper_that_never_asks_is_translated_once(tmp_path):
    made = agrees_with_python(tmp_path, '''
        def hop(i, j, N):
            return (j == (i + 1) % N) * 1

        def scaled(x):
            d = 2 * x
            return d
        ''', '''
        N = 2 ** n
        return [[hop(i, j, N) + hop(j, i, N) + scaled(i) + scaled(c) + scaled(Fraction(1, 3)) for j in range(N)]
                for i in range(N)]
        ''')
    assert helper_names(made) == ['hop', 'scaled']


# the kinds of two arguments, each a whole number (an index) or not (c times one)
KINDS = {'whole, whole': ('i', 'j'), 'whole, other': ('i', 'c * j'), 'other, whole': ('c * i', 'j'),
         'other, other': ('c * i', 'c * j')}
TWO = {
    'each asked': 'abs(a) + abs(b)',
    'asked together': 'abs(a - b)',
    'one asked': 'abs(a) + b',
    'a local of both': None,
}


@pytest.mark.parametrize('order', [list(KINDS), list(KINDS)[::-1], list(KINDS)[1:] + list(KINDS)[:1]],
                         ids=['in order', 'reversed', 'rotated'])
@pytest.mark.parametrize('name', list(TWO))
def test_a_helper_of_two_arguments_is_read_for_each_pair_of_kinds_it_is_called_with(tmp_path, name, order):
    if TWO[name] is None:
        helper = 'def f(a, b):\n    d = a - b\n    e = d + a\n    return abs(e) + abs(d)\n'
    else:
        helper = f'def f(a, b):\n    return {TWO[name]}\n'
    calls = ' + '.join(f'f({KINDS[kind][0]}, {KINDS[kind][1]})' for kind in order)
    calls += ' + (f(i, j) <= 2) * 1'   # compared: only the reading for two whole numbers can be
    made = agrees_with_python(tmp_path, helper, f'''
        N = 2 ** n
        return [[{calls} for j in range(N)] for i in range(N)]
        ''')
    assert len(helper_names(made)) <= 4


def test_a_default_answers_as_an_argument_does(tmp_path):
    agrees_with_python(tmp_path, '''
        def near(i, j=1, width=1):
            return (abs(i - j) <= width) * 1

        def far(x, scale=Fraction(1, 2)):
            return abs(x * scale)
        ''', '''
        N = 2 ** n
        k = 2

        def off(i, j=k):
            return abs(i - j)
        k = c
        return [[near(i) + near(i, j) + near(i, width=2) + far(i) + far(c) + far(j, 2) + off(i) + off(i, j)
                 for j in range(N)] for i in range(N)]
        ''')


def test_a_name_bound_again_changes_what_a_helper_asks(tmp_path):
    # x is a whole number, then one that is not, then whole again: f asks about its arguments only while x is whole
    agrees_with_python(tmp_path, '', '''
        N = 2 ** n
        x = 1

        def f(a, b):
            return abs(a * x + b)
        first = f(1, 2) + f(c, 2) + 7 * f(1, c) + (f(1, 2) <= 3) * 1
        x = c
        second = f(1, 2) + f(3 * c, 2)
        x = 2
        third = f(1, 2) + f(1, 5 * c) + 11 * f(c, c + 1) + (f(1, 2) == 4) * 13
        return [[first + 3 * second + 5 * third + abs(i - j) for j in range(N)] for i in range(N)]
        ''')


def test_a_helper_asks_through_the_helpers_that_call_it(tmp_path):
    made = agrees_with_python(tmp_path, '''
        def size(x):
            return abs(x)

        def gap(i, j):
            d = i - j
            return size(d)

        def near(i, j, width):
            return (gap(i, j) <= width) * 1
        ''', '''
        N = 2 ** n
        return [[near(i, j, 1) + gap(c * i, j) + gap(i, j) for j in range(N)] for i in range(N)]
        ''')
    assert helper_names(made) == ['gap', 'gap_1', 'near', 'size', 'size_1']


def test_a_helper_called_through_six_hundred_helpers_asks_without_recursion(tmp_path):
    depth = 600
    above = ''.join(f'def f{k}(a):\n    return f{k + 1}(a) + 1\n\n' for k in range(depth - 1, 0, -1))
    made = load(tmp_path, f'import marble_quantum as marble\n\ndef f{depth}(a):\n    return abs(a)\n\n' + above + '''
@marble.program
def p(n: marble.Size):
    return [[(f1(i - j) <= 600) * 1 for j in range(2 ** n)] for i in range(2 ** n)]
''').p
    assert entries(made.matrix(n=2)) == [[Fraction(abs(i - j) + depth - 1 <= 600) for j in range(4)] for i in range(4)]


# ---------------------------------------------------------------- helpers written at random

SETTINGS = settings(max_examples=300, deadline=None, suppress_health_check=list(HealthCheck), database=None)
WHOLE = ['i', 'j', 'i - j', '2', 'j + 1', 'N - i']
OTHER = ['c', 'c * i', 'j * c + 1', 'Fraction(1, 3)', 'c - j']


def random_expression(rng, names: dict, depth: int, plain: bool):
    """(an expression of these names, whether it holds an `abs` or a call). `names` says the same of each name.
    `abs` is taken only of a plain expression, one that holds neither: of an `abs` or a helper's value, `abs` is read
    as a modulus (in the program's body too), and a program does not compare that."""
    if plain:
        names = {name: held for name, held in names.items() if not held}
    if depth == 0 or rng.random() < 0.3:
        pick = rng.choice(list(names) + ['1', '2', '3'])
        return pick, names.get(pick, False)
    form = rng.choice(['+', '-', '*', 'abs', 'abs', 'negated'])
    if form == 'abs' and not plain:
        return f'abs({random_expression(rng, names, depth - 1, True)[0]})', True
    if form == 'negated':
        text, held = random_expression(rng, names, depth - 1, plain)
        return f'(-{text})', held
    left, right = random_expression(rng, names, depth - 1, plain), random_expression(rng, names, depth - 1, plain)
    return f'({left[0]} {"+" if form == "abs" else form} {right[0]})', left[1] or right[1]


def random_helper(rng, name: str, called: str | None = None) -> str:
    """`def name(a, b)`: up to four lines that bind a local or bind a parameter again (from itself too), then a
    `return`. With `called`, a line can call that helper on two plain expressions."""
    names, lines = {'a': False, 'b': False}, []
    for _ in range(rng.randint(0, 4)):
        target = rng.choice(['x', 'y', 'z', 'a', 'b'])
        if called and rng.random() < 0.3:
            given = ', '.join(random_expression(rng, names, 1, True)[0] for _ in range(2))
            text, held = f'{called}({given})', True
        else:
            text, held = random_expression(rng, names, 2, False)
        lines.append(f'    {target} = {text}')
        names[target] = held
    lines.append(f'    return {random_expression(rng, names, 3, False)[0]}')
    return f'def {name}(a, b):\n' + '\n'.join(lines) + '\n'


@SETTINGS
@given(st.integers(0, 2 ** 32))
def test_a_helper_written_at_random_has_python_s_value_for_whole_numbers_and_for_others(tmp_path, seed):
    rng = random.Random(seed)
    helpers = random_helper(rng, 'f')
    names = ['f']
    if rng.random() < 0.4:
        helpers += '\n' + random_helper(rng, 'g', called='f')
        names.append('g')
    python = {}
    exec('from fractions import Fraction\n' + helpers, python)
    terms = []
    for _ in range(rng.randint(2, 5)):
        whole = rng.random() < 0.6
        first = rng.choice(WHOLE if whole or rng.random() < 0.5 else OTHER)
        made = f'{rng.choice(names)}({first}, {rng.choice(WHOLE if whole else OTHER)})'
        # a call whose value is an int in Python is compared: a reading that takes a whole number for another refuses
        value = eval(made, dict(python, i=1, j=2, N=4, c=Fraction(-1, 2)))
        compared = whole and type(value) is int and rng.random() < 0.7
        terms.append(f'({made} <= {rng.randint(0, 6)}) * {rng.randint(1, 5)}' if compared else made)
    agrees_with_python(tmp_path, helpers, f'''
        N = 2 ** n
        return [[{" + ".join(terms)} for j in range(N)] for i in range(N)]
        ''')
