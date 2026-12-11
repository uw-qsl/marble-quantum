"""The exact values a program gives back (its matrix's entries, alpha and alpha's lower bound) are exact values like any
other: they take part in arithmetic, are given back as inputs, convert to the nearest float, and stay readable for as
long as something holds them, an exit callback included. A matrix is the denotation's own values, never re-read from
text, and one decision that runs past its budget refuses that decision alone."""
import subprocess
import sys
from fractions import Fraction

import pytest

import marble_quantum as marble
from python_programs import entries, load, program_of

PROGRAMS = '''
    import marble_quantum as marble


    @marble.program
    def identity():
        return [[(i == j) * 1 for j in range(2)] for i in range(2)]


    @marble.program
    def entry(x: marble.Number):
        return [[x for j in range(1)] for i in range(1)]


    @marble.program
    def root():
        return [[marble.sqrt(2) for j in range(1)] for i in range(1)]
'''


@pytest.fixture(scope='module')
def programs(tmp_path_factory):
    return load(tmp_path_factory.mktemp('exact_values'), PROGRAMS)


# ---------------------------------------------------------------- values given back

@pytest.mark.parametrize('source', ['entry', 'alpha', 'bound'])
@pytest.mark.parametrize('use, expected, magnitude', [
    (lambda x: x, 1, 1), (lambda x: x + 2, 3, 3), (lambda x: 2 + x, 3, 3),
    (lambda x: x * Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)), (marble.exp, marble.exp(1), marble.exp(1)),
    (lambda x: -x, -1, 1),
])
def test_a_value_the_program_gives_is_an_exact_input(programs, source, use, expected, magnitude):
    # The identity's entry (0, 0), its alpha and its lower bound are all 1; a 1 x 1 matrix's alpha is its magnitude.
    if source == 'entry':
        value = programs.identity.matrix()[0][0]
    else:
        result = programs.identity.compile()
        value = result.alpha if source == 'alpha' else result.alpha_lower_bound
    assert programs.entry.matrix(x=use(value)) == [[expected]]
    assert programs.entry.compile(x=use(value)).alpha == magnitude


def test_an_irrational_entry_is_an_input_and_takes_part_in_arithmetic(programs):
    s = programs.root.matrix()[0][0]
    assert s * s == 2 and s + marble.sqrt(2) == 2 * marble.sqrt(2) and s > Fraction(141, 100)
    assert programs.entry.matrix(x=s) == [[marble.sqrt(2)]]
    assert programs.entry.matrix(x=s / 2)[0][0] == marble.sqrt(2) / 2
    assert programs.entry.compile(x=s).alpha == marble.sqrt(2)


def test_entries_of_two_matrices_combine(programs):
    a, b = programs.root.matrix()[0][0], programs.root.matrix()[0][0]
    assert a * b == 2 and a - b == 0


def test_a_value_given_as_a_function_of_a_size_may_use_a_returned_value(tmp_path, programs):
    s = programs.root.matrix()[0][0]
    p = program_of(tmp_path, 'return [c for i in range(n)]', 'n: marble.Size, c: marble.Number')
    assert p.matrix(n=2, c=lambda n: s * n) == [[2 * marble.sqrt(2)], [2 * marble.sqrt(2)]]


def test_a_rational_entry_is_given_back_exactly(tmp_path):
    p = program_of(tmp_path, 'return [[x] for i in range(1)]', 'x: marble.Number = 1/3')
    value = p.matrix()[0][0]
    assert value == Fraction(1, 3)
    assert entries(p.matrix(x=value + Fraction(1, 3))) == [[Fraction(2, 3)]]


# ---------------------------------------------------------------- the nearest float

@pytest.mark.parametrize('sign', [1, -1])
def test_the_nearest_float_of_a_rational_is_correctly_rounded(sign):
    # 1 + 2^-53 is halfway between 1 and the next float: ties go to the even one, 1. Past it by 2^-110, the next.
    halfway = sign * (1 + Fraction(1, 2 ** 53))
    assert float(marble.sqrt(1) * halfway) == sign * 1.0
    above = sign * (1 + Fraction(1, 2 ** 53) + Fraction(1, 2 ** 110))
    assert float(marble.sqrt(1) * above) == float(above) == sign * (1 + 2.0 ** -52)
    assert float(marble.sqrt(1) * Fraction(sign, 3)) == sign / 3
    assert float(marble.sqrt(1) * halfway + marble.i - marble.i) == sign * 1.0


def test_the_nearest_float_of_an_entry_and_of_a_non_real_value(programs):
    assert float(programs.root.matrix()[0][0]) == 2 ** 0.5
    with pytest.raises(TypeError):
        float(1 + marble.i)


# ---------------------------------------------------------------- the matrix is the denotation's own values

@pytest.mark.parametrize('depth', [399, 400, 405])
def test_a_deep_entry_is_the_denotation_s_value_not_re_read_from_text(tmp_path, depth):
    m = load(tmp_path, 'import marble_quantum as marble\n\n\n@marble.program\ndef p():\n    x = marble.pi\n' + '    x = marble.exp(x)\n' * depth
             + '    return [[x for j in range(1)] for i in range(1)]\n')
    value = m.p.matrix()[0][0]
    assert value.value.text() == 'exp(' * depth + 'pi' + ')' * depth


# ---------------------------------------------------------------- one decision's budget is its own

@pytest.mark.parametrize('cap', [32, 64, 128])
def test_a_decision_past_its_budget_refuses_alone(monkeypatch, cap):
    from marble_quantum._native import math
    from marble_quantum.python import exact_expressions
    assert marble.sqrt(4) == 2
    budget = math.Budget()
    math._set_budget_option(budget, 'compilation_steps', str(cap))
    monkeypatch.setattr(exact_expressions, 'new_arena', lambda: math.ExactExpressions(budget))
    with pytest.raises(math.EvaluationError):
        assert sum((marble.sqrt(k) for k in range(2, 4 * cap)), start=marble.sqrt(1)) != 0
    assert marble.sqrt(4) == 2


# ---------------------------------------------------------------- held values outlive nothing they need

def _run(directory, code: str) -> subprocess.CompletedProcess:
    """A script run as a file (a program is read from its file), in its own interpreter."""
    path = directory / 'exit_script.py'
    path.write_text(code)
    return subprocess.run(['perl', '-e', 'alarm 60; exec @ARGV', '--', sys.executable, str(path)],
                          capture_output=True, text=True, timeout=70)


@pytest.mark.parametrize('kind', ['matrix', 'alpha', 'bound', 'built', 'native'])
def test_a_value_is_readable_in_an_exit_callback_registered_before_marble(tmp_path, kind):
    # An exit callback registered first runs last: the value it reads is still whole, and no native object outlives
    # the extension.
    child = _run(tmp_path, f'''import atexit
def use():
    print('use', value == 1)
atexit.register(use)
import marble_quantum as marble

@marble.program
def identity():
    return [[(i == j) * 1 for j in range(2)] for i in range(2)]
kind = {kind!r}
if kind == 'matrix':
    value = identity.matrix()[0][0]
elif kind == 'built':
    value = marble.sqrt(4) - 1
elif kind == 'native':
    value = (marble.sqrt(4) - 1).value.rational()
else:
    result = identity.compile()
    value = result.alpha if kind == 'alpha' else result.alpha_lower_bound
''')
    assert child.returncode == 0, child.stderr
    assert child.stdout.strip() == 'use True' and not child.stderr, (child.stdout, child.stderr)


def test_a_subclass_of_exact_is_readable_at_exit(tmp_path):
    child = _run(tmp_path, '''import marble_quantum as marble
from marble_quantum.python.exact import Exact
class Extended(Exact):
    pass
x = marble.sqrt(4)
value = Extended(x.node, x.value)
print(value == 2)
''')
    assert child.returncode == 0 and child.stdout.strip() == 'True' and not child.stderr, child.stderr


# ---------------------------------------------------------------- values of two arenas, and held values as inputs

def _two_programs(tmp_path, depth):
    return load(tmp_path, 'import marble_quantum as marble\n\n\n@marble.program\ndef deep():\n    x = marble.pi\n'
                + '    x = marble.exp(x)\n' * depth + '    return x\n\n\n@marble.program\ndef zero():\n    return 0\n\n\n'
                '@marble.program\ndef echo(c: marble.Number):\n    return c\n')


@pytest.mark.parametrize('depth', [50, 401, 405])
def test_values_of_two_arenas_are_compared_whatever_their_depth(tmp_path, depth):
    # Each matrix() has its arena: the deep tower is moved node by node, never through its text (whose reader nests
    # 400 deep at most), in either order of the operands.
    m = _two_programs(tmp_path, depth)
    deep, again, zero = m.deep.matrix()[0][0], m.deep.matrix()[0][0], m.zero.matrix()[0][0]
    assert deep.value is not again.value and deep == again
    assert deep == deep + zero and deep == zero + deep
    assert m.echo.matrix(c=deep)[0][0] == deep


@pytest.mark.parametrize('body, number, modulus', [
    ('s = marble.sqrt(2)\n    return marble.exp(s) + marble.log(s)',
     'marble.exp(marble.sqrt(2)) + marble.log(marble.sqrt(2))', 'marble.exp(marble.sqrt(2)) + marble.log(marble.sqrt(2))'),
    ('x = marble.sqrt(2)\n    return x + x * 1j', 'marble.sqrt(2) * (1 + marble.i)', '2'),
    ('return marble.root_of_unity(2, 7)', 'marble.root_of_unity(2, 7)', '1'),
])
def test_a_returned_value_that_shares_a_part_is_an_input_of_another_program(tmp_path, body, number, modulus):
    # A held value's expression shares its sqrt(2): spelled node by node, the shared part once. Alpha of the 1 x 1
    # matrix is the value's modulus (exp(sqrt 2) + log(sqrt 2) is positive).
    m = load(tmp_path, f'import marble_quantum as marble\n\n\n@marble.program\ndef value():\n    {body}\n\n\n'
                       '@marble.program\ndef echo(c: marble.Number):\n    return c\n')
    held, built = m.value.matrix()[0][0], eval(number)
    assert held == built
    assert m.echo.matrix(c=held) == [[built]]
    assert m.echo.compile(c=held).alpha == eval(modulus)


@pytest.mark.parametrize('cap', [32, 64])
def test_a_failed_decision_leaves_the_other_entries_of_its_matrix_readable(tmp_path, monkeypatch, cap):
    # A decision on an entry plus a long built value, its arena given a small allowance, fails in that arena of its
    # own, and neither that entry nor its sibling is spoiled.
    from marble_quantum._native import math
    from marble_quantum.python import exact_expressions
    m = load(tmp_path, 'import marble_quantum as marble\n\n\n@marble.program\ndef p():\n'
                       '    return [[4 + 5 * j for j in range(2)] for i in range(1)]\n')
    first, second = m.p.matrix()[0]
    budget = math.Budget()
    math._set_budget_option(budget, 'compilation_steps', str(cap))
    long = marble.sqrt(2)
    for k in range(100):
        long = marble.sqrt(long + k + 1)
    with monkeypatch.context() as patch:
        patch.setattr(exact_expressions, 'new_arena', lambda *args: math.ExactExpressions(budget))
        with pytest.raises(math.EvaluationError, match='compilation_steps'):
            bool(first + long)
    assert float(first) == 4.0 and float(second) == 9.0 and second == 9


def test_an_arena_adopts_a_value_of_another_node_by_node():
    # x doubled 40 times shares each step: its tree has 2^40 leaves, its graph 41 nodes.
    from marble_quantum._native import math
    source, target = math.ExactExpressions(), math.ExactExpressions()
    x = source.number(1).sqrt()
    for _ in range(40):
        x = x + x
    before = target.work_spent
    copy = target.adopt(x)
    assert copy.arena is target and target.work_spent - before < 1000
    assert copy.equals(target.number(2 ** 40)) == math.Tri.true_
    op, operands, number, _ = target.number(3).node()
    assert (op, operands, number) == ('number', [], Fraction(3))
    assert target.adopt(copy) is not None and target.root(Fraction(1, 5)).node()[2] == Fraction(1, 5)
