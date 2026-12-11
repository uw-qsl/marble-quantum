"""A value the decorator makes is a graph, and every walker keeps it one: a helper's lines that reuse the lines before
(each line a node read twice), a condition helper called as a condition, a value given to compile or matrix that shares
its nodes, and the text of an exact value (a tree, counted on the graph). Every Python value enters MARBLE in one place,
measured on its graph and refused past its budget before any other work; a helper's version stays valid until a binding
it read changes, so checking it costs nothing per call. Work is counted (calls), never timed; each ladder doubles and
is judged by its upper half; a rung is cut at a cap far above linear, so that a runaway fails instead of running."""
import tracemalloc
import warnings
from fractions import Fraction
from math import log2

import pytest

import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError
from marble_quantum.python.inputs import read_values
from helpers import steps
from python_programs import entries, load

LADDER = (4, 8, 16, 32)
_TEXT = {'compile': {'text_size': 0}, 'matrix': {'text_size': 0}}   # a text is a tree: none is written past it
_CALLS_A_LINE = 60_000   # a rung's cap, per unit of its size: linear work stays far below, 2^size passes it at 16


def upper_slope(counts):
    """The growth exponent over the upper half of a ladder that doubles at each rung."""
    return log2(counts[-1] / counts[-3]) / 2


def quietly(run):
    """run(), its warnings silenced and a refusal accepted (bounded work refuses within its budget)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            run()
        except MarbleError:
            pass


def bounded(run):
    """run()'s value, the run cut at a cap far above what its linear work needs."""
    out = []
    steps(lambda: out.append(run()), cap=3_000_000)
    return out[0]


def denoted(program, index, **values):
    """Read the exact entry from the checked graph, which can be smaller than the text for obligations."""
    given = read_values(program, values)
    _, _, checked = program._checked(given, given.budget())
    point = next(iter(given.positions()))
    signature = program._signature
    sizes = {signature.input(name).marble: value for name, value in point.items()}
    entry = marble.evaluate(checked, sizes, given.const_nodes(point, signature)).matrix[index][index]
    return marble.Exact(None, entry)


def ladder(make, run, sizes=LADDER):
    """The calls of run(make(size)) at each rung, each cut at its cap; one run first, so that imports are not counted."""
    quietly(lambda: run(make(sizes[0])))
    counts = []
    for size in sizes:
        made = make(size)
        counts.append(steps(lambda: quietly(lambda: run(made)), cap=_CALLS_A_LINE * size))
    return counts


# ---------------------------------------------------------------- helpers whose lines share the lines before

def _helper(tmp_path, lines, result, signature='n: marble.Size', use='h(1)'):
    return load(tmp_path, 'import marble_quantum as marble\n\ndef h(a):\n' + ''.join(f'    {line}\n' for line in lines)
                + f'    return {result}\n\n@marble.program\ndef p({signature}):\n'
                f'    return [[(i == j) * {use} for j in range(2)] for i in range(2)]\n').p


def doubling(tmp_path, depth):
    return _helper(tmp_path, ['v0 = a'] + [f'v{k + 1} = v{k} + v{k}' for k in range(depth)], f'v{depth}')


def fibonacci(tmp_path, depth):
    return _helper(tmp_path, ['v0 = a', 'v1 = a'] + [f'v{k} = v{k - 1} + v{k - 2}' for k in range(2, depth + 1)],
                   f'v{depth}')


@pytest.mark.parametrize('shape', [doubling, fibonacci])
@pytest.mark.parametrize('ask', ['compile', 'matrix'])
def test_a_helper_whose_lines_reuse_the_lines_before_costs_linear_work(tmp_path, shape, ask):
    # Python runs h in `depth` additions; its value is 2^depth (or a Fibonacci number), on depth + 1 distinct nodes.
    # compile (and matrix, deciding the conventions as compile does) writes the compiler's formula text, a tree, up to
    # text_size: with text_size 0 compile refuses there and matrix warns its conventions are unchecked, after the front
    # end's work on the graph.
    counts = ladder(lambda depth: shape(tmp_path, depth), lambda p: getattr(p, ask)(n=1, **_TEXT[ask]))
    assert upper_slope(counts) <= 1.3, counts


def test_a_helper_whose_lines_share_keeps_python_s_value(tmp_path):
    for program, index, expected in [(doubling(tmp_path, 40), 0, 2 ** 40),
                                     (fibonacci(tmp_path, 30), 1, 1346269)]:
        assert bounded(lambda: denoted(program, index, n=1)) == expected
        with pytest.raises(MarbleError, match='text_size'):
            bounded(lambda: program.matrix(n=1))


def _condition_chain(tmp_path, depth):
    # c0(x) is x >= 0; c(k)(x) is c(k-1)(x) and c(k-1)(x): Python's value is x >= 0, read 2^depth times by a tree
    lines = ['def c0(x):\n    return x >= 0\n']
    lines += [f'def c{k}(x):\n    return c{k - 1}(x) and c{k - 1}(x)\n' for k in range(1, depth + 1)]
    return load(tmp_path, 'import marble_quantum as '
                          'marble\n\n' + '\n'.join(lines) + '\n@marble.program\ndef p(n: marble.Size):\n'
                f'    return [[(i == j) * (1 if c{depth}(i - 1) else 2) for j in range(2)] for i in range(2)]\n').p


def test_a_condition_helper_called_as_a_condition_through_a_chain_costs_linear_work(tmp_path):
    counts = ladder(lambda depth: _condition_chain(tmp_path, depth), lambda p: p.matrix(n=1))
    assert upper_slope(counts) <= 1.3, counts
    assert [[int(x == 1) for x in row] for row in bounded(lambda: _condition_chain(tmp_path, 12).matrix(n=1))] == \
        [[0, 0], [0, 1]]


# ---------------------------------------------------------------- values given to compile and matrix

def _halves(depth):
    v = marble.sqrt(2)
    for _ in range(depth):
        v = v * Fraction(1, 2) + v * Fraction(1, 2)
    return v


@pytest.mark.parametrize('ask', ['compile', 'matrix'])
def test_a_shared_number_given_costs_linear_work(tmp_path, ask):
    # v = v/2 + v/2, `depth` times: sqrt(2) on 2 depth + 2 distinct nodes; compile writes its text (a tree), so past
    # text_size it refuses, after work linear in the graph.
    p = load(tmp_path, 'import marble_quantum as marble\n\n@marble.program\ndef p(x: marble.Number):\n'
                       '    return [[(i == j) * x for j in range(2)] for i in range(2)]\n').p
    counts = ladder(_halves, lambda v: getattr(p, ask)(x=v))
    assert upper_slope(counts) <= 1.3, counts


def test_a_shared_number_given_to_matrix_is_its_value(tmp_path):
    p = load(tmp_path, 'import marble_quantum as marble\n\n@marble.program\ndef p(x: marble.Number):\n    return x\n').p
    assert bounded(lambda: p.matrix(x=_halves(8)))[0][0] == marble.sqrt(2)
    assert bounded(lambda: denoted(p, 0, x=_halves(60))) == marble.sqrt(2)
    with pytest.raises(MarbleError, match='text_size'):
        bounded(lambda: p.matrix(x=_halves(60)))


def _doubled_integer(depth):
    def k(n):
        for _ in range(depth):
            n = n + n
        return n
    return k


@pytest.mark.parametrize('ask', ['compile', 'matrix'])
def test_a_shared_integer_given_costs_linear_work(tmp_path, ask):
    # k = n doubled `depth` times (n * 2^depth), on depth + 1 distinct nodes, written where k is used.
    p = load(tmp_path, 'import marble_quantum as marble\n\n@marble.program\ndef p(n: marble.Size, k: marble.Integer):\n'
                       '    return [[(i == j) * k for j in range(2)] for i in range(2)]\n').p
    counts = ladder(_doubled_integer, lambda k: getattr(p, ask)(n=1, k=k, **_TEXT[ask]))
    assert upper_slope(counts) <= 1.3, counts
    assert bounded(lambda: denoted(p, 1, n=3, k=_doubled_integer(50))) == 3 * 2 ** 50
    with pytest.raises(MarbleError, match='text_size'):
        bounded(lambda: getattr(p, ask)(n=3, k=_doubled_integer(50)))


def test_a_value_past_value_size_is_refused_before_any_other_work(tmp_path):
    # a Number of 2 depth + 2 distinct nodes, value_size 16: refused at its declaration naming value_size, after a
    # count of its graph alone
    p = load(tmp_path, 'import marble_quantum as marble\n\n@marble.program\ndef p(x: marble.Number):\n    return x\n').p
    with pytest.raises(MarbleError, match='value_size') as refused:
        p.matrix(x=_halves(10), value_size=16)
    assert refused.value.span is not None and refused.value.span.line == 4
    values = {depth: _halves(depth) for depth in (64, 128, 256)}
    counts = [steps(lambda d=depth: quietly(lambda: p.matrix(x=values[d], value_size=16))) for depth in values]
    assert upper_slope(counts) <= 1.2, counts


def test_a_module_value_past_value_size_is_refused_where_the_body_reads_it(tmp_path):
    module = load(tmp_path, 'import marble_quantum as marble\nfrom fractions import Fraction\n\nc = '
                            'marble.sqrt(2)\nfor _ in range(8):\n'
                            '    c = c * Fraction(1, 2) + c * Fraction(1, 2)\nw = [c, 1]\n\n@marble.program\n'
                            'def p():\n    return c\n\n@marble.program\ndef q():\n    return w[0]\n')
    for p in (module.p, module.q):
        with pytest.raises(MarbleError, match='value_size'):
            bounded(lambda: p.matrix(value_size=16))
        assert bounded(lambda: p.matrix())[0][0] == marble.sqrt(2)


# ---------------------------------------------------------------- the text of an exact value

def test_the_text_of_a_shared_value_is_bounded():
    # repr of v = v + v/3, `depth` times: its text as a tree doubles each level; past text_size it names its size
    def text(depth):
        v = marble.sqrt(2)
        for _ in range(depth):
            v = v + v * Fraction(1, 3)
        return repr(v)
    counts = [steps(lambda d=depth: text(d), cap=_CALLS_A_LINE * depth) for depth in LADDER]
    assert upper_slope(counts) <= 1.3, counts
    long = bounded(lambda: text(64))
    assert len(long) < 1000 and 'text_size' in long
    assert text(2) == 'marble.sqrt(2) + marble.sqrt(2) * Fraction(1, 3) + (marble.sqrt(2) + marble.sqrt(2) * Fraction(1, 3)) * Fraction(1, 3)'


def test_a_refusal_never_writes_out_a_shared_value(tmp_path):
    # a shared value refused for its kind (an exact value given to a Size) is named by a bounded text
    p = load(tmp_path, 'import marble_quantum as marble\n\n@marble.program\ndef p(n: marble.Size):\n    return [[1 for '
                       'j in range(n)] '
                       'for i in range(n)]\n').p
    value = _halves(40)
    with pytest.raises(MarbleError) as refused:
        steps(lambda: p.matrix(n=value), cap=2_000_000)
    assert len(str(refused.value)) < 2000


# ---------------------------------------------------------------- a float default's power: bounded before any budget

def test_a_float_default_s_exact_power_is_never_computed(tmp_path):
    # Python's 0.5 ** 10 ** 8 is 0.0; its exact value 2^(-10^8) stays an exact power, never 10^8 bits of a Fraction:
    # decorating builds nothing of that size, and the matrix reads the power within the budget
    source = ('import marble_quantum as marble\n\n@marble.program\ndef p(x: marble.Number = 0.5 ** 10 ** 8):\n'
              '    return x\n')
    tracemalloc.start()
    try:
        p = load(tmp_path, source).p
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 8_000_000, peak
    steps(lambda: quietly(lambda: p.matrix()), cap=2_000_000)


def test_python_s_own_power_past_number_bits_is_refused_naming_it(tmp_path):
    # Python's own value of the default's source, (1/2)^(2^25) * 0.0, is read again to compare it with the bound 0.0:
    # its power is a number past number_bits, refused naming number_bits at the default, not "the source changed"
    source = ('import marble_quantum as marble\nfrom fractions import Fraction\n\n@marble.program\n'
              'def p(x: marble.Number = Fraction(1, 2) ** 2 ** 25 * 0.0):\n    return x\n')
    with pytest.raises(MarbleError, match='number_bits') as refused:
        load(tmp_path, source)
    assert 'changed' not in str(refused.value)
    assert refused.value.span is not None and refused.value.span.line == 5


# ---------------------------------------------------------------- helper versions: valid until a binding read changes

def test_checking_a_helper_s_version_costs_nothing_per_call(tmp_path):
    # f(k) calls f(k-1) twice down to f0, which reads `scale`: each call of the chain finds its version valid without
    # walking the versions it calls
    def made(depth):
        body = '    scale = 3\n    def f0(x):\n        return scale * x\n' + ''.join(
            f'    def f{k}(x):\n        return f{k - 1}(x) + f{k - 1}(x)\n' for k in range(1, depth + 1))
        return load(tmp_path, 'import marble_quantum as marble\n\n@marble.program\ndef p():\n' + body
                    + f'    return [[f{depth}(1) for j in range(1)] for i in range(1)]\n').p
    counts = ladder(made, lambda p: p._translation(), sizes=(16, 32, 64, 128))
    assert upper_slope(counts) <= 1.2, counts


def test_a_name_rebound_between_calls_costs_linear_work(tmp_path):
    # x rebound m times, f() called after each: every call makes one version, never re-checks the old ones
    def made(m):
        body = '    x = 0\n    def f():\n        return x\n' + '    x = x + 1\n    y = f()\n' * m
        return load(tmp_path, 'import marble_quantum as marble\n\n@marble.program\ndef p():\n' + body
                    + '    return [[y for j in range(1)] for i in range(1)]\n').p
    counts = ladder(made, lambda p: p._translation(), sizes=(32, 64, 128, 256))
    assert upper_slope(counts) <= 1.2, counts
    assert made(5).matrix()[0][0] == 5


def test_a_helper_s_local_is_asked_once_however_often_it_is_read(tmp_path):
    # each local is twice the one before, and the last is read by `abs`: whether it is a whole number is asked of
    # each local once (a local asked again at each read is asked 2^m times here)
    def made(m):
        lines = ''.join(f'        a{k} = a{k - 1} + a{k - 1}\n' for k in range(1, m + 1))
        return load(tmp_path, 'import marble_quantum as marble\n\n@marble.program\ndef p(n: marble.Size):\n    def '
                              'f(a0):\n' + lines
                    + f'        return abs(a{m})\n'
                    + '    return [[f(i - j) for j in range(2 ** n)] for i in range(2 ** n)]\n').p
    counts = ladder(made, lambda p: p._translation())
    assert upper_slope(counts) <= 1.3, counts
    assert entries(made(3).matrix(n=1)) == [[0, 8], [8, 0]]


def test_a_helper_called_twice_by_each_helper_above_it_is_read_once_for_an_answer(tmp_path):
    # f1 calls f2 twice, f2 calls f3 twice, down to fm, which asks about its argument: each helper is read once for
    # the answer, and its second call finds that reading (a helper read again at each call is read 2^m times here)
    def made(m):
        helpers = ''.join(f'    def f{k}(a):\n        return f{k + 1}(a) - f{k + 1}(a) + 1\n'
                          for k in range(m - 1, 0, -1))
        return load(tmp_path, 'import marble_quantum as marble\n\n@marble.program\ndef p(n: marble.Size):\n'
                    + f'    def f{m}(a):\n        return abs(a)\n' + helpers
                    + '    return [[(f1(i - j) <= 1) * 1 for j in range(2 ** n)] for i in range(2 ** n)]\n').p
    counts = ladder(made, lambda p: p._translation())
    assert upper_slope(counts) <= 1.3, counts
    assert entries(made(3).matrix(n=1)) == [[1, 1], [1, 1]]


def test_a_def_above_a_helper_that_asks_is_put_off_without_reading_the_helpers_below_again(tmp_path):
    # fm asks about its argument, so its `def` is put off to its call, and so is every `def` above it: each is put
    # off by the one helper it calls, which is known to ask (reading down to fm at every `def` is m^2 readings)
    def made(m):
        helpers = ''.join(f'    def f{k}(a):\n        return f{k + 1}(a) + 1\n' for k in range(m - 1, 0, -1))
        return load(tmp_path, 'import marble_quantum as marble\n\n@marble.program\ndef p(n: marble.Size):\n'
                    + f'    def f{m}(a):\n        return abs(a)\n' + helpers
                    + f'    return [[(f1(i - j) <= {m}) * 1 for j in range(2 ** n)] for i in range(2 ** n)]\n').p
    counts = ladder(made, lambda p: p._translation(), sizes=(32, 64, 128, 256))
    assert upper_slope(counts) <= 1.2, counts
    assert entries(made(3).matrix(n=1)) == [[1, 1], [1, 1]]
