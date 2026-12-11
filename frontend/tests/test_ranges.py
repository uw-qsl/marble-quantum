"""Range analysis: a test per rule, per width rule, and range soundness."""
import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError
from marble_quantum.analysis.ranges import Interval, range_of, width
from marble_quantum.analysis.scoped import range_in_program
from marble_quantum.analysis.widths import bits
from marble_quantum.semantics.denotation import Evaluator
from marble_quantum.semantics.exact import leaves
from marble_quantum.types.decide import Decider, Unknown
from marble_quantum.syntax import core as C
from marble_quantum.types.size import Size
from marble_quantum.types.sizes import parameter_size, size_text
from corpus_matrices import CASES

n, N, L = parameter_size('n'), parameter_size('N'), parameter_size('L')

DECLS = ('param n >= 1\nparam N, L\nparam M >= 2\ntable vel : Range 3 -> Index = (1, -1, 0)\n'
         'table h : Range 2 -> Index = (n, 2 * n)\n')


def rng(expr: str, decls: str = DECLS, **vars_):
    text = decls + '[| 1 | i, j : Range 2 |]\n'
    return range_in_program(text, '<t>', expr, list(vars_.items())).range


def iv(lo, hi):
    return Interval(Size.from_value(lo), Size.from_value(hi))


def same(r, lo, hi) -> bool:
    return isinstance(r, Interval) and r.lower - lo == 0 and r.upper - hi == 0


# ---------------------------------------------------------------- variables

def test_variables():
    assert same(rng('x', x='Range N'), 0, N - 1)
    assert same(rng('x', x='Qubits n'), 0, 2 ** n - 1)
    r = rng('x', x='Range N * Range 3')
    assert isinstance(r, tuple) and same(r[0], 0, N - 1) and same(r[1], 0, 2)
    assert same(rng('x.2', x='Range N * Range 3'), 0, 2)
    r = rng('(x, 5)', x='Range 4')
    assert same(r[0], 0, 3) and same(r[1], 5, 5)


def test_literals_and_parameters():
    assert same(rng('7'), 7, 7)
    assert same(rng('n'), n, n)


# ---------------------------------------------------------------- arithmetic

def test_plus_minus_negate():
    assert same(rng('x + y', x='Range N', y='Range 3'), 0, N + 1)
    assert same(rng('x - y', x='Range N', y='Range N'), 1 - N, N - 1)
    assert same(rng('-x', x='Range N'), 1 - N, 0)
    assert same(rng('x - 1', x='Qubits n'), -1, 2 ** n - 2)


def test_times_takes_extreme_endpoint_products():
    assert same(rng('x * y', x='Range N', y='Range 3'), 0, 2 * N - 2)
    assert same(rng('(x - 2) * (y - 1)', x='Range 4', y='Range 3'), -2, 2)
    assert same(rng('6 * x * y', x='Qubits n', y='Qubits n'), 0, 6 * (2 ** n - 1) ** 2)


def test_powers():
    assert same(rng('(-1)^x', x='Range N'), -1, 1)
    assert same(rng('2^x', x='Range N'), 1, 2 ** (N - 1))
    assert same(rng('3^x', x='Range 4'), 1, 27)
    assert same(rng('2^n'), 2 ** n, 2 ** n)
    assert same(rng('x^2', x='Range 4'), 0, 9)          # e^k with a positive literal k
    assert same(rng('(x - 5)^2', x='Range 4'), 4, 25)   # an even power of [-5, -2], below 0
    assert same(rng('(x - 2)^2', x='Range 4'), 0, 4)    # across 0: [0, max(lo^k, hi^k)]
    assert same(rng('(x - 2)^3', x='Range 4'), -8, 1)
    assert rng('x^y', x='Range 4', y='Range 3') is Unknown  # neither a literal base nor a literal exponent
    assert rng('0^x', x='Range 4') is Unknown
    # an exponent that may be negative: the number power, a fraction at x = 0, no Index expression
    with pytest.raises(MarbleError, match='range analysis is for Index expressions, but this is a Value'):
        rng('2^(x - 1)', x='Range 4')
    assert same(rng('2^(n - 1)'), 2 ** (n - 1), 2 ** (n - 1))  # natural on n >= 1, an integer power


def test_mod():
    assert same(rng('(x + y) mod N', x='Range N', y='Range 3'), 0, N - 1)  # x : Range N gives N >= 1
    assert same(rng('x mod M', x='Range 2'), 0, 1)               # already inside [0, M - 1] since M >= 2
    assert same(rng('x mod 2^n', x='Qubits n'), 0, 2 ** n - 1)     # the operand's own range
    assert same(rng('(x - 1) mod 2^n', x='Qubits n'), 0, 2 ** n - 1)
    assert rng('x mod y', x='Range 4', y='Range 3') is Unknown   # not parameter-only
    assert rng('x mod (n - 1)', x='Range 4') is Unknown          # not provably positive (n >= 1 only)
    assert rng('x mod N', x='Range 4') is Unknown                # N >= 1 is not known: no type mentions N


def test_and_with_a_mask():
    assert same(rng('x & 3', x='Qubits n'), 0, 3)
    assert same(rng('x & ((1 << n) - 1)', x='Range 100'), 0, 2 ** n - 1)
    assert same(rng('(x - 5) & 7', x='Range 4'), 0, 7)
    assert rng('(x - 5) & (y - 5)', x='Range 4', y='Range 4') is Unknown


def test_xor_of_nonnegative_operands():
    assert same(rng('x xor y', x='Qubits n', y='Range 2'), 0, 2 ** n - 1)  # n >= 1, so max(n, 1) = n
    # max(n, 1) is undecided for n >= 0, so the sum of the ends (X.2): a xor b = a + b - 2 (a and b) <= a + b
    assert same(rng('x xor y', 'param n\n', x='Qubits n', y='Range 2'), 0, 2 ** n)
    assert same(rng('x xor y', x='Range 5', y='Range 3'), 0, 6)  # 2^3 - 1 = 7, but (5 - 1) + (3 - 1) = 6 is smaller (X.2)
    assert same(rng('x xor (1 << y)', x='Qubits n', y='Range n'), 0, 2 ** n - 1)
    assert rng('x xor (y - 1)', x='Range 4', y='Range 4') is Unknown


def test_xor_of_nonnegative_operands_is_within_the_sum_of_their_ends():
    """a xor b = a + b - 2 (a and b), so [0, hi_a + hi_b] for nonnegative operands where the widths do not
    decide a range; where both are known, the smaller of that and 2^max(w1, w2) - 1 when decided, else the width's (the
    range was that before, and only becomes narrower)."""
    M = parameter_size('M')
    assert same(rng('x xor y', x='Range N', y='Range M'), 0, N + M - 2)  # max(ceil(log2 N), ceil(log2 M)) undecided
    assert same(rng('x xor 1', x='Range M'), 0, 2 ** Size.bits_atom(M) - 1)  # undecided against M: the width's
    assert same(rng('x xor y', x='Range 3', y='Range 3'), 0, 3)            # widths 2: 2^2 - 1 = 3 < 2 + 2
    assert same(rng('x xor y', x='Range 4', y='Range 2'), 0, 3)            # 2^2 - 1 = 3 < (4 - 1) + (2 - 1) = 4
    assert same(rng('x xor y', x='Range N', y='Range N'), 0, 2 ** Size.bits_atom(N) - 1)  # kept
    assert rng('(x - 1) xor y', x='Range 4', y='Range 4') is Unknown       # a negative end



def test_shifts_act_on_endpoints():
    assert same(rng('x >> 1', x='Range 9'), 0, 4)
    assert same(rng('(x - 1) >> 1', x='Range 9'), -1, 3)
    assert same(rng('x << 2', x='Range 4'), 0, 12)
    assert same(rng('1 << y', x='Range 2', y='Range n'), 1, 2 ** (n - 1))
    assert same(rng('(x - 3) << y', x='Range 5', y='Range 3'), -12, 4)
    assert rng('x >> (y - 1)', x='Range 4', y='Range 4') is Unknown


def test_parity():
    assert same(rng('parity(x)', x='Qubits n'), 0, 1)


def test_table_lookup():
    assert same(rng('vel[x]', x='Range 3'), -1, 1)
    assert same(rng('vel[x]', x='Range 2'), -1, 1)
    assert same(rng('h[x]', x='Range 2'), n, 2 * n)
    assert same(rng('h[x]', x='Range 5'), 0, 2 * n)  # widened to include 0: the index reaches outside Range 2


def test_unknown_propagates():
    assert rng('(x^y) + 1', x='Range 4', y='Range 3') is Unknown


def test_domain_is_used():
    d = 'param n >= 3\n'
    assert same(rng('x mod (n - 2)', d, x='Range 9'), 0, n - 3)
    assert rng('x mod (n - 2)', 'param n\n', x='Range 9') is Unknown


# ---------------------------------------------------------------- widths

def test_bits():
    d = Decider()
    assert bits(2 ** n, d) == n                        # bits(2^a) = a
    assert bits(2 ** n + 1, d) == n + 1                # bits(2^a + c) = a + 1, 0 < c <= 2^a
    assert bits(2 ** (n + 1) + 2, d) == n + 2
    dn = Decider(marble.check_source('param n >= 3\n[| 1 | i, j : Range n |]\n').domain())
    assert bits(2 ** n - 3, dn) == n                   # bits(2^a - c) = a, 0 <= c < 2^(a - 1)
    assert bits(2 ** n - 1, Decider(marble.check_source('param n >= 2\n[| 1 | i, j : Range n |]\n').domain())) == n
    assert bits(1, d) == 0              # bits(c) = ceil(log2 c) for a number
    assert bits(5, d) == 3
    assert bits(8, d) == 3
    assert bits(N, d) == Size.bits_atom(d.size(N))  # otherwise symbolic
    assert bits(2 ** n - 3, d) == Size.bits_atom(d.size(2 ** n - 3))  # undecided without a domain


def test_width_of_ranges():
    assert width(iv(0, 2 ** n - 1)) == n
    assert width(iv(0, 4)) == 3
    assert width(iv(-3, 4)) == 3                        # shifted by 3: [0, 7]
    n1 = Decider(marble.check_source('param n >= 1\n[| 1 | i, j : Range n |]\n').domain())
    assert width(iv(1 - 2 ** n, 2 ** n - 1), n1) == n + 1   # shifted: [0, 2^(n + 1) - 2]; needs n >= 1
    assert width(iv(1 - 2 ** n, 2 ** n - 1)) != n + 1       # at n = 0 the range is [0, 0], of width 0
    assert width(Unknown) is Unknown


# ---------------------------------------------------------------- soundness

def _index_subexpressions(node, env):
    if isinstance(node.ty, C.IndexT):
        yield node, env
    inner = dict(env)
    for v, t in C.bound_vars(node):
        inner[v] = t
    for c in C.children(node):
        yield from _index_subexpressions(c, inner)


@pytest.fixture(scope='module')
def checked_corpus():
    from helpers import corpus_path
    return {pid: marble.check_file(corpus_path(pid)) for pid in sorted({c[0] for c in CASES})}


@pytest.mark.parametrize('pid,params,consts', CASES, ids=[f'{c[0]}-{c[1]}' for c in CASES])
def test_range_soundness(pid, params, consts, checked_corpus):
    """Every index subexpression's values, over all values of its variables, lie inside its range."""
    prog = checked_corpus[pid]
    ev = Evaluator(prog, params, {k: complex(v) for k, v in consts.items()})
    ev.setup()
    for node, env in _index_subexpressions(prog.result, {}):
        r = range_of(node, env, prog.domain(), prog.tables)
        values = ev.grid(node, env)
        ranges = list(leaves(r)) if isinstance(r, tuple) else [r]
        vals = list(leaves(values)) if isinstance(values, tuple) else [values]
        for rr, vv in zip(ranges, vals):
            if rr is Unknown:
                continue
            lo, hi = int(rr.at_parameters(params).lower), int(rr.at_parameters(params).upper)
            arr = np.asarray(vv, dtype=object).ravel()
            assert all(lo <= int(v) <= hi for v in arr), (pid, params, size_text(rr.lower), size_text(rr.upper))


@pytest.mark.parametrize('operator', ['<<', '>>'])
@pytest.mark.parametrize('offset', [0, 2, 7])
@pytest.mark.parametrize('amounts', [1, 3])
def test_shift_ends_are_attained(operator, offset, amounts):
    import operator as arithmetic
    shift = {'<<': arithmetic.lshift, '>>': arithmetic.rshift}[operator]
    result = rng(f'(i - {offset}) {operator} (j + 1)', i='Range 5', j=f'Range {amounts}')
    values = [shift(i - offset, j + 1) for i in range(5) for j in range(amounts)]
    assert same(result, min(values), max(values))


def test_scoped_types_and_explicit_override():
    source = ('[| a | a : Range 3, b : Qubits 2 |] + '
              '[| c | c : Range 3, b : Range (2 + 2) |] + '
              '[| b | b : Range 3, d : Range 4 |]')
    first_two = source.rsplit(' + ', 1)[0]
    assert same(range_in_program(first_two, '<t>', 'a').range, 0, 2)
    assert same(range_in_program(first_two, '<t>', 'b').range, 0, 3)
    with pytest.raises(MarbleError, match='bound at several types'):
        range_in_program(source, '<t>', 'b')
    assert same(range_in_program(source, '<t>', 'b', [('b', 'Range 5')]).range, 0, 4)


@pytest.mark.parametrize('module_name', ['analysis.ranges', 'analysis.warning_flow', 'analysis.warning_checks',
                                          'types.size', 'types.check', 'types.decide', 'types.size_order',
                                          'semantics.exact_evaluation', 'semantics.matrix_traversal', 'types.size_tree', 'types.storage', 'types.rtypes'])
def test_module_examples(module_name):
    import doctest
    import importlib
    module = importlib.import_module(f'marble_quantum.{module_name}')
    example = doctest.DocTestFinder(recurse=False).find(module)[0]
    assert example.examples
    runner = doctest.DocTestRunner()
    runner.run(example)
    assert runner.failures == 0
