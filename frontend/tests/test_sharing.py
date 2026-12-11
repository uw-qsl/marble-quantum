"""A term used twice is one node: a use of a definition is its body, one object wherever it is
used, and the checker, the denotation and the warnings walk it as a graph, each node once for what it reads."""
import marble_quantum as marble
import pytest
from marble_quantum.analysis.warnings import _Finder, find_warnings
from marble_quantum.diagnostics import MarbleError, Sources
from marble_quantum.expand.defs import expand
from marble_quantum.syntax import ast as A
from marble_quantum.syntax import core as C
from marble_quantum.syntax.parser import parse_program
from marble_quantum.types.sizes import size_text

from helpers import LINEAR, steps


def nested(k: int) -> str:
    """A definition used three times by the next, k deep: its expansion as a tree has 3^k comprehensions."""
    lines = ['param N', 'def A0 = [| [i == j] | i, j : Range N |]']
    lines += [f'def A{i} = A{i - 1} @ A{i - 1} + A{i - 1}' for i in range(1, k + 1)]
    return '\n'.join(lines + [f'A{k}', ''])


def test_a_definition_used_twice_is_one_term():
    """A use of a definition is its body, one object wherever it is used, so the expanded and
    the checked terms grow by the same number of nodes with each definition: each node copied per use made `marble
    check` exponential in the nesting."""
    sizes = []
    for k in (40, 41, 42):
        text = nested(k)
        expanded = expand(parse_program(text, '<chain>'), Sources(), None)
        checked = marble.check_source(text, '<chain>')
        sizes.append((len(list(A.walk(expanded.program.result))), len(list(C.walk(checked.result)))))
    assert sizes[2][0] - sizes[1][0] == sizes[1][0] - sizes[0][0] > 0
    assert sizes[2][1] - sizes[1][1] == sizes[1][1] - sizes[0][1] > 0


def test_a_formula_used_twice_is_checked_and_evaluated_once():
    """def sq(e) = e * e nested k deep is 2^k nodes as a tree: the checker, the warnings and the denotation walk it
    as a graph. Its text
    is still a tree."""
    sizes = []
    for k in (40, 41, 42):
        text = ('param N\ndef sq(e) = e * e\ndef f = ' + 'sq(' * k + '1' + ')' * k
                + '\n[| f * [i == j] | i, j : Range N |]\n')
        checked = marble.check_source(text, '<squares>')
        sizes.append(len(list(C.walk(checked.result))))
        assert marble.evaluate_with_doubles(checked, {'N': 2}).matrix.tolist() == [[1, 0], [0, 1]]
    assert sizes[2] - sizes[1] == sizes[1] - sizes[0] > 0


@pytest.mark.parametrize('param', ['x', 'i'])
def test_a_definition_used_under_two_binders_is_two_terms(param):
    """`g(i)` in A and in B, over binders of different types, shared A's body, so B's type error
    must not point at A. Arguments count with what binds their names, also an argument named as its parameter."""
    text = (f'param N\ndef g({param}) = [{param} * 2 == 0]\ndef A = [| g(i) | i, j : Range 4 |]\n'
            'def B = [| g(i) | i, j : Range 2 * Range 2 |]\nA kron B\n')
    with pytest.raises(MarbleError) as err:
        marble.check_source(text, '<two binders>')
    located = err.value.located()
    assert (located.line, located.col) == (5, 8) and 'in the expansion of `B`' in err.value.all_notes()[0]


def test_equal_arguments_built_apart_are_compared_in_linear_time():
    """G(a_k) + g(b_k), two equal chains that share no node, compared as terms in 2^k."""
    lines = ['param N >= 1', 'def g(x) = [| [i == x mod N] | i, j : Range N |]', 'def a0 = 1', 'def b0 = 1']
    lines += [f'def {x}{i} = {x}{i - 1} + {x}{i - 1}' for i in range(1, 41) for x in 'ab']
    checked = marble.check_source('\n'.join(lines + ['g(a40) + g(b40)']) + '\n', '<equal arguments>')
    assert marble.evaluate_with_doubles(checked, {'N': 1}).matrix.tolist() == [[2]]


def test_a_matrix_term_is_evaluated_once_for_each_value_of_its_binders():
    """A shared matrix term that reads a sum's variable was evaluated once for each path to it."""
    lines = ['param N >= 1', 'def B0(k) = [| [i == k] | i, j : Range 2 |]']
    lines += [f'def B{i}(k) = B{i - 1}(k) @ B{i - 1}(k)' for i in range(1, 41)]
    checked = marble.check_source('\n'.join(lines + ['sum k : Range 2. B40(k)']) + '\n', '<matrix chain>')
    assert marble.evaluate_with_doubles(checked, {'N': 1}).matrix.shape == (2, 2)


def test_a_guarded_definition_used_twice_is_warned_where_unguarded():
    """The warnings walk keys a guard by the node it guards, not by a negation built at each visit, so a
    use under another guard must not be skipped as walked."""
    text = ('param N >= 2\ndef r(a, b) = 2 * log(a - b)\n'
            '[| (if i < 5 then 0 else 1) + (if i == j then 0 else r(i, j)) + (if i < 1 then 0 else r(i, j)) '
            '| i, j : Range N |]\n')
    warnings = find_warnings(marble.check_source(text, '<guards>'))
    assert [(w.code, w.located().col) for w in warnings] == [('zero', 87)]


@pytest.mark.parametrize('body', ['1 / (0.5 * (i - 2) * (j - 1))', '2 * (1 / (0.5 * (i - 2) * (j - 1)))'])
def test_a_division_is_warned_once_however_its_definition_is_written(body):
    """A division is warned once however its definition is written: at the root of a body, or inside it. Once either
    way, at the first use."""
    text = f'param N\ndef f(i, j) = {body}\n[| [i != 2] * f(i, j) + [j != 1] * f(i, j) | i, j : Range N |]\n'
    warnings = find_warnings(marble.check_source(text, '<one division>'))
    assert [w.code for w in warnings] == ['zero'] and '[-1, N - 2]' in warnings[0].message


def walked(text: str) -> int:
    """The states the warnings walk visits in the program's result."""
    prog = marble.check_source(text, '<walked>')
    finder = _Finder(prog)
    finder.walk(prog.result, {}, ())
    return len(finder.states)


@pytest.mark.parametrize('body', ['if N == 0 then e else e + 1', '[N == 0] * e + [N == 1] * e'])
def test_a_definition_under_nested_guards_is_walked_once(body):
    """The warnings walk must not key a node by every guard above it, so a definition under
    an `if` nested k deep was walked under 2^k tuples of guards. Only a division or a
    log reads the guards: a node is keyed by those that guard one inside it."""
    def text(k):
        return (f'param N >= 1\ndef h(e) = {body}\ndef f = ' + 'h(' * k + 'N' + ')' * k
                + '\n[| f * [i == j] | i, j : Range N |]\n')
    counts = [walked(text(k)) for k in (20, 21, 22)]
    assert counts[2] - counts[1] == counts[1] - counts[0], counts


def test_guards_that_differ_by_path_are_not_enumerated():
    """Keyed by the guards that guard a denominator below a node, k nested `if N != m` around
    1/(N - 1) + ... + 1/(N - k) kept a different subset on each path, 2^k keys. A denominator is
    warned where some path reaches it unguarded, found by a flow down the graph."""
    def guarded(k):
        f = ' + '.join(f'1 / (N - {i})' for i in range(1, k + 1))
        for i in range(1, k + 1):
            f = f'h({f}, {i})'
        return marble.check_source(f'param N >= 1\ndef h(e, m) = if N != m then e else e + 1\ndef f = {f}\n'
                                   '[| f * [i == j] | i, j : Range N |]\n', '<nested guards>')
    assert {w.code for w in find_warnings(guarded(40))} == {'zero'}
    small, large = (steps(lambda: find_warnings(guarded(k))) for k in (20, 40))
    assert large < LINEAR * small, (small, large)


def test_a_chain_of_guarded_divisions_is_linear():
    """Each guard tested against each denominator below each node was quadratic in a sum of m guarded
    divisions; a guard finds what it guards by lookup."""
    counts = []
    for m in (500, 1000):
        d = ' + '.join(f'[i != {k}] / (i - {k})' for k in range(m))
        prog = marble.check_source(f'param N >= 1\ndef f(i) = {d}\n[| f(i) * [i == j] | i, j : Range N |]\n', '<chain>')
        counts.append(steps(lambda: find_warnings(prog) == [] or pytest.fail('a warning')))
    assert counts[1] < LINEAR * counts[0], counts


def test_divisions_sharing_a_denominator_read_each_factors_range_once(monkeypatch):
    """M divisions sharing a denominator of k factors asked each factor's range at each division, m k range
    analyses. A factor's range is found once for the types it reads."""
    from marble_quantum.analysis import warning_checks
    calls = []
    real = warning_checks.range_of
    monkeypatch.setattr(warning_checks, 'range_of', lambda *args: calls.append(args[0]) or real(*args))
    den = ' * '.join(f'(i + {c})' for c in range(1, 21))
    body = ' + '.join(f'[i != {c}] / d(i)' for c in range(1, 41))
    prog = marble.check_source(f'param N\ndef d(i) = 0.5 * {den}\n[| ({body}) * [i == j] | i, j : Range N |]\n',
                               '<shared denominator>')
    assert find_warnings(prog) == []
    assert len(calls) == len({id(e) for e in calls}) == 22, len(calls)  # the 20 factors, and i and j of [i == j]


def test_a_definition_given_its_own_parameter_is_its_body():
    """Q_n(i) = (q_(n-1)(i), 0).1 substituted i for i at each level, copying every body below it, which is quadratic.
    Each name given its own name is the identity."""
    def text(k):
        lines = ['param N >= 1', 'def q0(i) = i'] + [f'def q{n}(i) = (q{n - 1}(i), 0).1' for n in range(1, k + 1)]
        return '\n'.join(lines) + f'\n[| [q{k}(i) == j] | i, j : Range N |]\n'
    small, large = (steps(lambda: marble.check_source(text(k), '<chain>')) for k in (500, 1000))
    assert large < LINEAR * small, (small, large)
    long_sum = marble.check_source(text(2000), '<chain>')
    assert marble.evaluate_with_doubles(long_sum, {'N': 2}).matrix.tolist() == [[1, 0], [0, 1]]


def test_a_definition_given_its_own_parameter_under_its_binder_is_its_body():
    """Q_n(i) = q_(n-1)(i) + (sum i : Range 2. q_(n-1)(i)) substituted the sum's i for i, copying every body
    below. The body is shared under any binder; its errors are placed by the use being checked."""
    def text(k):
        lines = ['param N >= 1', 'def q0(i) = i']
        lines += [f'def q{n}(i) = q{n - 1}(i) + (sum i : Range 2. q{n - 1}(i))' for n in range(1, k + 1)]
        return '\n'.join(lines) + f'\n[| [q{k}(i) == j] | i, j : Range N |]\n'
    small, large = (steps(lambda: marble.check_source(text(k), '<chain>')) for k in (500, 1000))
    assert large < LINEAR * small, (small, large)


def doubled_size(k: int) -> str:
    """A size built by a definition used twice, k deep: Range (d(d(...d(N)))) with d(e) = e + e, 2^k N as a tree."""
    return ('param N >= 1\ndef d(e) = e + e\n[| [i == j] | i, j : Range (' + 'd(' * k + 'N' + ')' * k + ') |]\n')


def test_a_size_through_a_definition_used_twice_is_checked_in_linear_work():
    """`check` converted such a size to a polynomial, and printed it as the program wrote it, once per
    path: 2^k calls. The size is converted once per node, and its text only when asked."""
    # A first deep size costs a fixed set of calls once (lazily built tables), and the counts move a little with the
    # hash seed: so warm with a size of 10, count from that baseline, and compare doubling depths, where 2x is linear,
    # 4x quadratic and 2^40 x the tree.
    marble.check_source(doubled_size(10), '<warm>')
    calls = {k: steps(lambda k=k: marble.check_source(doubled_size(k), '<doubled size>')) for k in (40, 80, 160)}
    assert calls[80] < LINEAR * calls[40] and calls[160] < LINEAR * calls[80], calls
    base = steps(lambda: marble.check_source(doubled_size(10), '<baseline>'))
    assert calls[160] - base < 3 * (calls[80] - base), (base, calls)  # the cost of a level is the same at each depth


def test_a_size_through_a_definition_used_twice_has_its_value():
    axis = marble.check_source(doubled_size(40), '<doubled size>').result_type.out
    assert size_text(axis.size) == f'{2 ** 40} * N'
    assert marble.check_source(doubled_size(2), '<small>').result_type.out.written_text() == 'N + N + (N + N)'
