"""Sizes on marble_math (marble.types.size, size_world): the minima that negative_runs finds, a ceiling as a size, a
refusal as a diagnostic, and sizes of different Worlds."""
from collections import Counter
from fractions import Fraction
import sys

import pytest

import marble_quantum as marble
from marble_quantum._native import math
from marble_quantum.analysis.widths import bits
from marble_quantum.diagnostics import MarbleError
from marble_quantum.types.decide import Decider
from marble_quantum.types.size import Size
from marble_quantum.types.size_world import World
from marble_quantum.syntax import core as C
from marble_quantum.types.sizes import parameter_size, size_text, sizes_equal


def domain(typ: str, decl: str = 'param n'):
    return marble.check_source(f'{decl}\n[| 1 | i, j : {typ} |]\n').domain()


@pytest.mark.parametrize('typ, minimum', [('Range (n - 1000000)', 1000001), ('Range (n - 1267650600228229401496703205376)',
                                                                           2 ** 100 + 1),
                                          ('Range (2 * n - 7)', 4), ('Range (n * n - 3)', 2), ('Range (2^(n - 1000))', 1000)])
def test_the_least_value_is_found_without_counting_to_it(typ, minimum):
    d = domain(typ)
    assert d.minima == {'n': minimum} and not d.irregular


def test_failures_that_are_not_a_prefix_stay_as_written():
    d = domain('Range ((n - 3)^2)')            # (n - 3)^2 >= 1 fails at 3 only: its least value 0, kept as written
    assert d.minima.get('n', 0) == 0 and [c.text() for c in d.irregular] == ['(n - 3)^2 >= 1']
    assert domain('Range ((n - 3)^2)', 'param n >= 4').irregular == ()  # and holds from 4 on


def test_a_size_that_is_negative_for_every_value_has_an_empty_domain():
    with pytest.raises(MarbleError) as e:
        domain('Range (0 - n)')
    assert e.value.code == 'domain'


def test_a_ceiling_is_a_size_that_prints_and_evaluates():
    n = parameter_size('n')
    d = Decider()
    w = bits(n + 1, d)
    assert size_text(w) == 'ceil(log2(n + 1))'
    assert [w.value_at({'n': v}) for v in (0, 1, 2, 3, 4, 7, 8)] == [0, 1, 2, 2, 3, 3, 4]
    assert w.free_parameters() == {'n'}
    assert bits(n + 1, d) == w                      # one size for one argument
    assert d.nonnegative(w) is True and d.nonnegative(w - 1) is None
    at_two = Decider.with_minima({'n': 2})
    assert at_two.nonnegative(bits(n + 1, at_two) - 2) is True   # n >= 2: n + 1 >= 3, at least 2 bits


def test_releasing_a_world_releases_its_native_budget():
    budget = math.Budget(compilation_steps=200)
    before = sys.getrefcount(budget)
    world = World(budget)
    assert world.context.budget.compilation_steps == budget.compilation_steps
    world.release()
    assert sys.getrefcount(budget) == before


def test_a_size_is_a_text_that_does_not_depend_on_any_domain():
    """Equality and hash are the text's: symmetric, the same in every World, and unchanged as a check learns its domain."""
    a, b = World(), World()
    x = Size.from_value(2, a) ** Size.parameter('n', a) * 4 - 1
    y = Size.power(2, Size.parameter('n', b) + 2) - 1
    assert x == y and y == x and hash(x) == hash(y) and size_text(x) == '2^(n + 2) - 1'
    eight = 8 * Size.power(2, Size.parameter('n', a) - 3)           # pow(2, n - 3): n >= 3 is not known to the text
    n3 = Size.power(2, Size.parameter('n', a))
    assert eight != n3 and n3 != eight and hash(eight) != hash(n3)
    before = hash(eight)
    a.learn({'n': 3})
    assert hash(eight) == before and eight != n3 and sizes_equal(eight, n3) and sizes_equal(n3, eight)
    assert not sizes_equal(Size.power(2, Size.parameter('n', b)) + 1, n3)
    assert Size.from_value(Fraction(1, 2)) == Fraction(1, 2) and Size.from_value(5) == 5 and hash(Size.from_value(5)) == hash(5)


@pytest.mark.parametrize('body', ['h(i) * (sum k : Range (n - 3). 1) * h(i)', 'h(i) * (sum k : Range (n + 1). 1) * h(i)'])
def test_a_shared_node_is_checked_once_as_the_check_learns_its_domain(body, monkeypatch):
    """The memo of the checker is keyed by the types of the variables a node reads, which hash by their
    sizes: a size's hash does not move when the check learns n >= 3 from Range (n - 3)."""
    from marble_quantum.expand.scope import free_set
    from marble_quantum.types import check as K
    calls = Counter()

    def counted(name):
        original = getattr(K.Checker, name)

        def wrapper(self, e, scope):
            calls[(id(e), tuple(sorted(free_set(e) & scope.variables.keys())))] += 1
            return original(self, e, scope)
        return wrapper
    for name in dir(K.Checker):
        if not (name.startswith('check_') and name[len('check_'):][:1].isupper()):
            continue
        monkeypatch.setattr(K.Checker, name, counted(name))
    marble.check_source(f'param n\ndef h(x) = [x == 0]\n[| {body} | i, j : Range (2^(n*n - 3*n)) |]\n')
    assert calls
    assert [k for k, v in calls.items() if v > 1] == []


@pytest.mark.parametrize('typ', ['Range (2^(n*n - n - 1))', 'Range (6^(n*n - n - 6))', 'Range (2^((n - 10)^3) - 25)',
                                 'Range (3^(n*n - n - 3))', 'Range (2^(n*n - n - 1) * (n + 1))'])
def test_a_size_whose_domain_is_learned_checks_and_evaluates(typ):
    """The text of a size made when the domain was larger was not an index on the naturals (1/2 * 2^(n^2 - n))."""
    prog = marble.check_source(f'param n\n[| 1 | i, j : {typ} |]\n')
    assert prog.domain().minima['n'] >= 2
    prog.domain().check({'n': prog.domain().minima['n']})


def test_two_parameters_one_of_them_in_a_learned_exponent_check_evaluate_and_compile(tmp_path):
    src = ('param n\nparam m\n[| [i == j] | i, j : Range (2^(n*n - n - 1) * (m + 1))' + ' |]\n')
    prog = marble.check_source(src)
    assert prog.domain().positive_minima() == {'n': 2}
    assert marble.evaluate_with_doubles(prog, {'n': 2, 'm': 0}, {}).matrix.shape == (2, 2)
    # failing at 0, 1 and 5: the least value is the first gap's start, 2, which the emitted program carries, so the
    # compiler compares the types on the minima the checker did; 5 stays as written
    both = marble.check_source(src.replace(' |]\n', ' * Range ((n - 5)^2) |]\n'))
    assert both.domain().minima.get('n', 0) == 2 and both.domain().irregular


@pytest.mark.parametrize('typ, minimum', [('Range (3^n - 2^n - 1000)', None), ('Range ((4^n - n)^3)', None),
                                          ('Range (38 + n*n + 2^n + n - n*n*n)', None), ('Range ((20*n)^3 - 2^n)', None),
                                          ('Range (2^n * (4^22 - 2^n))', None),
                                          ('Range (2^(n - 3) - 5)', 6), ('Range (2^(n - 1) - 1)', 2), ('Range (2^(n - 1) - 3)', 3),
                                          ('Range (2^(2*n - 1) - 7)', 2), ('Range (4^(n - 2) - 3)', 3),
                                          ('Range (2^(n*n - 3*n) - 3)', 4)])
def test_a_constraint_the_decider_cannot_prove_stays_irregular_and_the_others_have_their_minimum(typ, minimum):
    """A search that meets a budget is 'undecided', never error[too-large]; and an exponent not yet known to be natural
    (2^(n - 3)) has its minimum."""
    domain_ = domain(typ)
    if minimum is None:
        assert domain_.irregular and domain_.minima.get('n', 0) >= 0
    else:
        assert domain_.minima['n'] == minimum


def test_a_process_has_no_meter_of_its_own():
    """Each check has its meter: a check that spends a lot leaves the next one its whole budget."""
    heavy = '[| 1 | i : Range ((n + m + 1)^60) * Range ((n + 2*m + 3)^60), j : Range 2 |]\n'
    for _ in range(2):
        marble.check_source('param n\nparam m\n' + heavy)
    prog = marble.check_source('param n\n[| 1 | i, j : Range (n + 1) * Range 2 |]\n')
    assert marble.evaluate_with_doubles(prog, {'n': 1}, {}) is not None


def test_a_refusal_is_at_the_size_that_met_it():
    for source in ('param a\nparam b\n[| 1 | i : Range ((a + b)^100000), j : Range 2 |]\n',
                   'param n\nparam m\nparam k\n[| 1 | i : Range ((n+m+k+1)^3000), j : Range 2 |]\n'):
        with pytest.raises(MarbleError) as e:
            marble.check_source(source)
        assert e.value.span is not None and e.value.code == 'too-large'


@pytest.mark.parametrize('typ, minimum', [('Range (n - {K})', lambda K: K + 1), ('Range ((n - {K})^3 + 1)', lambda K: K),
                                          ('Range (2^(n - {K}) - 5)', lambda K: K)])
def test_the_work_of_a_check_does_not_grow_with_the_values(typ, minimum):
    """Meter steps, never time: the constants 2^20, 2^60 and 2^100 cost the same to within the bits they have."""
    work = []
    for K in (2 ** 20, 2 ** 60, 2 ** 100):
        prog = marble.check_source('param n\n[| 1 | i, j : ' + typ.format(K=K) + ' |]\n')
        assert prog.domain().minima['n'] == minimum(K)
        work.append(prog.domain().world.work())
    assert work[1] <= 5 * work[0] + 64 and work[2] <= 5 * work[0] + 64, work


def test_a_size_past_the_budget_is_a_refusal_with_marble_maths_site():
    """A power past the nodes budget is marble_math's refusal, its site and resource kept; a constant past any number is
    no refusal: marble_math keeps it in the exponent, so 2^((n - 3)^20) holds no number of 3^20 bits."""
    with pytest.raises(MarbleError) as e:
        marble.check_source('param a\nparam b\n[| 1 | i : Range ((a + b)^100000), j : Range 2 |]\n')
    assert e.value.code == 'too-large' and e.value.resource == 'value_size' and e.value.site.startswith('math.')
    assert marble.check_source('param n >= 0\n[| [i == j] | i, j : Range (2^((n - 3)^20)) |]\n').domain().minima == {'n': 0}


@pytest.mark.parametrize('terms', [1, 2, 3])
def test_size_text_reports_its_own_limit(terms):
    for limit in (terms - 1, terms, terms + 1):
        world = World(math.Budget(text_size=limit))
        polynomial = world.parameter('a')
        for name in ('b', 'c')[:terms - 1]:
            polynomial = polynomial + world.parameter(name)
        if limit < terms:
            with pytest.raises(MarbleError) as refused:
                world.size(polynomial)
            error = refused.value
            assert (error.code, error.site, error.resource, error.allowed) == ('too-large', 'fe.text', 'text_size', limit)
        else:
            assert size_text(world.size(polynomial)) == ' + '.join(('a', 'b', 'c')[:terms])


def test_the_name_a_ceiling_is_kept_under_is_not_a_parameter_name():
    with pytest.raises(MarbleError) as e:
        marble.check_source('param Bits__ceil_log2__0\n[| 1 | i, j : Range Bits__ceil_log2__0 |]\n')
    assert e.value.code == 'def' and 'reserved' in e.value.message


def test_sizes_are_compared_on_the_domain_the_check_has_learned():
    """2^(n - 3) * 8 is 2^n once the program has said n >= 3 (its exponent's constraint): the types are equal.
    """
    marble.check_source('param n\ndef A = [| 1 | i, j : Range (2^(n - 3) * 8) |]\ndef B = [| 1 | i, j : Qubits n |]\nA @ B\n')
    marble.check_source('param n >= 3\ndef A = [| 1 | i, j : Range (2^(n - 3) * 8) |]\ndef B = [| 1 | i, j : Qubits n |]\nA @ B\n')
    with pytest.raises(MarbleError):      # not where nothing says n >= 3 (a Range of another size)
        marble.check_source('param n\ndef A = [| 1 | i, j : Range (2^n + 1) |]\ndef B = [| 1 | i, j : Qubits n |]\nA @ B\n')


def test_a_value_outside_the_domain_is_evaluated_for_the_domain_check():
    domain_ = domain('Range (n - 3)')
    with pytest.raises(MarbleError) as e:
        domain_.check({'n': 2})
    assert e.value.code == 'domain'
