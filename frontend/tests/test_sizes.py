"""Sizes, canonical forms, the domain and the inferred minima."""
import pytest

import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import core_mlir
from marble_quantum.syntax.parser import parse_expr
from marble_quantum.types.axes import fixed_axes
from marble_quantum.types.rtypes import show
from marble_quantum.types.domain import Constraint, compute_domain
from marble_quantum.types.size import Size
from marble_quantum.types.sizes import parameter_size, sizes_equal, size_text, to_size, exponent_of_two
from helpers import DECLS, chk, fails

n, L, a, b = (parameter_size(x) for x in 'nLab')


def size(text: str) -> Size:
    return to_size(parse_expr(text), lambda name: 'param').size


@pytest.mark.parametrize('x,y', [
    ('2^(n + 1)', '2 * 2^n'), ('4^n', '2^(2 * n)'), ('6^n', '2^n * 3^n'), ('2 * L * L', 'L * 2 * L'),
    ('(n + 1) * (n - 1)', 'n * n - 1'), ('2^(n + 1) - 1', '2 * 2^n - 1'), ('8^n', '2^n * 4^n'), ('1^n', '1'),
    ('2^n * 2^n', '4^n'), ('2^(2 * L * L)', '4^(L * L)'),
    ('(n + 1)^2', 'n * n + 2 * n + 1'), ('(2^n)^2', '4^n'), ('(n - 1)^3 + 1', 'n^3 - 3 * n^2 + 3 * n'),
])
def test_equal_sizes(x, y):
    assert sizes_equal(size(x), size(y))
    assert size(x) == size(y)  # the canonical forms are identical


@pytest.mark.parametrize('x,y', [('2^n', 'n * n'), ('n + 1', 'n'), ('2^(n + 1)', '2^n + 1'), ('3^n', '2^n')])
def test_different_sizes(x, y):
    assert not sizes_equal(size(x), size(y))


def test_canonical_form_rewrites_composite_bases():
    assert size('4^n') == 2 ** (2 * n)
    assert size('12^n') == 2 ** (2 * n) * 3 ** n


def test_exponents_are_recorded():
    res = to_size(parse_expr('2^(n - 1) + 3^L'), lambda name: 'param')
    assert [e for e, _, _ in res.exponents] == [n - 1, L]  # canonical
    res = to_size(parse_expr('2^((n - 1)^2)'), lambda name: 'param')
    assert [(e, w) for e, _, w in res.exponents] == [(n * n - 2 * n + 1, (n - 1)**2)]  # and as written


def test_size_text():
    for text in ['n', 'n - 1', '2 * L * L', '2^n', '2^(n + 1) - 1', '3^n', 'a * b']:
        assert sizes_equal(size(size_text(size(text))), size(text))
    assert exponent_of_two(size('2^(n + 1)')) == n + 1
    assert exponent_of_two(size('2^(2 * L * L)')) == 2 * L ** 2
    assert exponent_of_two(size('3 * 2^n')) is None


# ---------------------------------------------------------------- the domain

def minima(text: str):
    return marble.check_source(text).domain()


@pytest.mark.parametrize('decl,typ,want', [
    ('param L', 'Range L', {'L': 1}),
    ('param n', 'Range (n - 1)', {'n': 2}),
    ('param L', 'Qubits (2 * L * L)', {}),
    ('param n', 'Qubits (n - 1)', {'n': 1}),
    ('param n', 'Range (2^n - 1)', {'n': 1}),
    ('param n', 'Range (n * n - 3)', {'n': 2}),
    ('param n >= 3', 'Range (n - 1)', {'n': 3}),
    ('param n >= 1', 'Range (n - 4)', {'n': 5}),
    ('param n', 'Range 3', {}),
    # A positive literal times parameters, each to a positive power, is at least 1
    # only where each of them is
    ('param m, n', 'Range (m * n)', {'m': 1, 'n': 1}),
    ('param m, n', 'Range (2 * m^2 * n)', {'m': 1, 'n': 1}),
    ('param m\nparam n >= 3', 'Range (m * n)', {'m': 1, 'n': 3}),
    ('param m, n', 'Range m * Range (m * n)', {'m': 1, 'n': 1}),
    ('param m, n', 'Range (m + n)', {}),
    ('param m, n', 'Range (m * n + 1)', {}),
    ('param d, L', 'Range (d^L)', {}),
])
def test_inferred_minima(decl, typ, want):
    assert minima(f'{decl}\n[| 1 | i, j : {typ} |]\n').positive_minima() == want


def test_unused_definition_adds_nothing():
    d = minima('param n\ndef A = [| 1 | i, j : Range (n - 5) |]\n[| 1 | i, j : Qubits n |]\n')
    assert d.positive_minima() == {}


def test_a_product_size_is_implied_by_its_minima():
    """Range (m * n) gives m, n >= 1, which imply m * n >= 1: no constraint is left as written."""
    d = minima('param m, n\n[| 1 | i, j : Range (m * n) |]\n')
    assert d.irregular == () and d.describe() == 'm >= 1, n >= 1'


@pytest.mark.parametrize('expr, bound, kept', [
    # e >= k gives each factor the minimum 1 for any k >= 1, but the minima imply e >= k only where k is at most e's literal
    ('m * n', 1, False), ('m * n', 2, True), ('m * n', 4, True),
    ('2 * m * n', 1, False), ('2 * m * n', 2, False), ('2 * m * n', 3, True),
    ('3 * m^2 * n', 3, False), ('3 * m^2 * n', 4, True),
])
def test_a_product_constraint_is_kept_past_its_literal(expr, bound, kept):
    """m, n >= 1 imply m * n >= 1 and no more, so m * n >= 4 (Range (m * n - 3)) is still
    a constraint of the domain, wherever it comes from; the minima themselves are right for any k >= 1."""
    c = Constraint(to_size(parse_expr(expr), lambda name: 'param').size, bound, 'test')
    d = compute_domain(('m', 'n'), (c,))
    assert d.minima == {'m': 1, 'n': 1}
    assert (d.irregular == (c,)) is kept and (d.irregular == ()) is not kept
    assert (c.text() in d.describe()) is kept


@pytest.mark.parametrize('typ, text', [
    ('Range (m * n - 3)', 'm * n - 3 >= 1'),
    ('Range (2 * m * n - 3)', '2 * m * n - 3 >= 1'),
    ('Range (m * n - 1)', 'm * n - 1 >= 1'),
    ('Range (3 * m * m * n - 5)', '3 * n * m * m - 5 >= 1'),
])
def test_a_product_size_less_a_constant_keeps_its_constraint(typ, text):
    """Range (m * n - 3) needs m * n >= 4, which m, n >= 1 do not give: the constraint is reported as written, with the
    minima of the other sizes (Range (m * n) is in the program too), and the evaluator refuses the values it excludes."""
    prog = marble.check_source(f'param m, n\n[| 1 | i : Range (m * n), j : {typ} |]\n')
    d = prog.domain()
    assert d.minima == {'m': 1, 'n': 1} and [c.text() for c in d.irregular] == [text]
    assert d.describe() == f'm >= 1, n >= 1, {text}'
    with pytest.raises(MarbleError) as refused:
        marble.evaluate_with_doubles(prog, {'m': 1, 'n': 1})
    assert refused.value.code == 'domain' and text in refused.value.message
    marble.evaluate_with_doubles(prog, {'m': 2, 'n': 4})
    alone = marble.check_source(f'param m, n\n[| 1 | i, j : {typ} |]\n').domain()
    assert alone.positive_minima() == {} and [c.text() for c in alone.irregular] == [text]


def test_multivariate_constraint_is_reported_as_written():
    d = minima('param a, b\n[| 1 | i, j : Range (a - b) |]\n')
    assert [c.text() for c in d.irregular] == ['a - b >= 1']
    assert 'a - b >= 1' in d.describe()


def test_domain_check():
    prog = marble.check_source('param n\n[| 1 | i, j : Range (n - 1) |]\n')
    with pytest.raises(MarbleError) as e:
        prog.domain().check({'n': 1})
    assert e.value.code == 'domain' and 'Range (n - 1)' in e.value.message
    prog.domain().check({'n': 2})
    with pytest.raises(MarbleError) as e:
        prog.domain().check({'n': -1})
    assert e.value.code == 'domain'


def test_domain_error_names_its_origin_in_a_library():
    prog = marble.check_source('param n\nuse pauli(Range n)\nZ(0)\n')
    with pytest.raises(MarbleError) as e:
        marble.evaluate_with_doubles(prog, {'n': 0})
    assert e.value.code == 'domain'
    assert e.value.span is not None


@pytest.mark.parametrize('typ, fixed', [('Range 3', True), ('Qubits 100', True), ('Range (n - n + 3)', True),
                                        ('Range n', False), ('Qubits n', False)])
def test_fixed_and_parametric_axes(typ, fixed):
    """An axis is fixed when its canonical size mentions no parameter, however it is written."""
    ty = marble.check_source(f'param n\n[| 1 | i : {typ}, j : Range 2 |]').result_type
    assert fixed_axes(ty.out) == (fixed,) and fixed_axes(ty.inp) == (True,)


@pytest.mark.parametrize('size', ['t', 'k', '(n mod 2)', '(n div 2)', '(1 << n)', '(-n)', '(2^(2^n))', '(n^(2^n))',
                                  '(t^n)', '(0.5)', '(n / 2)', 'vel', '0', '(1 - 1)', '(2^(0 - 1))',
                                  '((n - 1)^n)', '((n + 1)^(0 - 1))', '((n + 1)^(1 + 1))', '((t + 1)^2)'])
def test_not_a_size(size):
    fails(f'{DECLS}sum k : Range 3. [| 1 | i, j : Range {size} |]\n')


@pytest.mark.parametrize('size', ['n', '(n + 1)', '(2 * n * n)', '(2^n)', '(2^(n + 1) - 1)', '(3^n)', '(2^(n * n))',
                                  '(n^2)', '(n^(n + 1))', '(2^(2 * n^2))', '(2^(n^3 + n))', '(n^(n^2))',
                                  '((n - 1)^3 + 1)', '((n + 1)^2)', '((2^n + 1)^2)', '((n + 1)^500)'])
def test_sizes(size):
    chk(f'param n\n[| 1 | i, j : Range {size} |]\n')


def test_a_power_in_a_sizes_exponent_is_a_polynomials():
    """Sizes (types and semantics): c^m with m a polynomial in the parameters, so 2^(2 * L^2) is one, as 2^(2 * L * L),
    which normalization's index maps write;
    an exponent of the exponent that is not a whole number, or not a literal, is not a polynomial."""
    a = to_size(parse_expr('2^(2 * n^2)'), lambda name: 'param').size
    b = to_size(parse_expr('2^(2 * n * n)'), lambda name: 'param').size
    assert sizes_equal(a, b)
    for size in ('(2^(n^n))', '(2^(n^(1/2)))', '(2^(n^(0 - 1)))'):
        fails(f'{DECLS}sum k : Range 3. [| 1 | i, j : Range {size} |]\n')


def test_a_size_to_a_literal_power_is_a_size_and_its_constraint_is_solved_as_written():
    """s^k is a size, for a size s and a whole-number literal k, so normalization's
    index-map extraction writes the width (n - 1)^500 + 1 and not its 501 terms. Its domain constraint is solved as
    written, not expanded
    """
    prog = marble.check_source('param n\n[| 1 | i : Range ((n - 1)^3 + 1), j : Range 2 |]\n')
    assert prog.domain().minima == {'n': 1}  # (n - 1)^3 + 1 >= 1: n >= 1
    prog = marble.check_source('param n >= 1\n[| 1 | i : Range ((n - 1)^500 + 1), j : Range 2 |]\n')
    (kept,) = [c for c in prog.constraints if '500' in c.text()]
    assert kept.text() == '(n - 1)^500 + 1 >= 1', kept.text()  # (n - 1)^500 and 1: not the expansion
    assert to_size(parse_expr('(n - 1)^500 + 1'), lambda name: 'param').size.polynomial.degree() == 500


@pytest.mark.parametrize('k', [3, 100, 500, 1000])
def test_a_size_to_a_literal_power_prints_as_written(k):
    """The type of Range ((n - 1)^k + 1) printed expanded, and past the compiler's
    nesting and nodes limits from k = 400. A Range keeps the size as written beside its canonical form, and prints that."""
    prog = marble.check_source(f'param n >= 0\n[| [i == j] | i, j : Range ((n - 1)^{k} + 1) |]\n')
    assert f'Range ((n - 1)^{k} + 1)' in show(prog.result_type.out).replace(' ^ ', '^')
    assert len(core_mlir.program(prog)) < 400


def test_a_power_of_a_size_past_the_budget_is_refused_as_marble_math_refuses_it():
    """2^((n - 3)^20) multiplied out 2^(3^20), a number of 3.5 billion bits.
    marble_math keeps a power's constant in its exponent, so the size is no number and no refusal, at
    every k, an odd k's domain from its exponent (n >= 3 where (n - 3)^21 >= 0). A power whose expansion has more than
    Budget::value_size terms is refused (C(t + k - 1, k), as marble_math counts it), in the front end as in the compiler."""
    for k, least in ((8, 0), (14, 0), (20, 0), (21, 3), (50, 0), (1000, 0)):
        source = f'param n >= 0\n[| [i == j] | i, j : Range (2^((n - 3)^{k})) |]\n'
        assert marble.check_source(source).domain().minima == {'n': least}, k
    with pytest.raises(MarbleError, match='terms'):
        marble.check_source('param a\nparam b\n[| 1 | i : Range ((a + b)^100000), j : Range 2 |]\n')
    marble.check_source('param a\nparam b\n[| 1 | i : Range ((a + b)^300 + 1), j : Range 2 |]\n')
