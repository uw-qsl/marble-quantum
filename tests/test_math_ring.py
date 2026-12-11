"""Ring laws and canonical equality against sympy's expand.

For random polynomials without opaque symbols: every ring law holds as equality of ids; the library's result equals
sympy's expansion; and two polynomials are one id exactly when sympy's expansion of their difference is 0.
"""
from hypothesis import given, strategies as st

from marble_quantum._native import math
from mathgen import build, expand, poly_to_sympy, polynomials, to_sympy


def agrees_with_sympy(poly, tree):
    return expand(poly_to_sympy(str(poly)) - to_sympy(tree)) == 0


@given(polynomials(), polynomials(), polynomials())
def test_ring_laws(a, b, c):
    ctx = math.Context()
    x, y, z = build(ctx, a), build(ctx, b), build(ctx, c)
    zero, one = ctx.constant(0), ctx.constant(1)
    assert x + y == y + x
    assert (x + y) + z == x + (y + z)
    assert x * y == y * x
    assert (x * y) * z == x * (y * z)
    assert x * (y + z) == x * y + x * z
    assert x - x == zero and x + zero == x and x * one == x and x * zero == zero
    assert -(-x) == x and x - y == x + (-y)
    for tree, poly in ((a, x), (b, y), (c, z)):
        assert agrees_with_sympy(poly, tree), (tree, str(poly))
    assert agrees_with_sympy(x * (y + z), ('mul', a, ('add', b, c)))


def equivalent(tree, k):
    """A different tree with the same value, by an identity chosen by k."""
    choice = k % 5
    if choice == 0:
        return ('sub', ('add', tree, ('param', 'N')), ('param', 'N'))
    if choice == 1:
        return ('add', ('mul', tree, ('int', 3)), ('mul', ('int', -2), tree))
    if choice == 2:
        return ('mul', ('powk', tree, 1), ('powk', ('param', 'M'), 0))
    if choice == 3 and tree[0] == 'mul' and tree[2][0] == 'add':  # distribute
        return ('add', ('mul', tree[1], tree[2][1]), ('mul', tree[1], tree[2][2]))
    if choice == 4 and tree[0] == 'power' and tree[2][0] == 'add' and tree[2][2][1] >= 1 and isinstance(tree[1], int):
        lower = ('add', tree[2][1], ('int', tree[2][2][1] - 1))  # c^(e + d) = c * c^(e + d - 1)
        return ('mul', ('int', tree[1]), ('power', tree[1], lower))
    return ('neg', ('neg', tree))


@given(polynomials(), polynomials(), st.integers(0, 4))
def test_one_id_exactly_when_equal(a, b, k):
    ctx = math.Context()
    x, y, x2 = build(ctx, a), build(ctx, b), build(ctx, equivalent(a, k))
    assert x == x2, (a, str(x), str(x2))
    assert (x == y) == (expand(to_sympy(a) - to_sympy(b)) == 0), (str(x), str(y))
