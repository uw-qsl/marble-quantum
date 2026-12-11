"""The text form and the canonical order.

- For random expressions, parsing their text gives the polynomial built through the API; printing it gives the
  canonical text; and parsing that gives the same id.
- Order independence: the same polynomials built in shuffled orders, in Contexts whose ids differ, have identical text.
"""
import random

from hypothesis import given, strategies as st

from marble_quantum._native import math
from mathgen import ALL_BASES, PARAMS, build, index_expressions, polynomials, to_text


def built(ctx, tree):
    try:
        p = build(ctx, tree)
    except ValueError as error:  # an integer power at a negative exponent: a fraction, no integer (the numbers convention)
        assert 'a fraction' in str(error), error
        return None
    return None if isinstance(p, math.Error) else p


@given(st.one_of(index_expressions(), polynomials(bases=ALL_BASES)))
def test_reading_printing_reading(tree):
    ctx = math.Context()
    try:
        p = built(ctx, tree)
    except TypeError:  # an Error value (over the budget) met an operator while building
        return
    if p is None:
        return
    read = ctx.parse(to_text(tree))
    assert read == p, (to_text(tree), str(read), str(p))
    text = str(p)
    again = ctx.parse(text)
    assert again == p, (text, str(again))
    assert str(again) == text


@given(st.lists(st.one_of(polynomials(bases=ALL_BASES), index_expressions()), min_size=2, max_size=6),
       st.randoms(use_true_random=False))
def test_order_independence(trees, rng):
    first = math.Context()
    second = math.Context()
    for name in reversed(PARAMS):  # create symbols in another order first, so that the ids differ
        second.param(name)
        second.var(name.lower())
    texts = {}
    for k, tree in enumerate(trees):
        try:
            p = built(first, tree)
        except TypeError:
            continue
        if p is not None:
            texts[k] = str(p)
    order = list(range(len(trees)))
    rng.shuffle(order)
    for k in order:
        if k in texts:
            assert str(built(second, trees[k])) == texts[k]
