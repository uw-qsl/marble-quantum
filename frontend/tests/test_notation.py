"""Notation the expansion rewrites: bit, !=, >, >=, multi-index lookups and binder lists; and names used as
what they are not."""
import pytest

from marble_quantum.syntax import ast as A
from marble_quantum.syntax.parser import parse_expr
from test_expand import def_err, result


@pytest.mark.parametrize('src,want', [
    ('[bit(i, k) == 1]', '[(i >> k) & 1 == 1]'),
    ('[i != j]', '[not (i == j)]'),
    ('[i > j]', '[j < i]'),
    ('[i >= j]', '[j <= i]'),
])
def test_operator_notation(src, want):
    r = result(f'param k\n[| {src} | i, j : Range 2 |]\n')
    assert r.body == parse_expr(want)


def test_multi_index_lookup_becomes_a_tuple():
    r = result('table t : Range 2 * Range 2 -> Value = (1, 2, 3, 4)\n[| t[i, j] | i, j : Range 2 |]\n')
    assert r.body == A.Lookup('t', (A.Tuple((A.Name('i'), A.Name('j'))),))


def test_binder_lists_nest():
    r = result('param L\n[| sum s : Range 2, x, y : Range L. 1 | i, j : Range 2 |]\n')
    assert r.body == parse_expr('sum s : Range 2. sum x : Range L. sum y : Range L. 1')


def test_wrong_kinds_of_names():
    def_err('table t : Range 2 -> Value = (1, 2)\n[| t | i, j : Range 2 |]\n', code='type')
    def_err('param n\n[| n[0] | i, j : Range 2 |]\n', code='type')
    def_err('table t : Range 2 -> Value = (1, 2)\n[| t(i) | i, j : Range 2 |]\n')
    def_err('def f(t) = t[0]\n[| 1 | i, j : Range 2 |]\n', code='type')
    def_err('param n\n[| 1 | i, j : n |]\n', code='type')
