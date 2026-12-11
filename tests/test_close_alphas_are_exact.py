"""Close α values are kept apart and equal ones found equal, exactly: selection interns each α by its exact order
(Selector::interned, ValueOrder.h), so two values a double cannot separate (2^-70 apart, past 2^53, past the double range, below the
subnormals) must still be priced as themselves.

Generator: diagonals and products whose α are derived by hand, written so that candidates' α differ by 2^-60 or 2^-70
or sit past the doubles' range; each frontier α must equal its derived value exactly, and every member of the
frontier must carry one of the derived values. It catches an interning that merges two close values (a member
priced at its neighbour's α) or drops one."""
from fractions import Fraction

import pytest

from simulated import report

V = 'param N >= 2\ndef V = [| [i == j] * (i + 1) | i, j : Range N |]\n'
TWO70 = Fraction(1, 2 ** 70)

# (source, size N, derived α at N as an exact string the report writes, or a Fraction)
CASES = [
    pytest.param(V + '(1 + 1/2^70) * V + V\n', 4, (2 + TWO70) * 4, id='2^-70 above a sum of two'),
    pytest.param(V + '(1 + 1/2^70) * V + (1 - 1/2^70) * V\n', 4, Fraction(8), id='2^-70 either side cancels'),
    pytest.param(V + 'V @ ((1 + 1/2^60) * V) + V @ V\n', 4, (2 + Fraction(1, 2 ** 60)) * 16, id='a product 2^-60 off'),
    pytest.param(V + 'V + (1/3) * V + (1/7) * V\n', 2 ** 70, Fraction(31, 21) * 2 ** 70, id='thirds and sevenths past 2^53'),
    pytest.param('param N >= 2\n[| [i == j] / N^2 | i, j : Range N |]\n', 2 ** 600, Fraction(1, 2 ** 1200),
                 id='below the subnormals'),
    pytest.param(V + 'sqrt(2) * V + (sqrt(2) + 1/2^70) * V\n', 4, '1/295147905179352825856 + 8 * sqrt(2)',
                 id='two irrational coefficients 2^-70 apart'),
]


def value(text):
    """An exact rational the report writes (`a/b`, `1 / b^2`), evaluated exactly."""
    import ast
    import operator
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.Pow: operator.pow}

    def walk(node):
        if isinstance(node, ast.Constant):
            return Fraction(node.value)
        if isinstance(node, ast.BinOp):
            return ops[type(node.op)](walk(node.left), walk(node.right))
        raise ValueError(text)
    return walk(ast.parse(text.replace('^', '**'), mode='eval').body)


@pytest.mark.parametrize('source, n, alpha', CASES)
def test_each_alpha_is_its_derived_value(source, n, alpha):
    got = report(source, {'N': n})
    members = got['frontier']
    assert members, got
    for member in members:
        at = member['alpha']['at'][0]
        if isinstance(alpha, str):
            assert at == alpha, (member['realization'], at, alpha)
        else:
            assert value(at) == alpha, (member['realization'], at, alpha)
