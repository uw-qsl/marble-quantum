"""pow refuses over its budget: for random polynomials and
exponents, pow returns error.budget_exceeded exactly when the expansion has more terms than the budget, which sympy
counts independently.
"""
import sympy
from hypothesis import assume, given, strategies as st

from marble_quantum._native import math
from mathgen import SYMBOLS, build, expand, polynomials, to_sympy


@given(polynomials(depth=2, powers=False), st.integers(2, 9), st.integers(1, 400))
def test_pow_refuses_over_its_budget(tree, k, budget):
    built = build(math.Context(), tree)
    # the budget is the Context's: p is read into it, and the result, within it, prints within the text budget, which
    # follows nodes (a polynomial's text counts its terms)
    ctx = math.Context(budget=math.Budget(value_size=budget))
    p = ctx.parse(str(built))
    assume(not isinstance(p, math.Error))  # p alone past the budget
    expansion = expand(to_sympy(tree) ** k)
    terms = len(sympy.Add.make_args(expansion)) if expansion != 0 else 0
    result = ctx.pow(p, k)
    if terms > budget:
        assert isinstance(result, math.Error) and result.code == math.ErrorCode.budget_exceeded, (str(p), k, terms)
    else:
        assert not isinstance(result, math.Error), (str(p), k, terms, result)
        assert len(result.terms()) == terms
        assert expand(sympy.sympify(str(result).replace('^', '**'), locals=dict(SYMBOLS)) - expansion) == 0
