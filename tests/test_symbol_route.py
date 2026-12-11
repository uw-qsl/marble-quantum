"""The symbol route: the eval's periodic stencils at their sizes, each
compiled alone, at α = sup |ĉ| exactly; and a budget that ends the candidate, not the compilation."""
import json
from pathlib import Path

import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import marble_quantum as marble
from marble_quantum._native import compiler, math as native_math
from marble_quantum.syntax import core_mlir

ROOT = Path(__file__).resolve().parent.parent
PROGRAMS = ROOT / 'eval' / 'programs'
SYMBOL = 'symbol⟨circulant⟩'

# (file, consts, sizes, α, whether the symbol route reaches that α there: a frontier member at the headline's α)
CASES = [
    ('advection_diffusion_periodic.mb', {'a': '4', 'b': '1'}, [0, 1, 2, 3, 8], '4.618802154', True),  # 8/√3
    ('first_derivative_order4_periodic.mb', {}, [1, 2, 3, 8], '1.372221980', True),  # cos t = 1 − √6/2
    ('first_derivative_order6_periodic.mb', {}, [1, 2, 3, 8], '1.585978396', True),  # a cubic's root
    # 16/3 = Σ|c| = σ₁ at every n ≥ 1; the sum of the shifts ties it, and with the cyclic shifts under the sum's
    # controls folded it is the cheaper (T + R) from n = 8, the symbol a member beside it
    ('second_derivative_order4_periodic.mb', {}, [1, 2, 3, 8], '5.333333333', True),
    ('second_derivative_order4_periodic.mb', {}, [64, 100], '5.333333333', False),
]


def frontier_at(name, consts, n, budget=None):
    text = core_mlir.program(marble.check_file(PROGRAMS / name))
    report, _, _, failed = compiler.compile(text, {'n': [str(n)]}, consts, False, False, False,
                                            *([budget] if budget else []))
    assert not failed
    return json.loads(report)['frontier']


def compile_at(name, consts, n, budget=None):
    return frontier_at(name, consts, n, budget)[0]


@pytest.mark.parametrize('name, consts, sizes, alpha, symbol', CASES, ids=[f'{c[0]}:{c[2]}' for c in CASES])
def test_the_eval_stencils_at_their_supremum(name, consts, sizes, alpha, symbol):
    for n in sizes:
        frontier = frontier_at(name, consts, n)
        head = frontier[0]
        assert head['alpha']['decimal'][0] == alpha, (name, n)
        if symbol:
            assert any(f['realization'] == SYMBOL and f['alpha']['decimal'][0] == alpha for f in frontier), (name, n)
        else:
            assert head['realization'] != SYMBOL, (name, n)
        assert head['efficient'] and head['alphaPolylog']['verdict'] == 'yes'
        lo, hi = head['lo']['decimal'][0], head['hi']['decimal'][0]
        assert lo == 'unknown' or float(hi) >= float(lo)  # α never crosses a lower bound of σ₁


def test_the_exact_norm_of_the_second_derivative():
    head = compile_at('second_derivative_order4_periodic.mb', {}, 1)
    assert head['alpha']['expression'] == '16/3'
    assert head['ratio']['high'][0] == '1.000000000'  # α = lo = σ₁ at n = 1


def test_a_budget_ends_the_candidate_not_the_compilation():
    name, consts = 'advection_diffusion_periodic.mb', {'a': '4', 'b': '1'}
    # Find a construction allowance that cuts the symbol route's proof. The sum of the shifts
    # still fits immediately below that boundary, with its independent bound Σ|c| = 6.
    roomy = native_math.Budget()
    assert compile_at(name, consts, 3, roomy)['realization'] == SYMBOL
    cut, enough = 0, roomy.attempt_steps
    while enough - cut > 1:
        middle = (cut + enough) // 2
        head = compile_at(name, consts, 3, native_math.Budget(attempt_steps=middle))
        if head['realization'] == SYMBOL:
            enough = middle
        else:
            cut = middle
    head = compile_at(name, consts, 3, native_math.Budget(attempt_steps=cut))
    assert head['realization'] != SYMBOL and head['alpha']['decimal'][0] == '6.000000000'
