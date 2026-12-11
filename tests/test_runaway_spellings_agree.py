"""Equivalent spellings of the nested products give the same frontier alphas: the sum's operands swapped, `1 *`,
`+ 0 *`, the products named by definitions, all at N = 4, three deep. The least is derived by hand: with a = α(U) = N
(the triangle as N shifts), a product's α is the product of its operands' and a sum's the sum, so
a(a + a(a + a(a + a))) = a² + a³ + 2a⁴ = 592 at a = 4. It catches a reader that keys on the order of ids or on how
a value was spelled (what checks make is numbered apart, and per-term answers are kept by scope)."""
import pytest

from simulated import report

H = 'param N >= 2\ndef U = [| [i <= j] | i, j : Range N |]\n'
PLAIN = 'U @ (U + U @ (U + U @ (U + U)))'
SPELLINGS = {
    'sum swapped': 'U @ (U @ (U @ (U + U) + U) + U)',
    'times one': 'U @ (U + U @ (U + U @ (U + 1 * U)))',
    'plus zero': 'U @ (U + U @ (U + U @ (U + U + 0 * U)))',
    'definitions': None,
}


def source(name):
    if name == 'definitions':
        return H + 'def V0 = U\ndef V1 = U @ (U + V0)\ndef V2 = U @ (U + V1)\ndef V3 = U @ (U + V2)\nV3\n'
    return H + SPELLINGS[name] + '\n'


def alphas(text):
    return sorted({m['alpha']['at'][0] for m in report(text, {'N': 4})['frontier']}, key=int)


@pytest.mark.parametrize('name', SPELLINGS)
def test_a_spelling_prices_what_the_plain_program_prices(name):
    plain = alphas(H + PLAIN + '\n')
    assert plain[0] == '592', plain
    assert alphas(source(name)) == plain
