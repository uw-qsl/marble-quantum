"""One value, one form: a quotient of powers of one base is one power where normalization writes formulas (Written.h),
the base proved nonzero on the scope by range analysis. `[i == j] * 2 * (i + 1)^512 / (i + 1)^512`, if never
cancelled, has a per-value loader of α = 2·16^512 for the matrix 2·I as its frontier, after 125,678 steps, most of them
the certificate's witness pushed through the 512-fold product, while `2 * ((i + 1)^512 / (i + 1)^512)`
is diagonal⟨identity⟩, α 2, in 79 steps, by its closed quotient's canonical form. Likewise `3 * (i + 1)^9 / (i + 1)^8`
would be a loader of α 2·10^11 for 3·diag(i + 1), whose α is 48.

Each pair spells one value two ways and is compared with itself only, at two exponents far apart: the same normal form
and the same frontier, both compiled within four times the second spelling's steps (an optional candidate's share is
taken from that allowance, so both are held to it), so that a regression is refused at once. A base that may be 0
keeps its quotient: x^a / x^b at x = 0 is 0 (s / 0 = 0), not x^(a - b)."""
import json

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir

EXPONENTS = (8, 512)
POINT = {'n': 4}


def diagonal(weight: str) -> str:
    return f'param n\n[| [i == j] * {weight} | i, j : Qubits n |]\n'


def core(source: str) -> str:
    return core_mlir.program(marble.check_source(source))


def compiled(source: str, steps: int | None = None) -> tuple[int, list]:
    """The steps and the frontier (headline, realization, alpha) at POINT, lowering off; under `steps` as the
    compilation's and each attempt's allowance where given."""
    budget = None
    if steps is not None:
        budget = math.Budget()
        budget.compilation_steps = steps
        budget.attempt_steps = steps
    text, _, _, _ = compiler.compile(core(source), {p: [str(v)] for p, v in POINT.items()}, {}, False, False, False,
                                     budget)
    report = json.loads(text)
    frontier = [(m.get('headline'), m['realization'], m['alpha']['decimal']) for m in report['frontier']]
    return report['work']['steps'], frontier


def normal(source: str) -> str:
    return compiler.normalize(core(source), {p: str(v) for p, v in POINT.items()})


PAIRS = {  # the value as a flat quotient of powers, and as what it equals
    'equal powers, and the same quotient in parentheses':
        lambda k: (f'2 * (i + 1)^{k} / (i + 1)^{k}', f'2 * ((i + 1)^{k} / (i + 1)^{k})'),
    'one power more above': lambda k: (f'3 * (i + 1)^{k + 1} / (i + 1)^{k}', '3 * (i + 1)'),
    'one power below': lambda k: (f'2 * (i + 1)^{2 * k} / (i + 1)', f'2 * (i + 1)^{2 * k - 1}'),
}


@pytest.mark.parametrize('k', EXPONENTS)
@pytest.mark.parametrize('name', PAIRS)
def test_a_quotient_of_powers_costs_what_the_power_it_equals_costs(name, k):
    flat, equal = (diagonal(w) for w in PAIRS[name](k))
    assert normal(flat) == normal(equal)
    allowance = 4 * compiled(equal)[0]
    _, equal_frontier = compiled(equal, allowance)
    try:
        _, flat_frontier = compiled(flat, allowance)
    except compiler.CompilerError as error:
        pytest.fail(f'the quotient refused within four times its value\'s steps ({allowance}): {str(error)[:300]}')
    assert flat_frontier == equal_frontier


def test_a_base_that_may_be_zero_keeps_its_quotient():
    """i - 1 is 0 at i = 1, where (i - 1)^3 / (i - 1)^3 is 0, not 1: the quotient is not cancelled."""
    assert ' / ' in normal(diagonal('2 * (i - 1)^3 / (i - 1)^3'))
