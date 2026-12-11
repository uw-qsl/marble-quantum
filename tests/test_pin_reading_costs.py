"""A factor read at a pin is charged no more than the factor as written.

Under a pin [x = r] of a row or column axis x, Queries::factorsOf reads a factor that names x at x = r, and where it
then reads no index writes it closed, for constant extraction to take out. That is the same matrix, and as a cost it
is no more than the factor's own wherever the pin holds at some point: the closed value is then a value the factor
takes on the product's support. Where the pin holds nowhere at a size (its value outside the axis's range: [j = 2] on
j : Range (N + 1) at N = 1) the product is the zero matrix there, and a value taken at a point the axis never reaches
was charged against it: (1/2)·[j = 2]·(sum i : Range 2. i + j) at N = 1 had least alpha 5/2 where the factor as
written gives 3/2 sqrt 2. So factors are read at a pin only where it holds at a witness point at every size the
compile allows (Queries::pinHoldsSomewhere).

The class (least alpha with the reading against the build without it):
products w·[x = r]·f with r outside the axis's range at the least size (a constant at or past the extent, a shift
past it), on square and unequal extents, f a sum binding another index, a conditional, a quotient, an index expression
or an order bracket, each compiled at the least size, where the pin holds nowhere, and at N = 3, where it holds. The
property: least alpha is no more than the build without the reading reached (pin_reading_costs_base.json, written
by that build: exact numbers, the same on every platform; a later change that lowers one leaves the test green). The
same entry with the pin written as two orders is no reference: the build without the reading itself charges
[j == 2]·(if j < 3 then ...) 9 where the two orders give 3, a difference of spellings older than the reading. Plus
the named witnesses, each at the build-without's value or below.

Run against a build of the extension with MARBLE_NATIVE=<build>/bindings/_native*.so (conftest)."""
import json
import math
from pathlib import Path

import pytest

SHAPES = {  # binders, the column's extent past the row's
    'N x N + 1': 'i : Range N, j : Range (N + 1)',
    'N + 1 x N': 'i : Range (N + 1), j : Range N',
    'N x N': 'i, j : Range N',
}
# Pins whose value lies outside the axis's range at the least size N = 1 (and inside it above): the column at a
# constant, the row at a constant, the column at a shift of the row.
PINS = [('j', '2'), ('i', '2'), ('j', 'i + 2')]
FACTORS = ['(sum k : Range 2. k + j + i)', '(if j < 3 then i + 1 else j + 2)', '((i + 1) / (j + 1))', '(i + j + 2)',
           '[i < j + 1]']
WEIGHTS = ['(1 / 2)', '3']
CASES = [(s, p, f, w) for s in SHAPES for p in PINS for f in FACTORS for w in WEIGHTS]


def least_alpha(src: str, size: int) -> float:
    import marble_quantum as marble
    from marble_quantum._native import compiler
    from marble_quantum.syntax import core_mlir
    core = core_mlir.program(marble.check_source(src))
    text, _, diagnostics, failed = compiler.compile(core, {'N': [str(size)]}, lower=False)
    assert not failed, diagnostics
    frontier = json.loads(text)['frontier']
    assert frontier, src
    return min(float(member['alpha']['decimal'][0]) for member in frontier)


def program(shape: str, entry: str) -> str:
    return f'param N >= 1\n[| {entry} | {SHAPES[shape]} |]\n'


def exact(alpha: str) -> float:
    """An alpha as the report writes it exactly (integers, fractions, sqrt), as a float."""
    return float(eval(alpha.replace('^', '**'), {'__builtins__': {}, 'sqrt': math.sqrt}))


BASE = json.loads((Path(__file__).parent / 'pin_reading_costs_base.json').read_text())


def case_name(shape, pin, factor, weight):
    return f'{shape} | [{pin[0]} == {pin[1]}] * {factor} * {weight}'


@pytest.mark.parametrize('shape, pin, factor, weight', CASES, ids=[case_name(*case) for case in CASES])
def test_a_factor_read_at_a_pin_costs_no_more_than_without_the_reading(shape, pin, factor, weight):
    axis, value = pin
    pinned = program(shape, f'{weight} * [{axis} == {value}] * {factor}')
    for size in (1, 3):
        before = BASE[f'{case_name(shape, pin, factor, weight)} | {size}']
        got = least_alpha(pinned, size)
        assert got <= exact(before) * (1 + 1e-9) + 1e-12, (shape, pin, factor, weight, size, got, before)


SQRT2, SQRT3 = math.sqrt(2), math.sqrt(3)
# The witnesses: the least alpha of the build without the reading.
WITNESSES = [
    pytest.param('(1 / 2) * [j == 2] * (sum i : Range 2. i + j)', 'i : Range N, j : Range (N + 1)', 1, 1.5 * SQRT2,
                 id='a closed constant at a pin out of range (the zero matrix)'),
    pytest.param('3 * [j == 3] * [i < j] * (if j < 3 then i else j + 2)', 'i : Range N, j : Range (N + 1)', 1,
                 9 * SQRT2, id='an order and a conditional at a pin out of range (the zero matrix)'),
    pytest.param('[i == 3] * ((i + 1) / (j + 1)) - conj(im * i + 1)', 'i : Range (N + 1), j : Range N', 1,
                 1 + 3 * SQRT2, id='a zero summand beside another'),
    pytest.param('[j == (i + 1) mod N] * (if i == j then 3 else 5)', 'i : Range N, j : Range (N + 1)', 3,
                 8 + 5 * SQRT3, id='a conditional closed at a wrap-around pin'),
]


@pytest.mark.parametrize('entry, binders, size, alpha', WITNESSES)
def test_a_witness_of_the_reading_is_no_worse_than_without_it(entry, binders, size, alpha):
    got = least_alpha(f'param N >= 1\n[| {entry} | {binders} |]\n', size)
    assert got <= alpha * (1 + 1e-9), (entry, size, got, alpha)
