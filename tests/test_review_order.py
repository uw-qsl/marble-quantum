"""Programs that broke the termination order, a bit
spelled through a power that is no integer, a coefficient read only as a literal, a sum over a number not split. Each
compiles with no internal error and its circuit is the matrix, at small sizes; each that broke the order also normalizes
with the order enforced (`in_the_order`: --marble-normalize's enforce-termination-order, so that in the builds with
assertions a rule application that does not lower the order fails; the order is a development advisory, by default a
miss is only counted), one marble-opt process a program.

- The order's splits must count each closed summand once, and index-map extraction must not write a decreasing part
  −2·x as k + lo, lo = 2 − 2·N (a closed group no part pays for): a bare part is an axis times a
  number plus closed formulas, and a decreasing part is written hi − k (IndexParts.cpp, MeasureCounts.cpp).
- bitOf must not read x div 2^(1/2) as a bit at the place 1/2; the bit's shift is a type error.
- (−2)^(N·x): an integer-valued coefficient that is no literal is one (BitExponential.h).

A register diagonal's computed residue beside a whole component (a family's index, a parameter-free
component) must be uncomputed on its own qubits alone, or its circuit is no lemma's (an internal error of the dev check);
a map's multiplier must not widen the register by its own bits (u mod 2^m is all the gadget reads)."""
import json

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

from boundary import needs_opt, opt
from test_compositionality import assert_efficient, assert_exact

# A miss of the termination order an error (in the builds with assertions; without them the option does nothing).
ENFORCED = 'enforce-termination-order=true'


def in_the_order(source: str) -> None:
    """`source` normalized with the order enforced and the fork check on: a miss or a fork's other normal form fails."""
    text = core_mlir.program(marble.check_source(source, '<order>'))
    opt([('program', text)], '--marble-unfold', f'--marble-normalize=fork-check=true {ENFORCED}')

ORDER = [
    'phase(-2 * x + x * y, N)',
    'exp(-(2 * x + 1 + x * y))',
    'exp(-2 * x + x * y)',
    'exp(-(-2 * x + x * y))',
    'phase(-(-2 * x + 3 + x * y), N)',
    '[-3 * (y + 2 * x) + 2 * x + 2 * (x + 2 * x + y) == 0]',
    'phase((2 * x + 1) - (2 * x + x * y), N) * [x mod 2 == y]',
    'phase(2 * ((2 * x + 1) + -(2 * x + (y - x * y))), N) * [x mod 2 == y]',
    'exp(2 * x / N) * [(y - 1) == -(N + (-1 * (x * y + 2 * x) + 2 * (2 * x + (x mod 2))))] * '
    'phase(-((-(x * y + x) - x * y) + (2 * x + 1)), N)',
]


@needs_opt
@pytest.mark.parametrize('entry', ORDER)
def test_a_body_normalizes_in_the_order(entry):
    text = f'param N >= 2\n[| {entry} | x, y : Range N |]'
    in_the_order(text)
    assert_exact(text, 'N', [2, 3, 5])


@needs_opt
def test_the_conjugate_of_a_shifted_phase_normalizes():
    text = 'param N >= 2\nconj([| phase(2 * x * y + x + 1, 2 * N) | x, y : Range N |])'
    in_the_order(text)
    assert_exact(text, 'N', [2, 3, 5])


def test_an_integer_valued_coefficient_is_read():
    text = 'param N >= 2\n[| (-2)^(x * N) * [x == y] | x, y : Range N |]'
    result = assert_efficient(text, {'N': [5, 2 ** 100]})
    assert 'bit product' in result['realization'], result['realization']
    assert_exact(text, 'N', [2, 3])


def test_a_sum_over_a_number_splits():
    text = 'param N >= 2\n[| phase((x + y) / 2, N) | x, y : Range N |]'
    assert_efficient(text, {'N': [5, 2 ** 100]})
    assert_exact(text, 'N', [2, 3, 5])


@pytest.mark.parametrize('base', ['3', '2', '1.5', '(1/3)'])
@pytest.mark.parametrize('coefficient', ['100000', '847288609443'])
@pytest.mark.parametrize('register', ['Range N', 'Range 2'])
def test_a_large_literal_coefficient_writes_its_circuit(base, coefficient, register):
    """s^(a·x) for a literal a past any number's bits: its circuit is written at N = 3 (the certifier must not
    read α's power pow(3, 100000) as 100000 products past the held budget, or the lowering is refused), and it is
    efficient at 2^100."""
    text = f'param N >= 2\n[| {base}^({coefficient} * x) * [x == y] | x, y : {register} |]'
    core = core_mlir.program(marble.check_source(text))
    report, *_ = compiler.compile(core, {'N': ['3']}, {}, False, False, True)
    circuit = json.loads(report)['circuits'][0]
    assert not circuit.get('refusal'), circuit.get('refusal')
    big, *_ = compiler.compile(core, {'N': [str(2 ** 100)]}, {}, False, False, False)
    head = json.loads(big)['frontier'][0]
    assert head['efficient'] and 'bit product' in head['realization'], head['realization']


def test_a_large_literal_coefficient_is_exact_where_its_values_are_numbers():
    assert_exact('param N >= 2\n[| (1/2)^(1000 * x) * [x == y] | x, y : Range N |]', 'N', [2, 3])


# A sign's exponent and the order (each a test, with its neighbours): the measure must count
# the body where every rule reads and writes its factors as they read (an axis named and unread
# given 0), and a sign's even summand, which it does not read ((−1)^(2a) = 1), must not be a summand to it: the
# Kronecker split, constant extraction and index-map extraction must not raise splits for it. Splits are counted on the
# factors as read, a sign's even summands (its canonical form's coefficients even) are none of its, and the exponential
# split leaves them out.
SIGNS = [
    '(-1)^((x * x - y - x) * (2 * y + x))',
    '(-1)^((2 * x - x) * (3 * y + y) + x * y)',
    '(-1)^(2 * x * y + x)',
    '(-1)^(2 * x * y)',
    '(-1)^(2 * x + 2 * y) * x',
    '(-1)^(-(2 * x + -((y - 1) + ((y + 1) * N + x))) * -(-((2 * x + 1) + -1 * (3 * y + y)) + (N - 1 - x)))',
    '(-1)^(((-1 * (N + x) - -(2 * x + x * y)) + -(-(x * y + (2 * x + 1)) + -(N + (x mod 2)))) * (N + x)) * (3 * y)',
    'phase((x + 1) * 1, N) * (-1)^(-(-(x + 1) + -((2 * x + 1) + 2 * ((y - 1) + (x + 1)))) * ((-(x + (x mod 2)) + '
    '2 * x) - (-((y - 1) + (2 * x + 1)) - -1 * (x + (x + 1))))) * [-((y + 1) * N + ((1 - 3 * y) + 1)) == x]',
]


@needs_opt
@pytest.mark.parametrize('entry', SIGNS)
def test_a_sign_normalizes_in_the_order(entry):
    text = f'param N >= 2\n[| {entry} | x, y : Range N |]'
    in_the_order(text)
    assert_exact(text, 'N', [2, 3, 4])


# Brackets and the order and the fork check: the factors view must read a solved pin again, not only solve it
# so [−((3y − x) + (2x − 3y)) − 2N = y], which reads x and y by its ranges, must not become
# [2N + x + y = 0], which reads neither, and constant extraction must not take it out naming them (two normal forms
# not ≈, then an assertion: a whole variable of several axes); and the Kronecker split must not write a component's
# pin solved, its mixed weight past its input's. The split writes the factors as they read, not solved.
BRACKETS = [
    '[(-((3 * y - x) + (2 * x - 3 * y)) + ((1 - 1) + -(N + N))) == y] * 2^((y - 1))',
    '[-((3 * y - x) + (2 * x - 3 * y)) - 2 * N == y] * 2^(y - 1)',
    '[-x - 2 * N == y]',
    '[x + y + 2 * N == 0]',
    '[-(y + ((x mod 2) - -((x mod 2) + 2 * x))) == (-(-((x mod 2) + (x + 1)) + 2 * ((y + 1) * N + (N - 1 - x))) + '
    '-((y + (2 * x + 1)) + -((2 * x + 1) + (2 * x + 1))))]',
    '[-(y + x) == -(2 * (N - 1 - x)) + -(y + 2 * x)]',
    '[-(y + (x mod 2)) == -(x + 1) + -(y + x)]',
]


@needs_opt
@pytest.mark.parametrize('entry', BRACKETS)
def test_a_bracket_normalizes_in_the_order(entry):
    text = f'param N >= 2\n[| {entry} | x, y : Range N |]'
    in_the_order(text)
    assert_exact(text, 'N', [2, 3, 4])


REGISTERS = [
    'dsum t : Range 2. [| phase(t * ((i + 1) mod 3), 3) * [i == j] | i, j : Range N |]',
    'sum t : Range 2. [| phase(t * ((i + 1) mod 3), 3) * [i == j] | i, j : Range N |]',
    '[| phase(x.1 * (x.2 mod 3), 3) * [x == y] | x, y : Range 2 * Range N |]',
]


@pytest.mark.parametrize('program', REGISTERS)
def test_a_computed_residue_beside_a_whole_is_uncomputed_alone(program):
    text = f'param N >= 2\n{program}'
    assert_efficient(text, {'N': [5, 2 ** 100]})
    assert_exact(text, 'N', [2, 3, 4, 5])


def test_a_multiplier_widens_no_register():
    def qubits(u):
        text = f'param n >= 1\n[| [i == ({u} * j + 1) mod 2^n] | i, j : Qubits n |]'
        report, *_ = compiler.compile(core_mlir.program(marble.check_source(text)), {'n': ['3']}, {}, False, False,
                                      False)
        head = json.loads(report)['frontier'][0]
        assert head['realization'].startswith('map'), head['realization']
        return int(head['qubits']['at'][0])
    assert qubits('18446744073709551617') == qubits('17')  # the same map mod 8: u ≡ 1

# Order failures found by fuzzing (each now a test, with its neighbours): distribution of a mixed sum
# over a one-sided co-factor that is one factor and a sum, (N − 1 − x), must not keep the mixed weight where the sum has a
# closed summand (c·1 is c, whose summands are more items; scale extraction goes first there); distribution, scale
# extraction and constant extraction must not write a pin solved, which raises the mixed weight (they write the factors unsolved,
# as the Kronecker split does); the Kronecker split must not split a map out of its axes' order (a piece is
# not split). The programs as the fuzzing found them, then the neighbours the fixes were tried on.
REVIEW_5 = [
    "[| (-1)^((((y.1 - (2 * x.1 - x.1 - x.1)) + -((2 * x.1 - x.1 - x.1) + N)) + ((N - 1) - (x.2 - x.1))) * 4 * ((y.2 mod 2) + N)) * [(y.1 - -3 * ((y.1) * (x.1) + (x.1 + x.2))) == ((x.2 + (1 - (N - 1 - y.2))) - (2 * y.1 - y.1 - y.1))] * (-((4 * (x.2 + (y.2 mod 2))) * (x.2) + (x.1) * ((N - 1)^2))) | x, y : Range N * Range 2 |]",
    "dsum k : Range 2. [| [(-(((x mod 2)) * (k) + ((N - 1 - y)) * (x))) * (-(y + (x) * (y))) == (-(-((N - 1)^2 + y) + x)) * ((y + 1))] | x, y : Range N |]",
    "[| ((x + (y + 1))) * ((N - 1 - x)) | x, y : Range N |]",
    "[| ((x.1 + (y.2 + 1))) * ((N - 1 - x.1)) | x, y : Range N * Range 2 |]",
    "[| phase((-(((x.1 - x.1)) * ((x.2 - x.2)) + (N) * (3)) + -1 * (((x.1 + 1) - y.1) + x.1)) * ((x.1 + -1 * ((2 * x.1 - x.1 - x.1) + 1))) * (((y.1) * (y.2) + y.2)), 2 * N) * ((-1 * (x.1 + ((x.2 - x.2) + y.1))) * (((N - 1)^2 + (2) * (x.2)))) * [(y.1 + y.1) == ((-(x.2 + y.1) + (x.2) * (x.2)) + (x.1 + (y.2) * (y.2)))] | x, y : Range N * Range 2 |]",
    "[| ((((y.1) * ((N - 1))) * (y.1) - -((y.2) * (2) + ((N - 1 - y.1) + (y.2 - y.2))))) * [((x.2 + x.1) + -((y.1) * (x.2) + 2)) == (((x.2 + y.2)) * ((y.2 - y.2)) - ((2 * x.1 - x.1 - x.1) + x.2))] * (x.2) | x, y : Range N * Range 2 |]",
    "[| phase((-3 * ((2 * y.2 - y.2 - y.2) + (x.2 - x.2)) + (2) * (y.2)) * x.1, N) * [-(-3 * (-((2 * x.1 - x.1 - x.1) + y.1) + x.2) + (x.2) * (-3 * ((2 * y.1 - y.1 - y.1) + x.2))) == ((N - 1 - x.1) + -1 * ((x.2) * (y.2) + (N + y.1)))] * (((-(x.2 + (N - 1 - x.2)) + ((2 * x.2 - x.2 - x.2) - x.1)) - (-((y.2 + 1) + x.2)) * (((2 * x.1 - x.1 - x.1) + x.1)))) | x, y : Range N * Range 2 |]",
]
REVIEW_5_NEIGHBOURS = [
    '[| (x + y + 1) * (N - 1 - x) | x, y : Range N |]',
    '[| (x + y) * (N - x) | x, y : Range N |]',
    '[| (x + y) * (1 - x) | x, y : Range N |]',
    '[| (x + y) * (x + 1) | x, y : Range N |]',
    '[| (x + y) * (2 * x + 1) | x, y : Range N |]',
    '[| (x + y) * x | x, y : Range N |]',
    '[| (x + y + 1) * (N - 1 - y) | x, y : Range N |]',
    '[| (x + y) * (x * y + 1) | x, y : Range N |]',
    '[| (x + y) / 6 | x, y : Range N |]',
    'dsum k : Range 2. [| [x == y.2] | x : Range N, y : Range 2 * Range N |]',
    '[| [x == y.2] | x : Range N, y : Range 2 * Range N |]',
    'sum k : Range 2. [| [x == y.2] | x : Range N, y : Range 2 * Range N |]',
    'dsum k : Range 2. [| [x == y.1] | x : Range N, y : Range N * Range 2 |]',
    'dsum k : Range 2. [| [x.2 == y] | x : Range 2 * Range N, y : Range N |]',
]


@needs_opt
@pytest.mark.parametrize('program', REVIEW_5 + REVIEW_5_NEIGHBOURS)
def test_the_fifth_reviews_programs_normalize_in_the_order(program):
    in_the_order(f'param N >= 2\n{program}')
    assert_exact(f'param N >= 2\n{program}', 'N', [2, 3])


# Distribution's side condition (Priorities.cpp, mixedSums), each side of it: a one-sided co-factor that is one factor
# and a sum, over a closed summand, is scale extraction's first; any
# other co-factor is distributed ((x + 1)·([x < y] + x); weights whose fused sum reads the
# summands: marblec-sectors.mlir). Each normalizes in the order, its forks rejoin (the fork check) and two random
# orders of the rules reach its normal form, and its circuit is the matrix.
DISTRIBUTION = [
    '[| (x + y + 1) * (N - 1 - x) | x, y : Range N |]',
    '[| (x + y + 2) * (N - 1 - x) | x, y : Range N |]',
    '[| (x + y - 1) * (N - 1 - x) | x, y : Range N |]',
    '[| (x + y + N) * (N - 1 - x) | x, y : Range N |]',
    '[| (x + 1) * ([x < y] + 1) | x, y : Range N |]',
    '[| (x + y + 1) * (N - x) | x, y : Range N |]',
    '[| (x * y + 1) * (N - x) | x, y : Range N |]',
    '[| (x + y + 1) * (N - 1) * x | x, y : Range N |]',
    '[| (x + y + 1) * (N - 1 - x) * 2^x | x, y : Range N |]',
    '[| (x + y + 1) * (N - 1 - x) / 2 | x, y : Range N |]',
    '[| (x + 1) * ([x < y] + x) | x, y : Range N |]',
    '[| (x + y) * (N - 1 - x) | x, y : Range N |]',
    '[| (x + y + 1) * x | x, y : Range N |]',
    '[| (x + y + 1) * 2^x * x | x, y : Range N |]',
    '[| (x + y + 1) * (x * y + 1) | x, y : Range N |]',
    '[| (x + y + 1) * (N - 1 - x) * (N - 1 - y) | x, y : Range N |]',
    '[| (x * y + x + 1) * (N - x) * (N - y) | x, y : Range N |]',
]


@needs_opt
@pytest.mark.parametrize('program', DISTRIBUTION)
def test_distributions_side_condition_keeps_the_order_and_the_forks(program):
    text = core_mlir.program(marble.check_source(f'param N >= 2\n{program}', '<distribution>'))
    for options in ('fork-check=true', 'random-seed=1 fork-check=false', 'random-seed=2 fork-check=false'):
        opt([('program', text)], '--marble-unfold', f'--marble-normalize={options} {ENFORCED}')
    assert_exact(f'param N >= 2\n{program}', 'N', [2, 3])


# A conditional with a branch 0 and the order: the rules read if c then a else 0 as [c]·a (math::factors),
# the order must read it as a product too, its branch off the spine, or distribution writes [c]·a's products onto
# the spine and the mixed weight rises (if x == y then 0 else x + 2·y + 1 would weigh 10, its distribution 27: an
# internal error in every
# dev build). One list, math::reads_as_product, is what the factors view unfolds and what the order reads as a product
# (BodyViews.cpp's viewOf), so each rule that reads a product lowers the weight by construction. The program the check
# found, then its neighbours: either branch 0, under a product and a sum, nested, times a sum, a square (a repeat).
CONDITIONALS = [
    'if x == y then 0 else x + 2 * y + 1',
    'if x != y then x + 2 * y + 1 else 0',
    'if x < y then 0 else x + 2 * y + 1',
    'if x == y then 0 else 1 / (x - y)',
    'if x < y then (x + 2 * y + 1) * (y + 1) else 0',
    '(if x < y then x + y else 0) * (x - y + 1)',
    '(if x == y then 0 else x + y) * (x + 2 * y)',
    '[x != y] * (if x < y then x + y + 1 else 0)',
    '(if x < y then x * y + 1 else 0) + x * y',
    '(if x == y then 0 else x + 1) + (if x < y then y + 1 else 0)',
    '(if x == y then 0 else x + 1) * (if x < y then y + 1 else 0)',
    'if x < y then (if x + 1 == y then 0 else x + y) else 0',
    'if x < y then 0 else (if x == y then 0 else x + 2 * y)',
    'if x == y then 2 else (if x == y + 1 then 0 else x + y)',
    'if x < y then (x - y)^2 else 0',
    'if x < y then (x - y) * (x - y) else 0',
    'if x < y then 0 else (x - y)^2',
    'if x < y and y < x + 3 then x + y else 0',
    'if x < y or y == 0 then 0 else x + 2 * y',
    'if x < y then 1 else 0',
]


@needs_opt
@pytest.mark.parametrize('entry', CONDITIONALS)
def test_a_conditional_with_a_branch_0_normalizes_in_the_order(entry):
    source = f'param N >= 2\n[| {entry} | x, y : Range N |]'
    text = core_mlir.program(marble.check_source(source, '<conditional>'))
    for options in ('fork-check=true', 'random-seed=1 fork-check=false', 'random-seed=2 fork-check=false'):
        opt([('program', text)], '--marble-unfold', f'--marble-normalize={options} {ENFORCED}')
    assert_exact(source, 'N', [2, 3, 5])


# A conditional with no branch 0 and the order: the rules read if c then a else b as the sum of its two conditionals
# with a branch 0 (math::summands), [c]·a + [not c]·b, and the order reads it as that sum (math::reads_as_sum, one
# list for both), so entry sum and distribution split it and each lowers the order. Each program normalizes with the
# order enforced, on the fork check and two random rule orders, and its circuit is its matrix.
CONDITIONALS_WITH_NO_BRANCH_0 = [
    'if x == y then 2 else 1',
    'if x == y then x + 1 else x + 2 * y + 1',
    'if x < y then x + y else x * y + 1',
    'if x == y then 2 else (if x == y + 1 then 1 else 3)',
    'if x == y then -2 else (if x == (y + 1) mod N then 1 else (if y == (x + 1) mod N then 1 else 0))',
    '(if x < y then x + y else 1) * (x - y + 1)',
    '(if x == y then 2 else x + y) * (if x < y then y + 1 else 3)',
    '[x != y] * (if x < y then x + y + 1 else 2)',
    '(if x < y then x * y + 1 else 2) + x * y',
    'if x < y and y < x + 3 then x + y else 5',
    'if x < y then (x - y)^2 else 1',
    '(if x mod 2 == 0 then 3 else 5) * [x == y + 1]',
    'exp(if x < y then 1 else 2) * [x == y]',
    'sum k : Range N. (if k == x then 2 else 1) * [y == k]',
]


@needs_opt
@pytest.mark.parametrize('entry', CONDITIONALS_WITH_NO_BRANCH_0)
def test_a_conditional_with_no_branch_0_normalizes_in_the_order(entry):
    source = f'param N >= 2\n[| {entry} | x, y : Range N |]'
    text = core_mlir.program(marble.check_source(source, '<conditional>'))
    for options in ('fork-check=true', 'random-seed=1 fork-check=false', 'random-seed=2 fork-check=false'):
        opt([('program', text)], '--marble-unfold', f'--marble-normalize={options} {ENFORCED}')
    assert_exact(source, 'N', [2, 3, 5])
