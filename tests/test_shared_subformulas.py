"""One subformula under two binders that differ in extent, compiled: every member of the frontier checked as
tests/frontier_soundness.py checks it (every circuit simulated on every column against the matrix derived by hand,
alpha at least and the lower bound at most its largest singular value, nothing left unchecked), with the two binders
in either order, each order a case of its own; and the program over a binder of each size requested at several sizes
in one compilation, in either order (tests/test_sizes_alone_and_together.py's check: each size against itself alone
and against sigma1).

An answer memoized for a question may be returned only for a question that is the same in everything the answer
depends on. The question here is the value of a divisor or a modulus d = (1 + g) div 1, whose guard g reads the bound
variable k: on Range 1 or Range 2 the guard is decided, so d is a number, while on Range 3, Range 4 or Range n it reads
k. The program is

    [| [S < v] * [i == j] | i, j : Range 2 |],   S = (sum k : Range a. c op d) + (sum k : Range b. c op d),

the identity where S < v and the zero matrix where not; v is S's value and S's value plus one, the two sides of the
bracket, so a value of S misread is a wrong circuit. S's values are worked out below in Python's integers, apart from
the compiler and from the front end, and the matrix compared with is the one they give. tests/test_math_formula.py
draws the same class of formulas (under_two_binders) against marble_math's intervals and formula equality, and the
quotient's floor, which the language does not write."""
import numpy as np
import pytest

import frontier_soundness as F
import marble_quantum as marble
import test_sizes_alone_and_together as S

NUMERATOR = 7
# The guards, each with its value at k: decided on Range 1 (and some on Range 2), not on Range 3 or Range 4.
GUARDS = {'[k < 1]': lambda k: k < 1, '[k < 2]': lambda k: k < 2, '[k == 0]': lambda k: k == 0,
          '[2 * k < 3]': lambda k: 2 * k < 3, '[2 <= k]': lambda k: 2 <= k}
# The division and its value, by the denotation's rules: the floor of the quotient, a remainder of the divisor's sign.
OPERATIONS = {'div': lambda c, d: c // d if d else 0, 'mod': lambda c, d: c % d if d else c}
EXTENTS = ((1, 3), (2, 4))
SIZES = (2, 3, 4)  # of n, in the program over Range 1 and Range n
SIDES = ('at the value', 'one past it')  # the bracket's bound: S's value (the zero matrix), S's value plus one


def summand(op: str, guard: str, k: int) -> int:
    return OPERATIONS[op](NUMERATOR, 1 + GUARDS[guard](k))


def program(op: str, guard: str, extents: tuple, bound: str, header: str = '') -> str:
    body = f'{NUMERATOR} {op} ((1 + {guard}) div 1)'
    total = ' + '.join(f'(sum k : Range {e}. {body})' for e in extents)
    return f'{header}[| [{total} < {bound}] * [i == j] | i, j : Range 2 |]\n'


def assert_sound(text: str, point: dict, identity: bool):
    """Every member right against the matrix derived by hand at the size, the identity or the zero matrix, and every
    result checked."""
    hand = np.eye(2, dtype=complex) if identity else np.zeros((2, 2), dtype=complex)
    observed = F.check_at(marble.check_source(text), point, {}, hand)
    assert observed.status == 'compiled', (text, point, observed.status, observed.message)
    assert not observed.findings and not observed.unchecked, (text, point, observed.findings, observed.unchecked)


CASES = [(op, guard, extents, order, side) for op in OPERATIONS for guard in GUARDS for extents in EXTENTS
         for order in ('in order', 'reversed') for side in SIDES]


@pytest.mark.parametrize('op, guard, extents, order, side', CASES, ids=[' '.join(map(str, c)) for c in CASES])
def test_one_subformula_under_two_binders(op, guard, extents, order, side):
    value = sum(summand(op, guard, k) for e in extents for k in range(e))
    bound = value + (side == SIDES[1])
    written = extents if order == 'in order' else extents[::-1]
    assert_sound(program(op, guard, written, str(bound)), {}, value < bound)


def under_a_binder_of_each_size(op: str, guard: str, order: str, side: str) -> tuple[str, list[int], int]:
    """(the program over Range 1 and Range n, n >= 2; S at each of SIZES; the bound's offset from S): S is
    f(0) + f(0) + f(1) + (n - 2) f(2), f(k) the summand at k (every guard is constant from k = 2)."""
    f = [summand(op, guard, k) for k in range(3)]
    offset = int(side == SIDES[1])
    bound = f'{2 * f[0] + f[1] - 2 * f[2] + offset} + {f[2]} * n'
    extents = (1, 'n') if order == 'in order' else ('n', 1)
    values = [f[0] + f[0] + f[1] + (n - 2) * f[2] for n in SIZES]
    return program(op, guard, extents, bound, 'param n >= 2\n'), values, offset


EACH_SIZE = [(op, guard, order, side) for op in OPERATIONS for guard in GUARDS for order in ('in order', 'reversed')
             for side in SIDES]


@pytest.mark.parametrize('op, guard, order, side', EACH_SIZE, ids=[' '.join(c) for c in EACH_SIZE])
def test_one_subformula_under_a_binder_of_each_size(op, guard, order, side):
    text, values, offset = under_a_binder_of_each_size(op, guard, order, side)
    for n, value in zip(SIZES, values):
        assert_sound(text, {'n': n}, value < value + offset)


@pytest.mark.parametrize('op, guard, order', [(op, guard, order) for op in OPERATIONS for guard in GUARDS
                                              for order in ('in order', 'reversed')])
def test_one_subformula_under_a_binder_of_each_size_at_several_sizes_in_one_compilation(op, guard, order):
    """The sizes requested together, in order and reversed: each the same as alone, alpha and the lower bound
    against sigma1, the tight claim true."""
    text, _, _ = under_a_binder_of_each_size(op, guard, order, SIDES[0])
    found, recorded = S.check(marble.check_source(text), {}, {'n': list(SIZES)})
    assert not found and not recorded, (text, found, recorded)


@pytest.mark.parametrize('side', SIDES)
def test_one_subformula_under_many_binders_at_its_value(side):
    """tools/growth_families.py's sums_of_one_guarded_divisor at m = 6, Range 1 .. Range 6: its value
    7 m (m + 1) / 2 - 4 m (7 div 2 = 3 at t = 0, 7 after), the bracket at it and one past it."""
    m = 6
    value = sum(summand('div', '[k < 1]', k) for e in range(1, m + 1) for k in range(e))
    assert value == 7 * m * (m + 1) // 2 - 4 * m
    bound = value + (side == SIDES[1])
    assert_sound(program('div', '[k < 1]', tuple(range(1, m + 1)), str(bound)), {}, value < bound)


FAULT_CASES = sorted(str(p.relative_to(F.ROOT)) for p in (F.ROOT / 'tests' / 'fault_cases').glob('*-under-*.mb'))


@pytest.mark.parametrize('program', FAULT_CASES)
def test_the_fault_cases_under_two_binders_nested_and_shadowing_in_either_order(program):
    """tests/fault_cases' programs of this fault, each against its matrix derived by hand (`# @matrix`) or its
    denotation, at each of its sizes: nothing wrong and nothing left unchecked."""
    refusal, observed = F.check_program(F.ROOT / program)
    assert refusal is None, (program, refusal)
    for o in observed:
        assert o.status == 'compiled' and not o.findings and not o.unchecked, (program, o.point, o.findings,
                                                                                o.unchecked)
