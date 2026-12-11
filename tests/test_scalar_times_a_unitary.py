"""c·U for a scalar c and a matrix U of σ₁ = 1 has σ₁ = |c|, and a diagonal matrix of entries f(i) has σ₁ = max |f(i)|.
"Unitary" in this file's name is the identity's; the shift [i == j + 1] is no unitary (its last column is 0), but its
σ₁ is 1 too, which is all the test uses (NORM_ONE). Here these are computed with Python's complex numbers, by this file alone, for values
written many ways (real, negative, complex, a root of a negative value, a phase; alone, multiplied by themselves and
by each other, raised to powers, under a root, divided; reading the size, or the row), and every member of the frontier
is held to them: its α is a real number at least σ₁, its lower bound is at most σ₁, its upper bound at least σ₁, and a
tight claim's constant holds at the size.

The compiler's own sets of programs held no complex value multiplied by itself, so a range read for a power that is
wrong for a complex base (α = 15 + 8i for (4 + i)², tight "yes") passed every comparison by value."""
import cmath
import itertools
import math
import re

import pytest

from simulated import report

# scalars as MARBLE writes them; each reads the size n
REAL = ['3', '(-2)', 'n', '(2^n)', '(2^n - 5)', '(n - 3)', '(1 / (n + 1))']  # parenthesized: (2^n)^2, not 2^(n^2)
NOT_REAL = ['im', '(2^n + im)', '(n + im)', '(1 - 2 * im)', 'phase(n, 8)', 'exp(im * pi * n / 4)', 'sqrt(3 - 2^n)',
            '((n - 3)^(1/2))', '(im * 2^n)']
ONE = ['{a}', '{a} * {a}', '{a}^2', '{a}^3', '{a}^4', '{a} * {a} * {a}', 'sqrt({a} * {a})', 'sqrt({a}^2)',
       '{a}^2 * {a}', '({a} * {a})^2', '{a}^2 / (1 + n)', '(-1) * {a}^2']
TWO = ['{a} * {b}', '{a}^2 * {b}', '({a} * {b})^2', '{a} * {b} * {a}', '{a} * {a} + {b}', '{a}^2 - {b}^2']
SCALARS = [form.format(a=a) for form in ONE for a in REAL + NOT_REAL] + [
    form.format(a=a, b=b) for form in TWO for a, b in itertools.product(NOT_REAL, (REAL + NOT_REAL)[::3]) if a != b]
# bases whose realness the exact layer reads from a root's or a log's argument (an even power of a base it reads as
# real is read as at least 0): real ones, one that is complex at these sizes (sqrt(n - 5)), one complex by a summand
ROOTS_AND_LOGS = ['log(n + 1)', '(sqrt(n) - 2)', '(sqrt(n + 1) - log(n + 2))', '(sqrt(n - 5) + 1)',
                  '(log(n + 1) + im)']
SCALARS += [form.format(a=a) for form in ONE for a in ROOTS_AND_LOGS]
SIZES = (2, 3)
NORM_ONE = {'identity': '[i == j]', 'shift': '[i == j + 1]'}  # matrices of σ₁ = 1
SLACK = 1e-9


def value(scalar: str, n: int, i: int = 0) -> complex:
    """The value at the size (and the row), by Python: ^ is a power, sqrt and a fractional power the principal ones,
    phase(a, b) is exp(2πi·a/b), log the natural logarithm (of positive values only here)."""
    python = re.sub(r'\bim\b', '1j', scalar).replace('^', '**')
    names = {'n': n, 'i': complex(i), 'pi': math.pi, 'sqrt': cmath.sqrt, 'exp': cmath.exp, 'log': cmath.log,
             'phase': lambda a, b: cmath.exp(2j * math.pi * a / b)}
    return complex(eval(python, {'__builtins__': {}}, names))  # noqa: S307  (this file's own expressions)


def real(decimal: str):
    """A printed decimal as a number; none where it is not one real number (unknown, or with an imaginary part)."""
    try:
        return float(decimal)
    except ValueError:
        return None


# entries of a diagonal as MARBLE writes them; each reads the row i (and the size n)
DIAGONALS = ['(2 * i - 2^n + 1)^2', '(2 * i - 2^n + 1)^3', '(2 * i - 2^n + 1)^4', '(i - 3) * (i - 3)', '(i - 3)^3',
             '(i + im)^2', '(i + im) * (i + im)', '(i + im) * (i - im)', '(i - 2 + im)^3', 'sqrt(i - 2)^2',
             'sqrt(i - 2) * sqrt(i - 2)', '((i - 2)^(1/2))^2', 'phase(i, 8)^2', 'phase(i, 8) * phase(i, 3)',
             '(i - 1) * (i - 1) * (i - 5)', '1 / (i + 1)^2', '(i - 3)^2 - 4', '(im * i)^2 + 1', '(2 * i - 3)^2 * im',
             'sqrt((i - 2) * (i - 2))', 'sqrt((i - 2 + im)^2)', '(i - 2^n)^2 / (i + 1)']


def held(compiled, sigma1, n, alpha_may_be_unknown=False):
    """Every member of the frontier against σ₁ at the size n; where `alpha_may_be_unknown`, an α printed "unknown" is
    passed over and every other check still made (the bounds; a tight claim's constant where α is a number)."""
    assert compiled['frontier']
    for member in compiled['frontier']:
        where = (n, sigma1, member['realization'][:50])
        alpha = real(member['alpha']['decimal'][0])
        if alpha is not None or not alpha_may_be_unknown or member['alpha']['decimal'][0] != 'unknown':
            assert alpha is not None and alpha >= sigma1 * (1 - SLACK) - SLACK, (where, member['alpha'])
        for bound, holds in (('lo', lambda b: b <= sigma1 * (1 + SLACK) + SLACK),
                             ('hi', lambda b: b >= sigma1 * (1 - SLACK) - SLACK)):
            printed = member[bound]['decimal'][0]
            if printed != 'unknown':
                assert real(printed) is not None and holds(real(printed)), (where, bound, member[bound])
        tight = (member.get('verdicts') or {}).get('tight') or {}
        if (alpha is not None and tight.get('verdict') == ['yes']
                and all(n >= int(least) for least in tight['from'][0].values())):
            constant = real(tight['constant'][0])
            assert constant is not None and alpha <= constant * sigma1 * (1 + SLACK) + SLACK, (where, tight)


@pytest.mark.parametrize('scalar', SCALARS)
def test_every_member_is_held_to_the_modulus(scalar):
    for (name, entry), n in itertools.product(NORM_ONE.items(), SIZES):
        compiled = report(f'param n\n[| ({scalar}) * {entry} | i, j : Qubits n |]', {'n': n})
        held(compiled, abs(value(scalar, n)), n)


# Open: the per-value loader's α for these is max|u| over the entries, printed "unknown"
# at the size, though the four or eight entries are numbers there. No wrong value, so no fault of soundness: every other
# check of theirs is made below, and the α alone is the expected failure. (i - 3) * (i - 3) is not on the list:
# its entry is written as the power (i - 3)^2 (Written.h), whose α is known at the size. (i - 1) * (i - 1) * (i - 5)
# and sqrt((i - 2) * (i - 2)) are not either: a product is read by its factors, so their α is a number at the size.
ALPHA_UNKNOWN_AT_THE_SIZE = ['((i - 2)^(1/2))^2', '(i - 3)^2 - 4']


def diagonal(entry, n):
    return report(f'param n\n[| ({entry}) * [i == j] | i, j : Qubits n |]', {'n': n})


@pytest.mark.parametrize('entry', DIAGONALS)
def test_every_member_is_held_to_the_largest_entry_of_a_diagonal(entry):
    for n in SIZES:
        held(diagonal(entry, n), max(abs(value(entry, n, i)) for i in range(2 ** n)), n,
             alpha_may_be_unknown=entry in ALPHA_UNKNOWN_AT_THE_SIZE)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason='the per-value loader prints its α, max|u|, as unknown')
@pytest.mark.parametrize('entry', ALPHA_UNKNOWN_AT_THE_SIZE)
def test_the_alpha_of_a_diagonal_is_known_at_the_size(entry):
    for n in SIZES:
        for member in diagonal(entry, n)['frontier']:
            assert real(member['alpha']['decimal'][0]) is not None, (n, member['realization'][:50], member['alpha'])
