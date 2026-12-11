"""The scalar matrix c·I has σ₁ = |c|, so every member's α is a real number at least |c|, derived here by hand, for c an
even power of a value that is not real, written as a power or as a product of the value with itself.

A range by form exists for real values only. An even power that read its base's range and, where the base has none (a
complex base, the root of a negative value, a phase), still claimed "at least 0" would make a modulus return the value
itself, so α would come out as 15 + 8i for (4 + i)², tight "yes", or the certificate's own check would end the
compilation with a fault (a lower bound above α). An even power of a base with no end has no range."""
import math

import pytest

from simulated import report

CASES = [
    # c as written, n, |c| by hand
    ('(2^n + im) * (2^n + im)', 2, 17.0),             # |(4 + i)²| = 17
    ('(2^n + im)^2', 3, 65.0),                        # |(8 + i)²| = 65
    ('(2^n + im)^4', 1, 25.0),                        # |(2 + i)⁴| = 25
    ('(n + im) * (n + im)', 2, 5.0),                  # |(2 + i)²| = 5
    ('sqrt(3 - 2^n)^2', 3, 5.0),                      # (√−5)² = −5
    ('sqrt(3 - 2^n) * sqrt(3 - 2^n)', 3, 5.0),
    ('sqrt(3 - 2^n)^2', 4, 13.0),
    ('(n - 3)^(1/2) * (n - 3)^(1/2)', 2, 1.0),        # (√−1)² = −1
    ('phase(n, 8) * phase(n, 8)', 2, 1.0),            # i² = −1
    ('phase(n, 8) * phase(n, 8)', 3, 1.0),            # e^(3πi/2) = −i
    ('phase(n, 8)^2', 2, 1.0),
    ('exp(im * pi * n / 4) * exp(im * pi * n / 4)', 2, 1.0),
    ('exp(im * pi * n / 4)^2', 2, 1.0),
    ('sqrt((2^n + im) * (2^n + im))', 2, 17 ** 0.5),  # √((4 + i)²) = 4 + i
    # real bases, for contrast: a square of a real value is at least 0 and its modulus is itself
    ('(2^n - 5) * (2^n - 5)', 2, 1.0),
    ('(2^n - 5)^2', 3, 9.0),
    ('(3 - 2^n)^3', 2, 1.0),
]


@pytest.mark.parametrize('c, n, modulus', CASES, ids=[f'{c} at n = {n}' for c, n, _ in CASES])
@pytest.mark.parametrize('entry', ['[i == j]', '[i == j + 1]'], ids=['diagonal', 'shift'])
def test_alpha_is_real_and_at_least_the_modulus(c, n, modulus, entry):
    compiled = report(f'param n\n[| {c} * {entry} | i, j : Qubits n |]', {'n': n})
    assert compiled['frontier']
    for member in compiled['frontier']:
        decimal = member['alpha']['decimal'][0]
        assert 'I' not in decimal, (member['realization'], member['alpha'])
        assert float(decimal) >= modulus * (1 - 1e-9), (member['realization'], member['alpha'])


# Even powers of values real by their form that have no range by form (log, a root less a number, a quotient, a value
# near 1 to the fourth, a sum of squares): each is at least 0, so its modulus is itself, and α's formula reads no |·|.
# An even power of a base with no end has no range (rightly, for the complex bases above), so these would read
# |log(n + 1)|² if their form did not show them real.
REAL_SQUARES = [
    # c as written, n, |c| by hand
    ('log(n + 1)^2', 2, math.log(3) ** 2),
    ('(sqrt(n) - 2)^2', 2, (math.sqrt(2) - 2) ** 2),
    ('((n - 3) / (n + 1))^2', 2, 1 / 9),
    ('(1 - (1/10)^(2^n))^4', 2, (1 - 10 ** -4) ** 4),
    ('log(n + 1)^2 + (sqrt(n) - 2)^2', 3, math.log(4) ** 2 + (math.sqrt(3) - 2) ** 2),
]


@pytest.mark.parametrize('c, n, modulus', REAL_SQUARES, ids=[f'{c} at n = {n}' for c, n, _ in REAL_SQUARES])
def test_an_even_power_of_a_real_value_needs_no_modulus(c, n, modulus):
    compiled = report(f'param n\n[| ({c}) * [i == j] | i, j : Qubits n |]', {'n': n})
    assert compiled['frontier']
    for member in compiled['frontier']:
        assert 'abs(' not in str(member['alpha']['expression']), (member['realization'], member['alpha'])
        assert float(member['alpha']['decimal'][0]) >= modulus * (1 - 1e-9), (member['realization'], member['alpha'])
