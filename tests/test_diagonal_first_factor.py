import pytest

import marble_quantum as marble
from boundary import same_denotation
from marble_quantum.syntax import core_mlir_read
from simulated import applied


@pytest.mark.parametrize('weight, original', [
    ('i^7 * (i + 1)^9', '9'),
    ('[i < N - 1] * (i + 1)^9', '9'),
    ('(j + 2)^6 * (j + 1)^11', '11'),
])
def test_diagonal_factors_halve_only_the_first_factor(weight, original):
    source = f'param N >= 2\n[| [i == j] * {weight} | i, j : Range N |]\n'
    right, applications = applied(source, 'diagonal factors')
    assert applications == 1
    assert f'^{original}' in right or f'^ {original}' in right
    assert same_denotation(marble.check_source(source), core_mlir_read.read(right, '<diagonal factors>'), source)
