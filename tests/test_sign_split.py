import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum.syntax import core_mlir_read
from simulated import applied


@pytest.mark.parametrize('coefficient', (2, 4))
@pytest.mark.parametrize('modulus', (None, 4, 3))
@pytest.mark.parametrize('reverse', (False, True))
def test_sign_split_uses_the_even_summand(coefficient, modulus, reverse):
    left, right = ('j', 'i') if reverse else ('i', 'j')
    exponent = f'{left} + {coefficient} * {right}'
    if modulus is not None:
        exponent = f'({exponent}) mod {modulus}'
    source = f'param N >= 3\n[| (-1)^({exponent}) | i,j : Range N |]'
    written, count = applied(source, 'exponential split')
    if modulus == 3:
        assert count == 0, written
        return
    assert count == 1, written
    reduced = core_mlir_read.read(written, '<even summand>')
    for extent in (3, 4, 5):
        expected = np.array([[(-1) ** (j if reverse else i) for j in range(extent)]
                             for i in range(extent)])
        actual = marble.evaluate_with_doubles(reduced, {'N': extent}, {}).matrix
        assert np.array_equal(actual, expected), written
