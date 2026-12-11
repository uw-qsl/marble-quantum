"""tools/certificate_check.py's own readers: a ball's ends (infinite ones too), and a result whose α is unknown at a size
still has its other bounds checked."""
import math

import certificate_check as K


def test_a_ball_reads_decimals_fractions_and_infinite_ends():
    assert K.ball('[3.5, 4]') == (3.5, 4.0)
    assert K.ball('[1/3, 2/3]') == (1 / 3, 2 / 3)
    assert K.ball('[-inf, 3]') == (-math.inf, 3.0)
    low, high = K.ball('[inf, inf]')
    assert low == math.inf and high == math.inf
    assert K.ball('unknown') is None
    assert K.ball('[1e+60, 2e+60]') == (1e60, 2e60)


def test_a_ball_that_cannot_be_read_is_an_error_not_a_skipped_bound():
    import pytest
    for text in ('[1, ]', '[nonsense, 3]', '3', ''):
        with pytest.raises(ValueError):
            K.ball(text)
