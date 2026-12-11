"""A power of a base that changes sign over the index, [i == j] * (2 i - 2^n + 1)^k: its magnitude is its base's largest
magnitude to the power k, |x^k| = |x|^k, read from the base and never from the power multiplied out. So the per-value
loader's alpha is (2^n - 1)^k for odd and even k alike, on both sides of the size at which a power stays unexpanded
(k = 36 here), and it is tight: the certificate's lower bound, the entry on its pin, is the same power.

Before: an odd k gave alpha = max(|P|, |-P|) of the power multiplied out and tightness unknown; from k = 35 the lower
bound |pow(1 - 2^n, k)| and alpha (2^n - 1)^k were two forms of one value that nothing compared, and every search ran
to its budget (k = 33 and k = 64 did not end)."""
import growth
import pytest

from simulated import report

SIZES = {'n': 4}


def members(k):
    result = report(f'param n\n[| [i == j] * (2 * i - 2^n + 1)^{k} | i, j : Qubits n |]', SIZES)
    return result['frontier']


def loader(k):
    return next(member for member in members(k) if member['realization'].startswith('per-value loader'))


@pytest.mark.parametrize('k', [2, 3, 5, 17, 33, 34, 35, 36, 37, 64, 65, 129])
def test_the_loaders_alpha_is_the_bases_bound_to_the_power_and_tight(k):
    member = loader(k)
    assert member['alpha']['at'] == [str(15 ** k)], member['alpha']
    assert member['verdicts']['tight']['verdict'] == ['yes'], member['verdicts']


@pytest.mark.parametrize('k', [2, 3, 35, 36, 37, 129])
def test_no_alpha_is_the_power_multiplied_out(k):
    """Each member's alpha is the base's bound to the power k written once with its exponent, (2^n - 1)^k (the product
    member's times its 3^k), never the power's k + 1 terms multiplied out."""
    for member in members(k):
        assert member['alpha']['expression'].endswith(f'(2^n - 1)^{k}'), (member['realization'][:60], member['alpha'])


@pytest.mark.parametrize('k', [2, 3, 5, 17, 33, 34, 35, 36, 37, 64, 65, 129, 645, 647, 1025])
def test_every_member_is_tight(k):
    """The product of k copies of the base's block encoding too: its alpha is 3^k times the same power, a base written
    once with its exponent, so the factor it shares with the lower bound cancels. Past k = 646 that ratio, 3^k, is past
    a double's range: the constant is still its certified decimal (Certify/Verdicts.cpp, tightConstant)."""
    for member in members(k):
        assert member['verdicts']['tight']['verdict'] == ['yes'], (member['realization'][:60], member['verdicts'])


def steps(k):
    return report(f'param n\n[| [i == j] * (2 * i - 2^n + 1)^{k} | i, j : Qubits n |]', SIZES)['work']['steps']


LADDER = [2 ** e for e in range(6, 15, 2)]  # k = 2^6 .. 2^14


def test_the_work_is_polylog_in_the_exponents_value():
    assert growth.order([(k, steps(k)) for k in LADDER]) <= 0.25


@pytest.mark.parametrize('k', [3, 36])
def test_the_loader_is_tight_on_a_base_one_end_of_which_is_zero(k):
    """The loader's alpha max(2^n, 2^n - 2)^k is (2^n)^k, the maximum decided by its items' difference: equal to the
    lower bound 2^(k n)."""
    result = report(f'param n\n[| [i == j] * (2 * i - 2^n)^{k} | i, j : Qubits n |]', SIZES)
    loaded = next(member for member in result['frontier'] if member['realization'].startswith('per-value loader'))
    assert loaded['verdicts']['tight']['verdict'] == ['yes'], loaded['verdicts']
