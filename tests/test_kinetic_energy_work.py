"""The kinetic energy of two particles in a periodic box (eval/programs/kinetic_first_quantized.mb, the sweep's R28) and
its terms alone: their compile work flat in np, the bits of a momentum component. The work would be linear in np (9.4M
steps and a certificate cut at np = 10^6, 10M steps and the per-value loader's tightness unknown at 2^40 and 2^100) if
two forms of one value of 2^np were compared through 2^np's digits (a comparison, an angle, a formal expansion, a sum
over k evaluated to a number), where their forms decide.

Flat: the order over the upper half of np = 10^3 .. 10^6 (growth.order), where 2^np's digits are within the bits budget
and a reader of them grows with np; and past that budget, at 2^40 and 2^100, the loader's tightness decided as at 10^3,
no cut, within twice the work at 10^6 (the exponent's own bits)."""
import growth
import pytest

from simulated import report

LADDER = [10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6]
PAST_THE_BITS = [2 ** 40, 2 ** 100]
TERMS = {
    'j': '[| [i == j] * j | i, j : Qubits np |]',
    'j squared': '[| [i == j] * j^2 | i, j : Qubits np |]',
    'a component': '[| [i == j] * (j mod 2^(np - 1)) | i, j : Qubits np |]',
    'its square': '[| [i == j] * (j mod 2^(np - 1))^2 | i, j : Qubits np |]',
    'two squares': '[| [i == j] * (sum k : Range 2. ((j div 2^(np * k)) mod 2^(np - 1))^2) | i, j : Qubits (2 * np) |]',
    'the kinetic energy': '[| [i == j] * 0.5 * (sum k : Range 6. ((j div 2^(np * k)) mod 2^(np - 1))^2) '
                          '| i, j : Qubits (6 * np) |]',
}


def compiled(name, np_):
    return report('param np >= 2\n' + TERMS[name], {'np': np_})


@pytest.mark.parametrize('name', TERMS)
def test_the_work_is_flat_in_the_bits_of_a_component(name):
    steps = [compiled(name, n)['work']['steps'] for n in LADDER]
    assert growth.order(list(zip(LADDER, steps))) <= 0.25, steps
    for n in PAST_THE_BITS:
        r = compiled(name, n)
        assert r['work']['steps'] <= 2 * steps[-1], (n, r['work']['steps'], steps)
        assert not [w for w in r.get('warnings', []) if w.get('code') == 'certificate'], (n, r['warnings'])
        loaders = [m for m in r['frontier'] if m['realization'].startswith('per-value loader')]
        assert loaders and loaders[0]['verdicts']['tight']['verdict'] == ['yes'], (n, r['frontier'])
