"""The storage map."""
import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum.types import rtypes as R
from marble_quantum.types.storage import basis_state_for_value, padding, stored, basis_states_for_values, width

TYPES = ['Range 3', 'Range 2 * Range 3', 'Qubits 2', 'Range 1', 'Range 3 * Range 1 * Range 5', '(Range 2 * Range 3) * Range 3']


def t(text):
    return marble.type_from_text(text)


def test_spec_example():
    r23 = t('Range 2 * Range 3')
    assert width(r23) == 3
    assert basis_states_for_values(r23) == [0b000, 0b001, 0b010, 0b100, 0b101, 0b110]
    assert padding(r23) == [0b011, 0b111]
    assert basis_state_for_value(r23, (1, 2)) == 6
    assert R.values(r23).index((1, 2)) == 5


def test_widths():
    assert width(t('Range 1')) == 0
    assert width(t('Range 2')) == 1
    assert width(t('Range 3')) == 2
    assert width(t('Range 4')) == 2
    assert width(t('Range 5')) == 3
    assert width(t('Qubits n'), {'n': 4}) == 4
    assert padding(t('Qubits 3')) == []


@pytest.mark.parametrize('text', TYPES)
def test_basis_states_increase_in_value_order(text):
    states = basis_states_for_values(t(text))
    assert all(x < y for x, y in zip(states, states[1:]))
    assert len(states) == R.count(t(text))
    assert all(0 <= s < 2 ** width(t(text)) for s in states)


@pytest.mark.parametrize('out_text,in_text', [('Range 3', 'Range 3'), ('Range 2 * Range 3', 'Qubits 2'),
                                              ('Qubits 2', 'Range 2 * Range 3'), ('Range 2 * Range 3', 'Range 3')])
def test_lemma1_stored_matrix(out_text, in_text):
    rng = np.random.default_rng(7)
    out, inp = t(out_text), t(in_text)
    a = rng.normal(size=(R.count(out), R.count(inp))) + 1j * rng.normal(size=(R.count(out), R.count(inp)))
    s = stored(a, out, inp)
    assert s.shape == (2 ** width(out), 2 ** width(inp))
    rows, cols = basis_states_for_values(out), basis_states_for_values(inp)
    assert np.array_equal(s[np.ix_(rows, cols)], a)                       # (a) A on the value states, same order
    assert not s[padding(out), :].any() and not s[:, padding(inp)].any()  # zero on padding
    assert np.isclose(np.linalg.norm(s, 2), np.linalg.norm(a, 2))        # (b) sigma_1 unchanged


def test_basis_state_rejects_non_values():
    with pytest.raises(ValueError):
        basis_state_for_value(t('Range 3'), 3)
    with pytest.raises(ValueError):
        basis_state_for_value(t('Range 2 * Range 3'), (1,))


def test_stored_corpus_matrix():
    prog = marble.check_source('table w : Range 3 -> Value = (1, 2, 3)\n'
                               '[| w[i.2] * [i == j] | i, j : Range 2 * Range 3 |]\n')
    a = marble.evaluate_with_doubles(prog, {}).matrix
    s = stored(a, prog.result_type.out, prog.result_type.inp)
    assert np.allclose(np.diag(s), [1, 2, 3, 0, 1, 2, 3, 0])
