"""The anchored family's regression cases: each program compiled and its least-α circuit simulated
against the front end's denotation (tests/corpus_compile.py's compare), at sizes where the old reading went wrong.
- A word of no sweep (c·I beside the Pauli words) must not be dropped:
  Σ_k (Z_k + 1/2·I) must not compile to Σ_k Z_k at α = n.
- Gates are multiplied in order: Z(k) @ X(k + (n − 3)) @ X(k) is −Z at n = 3.
- An anchor's base must be decided ≥ 0: x − 1 (exploratory) must not be selected and then refused at lowering.
- A table entry past 64 bits must not be read as a 64-bit amount;
  a window of 32 anchors must not wrap the budget's check."""
import json
from pathlib import Path

import numpy as np
import pytest

import marble_quantum as marble
from corpus_compile import compare
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir


def program(tmp_path: Path, text: str):
    path = tmp_path / 'p.mb'
    path.write_text(text)
    return marble.check_file(path)


def simulated(prog, point: dict, explore: bool = False) -> dict:
    """The report at the point, after its least-α circuit matched the denotation."""
    text, blocks, diagnostics, _ = compiler.simulate(core_mlir.program(prog), {k: [str(v)] for k, v in point.items()},
                                                        {}, False, explore)
    report = json.loads(text)
    assert report['frontier'], diagnostics
    rows, cols, entries, error, _ = blocks[0]
    assert not error, error
    alpha = float(report['frontier'][0]['alpha']['decimal'][0])
    detail = compare(prog, point, {}, np.array(entries, dtype=complex).reshape(rows, cols), alpha)
    assert detail is None, (point, report['frontier'][0]['realization'], detail)
    return report


IDENTITY = '[| [i == j] | i, j : Qubits n |]'


@pytest.mark.parametrize('pauli, c, alpha', [('Z', '1/2', 1.5), ('X', '1/3', 4 / 3), ('Y', '-1/4', 1.25),
                                             ('Z', '2', 3.0)])
@pytest.mark.parametrize('n', [1, 2, 3])
def test_a_multiple_of_the_identity_is_a_term(tmp_path, pauli, c, alpha, n):
    prog = program(tmp_path, f'param n >= 1\nuse pauli(Qubits n)\nsum k : Range n. {pauli}(k) + ({c}) * {IDENTITY}\n')
    report = simulated(prog, {'n': n})
    words = [r for r in report['frontier'] if r['realization'] == 'anchored⟨Pauli words⟩']
    for r in words:  # the words carry the identity's weight: (1 + |c|)·n
        assert abs(float(r['alpha']['decimal'][0]) - alpha * n) < 1e-9, r['alpha']


def test_only_identities_are_not_words(tmp_path):
    prog = program(tmp_path, f'param n >= 1\nuse pauli(Qubits n)\nsum k : Range n. (1/2) * {IDENTITY}\n')
    report = simulated(prog, {'n': 2})
    assert all('Pauli words' not in r['realization'] for r in report['frontier'])


@pytest.mark.parametrize('n', [3, 4, 5])
@pytest.mark.parametrize('word', ['Z(k) @ X(k + (n - 3)) @ X(k)', 'X(k) @ Z(k + (n - 3)) @ Z(k)',
                                  'Y(k) @ X(k + (n - 3)) @ Z(k)', 'Z(k) @ X(k) @ X(k + (n - 3))'])
def test_gates_on_one_qubit_keep_their_order(tmp_path, n, word):
    prog = program(tmp_path, f'param n >= 3\nuse pauli(Qubits n)\nsum k : Range 2. {word}\n')
    simulated(prog, {'n': n})


@pytest.mark.parametrize('n', [2, 3])
def test_a_position_below_bit_0_is_no_anchor(tmp_path, n):
    # j >> −1 reads bit 0 of 2j, 0: the term at x = 0 is the identity (exploratory: the obligation a warning)
    prog = program(tmp_path, 'param n >= 2\nuse pauli(Qubits n)\n'
                             'sum x : Range n. [| (-1) ^ ((j >> (x + (0 - 1))) & 1) * [i == j] | i, j : Qubits n |]\n')
    report = simulated(prog, {'n': n}, explore=True)
    assert all('anchored' not in r['realization'] for r in report['frontier'])


@pytest.mark.parametrize('entry', ['1180591620717411303424', '-9223372036854775808', '9223372036854775807'])
@pytest.mark.parametrize('L', [2, 3])
def test_a_table_past_64_bits_is_no_shift(tmp_path, entry, L):
    prog = program(tmp_path, f'param L >= 2\ntable dx : Range 2 -> Index = ({entry}, -1)\nuse pauli(Qubits L)\n'
                             'sum x : Range L, d : Range 2. X(x) @ X((x + dx[d]) mod L)\n')
    simulated(prog, {'L': L})


def test_a_window_of_32_bits_is_past_the_budget(tmp_path):
    # one comprehension reading 32 bits: its window is past Budget::value_size (2^32 × 2^32 would wrap to 0)
    bits = ' * '.join(f'[bit(j, {p}) == 1]' for p in range(32))
    prog = program(tmp_path, f'param n >= 32\nuse pauli(Qubits n)\n[| {bits} * [i == j] | i, j : Qubits n |]\n')
    text, _, diagnostics, _ = compiler.compile(core_mlir.program(prog), {'n': ['32']}, {}, False, False, False)
    assert json.loads(text)['frontier'], diagnostics


@pytest.mark.parametrize('L', [3, 4])
@pytest.mark.parametrize('position', ['(x - 1) mod L', '(x + L - 1) mod L', '(x - (0 - 1)) mod L'])
def test_a_position_read_through_its_differences(tmp_path, L, position):
    # x − 1 is x + (−1): the reader unfolds a difference and a negation (an anchored family, Pauli words or dense)
    prog = program(tmp_path, f'param L >= 3\nuse pauli(Qubits L)\nsum x : Range L. Z(x) @ Z({position}) + X(x)\n')
    report = simulated(prog, {'L': L})
    assert any(r['realization'].startswith('anchored') for r in report['frontier']), report['frontier']


@pytest.mark.parametrize('n', [3, 4])
def test_a_negated_index_is_no_digit(tmp_path, n):
    # n − 1 − k counts down: no mixed-radix chain, so the whole term is no anchored family (its X(k) part is one, in a
    # sum of candidates; the others build the countdown)
    prog = program(tmp_path, 'param n >= 1\nuse pauli(Qubits n)\nsum k : Range n. Z(n - 1 - k) + X(k)\n')
    report = simulated(prog, {'n': n})
    assert all(not r['realization'].startswith('anchored') for r in report['frontier']), report['frontier']


def counted(report: dict):
    """The headline's lemma (its T and R at each target) is the circuit's, as written."""
    head = report['frontier'][0]
    for c in report['circuits']:
        k = c['target']
        assert (head['t']['at'][k], head['r']['at'][k]) == (str(c['t']), str(c['r'])), (k, head['realization'], c)


@pytest.mark.parametrize('table, d', [('Range 4 -> Index = (1, 0, 1, -1)', 2), ('Range 4 -> Index = (1, -1, 0, 0)', 4),
                                      ('Range 2 -> Index = (1, -1)', 2), ('Range 2 -> Index = (1, -1)', 4),
                                      ('Range 8 -> Index = (0, 1, 0, -1, 0, 1, 0, -1)', 4)])
def test_a_table_read_at_an_index_shorter_or_longer_than_it(tmp_path, table, d):
    # the lemma and the circuit both read only the entries below the
    # index's extent (Shift::amounts)
    prog = program(tmp_path, f'param L >= 3\ntable dx : {table}\nuse pauli(Qubits L)\n'
                             f'sum x : Range L, d : Range {d}. X(x) @ X((x + dx[d]) mod L)\n')
    text, blocks, _, _ = compiler.simulate(core_mlir.program(prog), {'L': ['3', '4', '8']}, {}, False, False)
    counted(json.loads(text))
    for L in (3, 4):
        simulated(prog, {'L': L})


@pytest.mark.parametrize('n', [2, 3])
@pytest.mark.parametrize('pin', ['j xor j xor (1 << k)', '(1 << k) xor j xor j', 'j xor (1 << k) xor j xor j'])
def test_the_column_read_twice_is_no_pin(tmp_path, n, pin):
    # j xor j is 0, so [i == j xor j xor 1<<k] pins i to 1<<k (rank one), not the X_k the reader made
    # of it; j read three times is j again (the last case is X_k)
    prog = program(tmp_path, f'param n >= 2\nuse pauli(Qubits n)\nsum k : Range n. [| [i == {pin}] | i, j : Qubits n |]\n')
    simulated(prog, {'n': n})
