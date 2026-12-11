"""The simulator keeps a basis state's key as wide as the circuit's positions, 64, 128, 256 or 512 bits (Simulate.cpp).
The class: circuits whose qubits straddle each width, each simulated column against rows derived here by hand.

T_n = [| [j == i + 1] | i, j : Qubits n |] + [| [i == j + 1] | i, j : Qubits n |] has, in column c, a 1 at rows c - 1
and c + 1 (those inside [0, 2^n)); a Kronecker product of k copies has, in the column of digits (c_1 .. c_k), a 1 at
every row whose digits are each c_m - 1 or c_m + 1. One copy takes 3n + 4 qubits (61, 64, 67 at n = 19, 20, 21; 127,
130 at 41, 42), three copies 5n + 14 (249 .. 264 at n = 47 .. 50), four copies 379 at n = 60 (a
guard of the class the key widths were shown right for by identity alone)."""
import json

import pytest

import native_override  # noqa: F401  (the build MARBLE_NATIVE names, before marble loads one)
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

ONE = '([| [j == i + 1] | i, j : Qubits n |] + [| [i == j + 1] | i, j : Qubits n |])'
# (n, copies): below, at and above 64, 128 and 256 qubits, and far above
SIZES = [(19, 1), (20, 1), (21, 1), (22, 1), (41, 1), (42, 1), (43, 1), (30, 2), (31, 2), (47, 3), (48, 3), (49, 3),
         (50, 3), (60, 4)]


def rows_of(n, copies, digits):
    rows = {0}
    for k, digit in enumerate(digits):
        rows = {row + (entry << (n * k)) for row in rows for entry in (digit - 1, digit + 1) if 0 <= entry < 2 ** n}
    return rows


@pytest.mark.parametrize(('n', 'copies'), SIZES)
def test_a_column_is_its_rows_whatever_the_width_of_the_circuits_keys(n, copies):
    core = core_mlir.program(marble.check_source(f'param n >= 2\n{" kron ".join([ONE] * copies)}\n'))
    # an inner column, the first (a digit 0 has one row) and the last (2^n - 1 has one row)
    columns = {'inner': [5] * copies, 'first': [0] * copies, 'last': [2 ** n - 1] * copies,
               'mixed': [0, 2 ** n - 1, 6, 1][:copies]}
    asked = [sum(digit << (n * k) for k, digit in enumerate(digits)) for digits in columns.values()]
    text, runs, _ = compiler.simulate_columns(core, {'n': [str(n)]}, {}, asked, frontier='')
    parsed = json.loads(text)
    checked = 0
    for entry, run in zip(parsed['circuits'], runs):
        assert not entry.get('refusal'), entry
        assert not run[3], run[3]
        mark = entry['headline']
        place = int(mark.split()[1]) if mark.startswith('frontier') else (1 if mark == 'least α·(T + R)' else 0)
        member = parsed['frontier'][place]
        alpha = float(member['alpha']['decimal'][entry['target']])
        qubits = int(member['qubits']['at'][entry['target']])
        for (name, digits), nonzeros in zip(columns.items(), run[2]):
            got = {int(row): alpha * complex(amplitude) for row, amplitude in nonzeros}
            got = {row: value for row, value in got.items() if abs(value) > 1e-8}
            assert set(got) == rows_of(n, copies, digits), (name, qubits)
            assert all(abs(value - 1) < 1e-8 for value in got.values()), (name, qubits, got)
            checked += 1
    assert checked >= len(columns)
