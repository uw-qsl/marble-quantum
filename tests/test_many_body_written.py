"""The many-body constructions in the circuit vocabulary (stars, momentum basis, classes), lowered: each fault class the
stage-2b trace found, by its generator rather than its one witness.

- A found bound the subnormalization reads is found (the momentum basis's eigenvalue sum: the form that reads the
  found matrix notes it): at L = 1 and 2, where the momentum basis leads, its alpha is a number.
- Every lowered circuit is the one its lemma counts (the compiler's written-against-counted checks, LowerAll and Lower):
  the stars at L = 4 and 8 with 0, 1 and 2 controls around them (a Pauli word's Y is S X S-dagger with only the X under
  the controls in force; the torus network's backward pass at L = 8 written from its forward pass's state; positions on
  the torus whose stride is a product), and the classes at every table and N not a power of two (a flag below a bound
  priced in a list of stretches keeps its qubit).
- Where no component is flagged (N = 1) the classes declare the flags' register empty, as the writer does.
"""
import json
from pathlib import Path

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

ROOT = Path(__file__).resolve().parent.parent
HUBBARD = ROOT / 'eval' / 'programs' / 'hubbard_torus_majorana.mb'
CASES = ROOT / 'tests' / 'integration_cases'
# the same Hamiltonian with 0, 1, 2 and 3 controls around the stars: the stars' own flag folds all of them into one root
FOUR_CONTROLS = (CASES / 'stars_three_controls.mb').read_text().rstrip('\n').rsplit('\n', 1)[0] + (
    '\nH + 2 * ((((H + 3 * I) @ (H + 5 * I) + 7 * I) @ (H + 11 * I) + 13 * I) @ (H + 17 * I))\n')
CONTROLS = [HUBBARD, CASES / 'stars_two_controls.mb', CASES / 'stars_three_controls.mb', 'four controls']
TABLES = ['1, -1, -1, 1', '2, -1, -1, 2', '1, -2, -2, 1', '3, -1, -1, 1']


def classes(table: str) -> str:
    return (f'param N\ntable kel : Range 2 * Range 2 -> Value = ({table})\n'
            'def G = [| [i == j.1 + j.2] | i : Range (N + 1), j : Range N * Range 2 |]\n'
            'def Q = [| [i.1 == j.1] * kel[i.2, j.2] | i, j : Range N * Range 2 |]\nG @ Q @ G\'\n')


def lowered(text: str, sizes: dict, consts: dict):
    report, files, _, failed = compiler.compile(text, {k: [str(v)] for k, v in sizes.items()}, consts, False, False,
                                                True)
    return json.loads(report), dict(files), failed


def test_the_momentum_basis_finds_its_alpha_at_the_sides_where_it_leads():
    # L = 1, 2: the momentum basis is the least alpha there, its bound found by lowering (at L = 4 a sum's entry may
    # stay open)
    text = core_mlir.program(marble.check_file(HUBBARD))
    for side in (1, 2):
        for u in ('4', '8'):
            report, _, _ = lowered(text, {'L': side}, {'t': '1', 'u': u})
            found = [m for m in report['frontier'] if 'diagonalization⟨' in m['realization']]
            for m in found:
                assert m['alpha']['decimal'][0] != 'unknown', (side, u, m['realization'][:80])
            assert found, (side, u)


def test_the_stars_are_written_as_counted_under_zero_one_and_two_controls():
    for path in CONTROLS:
        program = marble.check_source(FOUR_CONTROLS) if path == 'four controls' else marble.check_file(path)
        name = getattr(path, 'name', path)
        text = core_mlir.program(program)
        for side in (4, 8):
            report, files, failed = lowered(text, {'L': side}, {'t': '1', 'u': '4'})
            assert not failed, (name, side)
            assert any('stars⟨' in m['realization'] for m in report['frontier'] if m['headline']), (name, side)
            assert report['circuits'] and files, (name, side)


def test_every_frontier_entry_with_a_momentum_basis_under_controls_is_written_within_its_count():
    # the entries that are not headlines too: each is lowered (the compiler's written-against-counted check: the circuit's
    # qubits, T, R and gates are within the entry's counts), under 0 to 3 outer controls, L = 3..8
    for path in CONTROLS:
        program = marble.check_source(FOUR_CONTROLS) if path == 'four controls' else marble.check_file(path)
        text = core_mlir.program(program)
        for side in range(3, 9):
            _, _, _, failed = compiler.compile(text, {'L': [str(side)]}, {'t': '1', 'u': '4'}, False, False, True, None,
                                               't+r', [], True, 'off', 'diagonalization')
            assert not failed, (getattr(path, 'name', path), side)


def test_the_classes_are_written_as_counted_at_every_table_and_unpadded_size():
    for table in TABLES:
        text = core_mlir.program(marble.check_source(classes(table)))
        for n in (3, 5, 6, 7):
            report, files, failed = lowered(text, {'N': n}, {})
            assert not failed, (table, n)
            assert report['circuits'] and files, (table, n)


def test_the_classes_declare_the_flags_register_where_no_component_is_flagged():
    for table in TABLES:
        report, files, failed = lowered(core_mlir.program(marble.check_source(classes(table))), {'N': 1}, {})
        assert not failed and report['circuits'], table
        written = files['N=1.qasm']
        assert 'qubit[0] ' in written, (table, written[:400])
