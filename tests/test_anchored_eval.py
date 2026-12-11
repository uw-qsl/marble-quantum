"""Anchored families on the eval programs (eval/expected.json).

Term by term: the Hubbard program of eval/programs compiled and its circuit simulated against eval/oracles.py, the
dense `hubbard_majorana` at L = 1 and 2 (every column, u = 4 and 8), `hubbard_column` at L = 3 and 4 (columns spread over
the register; at L = 4 at most two particles per spin), the negative control t -> -t, and the gates of the term by
term: alpha = 4 t L^2 + u L^2 / 4 at 5 L^2 + 4b - 7 ANDs and 2 R at L = 2^b. The other runs: their alpha against their
targets, and the least alpha not above 3 p L / 2.

Run against a build of the extension with MARBLE_NATIVE=<build>/bindings/_native*.so (conftest)."""
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir
from qasm_count import layout_counts
from test_construction_declarations import circuit_producer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'eval'))
import oracles  # noqa: E402

PROGRAMS = ROOT / 'eval' / 'programs'


def program(name):
    return core_mlir.program(marble.check_file(PROGRAMS / f'{name}.mb'))


def frontier(name, targets, consts):
    text, _, diagnostics = compiler.compile(program(name), targets, consts, False, False, False)[:3]
    return json.loads(text)['frontier']


def alphas(name, targets, consts):
    return {r['realization']: float(r['alpha']['decimal'][0]) for r in frontier(name, targets, consts)}


def columns(L, t, u, codes):
    """alpha * the circuit's columns `codes`, as {row: amplitude} each, and the report's headline."""
    consts = {'t': t, 'u': u}
    text, runs, _ = compiler.simulate_columns(program('hubbard_torus_majorana'), {'L': [str(L)]}, consts, codes)
    report = json.loads(text)
    rows, cols, nonzeros, error, _ = runs[0]
    assert not error, error
    alpha = float(report['frontier'][0]['alpha']['decimal'][0])
    return report, [{r: alpha * a for r, a in nz} for nz in nonzeros]


def close(got, want, bound=1e-8):
    return max(abs(got.get(k, 0) - want.get(k, 0)) for k in set(got) | set(want)) < bound


@pytest.mark.parametrize('L', [1, 2])
@pytest.mark.parametrize('u', ['4', '8'])
def test_the_whole_matrix_at_one_and_two_sites_a_side(L, u):
    report, cols = columns(L, '1', u, list(range(2 ** (2 * L * L))))
    assert 'anchored' in report['frontier'][0]['realization'], report['frontier'][0]['realization']
    want = oracles.hubbard_majorana(L, 1.0, float(u))
    for c, got in enumerate(cols):
        assert close(got, {r: want[r, c] for r in np.nonzero(want[:, c])[0]}), c
    # the control: t -> -t is another matrix
    flipped = oracles.hubbard_majorana(L, -1.0, float(u))
    assert max(abs(cols[c].get(r, 0) - flipped[r, c]) for c in range(len(cols)) for r in range(len(flipped))) > 1.0


@pytest.mark.parametrize('u', ['4', '8'])
def test_columns_at_three_and_four_sites_a_side(u):
    rng = random.Random(26)
    three = [rng.randrange(2 ** 18) for _ in range(12)]
    _, cols = columns(3, '1', u, three)
    for c, got in zip(three, cols):
        assert close(got, oracles.hubbard_column(3, 1.0, float(u), c)), c
    four = []
    for _ in range(6):  # at most two particles per spin: the middle sectors are 1.7e8 states
        code = 0
        for spin in range(2):
            for q in rng.sample(range(16), rng.randrange(3)):
                code |= 1 << (spin * 16 + q)
        four.append(code)
    _, cols = columns(4, '1', u, four)
    for c, got in zip(four, cols):
        assert close(got, oracles.hubbard_column(4, 1.0, float(u), c)), c


def term_by_term(members: list) -> dict:
    """The term-by-term member (each family by its Pauli words): the least α, ties by T + R, of those that are neither
    the stars nor hold the diagonalization (the headline rule, as it chose before either), α and T known."""
    known = [m for m in members if not m['realization'].startswith('stars⟨') and 'diagonalization⟨' not in m['realization']
             and 'unknown' not in (m['t']['at'][0], m['alpha']['decimal'][0])]
    return min(known, key=lambda m: (float(m['alpha']['decimal'][0]), float(m['t']['at'][0]) + float(m['r']['at'][0])))


# at L = 4 and 8: from 16 the stars dominate term by term (compiler/unittests/AnchoredStarsTest.cpp)
@pytest.mark.parametrize('b', [2, 3])
@pytest.mark.parametrize('u', ['4', '8'])
def test_the_gates_of_term_by_term(b, u):
    L = 2 ** b
    head = term_by_term(frontier('hubbard_torus_majorana', {'L': [str(L)]}, {'t': '1', 'u': u}))
    assert float(head['alpha']['decimal'][0]) == pytest.approx(4 * L * L + float(u) * L * L / 4)
    assert int(head['t']['at'][0]) == 4 * (5 * L * L + 4 * b - 7)
    assert int(head['r']['at'][0]) == 2
    assert head['efficient']


def test_the_fallback_is_not_the_headline():
    for L in (1, 2, 3, 4):
        head = frontier('hubbard_torus_majorana', {'L': [str(L)]}, {'t': '1', 'u': '4'})[0]
        assert 'per-value' not in head['realization'] and head['efficient'], head['realization']


def test_tfim_ring_is_sqrt_j2_h2_times_n():
    for n in (3, 4, 6, 100):
        head = alphas('tfim_ring', {'n': [str(n)]}, {'J': '1', 'h': '1'})
        assert min(head.values()) == pytest.approx(n * 2 ** 0.5)


def test_tfim_torus_is_met_and_bettered():
    for h, want in (('1', 35.77708764), ('3.04438', 58.28097368)):
        found = alphas('tfim_torus', {'L': ['4']}, {'J': '1', 'h': h})
        assert found['anchored⟨dense window⟩'] == pytest.approx(want, abs=1e-6)
        assert min(found.values()) <= want


def test_j1j2_plaquette():
    for j2, want in (('1/2', 12.0), ('3/10', 13.6), ('7/10', 16.8)):
        found = alphas('j1j2_heisenberg_torus', {'L': ['4']}, {'J1': '1', 'J2': j2})
        assert min(found.values()) == pytest.approx(want, abs=1e-8)


def test_tasep_bonds_and_the_walsh_bound():
    for L in (3, 4, 6, 100):
        found = alphas('tasep_ring', {'L': [str(L)]}, {'p': '1'})
        assert min(found.values()) == pytest.approx(2 ** 0.5 * L)
        assert min(found.values()) <= 1.5 * L


@pytest.mark.parametrize("extent", [3, 5, 6, 7])
def test_hubbard_prices_the_digit_shifts_it_writes(extent):
    core = program("hubbard_torus_majorana")
    targets, consts = {"L": [str(extent)]}, {"t": "1", "u": "8"}
    priced_text, _, diagnostics, failed = compiler.compile(core, targets, consts, lower=False)
    assert not failed, diagnostics
    text, files, diagnostics, failed = compiler.compile(core, targets, consts)
    assert not failed, diagnostics
    report = json.loads(text)
    selected, = report["circuits"]
    assert selected.get("refusal") is None
    producer = circuit_producer(report, selected)
    assert "anchored" in producer["realization"]
    priced, = (point for point in json.loads(priced_text)["frontier"]
               if point["realization"] == producer["realization"])
    assert int(priced["gates"]["at"][0]) == selected["gates"]
    output = dict(files)
    gates, qubits, depth = layout_counts(output[selected["file"]])
    assert producer["countsAre"] == ["written"]
    assert int(producer["gates"]["at"][0]) == selected["afterPasses"]["gates"] == gates > 0
    assert (selected["afterPasses"]["qubits"], selected["afterPasses"]["depth"]) == (qubits, depth)
    assert {selected["file"], selected["unitaryFile"]} == output.keys()
