"""Per-sector frames: the compression of
the lattice Boltzmann collision blocks of eval/programs, whose sectors are given by the velocity reversals' parity bits.
Each sector's frame is a reduction on the bits its columns vary on, under a flag of the others, its first column's
tensor factors split off by one-qubit rotations and, where its second column is a product less its entry at e_0, that
column by the chain: F1 at 312 T + 105 R (with the one frame it would be 1900 T + 129 R), α still σ₁. The D3Q27 blocks'
emitted OpenQASM is simulated from its text against the oracles' matrices; the neighbouring lattices' counts are
pinned."""
import importlib.util
import itertools
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir
from qasm_count import count
from qasm_sparse import block

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location('oracles', ROOT / 'eval' / 'oracles.py')
oracles = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(oracles)


def compile_program(name, targets=None, consts=None, emit=False):
    program = core_mlir.program(marble.check_file(ROOT / 'eval' / 'programs' / f'{name}.mb'))
    report, files, diagnostics, failed = compiler.compile(
        program, {k: [str(v)] for k, v in (targets or {}).items()}, consts or {}, False, False, emit)
    assert not failed, diagnostics
    return json.loads(report)['frontier'], files


def counts(head):
    return head['t']['at'][0], head['r']['at'][0], head['qubits']['at'][0]


def digits_embedded(matrix):
    """The 27 × 27 matrix of three base-3 digits on the 64 codes (two bits a digit, the first digit highest)."""
    out = np.zeros((64, 64))
    code = [(a << 4) | (b << 2) | c for a, b, c in itertools.product(range(3), repeat=3)]
    for i, ci in enumerate(code):
        for j, cj in enumerate(code):
            out[ci, cj] = matrix[i, j]
    return out


def simulated(files, head, shape):
    qasm = [text for name, text in files if not name.endswith('.unitary.qasm')]
    assert tuple(int(head[key]['at'][0]) for key in ('t', 'r')) == count(qasm[0])
    return float(head['alpha']['decimal'][0]) * block(qasm[0])[:shape[0], :shape[1]]


# (program, consts, counts the sectors' frames give, counts the one frame gave): the D3Q27 blocks split into four windows
D3Q27 = [
    ('lbm_d3q27_moment_collision', {}, ('312', '105', '16'), ('1900', '129', '16'), lambda: oracles.moment_collision()),
    ('lbm_bgk_collision_d3q27', {'omega': '3/2'}, ('312', '105', '16'), ('1900', '129', '16'),
     lambda: oracles.bgk('d3q27_digits', 1.5)),
]


@pytest.mark.parametrize('name, consts, now, before, oracle', D3Q27, ids=[d[0] for d in D3Q27])
def test_the_d3q27_blocks_by_sector_frames(name, consts, now, before, oracle):
    frontier, files = compile_program(name, consts=consts, emit=True)
    head = frontier[0]
    assert head['realization'].startswith('compression⟨split 2+2+2+2')
    priced, _ = compile_program(name, consts=consts)
    assert priced[0]['realization'] == head['realization']
    assert counts(priced[0]) == now != before
    assert int(now[0]) + int(now[1]) < int(before[0]) + int(before[1])  # fewer T + R
    assert set(priced[0]['countsAre']) == {'exact'} and head['efficient']
    got = simulated(files, head, (64, 64))
    assert np.allclose(got, digits_embedded(oracle()), atol=1e-8)  # α·B is the block, 0 on padding


def test_the_lattice_variant_has_the_same_core():
    """I_{2^n} ⊗ F1: the kron factor is a constant, the compression the same circuit on 17 qubits."""
    frontier, _ = compile_program('lbm_d3q27_moment_collision_lattice', targets={'n': 1})
    head = frontier[0]
    assert head['realization'].startswith('(diagonal⟨identity⟩ ⊗ compression⟨split 2+2+2+2')
    assert counts(head)[:2] == ('312', '105')
    assert float(head['alpha']['decimal'][0]) == pytest.approx(5.790087099, abs=1e-8)


def test_a_compression_of_one_window_is_the_one_frame():
    """D3Q15's block is one window of eight columns (no sector split): its frame is the whole register's, the counts."""
    frontier, _ = compile_program('lbm_bgk_collision_d3q15', consts={'omega': '3/2'})
    head = frontier[0]
    assert head['realization'].startswith('compression⟨8, c = -1/2')
    assert counts(head) == ('1488', '349', '11')  # 1524 T before the reduction by minors


def test_the_d3q19_block_at_three_halves_is_compressed_at_sigma1():
    """D3Q19 at ω = 3/2: its windows' cores whose σ₁² is rational are reduced by their scales (Dense.h's
    ScaledColumns), so an entry that is 0 is decided, and compression takes them at σ₁,
    the eval's target, its emitted OpenQASM the oracle's block on the 19 codes (0 on the padding)."""
    frontier, files = compile_program('lbm_bgk_collision_d3q19', consts={'omega': '3/2'}, emit=True)
    head = frontier[0]
    assert head['realization'].startswith('compression⟨8, c = -1/2, σ₁⟩')
    assert float(head['alpha']['decimal'][0]) == pytest.approx(2.2105060348, abs=1e-9)
    priced, _ = compile_program('lbm_bgk_collision_d3q19', consts={'omega': '3/2'})
    assert priced[0]['realization'] == head['realization']
    assert counts(priced[0])[:2] == ('3244', '513')
    assert set(priced[0]['countsAre']) == {'exact'} and head['efficient']
    want = np.zeros((32, 32))
    want[:19, :19] = oracles.bgk('d3q19', 1.5)
    assert np.allclose(simulated(files, head, (32, 32)), want, atol=1e-8)
