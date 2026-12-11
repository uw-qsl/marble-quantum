"""Per-piece χ: each per-site eval run's
`_lattice` program (I on Qubits n ⊗ block) at the block's own α, which is σ₁ wherever the block's is, at n = 1, 2, 3 and
100 (2^100 sites), the same construction with the same T and R and the block's σ₁ certificate; the D2Q9 BGK, D2Q5
and D3Q15 BGK lattices simulated from their emitted OpenQASM against I ⊗ the oracle's block."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.report_certificate import certificate_at
from marble_quantum.syntax import core_mlir
from qasm_sim import block

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location('oracles', ROOT / 'eval' / 'oracles.py')
oracles = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(oracles)

SITES = (1, 2, 3, 100)
# (block, consts, whether the block has a σ₁ certificate (lo = α), oracle of its matrix)
BLOCKS = [
    ('lbm_d3q27_moment_collision', {}, True, None),
    ('lbm_bgk_collision_d2q9', {'omega': '1'}, True, lambda: oracles.bgk('d2q9', 1.0)),
    ('lbm_bgk_collision_d2q9', {'omega': '3/2'}, True, lambda: oracles.bgk('d2q9', 1.5)),
    ('lbm_bgk_collision_d3q15', {'omega': '1'}, True, lambda: oracles.bgk('d3q15', 1.0)),
    ('lbm_bgk_collision_d3q15', {'omega': '3/2'}, True, lambda: oracles.bgk('d3q15', 1.5)),
    ('lbm_bgk_collision_d3q19', {'omega': '1'}, False, None),
    ('lbm_bgk_collision_d3q27', {'omega': '1'}, False, None),
    ('lbm_bgk_collision_d3q27', {'omega': '3/2'}, True, None),
    ('lbm_d3q27_quadratic', {}, True, None),
    ('lbm_quadratic_collision_d2q9', {}, True, None),
    ('lbm_advection_diffusion_equilibrium_d2q5', {'ux': '0', 'uy': '0'}, False,
     lambda: oracles.equilibrium_d2q5(0.0, 0.0)),
]


def compile_program(name, targets=None, consts=None, emit=False):
    program = core_mlir.program(marble.check_file(ROOT / 'eval' / 'programs' / f'{name}.mb'))
    report, files, diagnostics, failed = compiler.compile(
        program, {k: [str(v)] for k, v in (targets or {}).items()}, consts or {}, False, False, emit)
    assert not failed, diagnostics
    return json.loads(report)['frontier'][0], files


def costs(head):
    return head['t']['at'][0], head['r']['at'][0]


@pytest.mark.parametrize('name, consts, certified, oracle', BLOCKS, ids=[f'{b[0]}-{b[1].get("omega", "")}' for b in BLOCKS])
def test_a_lattice_is_at_its_blocks_sigma1(name, consts, certified, oracle):
    alone, _ = compile_program(name, consts=consts)
    for n in SITES:
        head, _ = compile_program(f'{name}_lattice', {'n': n}, consts)
        assert head['alpha']['decimal'] == alone['alpha']['decimal'], (n, head['realization'])
        assert costs(head) == costs(alone), (n, head['realization'], alone['realization'])
        assert head['efficient']  # (exact only where the block is square: a Kronecker product moves non-square rows by bounded swaps)
        # the σ₁ certificate: the lattice's lo at least the block's (⊗ with I keeps it; the lattice's class
        # has members of its own), r's upper end α/lo
        if alone['lo']['decimal'] != ['unknown']:
            assert float(head['lo']['decimal'][0]) >= float(alone['lo']['decimal'][0]) * (1 - 1e-9), head['lo']
        if certified:  # lo is α: tight with C = 1 and r's upper end exactly 1 (lo's decimal rounds down, α's to nearest)
            tight = certificate_at(head, 0)['verdicts']['tight']
            assert (tight['verdict'], tight['constant']) == ('yes', '1'), head['verdicts']
            assert head['lo']['at'] == head['alpha']['at'] and head['ratio']['high'] == ['1.000000000'], head['lo']



def test_the_two_sided_block_of_a_lattice_is_compressed():
    """c = 0 (omega = 1): the block's two-sided compression is the lattice's too, at the block's own costs
    (366 T + 58 R for D2Q9, 842 T + 176 R for D3Q15)."""
    for name, expected in (('lbm_bgk_collision_d2q9', ('366', '58')), ('lbm_bgk_collision_d3q15', ('842', '176'))):
        head, _ = compile_program(f'{name}_lattice', {'n': 2}, {'omega': '1'})
        assert head['realization'].startswith('(diagonal⟨identity⟩ ⊗ compression⟨')
        assert costs(head) == expected


@pytest.mark.parametrize('name, consts, certified, oracle',
                         [b for b in BLOCKS if b[3] is not None and b[0] != 'lbm_bgk_collision_d3q15'],
                         ids=lambda v: v if isinstance(v, str) else None)
def test_the_lattice_circuit_is_identity_times_the_block(name, consts, certified, oracle):
    head, files = compile_program(f'{name}_lattice', {'n': 1}, consts, emit=True)
    qasm = [text for file, text in files if not file.endswith('.unitary.qasm')]
    matrix = np.asarray(oracle(), dtype=float)
    rows = 1 << max(1, (matrix.shape[0] - 1).bit_length())  # the block's rows at their codes
    cols = 1 if matrix.shape[1] == 1 else 1 << max(1, (matrix.shape[1] - 1).bit_length())
    got = float(head['alpha']['decimal'][0]) * block(qasm[0])
    want = np.zeros((2 * rows, 2 * cols))
    for site in range(2):
        want[site * rows:site * rows + matrix.shape[0], site * cols:site * cols + matrix.shape[1]] = matrix
    assert got.shape == want.shape, (got.shape, want.shape)
    assert np.allclose(got, want, atol=1e-8)
