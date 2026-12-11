"""The eval's FEM assembly forms:
the periodic Q4 Poisson assembly G D G' with G = [x.1 == (e.1 + ox[e.3]) mod 2^n and x.2 == (e.2 + oy[e.3]) mod 2^n]
reaches its σ₁ = 4 at n = 1, 2, 3 and 100 (2^100 nodes), efficient, with T linear in n; the elasticity assembly
through the same gather at 4·100/91, its block read from the table's index maps; both with the
inclusion's two phases at 4·3 = 12 and 4·300/91 = 1200/91 (the elasticity's by the select over the phases, the
Poisson's by the sum 1 + 2·[box] of its moduli, at the select's α);
each emitted OpenQASM simulated against the assembled matrix."""
import json
from pathlib import Path

import numpy as np
import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir
from qasm_sim import block

import importlib.util

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location('oracles', ROOT / 'eval' / 'oracles.py')
oracles = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(oracles)

SIZES = (1, 2, 3, 100)


def compile_program(name, n, emit=False):
    program = core_mlir.program(marble.check_file(ROOT / 'eval' / 'programs' / f'{name}.mb'))
    report, files, diagnostics, failed = compiler.compile(program, {'n': [str(n)]}, {}, False, False, emit)
    assert not failed, diagnostics
    return json.loads(report)['frontier'][0], files


@pytest.mark.parametrize('n', SIZES)
def test_poisson_is_at_its_sigma1(n):
    head, _ = compile_program('fem_q4_poisson_periodic', n)
    assert head['alpha']['decimal'][0] == '4.000000000', head['realization']
    assert head['efficient'], head['realization']
    assert head['realization'].count('gather') == 2, head['realization']
    t, r = int(head['t']['at'][0]), int(head['r']['at'][0])
    assert r == 10
    if n >= 2:
        assert t == 16 * n + 12  # linear in n, one AND per carry of the four adds: polylog in the 2^n nodes


@pytest.mark.parametrize('n', (1, 2))
def test_poisson_circuit_is_the_assembled_matrix(n):
    head, files = compile_program('fem_q4_poisson_periodic', n, emit=True)
    qasm = [text for file, text in files if not file.endswith('.unitary.qasm')]
    want = np.asarray(oracles.assemble_periodic(2 ** n, oracles.Q1, oracles.Q1_CORNERS, 1), dtype=float)
    got = float(head['alpha']['decimal'][0]) * block(qasm[0])
    assert got.shape == want.shape, (got.shape, want.shape)
    assert np.allclose(got, want, atol=1e-8)


CASES = {  # program: its α, its element, corners, dofs per node, and modulus field
    'fem_q4_elasticity_periodic': ('4.395604396', oracles.KE, oracles.KE_CORNERS, 2, None),
    'fem_q4_poisson_periodic_inclusion': ('12.00000000', oracles.Q1, oracles.Q1_CORNERS, 1, oracles.inclusion),
    'fem_q4_elasticity_periodic_inclusion': ('13.18681319', oracles.KE, oracles.KE_CORNERS, 2, oracles.inclusion),
}


@pytest.mark.parametrize('name, n', [('fem_q4_elasticity_periodic', 1), ('fem_q4_poisson_periodic_inclusion', 1),
                                     ('fem_q4_poisson_periodic_inclusion', 2),
                                     ('fem_q4_elasticity_periodic_inclusion', 1)])
def test_circuit_is_the_assembled_matrix(name, n):
    _, k, corners, dofs, field = CASES[name]
    head, files = compile_program(name, n, emit=True)
    qasm = [text for file, text in files if not file.endswith('.unitary.qasm')]
    args = (2 ** n, k, corners, dofs) + ((field(2 ** n),) if field else ())
    want = np.asarray(oracles.assemble_periodic(*args), dtype=float)
    got = float(head['alpha']['decimal'][0]) * block(qasm[0])
    assert got.shape == want.shape, (got.shape, want.shape)
    assert np.allclose(got, want, atol=1e-8)


@pytest.mark.parametrize('name', CASES)
@pytest.mark.parametrize('n', SIZES)
def test_at_the_assembly_bound(name, n):
    head, _ = compile_program(name, n)
    assert head['alpha']['decimal'][0] == CASES[name][0], head['realization']
    assert head['efficient'], head['realization']
    assert head['realization'].count('gather') == 2, head['realization']
    # A two-phase field is selected over its phases where that has the least α. The Poisson inclusion's moduli 3 and 1
    # share a sign, so the field is also the sum 1 + 2·[box] of brackets at the same α 12 and fewer gates: its head.
    by_phases = CASES[name][4] is not None and name != 'fem_q4_poisson_periodic_inclusion'
    assert ('phases' in head['realization']) == by_phases, head['realization']
    if name == 'fem_q4_poisson_periodic_inclusion':
        assert 'diagonal⟨interval⟩' in head['realization'] and '2 · diagonal⟨identity⟩' in head['realization']
