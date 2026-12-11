"""Every circuit a compilation writes has files of its own: each circuit the report lists names its counted file and
its unitary file, no other circuit's names either, and each file is that circuit's: its counts are the circuit's
written counts, and its block times the circuit's own α is the matrix, derived here by hand. The frontier's results
lowered beside the headlines (the test oracle's `frontier` option) are circuits too, read after the report's frontier
is published (the place each circuit's mark names)."""
import json

import mpmath
import numpy as np
import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import marble_quantum as marble
import qasm_count
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir
from qasm_exact import settled, value
from qasm_sim import Program, block

# One diagonal written as two products, in either order (the second times 1): its entry at i is
# (1 + 2·[i < 2])·(1 - [i < 4]/2), so 3/2, 3/2, 1/2, 1/2, then 1.
SPELLINGS = ('(1 + 2*[i<2]) * (1 - [i<4]/2)', '(1 - [i<4]/2) * (1 + 2*[i<2]) * 1')


def by_hand(n: int) -> list[float]:
    return [(1 + 2 * (i < 2)) * (1 - (i < 4) / 2) for i in range(n)]


def member_of(report: dict, circuit: dict) -> dict:
    """The frontier member a circuit is of: `frontier k` names the k-th, a headline's mark the member it heads."""
    mark = circuit['headline']
    if mark.startswith('frontier '):
        return report['frontier'][int(mark.split()[1])]
    return next(m for m in report['frontier'] if m['headline'] in (mark, 'both'))


def alpha_at(member: dict, k: int) -> float:
    """The member's α at the k-th target, from its exact text (the tests' own reader, tests/qasm_exact.py)."""
    return float(settled(lambda: mpmath.re(value(member['alpha']['at'][k]))).real)


def compiled(expression: str, n: int, frontier: str):
    core = core_mlir.program(marble.check_source(f'param n >= 1\n[| ({expression}) * [i==j] | i,j : Range n |]'))
    raw, files, diagnostics, failed = compiler.compile(core, {'n': [str(n)]}, {}, frontier=frontier)
    assert not failed, diagnostics
    return core, json.loads(raw), files


@pytest.mark.parametrize('frontier', ['', '⟨'])
@pytest.mark.parametrize('n', [1, 3, 5])
@pytest.mark.parametrize('expression', SPELLINGS)
def test_each_circuit_has_its_own_files_and_each_file_is_its_circuit(expression, n, frontier):
    _, report, files = compiled(expression, n, frontier)
    names = [name for name, _ in files]
    assert len(names) == len(set(names)), names
    written = [c for c in report['circuits'] if c['file']]
    assert written and len(names) == 2 * len(written)
    assert sorted(names) == sorted(name for c in written for name in (c['file'], c['unitaryFile']))
    texts = dict(files)
    for circuit in written:
        counted, unitary = texts[circuit['file']], texts[circuit['unitaryFile']]
        after = circuit['afterPasses']
        t, r, _ = qasm_count.counts(counted)
        gates, qubits, depth = qasm_count.layout_counts(counted)
        assert (t, r, gates, qubits, depth) == tuple(after[k] for k in ('t', 'r', 'gates', 'qubits', 'depth'))
        assert len(Program(unitary).qubits) == after['qubits']
        alpha = alpha_at(member_of(report, circuit), circuit['target'])
        for text in (counted, unitary):
            found = alpha * block(text)
            want = np.zeros(found.shape, dtype=complex)
            want[range(n), range(n)] = by_hand(n)
            assert np.abs(found - want).max() < 1e-9, (circuit['headline'], circuit['file'])
    if frontier and n > 1:  # at n = 1 the one entry is the whole matrix: one member, both headlines
        assert any(c['headline'].startswith('frontier ') for c in written), [c['headline'] for c in written]


@pytest.mark.parametrize('n', [3, 5])
def test_the_simulated_report_names_each_circuit_as_the_compiled_one_does(n):
    """The simulator's compile of the same request names its circuits' files as the compile does, circuit by circuit:
    an oracle that reads one's circuits and the other's files pairs them by name."""
    core, report, _ = compiled(SPELLINGS[0], n, '⟨')
    simulated, _, _ = compiler.simulate_columns(core, {'n': [str(n)]}, {}, [], frontier='⟨')
    pairs = [(c['headline'], c['target'], c['file'], c['unitaryFile']) for c in report['circuits']]
    assert [(c['headline'], c['target'], c['file'], c['unitaryFile']) for c in json.loads(simulated)['circuits']] == \
        pairs



@pytest.mark.parametrize('expression', SPELLINGS)
def test_simulate_returns_blocks_and_names_their_circuits_in_the_report(expression):
    source = f'param n >= 1\n[| ({expression}) * [i==j] | i,j : Range n |]'
    core = core_mlir.program(marble.check_source(source))
    targets = {'n': ['3', '5']}
    raw, blocks, diagnostics, failed = compiler.simulate(core, targets)
    assert not failed, diagnostics
    compiled, files, diagnostics, failed = compiler.compile(core, targets)
    assert not failed, diagnostics
    report = json.loads(raw)
    circuits = report['circuits']
    identity = ('target', 'headline', 'file', 'unitaryFile')
    assert [tuple(c[key] for key in identity) for c in circuits] == [
        tuple(c[key] for key in identity) for c in json.loads(compiled)['circuits']]
    assert len(blocks) == len(circuits)
    assert sorted(name for name, _ in files) == sorted(
        circuit[key] for circuit in circuits for key in ('file', 'unitaryFile'))
    for circuit, (rows, cols, entries, error, _) in zip(circuits, blocks, strict=True):
        assert not error
        n = int(report['targets'][circuit['target']]['n'])
        want = np.zeros((rows, cols), dtype=complex)
        want[range(n), range(n)] = by_hand(n)
        found = np.array(entries).reshape(rows, cols) * alpha_at(member_of(report, circuit), circuit['target'])
        assert np.abs(found - want).max() < 1e-9
