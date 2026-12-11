"""The exclusive shifts: summands w·[y = (x + t_r) mod 2^n]·[x mod 2^b = r] whose residues
are every r of Z_(2^b) once and whose images are each once are one permutation, at α 1 under w (the DIMERIZED chain: the
inter-cell hopping, α v + w, the target, against v + 2w as two summands). The neighbours: four residues (b = 2), a
negative scale, the chain at its three w, its lemma at least its circuit, the work at n = 100 and 2^100's size not growing;
and what is declined: one residue alone, two residues of one image, an extent that is no power of 2, two scales."""
import json
from pathlib import Path

import numpy as np
import pytest

import corpus_compile as C
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

ROOT = Path(__file__).resolve().parent.parent
DIMERIZED = marble.check_file(ROOT / 'eval' / 'programs' / 'ssh_chain_periodic.mb')


def compiled(prog, sizes: dict, consts: dict):
    text, blocks, _, _ = compiler.simulate(core_mlir.program(prog), {k: [str(v)] for k, v in sizes.items()}, consts,
                                              False, False)
    return json.loads(text), blocks


def simulated(prog, sizes: dict, consts: dict, report: dict, blocks) -> None:
    rows, cols, entries, error, _ = blocks[0]
    assert not error, error
    got = np.array(entries, dtype=complex).reshape(rows, cols)
    assert C.compare(prog, sizes, consts, got, float(report['frontier'][0]['alpha']['decimal'][0])) is None


def counted(report: dict) -> None:
    """The headline's lemma at least its circuit (T + R and the qubits: the leaf's lemma is a bound)."""
    head = report['frontier'][0]
    for c in report['circuits']:
        if c['headline'] in (head['headline'], 'both') and c['refusal'] is None:
            assert c['t'] + c['r'] <= int(head['t']['at'][0]) + int(head['r']['at'][0])
            assert c['qubits'] <= int(head['qubits']['at'][0])


@pytest.mark.parametrize('w', ['1/2', '1/4', '3/4'])
@pytest.mark.parametrize('n', [1, 2, 3])
def test_the_dimerized_ring(n, w):
    consts = {'v': '1', 'w': w}
    report, blocks = compiled(DIMERIZED, {'n': n}, consts)
    head = report['frontier'][0]
    assert 'exclusive shifts⟨2 pieces⟩' in head['realization'], head['realization']
    assert head['alpha']['expression'] == 'abs(@v) + abs(@w)'
    assert float(head['alpha']['decimal'][0]) == pytest.approx(1 + float(eval(w)))
    simulated(DIMERIZED, {'n': n}, consts, report, blocks)
    counted(report)


def program(body: str, domain: str = 'n >= 2', shape: str = 'Qubits n'):
    return marble.check_source(f'param {domain}\nconst w\n[| {body} | i, j : {shape} |]\n')


def guarded(residue: int, bits: int, shift: str, modulus: str = '2^n') -> str:
    return f'[j mod {2 ** bits} == {residue}] * [i == (j {shift}) mod {modulus}]'


# four residues, each shifted within its block of four: 0 → 1 → 2 → 3 → 0 (t = +1, +1, +1, −3)
CYCLE = ' + '.join(guarded(r, 2, '+ 1' if r < 3 else '- 3') for r in range(4))
CASES = {
    'four residues': (f'w * ({CYCLE})', True),
    'four residues beside a flip': (f'w * ({CYCLE}) + [i == j xor 1]', True),  # b = 2 under the LCU's control
    'a negative scale': (f'-w * ({guarded(1, 1, "+ 1")} + {guarded(0, 1, "- 1")})', True),
    # |t| past 2^n at n = 2: the adder's addend t mod 2^n (1: the lemma counted none)
    'shifts of five': (f'w * ({guarded(0, 1, "+ 5")} + {guarded(1, 1, "- 5")})', True),
    'shifts of eight and zero': (f'w * ({guarded(0, 1, "+ 8")} + {guarded(1, 1, "- 0")})', True),
    'two groups': (f'w * ({guarded(1, 1, "+ 1")} + {guarded(0, 1, "- 1")}) + '
                   f'2 * ({guarded(0, 1, "+ 1")} + {guarded(1, 1, "- 1")})', True),
    'one residue alone': (f'w * {guarded(1, 1, "+ 1")} + [i == j xor 1]', False),
    'two residues of one image': (f'w * ({guarded(0, 1, "+ 1")} + {guarded(1, 1, "+ 2")})', False),
    'a residue twice': (f'w * ({guarded(0, 1, "+ 1")} + {guarded(0, 1, "- 1")})', False),
    'two scales': (f'w * {guarded(1, 1, "+ 1")} + 2 * {guarded(0, 1, "- 1")}', False),
    'the guard on the row': ('w * ([i mod 2 == 1] * [i == (j + 1) mod 2^n] + [i mod 2 == 0] * [i == (j - 1) mod 2^n])',
                             False),
    'a modulus past the residues': (f'w * ({guarded(1, 1, "+ 1", "2^(n - 1)")} + {guarded(0, 1, "- 1", "2^(n - 1)")})',
                                    False),
    # 2^3 divides 2^n from n = 3 only (the domain cut to the target size): eight residues on four values at n = 2
    'eight residues': (' + '.join(guarded(r, 3, '+ 1' if r < 7 else '- 7') for r in range(8)), 'n >= 3'),
}


@pytest.mark.parametrize('name', sorted(CASES))
@pytest.mark.parametrize('n', [2, 3])
def test_the_neighbours(name, n):
    body, built = CASES[name]
    built = n >= 3 if built == 'n >= 3' else built
    prog = program(body)
    report, blocks = compiled(prog, {'n': n}, {'w': '1/2'})
    realizations = [r['realization'] for r in report['frontier']]
    assert any('exclusive shifts' in r for r in realizations) == built, realizations
    if built:  # c·P at |c|, beside the rest (two groups: their LCU, 1/2 + 2; beside a flip: 1/2 + 1)
        alpha = {'two groups': 2.5, 'four residues beside a flip': 1.5, 'eight residues': 1.0}.get(name, 0.5)
        assert any(float(r['alpha']['decimal'][0]) == pytest.approx(alpha)
                   for r in report['frontier'] if 'exclusive shifts' in r['realization']), realizations
    sigma = float(np.linalg.norm(marble.evaluate_with_doubles(prog, {'n': n}, {'w': 0.5}).matrix, 2))
    for r in report['frontier']:
        assert float(r['alpha']['decimal'][0]) >= sigma * (1 - 1e-9), r['realization']
        lo = r['lo']['decimal'][0]
        assert lo == 'unknown' or float(lo) <= sigma * (1 + 1e-9), (r['realization'], lo, sigma)
    simulated(prog, {'n': n}, {'w': '1/2'}, report, blocks)
    counted(report)


def test_an_extent_that_is_no_power_of_two():
    prog = marble.check_source('param n >= 2\nconst w\n[| w * ([j mod 2 == 1] * [i == (j + 1) mod (2 * n)] + '
                               '[j mod 2 == 0] * [i == (j - 1) mod (2 * n)]) | i, j : Range (2 * n) |]\n')
    report, blocks = compiled(prog, {'n': 3}, {'w': '1/2'})
    assert not any('exclusive shifts' in r['realization'] for r in report['frontier'])
    simulated(prog, {'n': 3}, {'w': '1/2'}, report, blocks)


def test_the_work_does_not_grow_with_n():
    """The reading and the lemma read the residues and the shifts, never the register's values: the compile's
    expressions at n = 100 within a few of n = 3's (the adders' lemma is symbolic in the width)."""
    work = {}
    for n in (3, 100):
        text, *_ = compiler.compile(core_mlir.program(DIMERIZED), {'n': [str(n)]}, {'v': '1', 'w': '1/2'}, False, False,
                                    False)
        report = json.loads(text)
        assert report['frontier'][0]['alpha']['decimal'][0] == '1.500000000'
        work[n] = report['work']['expressions']
    assert work[100] <= work[3] + 64, work


def test_the_counts():
    """The dimerized chain's T and R at n = 1, 2, 3: 16, 24, 32 and 2 (one AND per carry of each piece's add)."""
    for n, t in ((1, 16), (2, 24), (3, 32)):
        report, _ = compiled(DIMERIZED, {'n': n}, {'v': '1', 'w': '1/2'})
        head = report['frontier'][0]
        assert (head['t']['at'][0], head['r']['at'][0]) == (str(t), '2'), (n, head['t'], head['r'])


def test_shifts_past_the_register_at_n_1():
    """n = 1: the register has two values, the shifts ±3 are ±1 there."""
    prog = program(f'w * ({guarded(0, 1, "+ 3")} + {guarded(1, 1, "- 3")})', domain='n >= 1')
    report, blocks = compiled(prog, {'n': 1}, {'w': '1/2'})
    assert 'exclusive shifts' in report['frontier'][0]['realization']
    simulated(prog, {'n': 1}, {'w': '1/2'}, report, blocks)
    counted(report)


def test_a_literal_modulus():
    prog = program(f'w * ({guarded(1, 1, "+ 1", "8")} + {guarded(0, 1, "- 1", "8")})', domain='n >= 1',
                   shape='Qubits 3')
    report, blocks = compiled(prog, {'n': 1}, {'w': '1/2'})
    assert 'exclusive shifts' in report['frontier'][0]['realization']
    simulated(prog, {'n': 1}, {'w': '1/2'}, report, blocks)


def test_summands_written_apart():
    """Each summand its own comprehension: the e-graph keeps the written comprehensions, which the reading takes
    whole (both brackets in one), as well as normalization's T @ D."""
    prog = marble.check_source('param n >= 2\nconst w\nw * [| [j mod 2 == 1] * [i == (j + 1) mod 2^n] | i, j : Qubits n |]'
                               ' + w * [| [j mod 2 == 0] * [i == (j - 1) mod 2^n] | i, j : Qubits n |]\n')
    report, blocks = compiled(prog, {'n': 3}, {'w': '1/2'})
    assert 'exclusive shifts' in report['frontier'][0]['realization']
    simulated(prog, {'n': 3}, {'w': '1/2'}, report, blocks)
