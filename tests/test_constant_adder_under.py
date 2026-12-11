"""A constant added under controls costs one AND per carry (circuit::addConstantUnder): the sites that add a constant
under controls, on programs outside the eval corpus. Each program is simulated against its denotation at small sizes
(the integration oracle), its circuits' T, R and gates are its lemma's at several sizes (with and without a control in
force from an enclosing sum), and its T grows linearly in n with at most one AND per carry and add, plus slack
(n = 20, 60, 100).

The gather with a table offset: a 1D two-corner element, a Q4 mass element, a 3D eight-corner element, and a table
whose groups are not subcubes of z's values (each member then added under all of z's literals). The exclusive shifts:
2 and 4 pieces, alone and in a sum. A map's cyclic shift: periodic 1D stencils of shifts ±1, ±2, ±3, ±5 in sums of two,
three and five terms and in nested sums."""
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import integration
import qasm_sparse
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir


def table(name: str, shape: str, values) -> str:
    return f'table {name} : {shape} = ({", ".join(str(v) for v in values)})\n'


def assembled(tables: str, gather: str, node: str, element: str, block: str, extra: str = '') -> str:
    """G @ D @ G' with G the gather and D the element block on every element, plus `extra` (a sum around it)."""
    return ('param n\n' + tables +
            f'def G = [| {gather} | x : {node}, e : {element} |]\n'
            f'def D = [| {block} | e, f : {element} |]\n'
            f'G @ D @ G\'{extra}\n')


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count('1')


# Each program: its source and the adds its two gathers write (forward and mirror), derived from the tables by the
# subcube rule: a value's members that are exactly the values of z with some bits fixed are one add.
TWO_CORNER = assembled(table('o', 'Range 2 -> Index', (0, 1)) + table('k', 'Range 2 * Range 2 -> Value', (1, -1, -1, 1)),
                       '[x == (e.1 + o[e.2]) mod 2^n]', 'Qubits n', 'Qubits n * Range 2',
                       '[e.1 == f.1] * k[e.2, f.2]')
Q4_MASS = assembled(
    table('ox', 'Range 4 -> Index', (0, 1, 0, 1)) + table('oy', 'Range 4 -> Index', (0, 0, 1, 1)) +
    table('m', 'Range 4 * Range 4 -> Value',
          [Fraction(2 ** (2 - hamming(a, b)), 36) for a in range(4) for b in range(4)]),
    '[x.1 == (e.1 + ox[e.3]) mod 2^n and x.2 == (e.2 + oy[e.3]) mod 2^n]', 'Qubits n * Qubits n',
    'Qubits n * Qubits n * Range 4', '[e.1 == f.1 and e.2 == f.2] * m[e.3, f.3]')
CUBE = assembled(
    table('ox', 'Range 8 -> Index', [u % 2 for u in range(8)]) +
    table('oy', 'Range 8 -> Index', [u // 2 % 2 for u in range(8)]) +
    table('oz', 'Range 8 -> Index', [u // 4 for u in range(8)]) +
    table('m', 'Range 8 * Range 8 -> Value',
          [Fraction(2 ** (3 - hamming(a, b)), 27) for a in range(8) for b in range(8)]),
    '[x.1 == (e.1 + ox[e.4]) mod 2^n and x.2 == (e.2 + oy[e.4]) mod 2^n and x.3 == (e.3 + oz[e.4]) mod 2^n]',
    'Qubits n * Qubits n * Qubits n', 'Qubits n * Qubits n * Qubits n * Range 8',
    '[e.1 == f.1 and e.2 == f.2 and e.3 == f.3] * m[e.4, f.4]')
# the values 1 at z = 0, 3 and 2 at z = 1, 2: neither pair is a subcube, so four adds each way
SCATTERED = assembled(
    table('o', 'Range 4 -> Index', (1, 2, 2, 1)) +
    table('k', 'Range 4 * Range 4 -> Value', (2, -1, 0, -1, -1, 2, -1, 0, 0, -1, 2, -1, -1, 0, -1, 2)),
    '[x == (e.1 + o[e.2]) mod 2^n]', 'Qubits n', 'Qubits n * Range 4', '[e.1 == f.1] * k[e.2, f.2]')
GATHERS = {'two corners': (TWO_CORNER, 2), 'Q4 mass': (Q4_MASS, 4), 'eight corners': (CUBE, 6),
           'scattered table': (SCATTERED, 8)}
DIMENSIONS = {'two corners': 1, 'Q4 mass': 2, 'eight corners': 3, 'scattered table': 1}
# the same under a control in force: the assembly in a sum with the identity. The control reaches the gathers' moves
# of their results onto the output too (n swaps per dimension each way, each a Fredkin's AND: not an adder's).
IN_A_SUM = {name: (source.rstrip('\n') + ' + [| [x == y] | x, y : ' + ' * '.join(['Qubits n'] * DIMENSIONS[name]) +
                   ' |]\n', adds + 2 * DIMENSIONS[name])
            for name, (source, adds) in GATHERS.items()}


def compiled(source: str, n: int, lower: bool = True) -> dict:
    text, _, diagnostics, failed = compiler.compile(core_mlir.program(marble.check_source(source)), {'n': [str(n)]},
                                                    {}, False, False, lower)
    assert not failed, diagnostics
    return json.loads(text)


def lemma_is_circuit(source: str, sizes) -> None:
    """Check the lemma against the built circuit and the published totals against the written circuit."""
    for n in sizes:
        report = compiled(source, n)
        priced = compiled(source, n, lower=False)
        heads = {h['headline']: h for h in report['frontier'] if h.get('headline')}
        prices = {h['headline']: h for h in priced['frontier'] if h.get('headline')}
        assert report['circuits'], n
        for c in report['circuits']:
            head = heads[c['headline']]
            lemma = prices[c['headline']]
            assert c['refusal'] is None, c['refusal']
            assert c['writtenInstead'] is None and head['realization'] == lemma['realization']
            for key in ('t', 'r', 'gates', 'qubits'):
                assert c[key] == int(lemma[key]['at'][0]), (n, key, c[key], lemma[key]['at'][0], lemma['realization'])
                assert c['afterPasses'][key] == int(head[key]['at'][0]), (n, key, head['realization'])


def linear_in_n(source: str, adds: int, realization: str) -> None:
    """T at n = 20, 60, 100 (the least α's): linear, and per qubit of n at most one AND (4 T) per add (or other
    controlled step that moves n qubits), plus slack."""
    t = {}
    for n in (20, 60, 100):
        head = compiled(source, n, lower=False)['frontier'][0]
        assert realization in head['realization'], head['realization']
        t[n] = int(head['t']['at'][0])
    assert abs((t[100] - t[60]) - (t[60] - t[20])) <= 4 * adds, t
    assert t[100] - t[20] <= 80 * 4 * (adds + 1), t


@pytest.mark.parametrize('name', GATHERS)
def test_a_tabled_gather_is_its_denotation(name):
    source, _ = GATHERS[name]
    result = integration.check(source, [{'n': 1}, {'n': 2}])
    assert result.says('alpha * block is the denotation'), result.skipped


@pytest.mark.parametrize('name', IN_A_SUM)
def test_a_tabled_gather_under_a_control_is_its_denotation(name):
    source, _ = IN_A_SUM[name]
    result = integration.check(source, [{'n': 1}, {'n': 2}])
    assert result.says('alpha * block is the denotation'), result.skipped


@pytest.mark.parametrize('name', [*GATHERS, *(f'{k} in a sum' for k in IN_A_SUM)])
def test_a_tabled_gathers_lemma_is_its_circuit(name):
    source, _ = GATHERS.get(name) or IN_A_SUM[name.removesuffix(' in a sum')]
    lemma_is_circuit(source, (2, 3, 7, 100))


@pytest.mark.parametrize('name', [*GATHERS, *(f'{k} in a sum' for k in IN_A_SUM)])
def test_a_tabled_gather_takes_one_and_per_carry(name):
    source, adds = GATHERS.get(name) or IN_A_SUM[name.removesuffix(' in a sum')]
    linear_in_n(source, adds, 'gather⟨+ T[z]')


# The exclusive shifts: Σ_r [j mod 2^b = r]·[i = (j + t_r) mod 2^n], one controlled add of t_r per piece, under [f = r]
# and the controls in force of a sum around it.
def shifts_body(pieces: list[tuple[int, int]], bits: int) -> str:
    return '(1/2) * (' + ' + '.join(f'[j mod {2 ** bits} == {r}] * [i == (j {"+" if t >= 0 else "-"} {abs(t)}) mod 2^n]'
                                     for r, t in pieces) + ')'


def shifts(pieces: list[tuple[int, int]], bits: int, extra: str = '') -> str:
    return f'param n >= 2\n[| {shifts_body(pieces, bits)}{extra} | i, j : Qubits n |]\n'


TWO_PIECES = shifts([(0, 3), (1, -3)], 1)
FOUR_PIECES = shifts([(0, 5), (1, 1), (2, 5), (3, -3)], 2)  # σ: 0 → 1 → 2 → 3 → 0
SHIFTS = {'two pieces': (TWO_PIECES, 2, '⟨2 pieces⟩'), 'four pieces': (FOUR_PIECES, 4, '⟨4 pieces⟩'),
          'two pieces beside a flip': (shifts([(0, 3), (1, -3)], 1, ' + [i == j xor 1]'), 2, '⟨2 pieces⟩'),
          'four pieces in three terms': (shifts([(0, 5), (1, 1), (2, 5), (3, -3)], 2, ' + [i == j xor 1] + [i == j]'),
                                         4, '⟨4 pieces⟩')}


@pytest.mark.parametrize('name', SHIFTS)
def test_exclusive_shifts_are_their_denotation(name):
    source, _, pieces = SHIFTS[name]
    assert pieces in compiled(source, 3, lower=False)['frontier'][0]['realization']
    result = integration.check(source, [{'n': 2}, {'n': 3}])
    assert result.says('alpha * block is the denotation'), result.skipped


@pytest.mark.parametrize('name', SHIFTS)
def test_exclusive_shifts_lemma_is_their_circuit(name):
    lemma_is_circuit(SHIFTS[name][0], (2, 3, 7, 100))


@pytest.mark.parametrize('name', SHIFTS)
def test_exclusive_shifts_take_one_and_per_carry(name):
    source, adds, pieces = SHIFTS[name]
    linear_in_n(source, adds, 'exclusive shifts' + pieces)


# 2^b pieces each shifted by 1 within its block of 2^b (the last by 1 − 2^b): σ the cycle r → r + 1.
CYCLES = {bits: [(r, 1 if r + 1 < 2 ** bits else 1 - 2 ** bits) for r in range(2 ** bits)] for bits in (1, 2, 3)}


@pytest.mark.parametrize('bits', CYCLES)
def test_exclusive_shifts_under_one_control_take_one_and_per_control(bits):
    """Under a one-control sum (beside a flip), each gate that takes the control costs at most one AND more: the copy's b
    CNOTs, each piece's fold of [f = r] and the control (counted generously as b), each uncompute's CNOTs (popcount(r)),
    plus slack: a control folded with [f = r] once, never again over a fold that already holds it."""
    pieces = CYCLES[bits]
    alone = compiled(shifts(pieces, bits), 4, lower=False)['frontier'][0]
    beside = compiled(shifts(pieces, bits, ' + [i == j xor 1]'), 4, lower=False)['frontier'][0]
    for head in (alone, beside):
        assert f'exclusive shifts⟨{2 ** bits} pieces⟩' in head['realization'], head['realization']
    extra = int(beside['t']['at'][0]) - int(alone['t']['at'][0])
    ones = sum(bin(r).count('1') for r, _ in pieces)
    assert extra <= 4 * (bits + len(pieces) * bits + ones) + 4, (extra, alone['t'], beside['t'])
    lemma_is_circuit(shifts(pieces, bits, ' + [i == j xor 1]'), (4, 7))


# Under a control the −1 shift (k = 2^w − 1, every bit a middle one) is written as ¬(¬x + 1): the controlled adder's
# majorities would cost ten CNOTs per middle one, at the same T.
NEGATIVE_ONE = shifts([(0, 1), (1, -1)], 1, ' + [i == j xor 1]')


def test_a_negative_shift_under_a_control_writes_few_gates():
    """Gates per qubit of n for the ±1 pieces under a control (n = 20, 60, 100): at most 6 per piece (the +1 piece 3,
    the −1 piece 5 with its 2 complements), plus slack; T per qubit the same 4 per piece."""
    gates, t = {}, {}
    for n in (20, 60, 100):
        head = compiled(NEGATIVE_ONE, n, lower=False)['frontier'][0]
        assert 'exclusive shifts⟨2 pieces⟩' in head['realization'], head['realization']
        gates[n], t[n] = int(head['gates']['at'][0]), int(head['t']['at'][0])
    assert gates[100] - gates[20] <= 80 * 6 * 2 + 16, gates
    assert t[100] - t[20] == 80 * 4 * 2, t
    lemma_is_circuit(NEGATIVE_ONE, (2, 3, 20))


def sparse_is_denotation(source: str, n: int) -> int:
    """α·block, read on sparse states (qasm_sparse, any width), is the denotation at n for every written circuit; the
    most qubits one has."""
    prog = marble.check_source(source)
    values = integration.const_values(prog)
    report, files = integration.compile_point(prog, {'n': [str(n)]}, values)
    most = 0
    for circuit in report['circuits']:
        alpha, slack = integration.alpha_exact(report, circuit)
        full = alpha * qasm_sparse.block(files[circuit['unitaryFile']])
        err = np.abs(full - integration.denotation(prog, {'n': n}, values, full.shape)).max(initial=0.0)
        assert err <= 1e-9 + slack * alpha, (n, circuit['headline'], err)
        most = max(most, circuit['afterPasses']['qubits'])
    return most


# 2 and 3 controls in force over the shifts (sums of three and of five terms), past the dense oracle's 16 qubits.
DEEPER = {2: ' + [i == j xor 1] + [i == j]', 3: ' + [i == j xor 1] + [i == j xor 2] + [i == j xor 3] + [i == j]'}


def test_exclusive_shifts_under_two_and_three_controls_are_their_denotation():
    most = 0
    for bits, pieces in CYCLES.items():
        for extra in DEEPER.values():
            most = max(most, sparse_is_denotation(shifts(pieces, bits, extra), 4))
    assert most > integration.SIMULATE_QUBITS, most


# A map's cyclic shift, (j + k) mod 2^n, under the controls in force of the sums around it: periodic 1D stencils.
def stencil(terms: list[tuple[str, int]]) -> str:
    """Σ weight·[j = (i + k) mod 2^n] over one comprehension."""
    body = ' + '.join(f'{w} * [j == (i {"+" if k >= 0 else "-"} {abs(k)}) mod 2^n]' if k else f'{w} * [i == j]'
                      for w, k in terms)
    return f'[| {body} | i, j : Qubits n |]'


STENCILS = {  # source, the shifts it adds (each a cyclic shift under controls)
    'shifts of two': (stencil([('1', 2), ('1', -2)]), 2),
    'shifts of three about a centre': (stencil([('1', 3), ('-2', 0), ('1', -3)]), 2),
    'five terms': (stencil([('1/12', 5), ('4/3', 1), ('-5/2', 0), ('4/3', -1), ('1/12', -5)]), 4),
    'nested sums': (f'{stencil([("1", 1), ("1", -1)])} + 3 * ({stencil([("1", 5)])} + {stencil([("2", -3)])})', 4),
}
STENCILS = {name: ('param n >= 3\n' + source + '\n', adds) for name, (source, adds) in STENCILS.items()}


@pytest.mark.parametrize('name', STENCILS)
def test_a_stencil_is_its_denotation(name):
    source, _ = STENCILS[name]
    assert 'map⟨+ k mod M⟩' in compiled(source, 4, lower=False)['frontier'][0]['realization']
    result = integration.check(source, [{'n': 3}, {'n': 4}])
    assert result.says('alpha * block is the denotation'), result.skipped


@pytest.mark.parametrize('name', STENCILS)
def test_a_stencils_lemma_is_its_circuit(name):
    lemma_is_circuit(STENCILS[name][0], (3, 4, 7, 100))


@pytest.mark.parametrize('name', STENCILS)
def test_a_stencil_takes_one_and_per_carry(name):
    source, adds = STENCILS[name]
    linear_in_n(source, adds, 'map⟨+ k mod M⟩')


# The shift at the sizes where it is one bit flip (by 2^(n − 1) at every n; ±4 at n = 3) or nothing (±4 at n = 1, 2):
# its denotation, and the lemma the circuit, qubits too.
EDGES = {'a shift by half the ring': 'param n >= 1\n[| [j == (i + 2^(n - 1)) mod 2^n] + 2 * [i == j] | i, j : Qubits n |]\n',
         'shifts of four': 'param n >= 1\n' + stencil([('1', 4), ('-2', 0), ('1', -4)]) + '\n'}


@pytest.mark.parametrize('name', EDGES)
def test_a_stencil_at_its_edge_sizes_is_its_denotation(name):
    result = integration.check(EDGES[name], [{'n': n} for n in (1, 2, 3, 4)])
    assert result.says('alpha * block is the denotation'), result.skipped


@pytest.mark.parametrize('name', EDGES)
def test_a_stencils_lemma_is_its_circuit_at_its_edge_sizes(name):
    lemma_is_circuit(EDGES[name], (1, 2, 3, 4, 100))


def test_a_stencil_of_plus_and_minus_one_writes_few_gates():
    """Gates per qubit of n for a +1 and a −1 shift under the sum's controls (n = 20, 60, 100): at most 6 per shift,
    plus slack (the −1 as the complement of (complement x) + 1, not ten CNOTs per middle one); T 4 per shift."""
    source = 'param n >= 3\n' + stencil([('1', 1), ('-3', 0), ('2', -1)]) + '\n'
    gates, t = {}, {}
    for n in (20, 60, 100):
        head = compiled(source, n, lower=False)['frontier'][0]
        assert 'map⟨+ k mod M⟩' in head['realization'], head['realization']
        gates[n], t[n] = int(head['gates']['at'][0]), int(head['t']['at'][0])
    assert gates[100] - gates[20] <= 80 * 6 * 2 + 16, gates
    assert t[100] - t[20] == 80 * 4 * 2, t


def test_stencils_under_two_and_three_controls_are_their_denotation():
    """The cyclic shifts of a stencil in sums of three and of five terms (2 and 3 controls in force over some),
    simulated on sparse states past the dense oracle's 16 qubits."""
    most = 0
    for terms in ([('1', 1), ('-2', 0), ('1', -1)], [('1', 3), ('2', 1), ('-5', 0), ('2', -1), ('1', -3)]):
        most = max(most, sparse_is_denotation('param n >= 3\n' + stencil(terms) + '\n', 8))
    assert most > integration.SIMULATE_QUBITS, most


# Against the unmodified compiler: programs where the fold could cost more than the adder under the controls (b ≥ 2
# literals with one carry, a bit flip, one carry under one or several controls) and where it saves. The least-α
# headline's T is never above the unmodified compiler's, and its gates never above where T is equal. The reference,
# tests/constant_adder_base.json, is those programs' counts from arxiv-submission's build (the frozen base module),
# written by `python tests/test_constant_adder_under.py --base` under MARBLE_NATIVE = that module.
def against_base() -> dict[str, tuple[str, int]]:
    out = {}
    for bits in (1, 2, 3):
        for n in range(max(bits, 2), bits + 3):
            shapes = {'a cycle': CYCLES[bits],
                     'one carry': [(r, 2 ** (n - 2) * (1 if r % 2 == 0 else 3)) for r in range(2 ** bits)],
                     'a flip': [(r, 2 ** (n - 1) * (1 if r % 2 == 0 else -1)) for r in range(2 ** bits)]}
            for kind, pieces in shapes.items():
                images = {(r + t) % 2 ** bits for r, t in pieces}
                if len(images) < 2 ** bits:  # σ not one-to-one
                    continue
                for terms, extra in (('alone', ''), ('beside a flip', DEEPER[2].split(' + [i == j]')[0]),
                                     ('in three terms', DEEPER[2])):
                    out[f'{bits} bits, {kind}, {terms}, n={n}'] = (shifts(pieces, bits, extra), n)
    four = shifts([(0, 1), (1, 1), (2, 1), (3, -3)], 2)
    eight = shifts([(r, 2 if r < 6 else -6) for r in range(8)], 3)
    out['four residues, n=2'] = (four, 2)
    out['eight residues, n=3'] = (eight, 3)
    quarter = '[j == (i + 2^(n - 2)) mod 2^n]'
    for controls, body in ((1, f'{quarter} + [i == j]'),
                           (2, f'{quarter} + 2 * [j == (i - 2^(n - 2)) mod 2^n] + 3 * [i == j]'),
                           (3, f'{quarter} + 2 * [j == (i - 2^(n - 2)) mod 2^n] + 3 * [i == j] + '
                               f'5 * [j == (i + 1) mod 2^n] + 7 * [j == (i - 1) mod 2^n]')):
        for n in (3, 4, 5, 6):
            out[f'a quarter shift under {controls} controls, n={n}'] = (f'param n >= 3\n[| {body} | i, j : Qubits n |]\n', n)
    for name, (source, _) in GATHERS.items():
        for n in (2, 3):
            out[f'gather: {name}, n={n}'] = (source, n)
            out[f'gather: {name} in a sum, n={n}'] = (IN_A_SUM[name][0], n)
    out.update({f'blocks: {name}, n={n}': (source, n) for name, source in BLOCKS.items() for n in (2, 3, 4, 5)})
    return out


# Blocks whose terms hold adders under controls (Range 3 selectors, four nonzero entries: the blocks' term register
# of two qubits), the terms sums of cyclic shifts by 2^(n − 1), 2^(n − 2) and 1 (none, one and n − 1 carries), tabled
# gathers, and exclusive shifts. A blocks peak sizes every term's adds in one inventory, which only one term runs at once.
SEL = '[| (1/4) * [i == 0 and j == 1] - 3 * [i == 1 and j == 2] + 2 * [i == 2 and j == 0] | i, j : Range 3 |]'
TT = '[| (1/8) * [i == 0 and j == 0] | i, j : Range 3 |]'
BLOCK_TERMS = 4


def cyclic(shift: str, sign: str = '+') -> str:
    return f'[| [j == (i {sign} {shift}) mod 2^n] | i, j : Qubits n |]'


BLOCKS = {
    'sums of cyclic shifts': f'param n >= 2\n{SEL} kron ({cyclic("2^(n - 2)")} + 3 * {cyclic("2^(n - 2)", "-")}) + '
                             f'{TT} kron ({cyclic("2^(n - 1)")} + 2 * {cyclic("1")})\n',
    'shifts of one carry and of many': f'param n >= 2\n{SEL} kron ({cyclic("1")} + 2 * {cyclic("1", "-")}) + '
                                       f'{TT} kron ({cyclic("2^(n - 2)")} + 2 * [| [i == j] | i, j : Qubits n |])\n',
    'tabled gathers': ('param n >= 2\ntable o : Range 2 -> Index = (0, 1)\ntable q : Range 2 -> Index = (1, 0)\n'
                       f'{SEL} kron [| [x == (e.1 + o[e.2]) mod 2^n] | x : Qubits n, e : Qubits n * Range 2 |] + '
                       f'{TT} kron [| [x == (e.1 + q[e.2]) mod 2^n] | x : Qubits n, e : Qubits n * Range 2 |]\n'),
    'exclusive shifts': (f'param n >= 2\n{SEL} kron [| {shifts_body([(0, 1), (1, -1)], 1)} | i, j : Qubits n |] + '
                         f'{TT} kron [| {shifts_body([(0, 3), (1, -3)], 1)} | i, j : Qubits n |]\n'),
}


def least_alpha_counts(source: str, n: int) -> list:
    """The least-α headline's T, R, qubits, gates and realization."""
    head = compiled(source, n, lower=False)['frontier'][0]
    return [*(int(head[key]['at'][0]) for key in ('t', 'r', 'qubits', 'gates')), head['realization']]


BASE = Path(__file__).resolve().parent / 'constant_adder_base.json'


@pytest.mark.parametrize('name', sorted(against_base()))
def test_never_above_the_unmodified_compiler(name):
    """T, R and qubits at most the unmodified compiler's, and gates where T is equal. Where the least-α realization
    itself changed (at equal α, a route the cheaper adds now win), only its qubits are excused, that route's: T and R
    still at most base's, T + R lower, by which selection ranked it."""
    source, n = against_base()[name]
    base_t, base_r, base_qubits, base_gates, base_realization = json.loads(BASE.read_text())[name]
    t, r, qubits, gates, realization = least_alpha_counts(source, n)
    if realization != base_realization:
        assert t <= base_t and r <= base_r and t + r < base_t + base_r, ((t, r), (base_t, base_r), realization)
        return
    assert t <= base_t and r <= base_r and qubits <= base_qubits, ((t, r, qubits), (base_t, base_r, base_qubits))
    assert t < base_t or gates <= base_gates, (gates, base_gates)


@pytest.mark.parametrize('name', sorted(BLOCKS))
@pytest.mark.parametrize('n', (2, 3, 4, 5))
def test_a_blocks_peak_counts_one_terms_adds(name, n):
    """The blocks' lemma qubits at least the circuit's and at most the circuit's and the term register's width less one
    (the term's own peak beside the register's ladder), never the folds of every term summed."""
    report = compiled(BLOCKS[name], n)
    heads = {h['headline']: h for h in report['frontier'] if h.get('headline')}
    slack = (BLOCK_TERMS - 1).bit_length() - 1
    for c in report['circuits']:
        lemma = int(heads[c['headline']]['qubits']['at'][0])
        assert c['qubits'] <= lemma <= c['qubits'] + slack, (c['headline'], c['qubits'], lemma)


if __name__ == '__main__' and '--base' in sys.argv:
    BASE.write_text(json.dumps({name: least_alpha_counts(s, n) for name, (s, n) in sorted(against_base().items())},
                               indent=1) + '\n')
