"""A Pauli word takes one pass of unary iteration, not one per anchor: at the leaf of an index tuple every anchor's
qubit is a number at lowering, so the leaf's flag controls each factor at its own site. Each program's words member
(the frontier result anchored⟨Pauli words⟩) is simulated against the dense denotation, and its work is bounded with
slack: a family of W words over N index tuples costs about W·(N − 1) ANDs whatever the number of anchors, so its T is
at most W times the T of one single-anchor word over the same indices (which also pays the indices' preparation) plus
a few ANDs. The lemma prices the circuit written: its T is the circuit's (a rotation it prices R may be written as a
T or a Clifford at the target, so T + R is at most the lemma's), and the qubits and gates at most the lemma's.

Run against a build of the extension with MARBLE_NATIVE=<build>/bindings/_native*.so (conftest)."""
import json
import random
import re
from pathlib import Path

import numpy as np
import pytest

import marble_quantum as marble
from circuit_compare import every_circuit_matches, result_of
from eval_one import raised_guard
from marble_quantum._native import compiler
from marble_quantum.compiler_errors import is_compiler_fault
from marble_quantum.syntax import core_mlir
from work_measure import work

WORDS = 'anchored⟨Pauli words⟩'
SLACK_T = 8  # two ANDs a word: the monomials' tree and a margin; a per-anchor sweep costs N − 1 ANDs an anchor


def words_circuits(text, params, consts=None, columns=(0,), frontier='Pauli words'):
    """The words member's circuits at the points (each parameter a list of sizes), each simulated on `columns`:
    (circuit, frontier result, run) triples (`frontier` '': the headlines' circuits only)."""
    prog = marble.check_source(text)
    report, runs, diagnostics = compiler.simulate_columns(
        core_mlir.program(prog), {k: [str(v) for v in vs] for k, vs in params.items()}, consts or {}, list(columns),
        frontier=frontier)
    assert not is_compiler_fault(diagnostics), diagnostics
    report = json.loads(report)
    out = [(entry, result_of(report, entry), run) for entry, run in zip(report['circuits'], runs)
           if not entry.get('refusal') and result_of(report, entry)['realization'] == WORDS]
    assert out or not frontier, ('no words member', [r['realization'] for r in report['frontier']])
    return out


def words_t(text, params, consts=None):
    """The words member's T at the single point `params`."""
    (entry, _, _), = words_circuits(text, {k: [v] for k, v in params.items()}, consts)
    return entry['t']


def expect_counted(text, params, consts=None):
    """At every size of `params`, the words member's lemma against its circuit."""
    for entry, result, _ in words_circuits(text, params, consts):
        k = entry['target']
        t, r = int(result['t']['at'][k]), int(result['r']['at'][k])
        assert t <= entry['t'] and entry['t'] + entry['r'] <= t + r, (entry, t, r)
        assert entry['qubits'] <= int(result['qubits']['at'][k]), (entry, result['qubits'])
        assert entry['gates'] <= int(result['gates']['at'][k]), (entry, result['gates'])


def matches(text, params, consts=None, columns=None):
    every_circuit_matches(text, params, consts, columns, frontier='Pauli words', require=WORDS)


def words_match(text, params):
    """The single-family words member at the point exists and its circuit is the denotation on every column (the other
    circuits of the frontier not simulated)."""
    prog = marble.check_source(text)
    with raised_guard():
        want = marble.evaluate_with_doubles(prog, params, {}).matrix
    columns = list(range(want.shape[1]))
    point = {k: [v] for k, v in params.items()}
    # the headlines' circuits alone where the words member is one (the others of the frontier can be slow to simulate)
    found = words_circuits(text, point, columns=columns, frontier='') or words_circuits(text, point, columns=columns)
    (_, result, run), = found
    assert not run[3], run[3]
    alpha = float(result['alpha']['decimal'][0])
    got = np.zeros_like(want)
    for col, nonzeros in zip(columns, run[2]):
        for row, a in nonzeros:
            got[row, col] = alpha * a
    assert np.max(np.abs(got - want)) < 1e-8 * max(1.0, alpha), (params, text)


def ring(word, width='n'):
    return f'param n >= 2\nuse pauli(Qubits ({width}))\nsum k : Range n. {word}\n'


FIELD = 'X(k)'  # one single-anchor word over k: the reference work


# a word of 1, 2, 3 and 4 anchors at distance s, each wrapping round the ring
def anchors(a, s):
    gates = ['Z(k)', f'X((k + {s}) mod n)', f'Y((k + {2 * s}) mod n)', f'Z((k + n - {s}) mod n)']
    return ' @ '.join(gates[:a])


@pytest.mark.parametrize('n', [3, 4, 5, 6, 8])
@pytest.mark.parametrize('s', [1, 2, 3])
@pytest.mark.parametrize('a', [1, 2, 3, 4])
def test_a_word_of_several_anchors_on_a_ring(n, s, a):
    text = ring(anchors(a, s))
    matches(text, {'n': n})
    assert words_t(text, {'n': n}) <= words_t(ring(FIELD), {'n': n}) + SLACK_T, (n, s, a)


@pytest.mark.parametrize('a', [2, 3, 4])
def test_the_lemma_is_the_circuit_at_several_sizes(a):
    expect_counted(ring(anchors(a, 1)), {'n': [3, 4, 5, 8, 12, 100]})


# anchors at a stride: qubit 2k (or 3k) and its neighbours in the same block, and one at stride 1 beside them
@pytest.mark.parametrize('n', [2, 3])
@pytest.mark.parametrize('stride, word', [(2, 'X(2 * k) @ Z(2 * k + 1)'), (2, 'Z(2 * k + 1) @ Y(2 * ((k + 1) mod n))'),
                                          (3, 'X(3 * k) @ Y(3 * k + 1) @ Z(3 * k + 2)'),
                                          (2, 'Z(2 * k) @ X((k + 1) mod n)')])
def test_anchors_at_a_stride(n, stride, word):
    text = ring(word, f'{stride} * n')
    matches(text, {'n': n})
    assert words_t(text, {'n': n}) <= words_t(ring(FIELD, f'{stride} * n'), {'n': n}) + SLACK_T
    expect_counted(text, {'n': [2, 3, 5, 9]})


TORUS = """param L >= 2
use pauli(Qubits (L * L))
def s(x, y) = x * L + y
sum x, y : Range L. {body}
"""
TORUS_WORDS = ('Z(s(x, y)) @ Z(s((x + 1) mod L, y)) + X(s((x + L - 1) mod L, y)) @ Z(s(x, y)) @ X(s(x, (y + 1) mod L))'
               ' + (1/2) * Y(s(x, (y - 1) mod L)) @ Z(s((x + 1) mod L, (y + 1) mod L))')


def torus_column(L, col):
    """The torus's words applied to the basis state `col` by hand (not the denotation: 2^16 columns at L = 4)."""
    s = lambda x, y: (x % L) * L + (y % L)
    out = {}
    for x in range(L):
        for y in range(L):
            # each word in matrix order, its rightmost factor applied first
            for coef, word in ((1, [('Z', s(x, y)), ('Z', s(x + 1, y))]),
                               (1, [('X', s(x - 1, y)), ('Z', s(x, y)), ('X', s(x, y + 1))]),
                               (0.5, [('Y', s(x, y - 1)), ('Z', s(x + 1, y + 1))])):
                state, amp = col, complex(coef)
                for gate, q in reversed(word):
                    bit = (state >> q) & 1
                    if gate == 'Z':
                        amp *= -1 if bit else 1
                    elif gate == 'X':
                        state ^= 1 << q
                    else:  # Y|0⟩ = i|1⟩, Y|1⟩ = −i|0⟩
                        amp *= -1j if bit else 1j
                        state ^= 1 << q
                out[state] = out.get(state, 0) + amp
    return out


@pytest.mark.parametrize('L', [2, 3, 4])
def test_two_index_digits_on_a_torus(L):
    text = TORUS.format(body=TORUS_WORDS)
    if L < 4:
        matches(text, {'L': L})
    else:  # a few columns against the hand oracle
        columns = [0, 1, 6, 255, 4097, 30000, 65535]
        (_, result, run), = words_circuits(text, {'L': [L]}, columns=columns)
        alpha = float(result['alpha']['decimal'][0])
        assert not run[3], run[3]
        for col, nonzeros in zip(columns, run[2]):
            got = {row: alpha * a for row, a in nonzeros if abs(a) > 1e-12}
            want = {row: a for row, a in torus_column(L, col).items() if abs(a) > 1e-12}
            assert set(got) == set(want), (col, sorted(got), sorted(want))
            assert all(abs(got[row] - want[row]) < 1e-8 * max(1.0, alpha) for row in want), col
    assert words_t(text, {'L': L}) <= 3 * words_t(TORUS.format(body='X(s(x, y))'), {'L': L}) + 3 * SLACK_T
    expect_counted(text, {'L': [2, 3, 4, 10]})


# programs outside the eval corpus: (text, the parameter's sizes, W words, the reference single-anchor family)
OUTSIDE = {
    'an XY chain': (ring('X(k) @ X((k + 1) mod n) + Y(k) @ Y((k + 1) mod n)'), [3, 4, 5], 2, ring(FIELD)),
    'a three-site term': (ring('Z(k) @ X((k + 1) mod n) @ Z((k + 2) mod n)'), [3, 4, 5, 6], 1, ring(FIELD)),
    'a next-nearest-neighbour Ising ring': (
        ring('Z(k) @ Z((k + 1) mod n) + (1/2) * Z(k) @ Z((k + 2) mod n) + (3/4) * X(k)'), [3, 4, 5, 6], 3,
        ring(FIELD)),
    'a staggered coupling': (
        'param n >= 2\ntable w : Range 2 -> Value = (1, -0.5)\nuse pauli(Qubits n)\n'
        'sum k : Range n. w[k mod 2] * (Z(k) @ Z((k + 1) mod n) + X(k))\n', [3, 4, 5, 6], 2,
        'param n >= 2\ntable w : Range 2 -> Value = (1, -0.5)\nuse pauli(Qubits n)\nsum k : Range n. w[k mod 2] * X(k)\n'),
    'a ladder': (ring('Z(k) @ Z(n + k) + Z(k) @ Z((k + 1) mod n) + Z(n + k) @ Z(n + ((k + 1) mod n))'
                      ' + X(k) + (1/2) * X(n + k)', '2 * n'), [2, 3, 4], 5, ring(FIELD, '2 * n')),
}


@pytest.mark.parametrize('name', sorted(OUTSIDE))
def test_programs_outside_the_corpus(name):
    text, sizes, words, reference = OUTSIDE[name]
    for n in sizes:
        matches(text, {'n': n})
        assert words_t(text, {'n': n}) <= words * words_t(reference, {'n': n}) + words * SLACK_T, (name, n)
    expect_counted(text, {'n': sizes + [20]})


# Words the pass does not fuse keep their sweeps: a Jordan–Wigner string (its accumulator walks the anchor's own
# positions), and a table read at an index no anchor of the word reads (fusing would iterate over that index too).
@pytest.mark.parametrize('n', [3, 4, 5])
def test_strings_and_fused_words_in_one_family(n):
    matches(ring('im * gamma0(k) @ gamma1((k + 1) mod n) + Z(k) @ Z((k + 2) mod n) + gamma0((k + 1) mod n)'),
            {'n': n})


@pytest.mark.parametrize('n', [3, 4])
def test_a_table_read_at_an_index_no_anchor_reads(n):
    matches('param n >= 3\ntable dx : Range 2 -> Index = (1, -1)\nuse pauli(Qubits n)\n'
            'sum k : Range n, d : Range 2. Z(k) @ X((k + dx[d]) mod n) + Z((k + dx[d]) mod n) @ X((k + 1) mod n)\n',
            {'n': n})


@pytest.mark.parametrize('n', [3, 4])
def test_a_register_whose_table_index_is_shifted(n):
    """A string's sweep leaves k shifted by dx[d], the next one d by 1; the fused Z(k) brings d back before it takes
    the table's shift out of k (a sweep without the fused Z(k) cannot: a table subtracted at a shifted index)."""
    matches('param n >= 3\ntable dx : Range 2 -> Index = (1, -1)\nuse pauli(Qubits (n + 2))\n'
            'sum k : Range n, d : Range 2. gamma0((k + dx[d]) mod n) + gamma0(n + ((d + 1) mod 2)) + Z(k)\n', {'n': n})


# A string's sweep carries the string-free factors beside it of its digits whose qubits are never below its anchor: they
# add no leaf, in either order (a merge that carried them only when they came first would add leaves in the other
# order).
@pytest.mark.parametrize('word', ['gamma0(k) @ X(n + k)', 'X(n + k) @ gamma0(k)', 'gamma1(k) @ Z(n + k) @ X(k + 1)'])
def test_a_string_carries_the_factors_above_it(word):
    text = ring(word, '2 * n')
    for n in (2, 3, 4):
        matches(text, {'n': n})
    for n in (4, 8, 16):
        assert words_t(text, {'n': n}) <= words_t(ring('gamma0(k)', '2 * n'), {'n': n}) + SLACK_T, (n, word)
    expect_counted(text, {'n': [2, 3, 5, 16]})


# After a pass that reads its registers as they are, the next sweep starts from their shifts: it brings every register
# back first, a table's index before the table, wherever its anchor admits a state.
@pytest.mark.parametrize('n', [3, 4])
def test_a_sweep_after_a_pass_that_held_a_shift(n):
    text = ('param n >= 3\ntable dx : Range 2 -> Index = (1, -1)\nuse pauli(Qubits (n + 2))\n'
            'sum k : Range n, d : Range 2. X((k + dx[d]) mod n) @ Z(n + d) @ gamma0(n + ((d + 1) mod 2))\n')
    words_circuits(text, {'n': [n]})
    matches(text, {'n': n})


# Random words over (k, d) with a shift table and strings (the tracker vocabulary), each at a size where a
# single-family words leaf can be built: one is built, and it is the denotation.
TRACKER = json.loads((Path(__file__).parent / 'programs' / 'anchored-words' / 'tracker.json').read_text())


@pytest.mark.parametrize('case', range(len(TRACKER)))
def test_random_words_with_tables_and_strings(case):
    words_match(TRACKER[case]['text'], {'n': TRACKER[case]['n']})


# A pass never costs more than the separate steps it replaces: a factor whose qubit depends on fewer of the pass's
# indices than the others is applied once per value of its own indices (at that depth of the nested iteration), not
# at every leaf. Over a vocabulary with S and S† (a controlled S is not a Clifford), constant sites and factors on
# fewer indices, the word A @ B costs at most A and B apart, in T and in gates, each summed over the same indices.
GRID = ('param L >= 2\nuse pauli(Qubits (L + L*L))\n'
        'def S(p) = [| (1 + (im - 1) * bit(j, p)) * [i == j] | i, j : Qubits (L + L*L) |]\n'
        'def Sd(p) = [| (1 - (im + 1) * bit(j, p)) * [i == j] | i, j : Qubits (L + L*L) |]\n'
        'sum x, y : Range L. {body}\n')
ON_X = ['S(x)', 'Sd(x)', 'X(x)', 'Z(x)']
ON_XY = ['S(L + x*L + y)', 'Sd(L + x*L + y)', 'X(L + x*L + y)', 'Z(L + ((x + 1) mod L)*L + y)',
         'Y(L + x*L + ((y + 1) mod L))']
CONSTANT = ['Z(0)', 'S(1)', 'X(0)']
SCALED_WORDS = re.compile(r'^(.+ · )?anchored⟨Pauli words⟩$')


def family_cost(text, params):
    """T and gates of the cheapest circuit of a single words family (scaled where an index is not read); None where
    normalization splits the word into several families. The circuits are written and counted, and no column is
    simulated: only their counts are read."""
    prog = marble.check_source(text)
    # the headlines' circuits first (the frontier's others can be slow to lower), all words families where none is one
    for frontier in ('', 'Pauli words'):
        report, _, diagnostics = compiler.simulate_columns(core_mlir.program(prog),
                                                           {k: [str(v)] for k, v in params.items()}, {}, [],
                                                           frontier=frontier)
        assert not is_compiler_fault(diagnostics), diagnostics
        report = json.loads(report)
        costs = [(e['t'], e['gates']) for e in report['circuits']
                 if not e.get('refusal') and SCALED_WORDS.match(result_of(report, e)['realization'])]
        if costs or frontier:
            return min(costs) if costs else None
    return None


def random_factor(rng):
    """A factor on (x, y) or on x; a constant site before or after one on (x, y) at times."""
    if rng.random() < 0.3:
        f, c = rng.choice(ON_XY), rng.choice(CONSTANT)
        return f'{c} @ {f}' if rng.random() < 0.5 else f'{f} @ {c}'
    return rng.choice(ON_X + ON_XY)


def test_a_pass_costs_at_most_its_steps_apart():
    checked = 0
    for seed in range(24):
        rng = random.Random(seed)
        a, b = random_factor(rng), random_factor(rng)
        every_circuit_matches(GRID.format(body=f'{a} @ {b}'), {'L': 2}, frontier='Pauli words')
        for L in (3, 4):
            both = family_cost(GRID.format(body=f'{a} @ {b}'), {'L': L})
            apart = [family_cost(GRID.format(body=w), {'L': L}) for w in (a, b)]
            if both is None or None in apart:
                continue  # a word normalization splits: no single family to compare
            checked += 1
            assert both[0] <= apart[0][0] + apart[1][0], ('T', L, a, b, both, apart)
            assert both[1] <= apart[0][1] + apart[1][1], ('gates', L, a, b, both, apart)
    assert checked >= 24, checked

@pytest.mark.parametrize('a, b', [('S(x)', 'X(L + x*L + y)'), ('X(x)', 'Z(L + x*L + y)'), ('Z(0) @ X(L + x*L + y)', 'S(x)'),
                                  ('X(L + x*L + y)', 'Sd(x)')])
def test_a_factor_on_fewer_indices_at_size_ten(a, b):
    both = family_cost(GRID.format(body=f'{a} @ {b}'), {'L': 10})
    apart = [family_cost(GRID.format(body=w), {'L': 10}) for w in (a, b)]
    assert both[0] <= apart[0][0] + apart[1][0] and both[1] <= apart[0][1] + apart[1][1], (a, b, both, apart)


# A pair of factors that cancels on its qubit leaves no gate there, and no index for the pass to iterate over: the word
# costs what the rest of it costs alone.
@pytest.mark.parametrize('seed', range(6))
def test_a_cancelling_pair_is_dropped(seed):
    rng = random.Random(seed)
    w = ' @ '.join(rng.choice(['Z(k)', 'X((k + 1) mod n)', 'Y(n + k)']) for _ in range(rng.randint(1, 2)))
    pauli = rng.choice(['X', 'Y', 'Z'])
    p = f'{pauli}(2 * k + d)' if rng.random() < 0.5 else f'{pauli}(2 * ((k + 1) mod n) + d)'
    over = 'param n >= 2\nuse pauli(Qubits (2 * n))\nsum k : Range n, d : Range 2. {}\n'
    for n in (3, 8):
        with_pair = family_cost(over.format(f'{w} @ {p} @ {p}'), {'n': n})
        alone = family_cost(over.format(w), {'n': n})
        assert with_pair is not None and alone is not None and with_pair[0] == alone[0], (w, p, n, with_pair, alone)
    every_circuit_matches(over.format(f'{w} @ {p} @ {p}'), {'n': 3}, frontier='Pauli words', require='Pauli words')


# A word whose factors all cancel is its coefficient times the identity, a term like any other: the family keeps its
# words leaf (only a family written as multiples of the identity is the constant diagonal's), at no more than a word
# of one gate costs.
@pytest.mark.parametrize('n', [3, 4, 8])
@pytest.mark.parametrize('word', ['(3/4) * Y(k) @ Y(k)', 'X(k) @ X(k) + (1/2) * Z((k + 1) mod n) @ Z((k + 1) mod n)'])
def test_a_family_whose_words_all_cancel(n, word):
    text = ring(word, '2 * n')
    assert words_t(text, {'n': n}) <= words_t(ring('(3/4) * Z(k)', '2 * n'), {'n': n}), (word, n)
    if n < 8:
        words_match(text, {'n': n})


# Two words over (k, d) with tables and strings: the family A + B costs no more than on the base in either order (A + B
# at 180 T against B + A and the base's 108 came from a pass's fixed order: it orders its slots by the shifts the
# registers hold). 40 random pairs and that one, each at n = 3, 4, 8, the base's T recorded.
PAIRS = json.loads((Path(__file__).parent / 'programs' / 'anchored-words' / 'pairs.json').read_text())
PAIR_HEAD = 'param n >= 3\ntable dx : Range 2 -> Index = (1, -1)\nuse pauli(Qubits (2 * n))\nsum k : Range n, d : Range 2. ({})\n'


@pytest.mark.parametrize('case', range(len(PAIRS)))
def test_two_words_cost_no_more_than_on_the_base(case):
    """Both orders of the pair are compiled, each without a compiler fault (family_cost); each the base wrote as one
    words family (its T recorded) costs no more, and one the base did not write as one (its T None) has nothing to
    compare."""
    a, b, n, base = PAIRS[case]['a'], PAIRS[case]['b'], PAIRS[case]['n'], PAIRS[case]['base']
    for key, body in (('ab', f'{a} + {b}'), ('ba', f'{b} + {a}')):
        got = (family_cost(PAIR_HEAD.format(body), {'n': n}) or (None,))[0]
        if base[key] is not None:
            assert got is not None and got <= base[key], (key, n, a, b, got, base)


# Near-identities on one qubit are not dropped: S·S is Z, X·Z·X is −Z, γ₀·γ₁ on one site is i·Z (its strings cancel).
@pytest.mark.parametrize('n', [2, 3])
@pytest.mark.parametrize('pair', ['S(2 * k + d) @ S(2 * k + d)', 'X(2 * k + d) @ Z(2 * k + d) @ X(2 * k + d)',
                                  'gamma0(2 * k + d) @ gamma1(2 * k + d)'])
def test_a_near_identity_is_kept(n, pair):
    text = ('param n >= 2\nuse pauli(Qubits (2 * n))\n'
            'def S(p) = [| (1 + (im - 1) * bit(j, p)) * [i == j] | i, j : Qubits (2 * n) |]\n'
            f'sum k : Range n, d : Range 2. Z(k) @ {pair}\n')
    every_circuit_matches(text, {'n': n}, frontier='Pauli words', require='Pauli words')


# A piece keeps the product of its factors on one qubit, not only of adjacent pairs: X·S·S†·X is the identity and is
# dropped (the one-qubit monomials are phase·X^a·diag(1, i^b)), and X·S, no gate of the alphabet, is two gates.
@pytest.mark.parametrize('n', [3, 8])
@pytest.mark.parametrize('factors, rest', [('X(2 * k + d) @ S(2 * k + d) @ Sd(2 * k + d) @ X(2 * k + d)', ''),
                                         ('S(2 * k + d) @ X(2 * k + d) @ S(2 * k + d) @ X(2 * k + d)', ' @ Z(2 * k + d)'),
                                         ('X(2 * k + d) @ S(2 * k + d)', '')])
def test_a_piece_keeps_the_product_of_its_qubit(n, factors, rest):
    head = ('param n >= 2\nuse pauli(Qubits (2 * n))\n'
            'def S(p) = [| (1 + (im - 1) * bit(j, p)) * [i == j] | i, j : Qubits (2 * n) |]\n'
            'def Sd(p) = [| (1 - (im + 1) * bit(j, p)) * [i == j] | i, j : Qubits (2 * n) |]\n'
            'sum k : Range n, d : Range 2. {}\n')
    text = head.format(f'Z(k) @ {factors}{rest}')
    if n == 3:
        every_circuit_matches(text, {'n': n}, frontier='Pauli words', require='Pauli words')
    if factors.endswith('X(2 * k + d)') and factors.startswith('X'):  # the identity: Z(k) alone over (k, d)
        assert family_cost(text, {'n': n})[0] == family_cost(head.format('Z(k)'), {'n': n})[0], (factors, n)


# The compile's work grows with the program's own size in each of its dimensions: the meter's steps at 256 at most 3
# times those at 128 (about 2 is linear), no lowering, for one word of many factors on one qubit (each factor one
# multiplication of the piece's product: re-multiplying the piece at every factor was quadratic), one word alternating
# between two qubits, one word on many qubits, many two-anchor words, many shifted words on one index, and one word
# alternating between two table-shifted digit lists (the run search looks at each piece a bounded number of times).
GROWTH = {
    'one qubit': (lambda L: 'param n >= 3\nuse pauli(Qubits (2 * n))\nsum k : Range n. ('
                  + ' @ '.join(['Z(k)'] * (L - 1) + ['X(k)']) + ' + (1/2) * Z(n + k))\n', '4'),
    'two qubits': (lambda L: 'param n >= 3\nuse pauli(Qubits (2 * n))\nsum k : Range n. ('
                   + ' @ '.join(['Z(k)', 'X(n + k)'] * (L // 2)) + ' + (1/2) * Z(n + k))\n', '4'),
    'many qubits': (lambda L: f'param n >= 3\nuse pauli(Qubits ({L} * n))\nsum k : Range n. ('
                    + ' @ '.join(f'Z({c} * n + k)' for c in range(L)) + ' + (1/2) * X(k))\n', '4'),
    'many words': (lambda L: f'param n >= 3\nuse pauli(Qubits ({L} * n))\nsum k : Range n. ('
                   + ' + '.join(f'Z({c} * n + k) @ X({(c + 1) % L} * n + k)' for c in range(L)) + ')\n', '4'),
    'ring words': (lambda L: f'param n >= {L + 2}\nuse pauli(Qubits n)\nsum k : Range n. ('
                   + ' + '.join(f'Z(k) @ Z((k + {c + 1}) mod n)' for c in range(L)) + ')\n', '300'),
    'tabled pieces': (lambda L: 'param n >= 3\ntable dx : Range 2 -> Index = (1, -1)\n'
                      'table dy : Range 2 -> Index = (2, -2)\nuse pauli(Qubits (2 * n))\n'
                      'sum k : Range n, d : Range 2. ('
                      + ' @ '.join(['X((k + dx[d]) mod n)', 'Z(n + ((k + dy[d]) mod n))'] * (L // 2))
                      + ' + (1/2) * Z(k))\n', '4'),
}


@pytest.mark.parametrize('family', sorted(GROWTH))
def test_the_compile_work_grows_with_the_program(family):
    program, n = GROWTH[family]
    steps = {}
    for L in (128, 256):
        prog = marble.check_source(program(L))
        report, _, diagnostics, _ = compiler.compile(core_mlir.program(prog), {'n': [n]}, {}, False, False, False)
        steps[L] = work(json.loads(report))
    assert steps[256] <= 3 * steps[128], (family, steps)
