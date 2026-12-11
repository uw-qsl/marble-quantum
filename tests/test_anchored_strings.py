"""Jordan-Wigner strings, weights and the order split on the anchored routes: every
anchored entry of the frontier (not only the headline) compiled to a circuit (simulate_columns's `frontier`) and
simulated against the dense denotation. A gate below its own string (both orientations), strings in the operands of a
⊗ that are not the lowest, an entry that mixes terms with and without a string, a weighted family whose anchor is
shifted ((p + 1) mod n) on both routes, [k < l] weights that read both indices, and the order split's refusals.

Run against a build of the extension with MARBLE_NATIVE=<build>/bindings/_native*.so (conftest)."""
import json

import pytest

import marble_quantum as marble
from circuit_compare import PAIRING, every_circuit_matches
from marble_quantum._native import compiler
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import core_mlir

HEAD = PAIRING
# the number operator written with the string through its own qubit: (−1)^parity(j & (2^(p+1) − 1)) [bit p of j = 0]
# [i = j xor 2^p] — a gate (at p) below its string (anchored at p + 1)
BELOW = HEAD + "def a(p) = [| (-1)^parity(j & ((1 << (p + 1)) - 1)) * [bit(j, p) == 0] * [i == j xor (1 << p)] " \
               "| i, j : Qubits (2 * m) |]\n"


def compiles_anchored(text, params):
    """The anchored realizations of the frontier at the point."""
    prog = marble.check_source(text)
    report, _, _, _ = compiler.compile(core_mlir.program(prog), {k: [str(v)] for k, v in params.items()}, {}, False,
                                       False, False)
    return [r['realization'] for r in json.loads(report)['frontier'] if 'anchored' in r['realization']]


def work_of(text, params):
    prog = marble.check_source(text)
    report, _, _, _ = compiler.compile(core_mlir.program(prog), {k: [str(v)] for k, v in params.items()}, {}, False,
                                       False, False)
    return json.loads(report)['work']


# 1. a gate below its own string
@pytest.mark.parametrize('m', [1, 2])
def test_a_gate_below_its_string_is_not_fused(m):
    """Σ_l a(2l) @ c(2l) is Σ n_(2l), the string of a(2l) running through its own gate's qubit: the Z may not be moved to
    the other side of that gate (−Σ n is not reproduced here: the circuit is right before and after; the
    neighbour `..._beside_one_above` is the case that breaks it)."""
    every_circuit_matches(BELOW + "sum l : Range m. a(2 * l) @ c(2 * l)\n", {'m': m})


@pytest.mark.parametrize('m', [1, 2])
def test_a_gate_below_its_string_read_transposed(m):
    """The same operators written as adjoints (the string read from the row variable): c(2l)' @ a(2l)'."""
    every_circuit_matches(BELOW + "sum l : Range m. c(2 * l)' @ a(2 * l)'\n", {'m': m})


@pytest.mark.parametrize('m', [1, 2])
def test_a_gate_below_its_string_beside_one_above(m):
    every_circuit_matches(BELOW + "sum l : Range m. a(2 * l) @ c(2 * l + 1)\n", {'m': m})


# 2. strings in the operands of a ⊗
@pytest.mark.parametrize('n', [2, 3])
def test_a_string_in_a_middle_operand_of_a_kron(n):
    """X_r ⊗ c_1 (on Qubits 2) ⊗ c_0 (on Qubits 1): the string of c_1 is its register's alone."""
    c1 = '[| (-1)^parity(j & ((1 << 1) - 1)) * bit(j, 1) * [i == j xor (1 << 1)] | i, j : Qubits 2 |]'
    c0 = '[| bit(j, 0) * [i == j xor 1] | i, j : Qubits 1 |]'
    text = f'param n >= 1\nsum r : Range n. [| [i == j xor (1 << r)] | i, j : Qubits n |] kron {c1} kron {c0}\n'
    every_circuit_matches(text, {'n': n})


@pytest.mark.parametrize('m', [1, 2, 3])
def test_a_pair_beside_a_qubit(m):
    """Σ_l pair(l) ⊗ I (Qubits 1): the pair's strings cancel inside the operand, which is not the lowest."""
    text = HEAD + "sum l : Range m. pair(l) kron [| [i == j] | i, j : Qubits 1 |]\n"
    every_circuit_matches(text, {'m': m}, require='anchored')


@pytest.mark.parametrize('m', [1, 2, 3])
def test_a_qubit_beside_a_pair(m):
    text = HEAD + "sum l : Range m. [| [i == j] | i, j : Qubits 1 |] kron pair(l)\n"
    every_circuit_matches(text, {'m': m}, require='anchored')


# 3. weights over shifted anchors
@pytest.mark.parametrize('n', [2, 3])
def test_a_weighted_family_with_a_shifted_anchor_words(n):
    """Σ_p p·X_p X_((p+1) mod n): the word's pass reads p's register as it is and puts X on (p + 1) mod n at each leaf,
    so no shift is left on the index register and the weighted preparation stays right: the words leaf is built."""
    text = 'param n >= 2\nuse pauli(Qubits n)\nsum p : Range n. p * (X(p) @ X((p + 1) mod n))\n'
    every_circuit_matches(text, {'n': n}, require='anchored⟨Pauli words⟩')


@pytest.mark.parametrize('n', [2, 3])
def test_a_weighted_family_with_a_shifted_anchor_dense(n):
    """The dense route's gather leaves the index register shifted: the weighted preparation is not invariant under that
    shift, so no dense window is built for the weighted family."""
    text = 'param n >= 2\nuse pauli(Qubits n)\nsum p : Range n. p * (X((p + 1) mod n) @ X(p))\n'
    every_circuit_matches(text, {'n': n})
    assert not [r for r in compiles_anchored(text, {'n': n}) if 'dense window' in r], 'a weighted shifted window'


@pytest.mark.parametrize('n', [2, 3])
def test_a_weighted_family_with_a_string_at_a_shifted_anchor(n):
    """A string's sweep shifts the index register to its anchor, (p + 1) mod n, and leaves it there; the weighted
    preparation is undone reading the register's own value, so the shift is undone first (WordsRoute::restore): the
    weighted words leaf is built, and its circuit is the matrix."""
    text = 'param n >= 2\nuse pauli(Qubits n)\nsum p : Range n. (p + 1) * gamma0((p + 1) mod n)\n'
    every_circuit_matches(text, {'n': n})
    assert [r for r in compiles_anchored(text, {'n': n}) if 'Pauli words' in r], 'no weighted shifted sweep'


@pytest.mark.parametrize('n', [2, 3])
def test_a_weighted_family_with_a_shifted_anchor_and_a_sign(n):
    every_circuit_matches('param n >= 2\nuse pauli(Qubits n)\nsum p : Range n. (p - 1) * (Z(p) @ X((p + 1) mod n))\n',
                          {'n': n})


# 4. an entry that mixes terms with and without a string
@pytest.mark.parametrize('n', [1, 2, 3])
def test_an_entry_mixing_terms_with_and_without_a_string(n):
    text = 'param n >= 1\nsum p : Range n. [| [i == j] + (-1)^parity(j & ((1 << p) - 1)) * [i == j] | i, j : Qubits n |]\n'
    every_circuit_matches(text, {'n': n})


@pytest.mark.parametrize('n', [2, 3])
def test_an_entry_mixing_a_string_first(n):
    text = ('param n >= 1\nsum p : Range n. [| (-1)^parity(j & ((1 << p) - 1)) * [i == j] + [i == j xor (1 << p)] '
            '| i, j : Qubits n |]\n')
    every_circuit_matches(text, {'n': n})


# 5. the order split
@pytest.mark.parametrize('m', [2])
def test_the_order_split_with_a_weight_that_reads_both_indices(m):
    text = HEAD + "sum k, l : Range m. [k < l] * (k + 2 * l + 1) * (pair(k)' @ pair(l))\n"
    every_circuit_matches(text, {'m': m})


@pytest.mark.parametrize('m', [2])
def test_a_double_sum_over_a_bracket_is_not_split_twice(m):
    text = HEAD + "sum k : Range m. sum l : Range m. [k < l] * (pair(k)' @ pair(l) + pair(l)' @ pair(k))\n"
    every_circuit_matches(text, {'m': m})


def test_the_order_split_leaves_a_body_that_binds_the_names():
    """A body with a family of its own named k (or l) is not renamed: the sum is not split, and is still right."""
    for inner in ('k', 'l'):
        text = HEAD + f"sum k : Range m. sum l : Range m. pair(k)' @ pair(l) @ (sum {inner} : Range 1. [| [i == j] | i, j : Qubits (2 * m) |])\n"
        try:
            marble.check_source(text)
        except MarbleError:
            continue  # the front end forbids the shadowing: nothing reaches the rule
        every_circuit_matches(text, {'m': 2})


def test_the_order_split_declines_a_comprehension_that_names_a_family_variable():
    for name in ('k', 'l'):
        text = (f"param m >= 1\nsum k : Range m. sum l : Range m. "
                f"[| [{name} == {name}] * [i == j xor (1 << k)] | {name}, j : Qubits m |]\n")
        try:
            marble.check_source(text)
        except MarbleError:
            continue  # shadowing is the front end's error
        every_circuit_matches(text, {'m': 2})


# 6. a string in a ⊗ operand that depends on the index, and the bounds of the fusion and of the split
@pytest.mark.parametrize('n', [2, 3])
def test_a_string_in_a_kron_operand_that_depends_on_the_index(n):
    """Σ_r c_r ⊗ X_(r mod 2) with c_r a Jordan-Wigner operator on Qubits n, not the lowest operand: its string is the
    operand's register alone, so the ⊗ stays out of the anchored reading; the circuits are the denotation."""
    c_r = '[| (-1)^parity(j & ((1 << r) - 1)) * bit(j, r) * [i == j xor (1 << r)] | i, j : Qubits n |]'
    x_r = '[| [i == j xor (1 << (r mod 2))] | i, j : Qubits 2 |]'
    every_circuit_matches(f'param n >= 1\nsum r : Range n. {c_r} kron {x_r}\n', {'n': n})


def test_strings_more_than_64_qubits_apart_do_not_fuse():
    """c_r @ c_(r + 70) on 71 + n qubits: the offsets between the two strings are past the word's 64 bits, so the fusion
    declines before any qubit set is made (kFarthest) and no dense window is built; next to each other one is."""
    def program(gap):
        c = lambda p: (f'[| (-1)^parity(j & ((1 << ({p})) - 1)) * bit(j, {p}) * [i == j xor (1 << ({p}))] '
                       f'| i, j : Qubits (n + {gap + 1}) |]')
        return f'param n >= 1\nsum r : Range n. {c("r")} @ {c(f"r + {gap}")}\n'
    assert compiles_anchored(program(1), {'n': 3}), 'a pair next to each other is read'
    assert not any('dense window' in r for r in compiles_anchored(program(70), {'n': 3}))


def test_the_order_split_is_made_on_a_product_that_separates_the_indices_and_not_on_a_lattice():
    """`separated`: pairing_levels (pair(k)' @ pair(l)) splits (the rule makes classes), the torus programs, whose
    operands read both indices, are as without the rule (the same classes with `order split` left out)."""
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent / 'eval' / 'programs'
    sizes = {'tfim_torus': ({'L': 4}, {'J': '1', 'h': '1'}, False), 'j1j2_heisenberg_torus': ({'L': 3}, {'J1': '1', 'J2': '1/2'}, False),
             'pairing_levels': ({'m': 3}, {}, True)}
    for name, (point, consts, splits) in sizes.items():
        prog = marble.check_file(root / f'{name}.mb')
        classes = []
        for without in ([], ['order split']):
            report, _, _, _ = compiler.compile(core_mlir.program(prog), {k: [str(v)] for k, v in point.items()}, consts,
                                               False, False, False, without_rules=without)
            classes.append(json.loads(report)['work']['classes'])
        assert (classes[0] != classes[1]) == splits, (name, classes)
