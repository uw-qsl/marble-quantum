"""A sum's private parts lose nothing when the sum is a tree, not a chain.

Selection prices a class that is one binary + node read by one binary + node of another class (a private part) where
its sum is priced, and leaves out the members a complete candidate of the sum's class beats in every completion. The
bound for a part reads, outside the part, the least of each leaf summand (the classes that are no private part), as if
every completion joined the leaves by LCUs. That is the shape of a chain (a + (b + (c + d))): the sibling of every part
on the way up is a leaf. Distribution of a product of sums makes trees ((A@C + A@D) + (B@C + B@D)): there the sibling
of a part can itself be a private part, whose own set holds more than LCUs of its leaves (its fused sum, exclusive
shifts, blocks, symbol, compression), which can cost less than its leaves' LCU in α, T, R or qubits. So a part is
bounded only where every sibling on its way up is a leaf, and a tree's other parts are priced in full.

Generator: products of two or three sums of two or three scaled leaves, on a Range shape (triangles, a shift, a
diagonal) and on a Qubits shape (cyclic shifts, residue projectors, guarded shifts whose sums exclusive shifts build,
a flip), each compiled with the bound on and off: the frontier is the same member by member, by value (realization,
efficient, each cost's value at the size). The guard for a construction added at sums later."""
import json
import random

import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE's extension, before marble loads one)
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

RANGE = ('param N >= 2\n'
         'def U = [| [i <= j] | i, j : Range N |]\n'
         'def S = [| [i < j] | i, j : Range N |]\n'
         'def V = [| [i == j + 1] | i, j : Range N |]\n'
         'def D = [| [i == j] * (i + 1) | i, j : Range N |]\n'
         'def L = [| [i >= j] | i, j : Range N |]\n', 'N', '4', ['U', 'S', 'V', 'D', 'L'])
QUBITS = ('param n >= 2\n'
          'def S1 = [| [i == (j + 1) mod 2^n] | i, j : Qubits n |]\n'
          'def Sm = [| [i == (j - 1) mod 2^n] | i, j : Qubits n |]\n'
          'def P1 = [| [i == j] * [j mod 2 == 1] | i, j : Qubits n |]\n'
          'def P0 = [| [i == j] * [j mod 2 == 0] | i, j : Qubits n |]\n'
          'def A = [| [j mod 2 == 1] * [i == (j + 1) mod 2^n] | i, j : Qubits n |]\n'
          'def B = [| [j mod 2 == 0] * [i == (j - 1) mod 2^n] | i, j : Qubits n |]\n'
          'def X = [| [i == j xor 1] | i, j : Qubits n |]\n'
          'def D = [| [i == j] * (i + 1) | i, j : Qubits n |]\n'
          'def U = [| [i <= j] | i, j : Qubits n |]\n', 'n', '3', ['S1', 'Sm', 'P1', 'P0', 'A', 'B', 'X', 'D', 'U'])
SCALES = ['', '', '', '2 * ', '3 * ', '(1/2) * ', '-1 * ']


def programs(shape, count, seed):
    rng = random.Random(seed)
    leaves = shape[3]
    out = []
    for _ in range(count):
        factors = [' + '.join(rng.choice(SCALES) + rng.choice(leaves) for _ in range(rng.choice([2, 2, 3])))
                   for _ in range(rng.choice([2, 2, 3]))]
        out.append(' @ '.join(f'({f})' for f in factors))
    return out


CASES = ([pytest.param(RANGE, p, id=f'range: {p}') for p in programs(RANGE, 12, 23)]
         + [pytest.param(QUBITS, p, id=f'qubits: {p}') for p in programs(QUBITS, 12, 11)])


def members(header, program, bound_sums):
    core = core_mlir.program(marble.check_source(header[0] + program + '\n'))
    report, _, diagnostics, failed = compiler.compile(core, {header[1]: [header[2]]}, lower=False,
                                                      bound_sums=bound_sums)
    if failed:
        pytest.fail(str(diagnostics))
    at = lambda v: v.get('at') if isinstance(v, dict) else v  # noqa: E731
    return [{k: (at(m.get(k)) if k in ('alpha', 't', 'r', 'qubits', 'gates') else m.get(k))
             for k in ('realization', 'alpha', 't', 'r', 'qubits', 'gates', 'efficient')}
            for m in json.loads(report)['frontier']]


@pytest.mark.parametrize('header, program', CASES)
def test_a_tree_of_private_parts_keeps_the_frontier_it_has_with_every_part_priced_in_full(header, program):
    assert members(header, program, True) == members(header, program, False)
