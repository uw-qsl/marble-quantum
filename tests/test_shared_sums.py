"""Sums that share their children, in core IR (the language's expansion and normalization merge like terms, so no
program writes them; exploration can make them): x_k = x_(k-1) + x_(k-1), x_k = 1/2·x_(k-1) + 1/3·x_(k-1), and
x_k = x_(k-1) + P @ x_(k-1), each 40 to 100 deep. Every walk through a sum's summands reads each class once
(saturate::flattenSum, the certifier's push memo): five walks must read each class once, not once a path (selection's block
terms and sum summands, the shared pieces' product summands, the merging rule, the certifier's push); a chain 30
deep compiles within its work budget. The headline's α is the exact one, its lower bound at most α, and at a small depth
its circuit is the matrix."""
import json
from fractions import Fraction

import numpy as np
import pytest

from marble_quantum._native import compiler

TYPE = '!marble.matrix<["N"], ["N"]>'
BINARY = f'({TYPE}, {TYPE}) -> {TYPE}'
N = 8
SHIFT = np.eye(N, k=-1)  # [i == j + 1]
# each shape: how x_k is made from x_(k-1), and the factor x_k is of x_(k-1) (P is the identity)
SHAPES = {
    'a sum of one child twice': (lambda a, k: [f'%x{k} = marble.add {a}, {a} : {BINARY}'], Fraction(2)),
    'two scales of one child': (lambda a, k: [f'%h{k} = marble.scale (#marble.scalar<"1/2">) {a} : {TYPE}',
                                              f'%t{k} = marble.scale (#marble.scalar<"1/3">) {a} : {TYPE}',
                                              f'%x{k} = marble.add %h{k}, %t{k} : {BINARY}'], Fraction(5, 6)),
    'a child and its product': (lambda a, k: [f'%m{k} = marble.matmul %p, {a} : {BINARY}',
                                              f'%x{k} = marble.add {a}, %m{k} : {BINARY}'], Fraction(2)),
}


def program(shape: str, depth: int) -> str:
    """x_0 the shift, P the identity, x_k by the shape, and the result 2·x_depth + P (x_depth twice in one sum)."""
    make, _ = SHAPES[shape]
    ops = [f'%x0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j + 1]">) : {TYPE}',
           f'%p = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : {TYPE}']
    for k in range(1, depth + 1):
        ops += make(f'%x{k - 1}', k)
    ops.append(f'%r = marble.add %x{depth}, %x{depth}, %p : ({TYPE}, {TYPE}, {TYPE}) -> {TYPE}')
    return 'marble.program "N >= 1" {\n' + ''.join(f'  {op}\n' for op in ops) + f'  marble.return %r : {TYPE}\n}}\n'


def factor(shape: str, depth: int) -> Fraction:
    """The result is factor·S + I, S the shift."""
    return 2 * SHAPES[shape][1] ** depth


@pytest.mark.parametrize('shape', sorted(SHAPES))
@pytest.mark.parametrize('depth', [40, 100])
def test_a_deep_shared_sum_compiles_to_its_exact_alpha(shape, depth):
    report, *_ = compiler.compile(program(shape, depth), {'N': [str(N)]}, {}, False, False, False)
    head = json.loads(report)['frontier'][0]
    alpha = float(factor(shape, depth) + 1)  # the LCU of factor·S and I, each at its own α
    assert abs(float(head['alpha']['decimal'][0]) - alpha) <= 1e-9 * alpha, head['realization'][:200]
    lo = head['lo']['ball'][0]
    assert lo != 'unknown' and float(Fraction(lo.strip('[]').split(',')[0].strip())) <= alpha * (1 + 1e-9)


@pytest.mark.parametrize('shape', sorted(SHAPES))
def test_its_circuit_is_the_matrix(shape):
    depth = 3
    text, blocks, _, _ = compiler.simulate(program(shape, depth), {'N': [str(N)]}, {}, False, False)
    rows, cols, entries, error, _ = blocks[0]
    assert not error, error
    alpha = float(json.loads(text)['frontier'][0]['alpha']['decimal'][0])
    got = alpha * np.array(entries, dtype=complex).reshape(rows, cols)
    want = float(factor(shape, depth)) * SHIFT + np.eye(N)
    assert np.allclose(got, want, atol=1e-8), (shape, np.max(np.abs(got - want)))
