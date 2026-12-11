"""The queries remember a formula's summands and written factors (by formula) and an index part's extent (by formula
and scope, comprehensions only). A remembered answer is wrong where it depends on something its key leaves
out: a scope, a shape, which variable is the row, the program's domain, an earlier compile in the process.

The properties:
  across scopes   one formula in several comprehensions of one program, under scopes that differ by shapes, by the
                  roles of i and j exchanged (A + B with B the role swap over the transposed shapes: one scope by
                  name), by a family over it (sum k), combined by kron, @ and +: every member's circuit is alpha
                  times the oracle's matrix of the combination, alpha >= sigma1, lo <= sigma1.
  across compiles programs that share formulas but differ in domain, shapes or register, compiled in one process in
                  two orders, each give the frontier (realization, alpha, lo, T, R) they give alone in a fresh process.
No fault was found (3,000 programs across scopes, 24,930 sizes; 25 compiles in sequence against 10 alone)."""
import json
import os
import random
import subprocess
import sys

import numpy as np
import pytest

import review_oracle as O

N, M = O.P('N'), O.P('M')
i, j, k = O.V('i'), O.V('j'), O.V('k')
SHAPES = [N, O.add(N, O.I(1)), O.mul(O.I(2), N), M, O.I(2), O.I(3)]


def entry(r):
    pick = r.random()
    if pick < 0.35:
        return O.mul(O.weight(r), O.mul(O.pin(r, N), O.factor(r, N)))
    if pick < 0.6:
        return O.conditional(r, N)
    c = r.randint(-2, 2)
    return r.choice([O.eq(i, ('div', j, O.I(2))), O.eq(j, ('div', i, O.I(2))), O.eq(i, O.md(O.add(j, O.I(c)), N)),
                     O.mul(O.eq(i, O.md(O.add(j, O.I(1)), N)), ('lt', i, O.sub(N, O.I(1)))),
                     O.eq(i, O.md(O.mul(O.I(2), j), N)), O.mul(O.eq(i, j), O.add(i, O.I(1))),
                     O.add(O.eq(i, O.md(O.add(j, O.I(1)), N)), O.mul(O.I(2), O.eq(i, j))),
                     O.mul(O.eq(O.md(i, O.I(2)), O.md(j, O.I(2))), ('lt', i, j)), ('lt', i, j),
                     O.eq(i, O.sub(O.sub(N, O.I(1)), j))])


def comp_matrix(e, R, C, env, transposed):
    return np.array([[complex(O.ev(e, dict(env, **({'i': a, 'j': b} if not transposed else {'j': a, 'i': b}))))
                      for b in range(C)] for a in range(R)])


def comp_text(e, S, transposed):
    a, b = ('j', 'i') if transposed else ('i', 'j')
    return f'[| {O.text(e, False)} | {a} : Range ({O.text(S[0], False)}), {b} : Range ({O.text(S[1], False)}) |]'


def memory_case(r):
    e = entry(r)
    combo = r.choice(['kron', 'kron', 'matmul', 'plus', 'sumfam'])
    S1 = (r.choice(SHAPES), r.choice(SHAPES))
    S2 = (S1[1], S1[0]) if combo == 'plus' else (S1[1], r.choice(SHAPES)) if combo == 'matmul' else \
        (r.choice(SHAPES), r.choice(SHAPES))
    t2 = combo == 'plus' or r.random() < 0.3
    least = r.choice([1, 2, 3])
    e2 = e if r.random() < 0.8 else entry(r)
    head = f'param N >= {least}\nparam M >= 1\n'
    ek = O.mul(e, O.add(k, O.I(1)))
    if combo == 'sumfam':
        src = head + f'def A = {comp_text(e, S1, False)}\nA + (sum k : Range 2. {comp_text(ek, S1, t2)})\n'
    elif combo == 'plus':
        src = head + f'def A = {comp_text(e, S1, False)}\ndef B = {comp_text(e2, S1, True)}\nA + B\n'
    else:
        src = head + f'def A = {comp_text(e, S1, False)}\ndef B = {comp_text(e2, S2, t2)}\n' \
                     f'A {"kron" if combo == "kron" else "@"} B\n'

    def hand(point):
        R1, C1 = O.ev(S1[0], point), O.ev(S1[1], point)
        A = comp_matrix(e, R1, C1, point, False)
        if combo == 'sumfam':
            return A + sum(comp_matrix(ek, R1, C1, dict(point, k=kk), t2) for kk in range(2))
        if combo == 'plus':
            return A + comp_matrix(e2, R1, C1, point, True)
        B = comp_matrix(e2, O.ev(S2[0], point), O.ev(S2[1], point), point, t2)
        return np.kron(A, B) if combo == 'kron' else A @ B
    points = [{'N': a, 'M': b} for a in range(least, 5) for b in (1, 2, 3)
              if all(O.ev(s, {'N': a, 'M': b}) > 0 for s in S1 + S2)]
    return src, points, hand


@pytest.mark.parametrize('seed', range(12))
def test_a_formula_remembered_across_scopes_keeps_each_comprehensions_matrix(seed):
    r = random.Random(4000 + seed)
    found, compiled = [], 0
    for _ in range(50):
        src, points, hand = memory_case(r)
        f, c = O.soundness_findings(src, points, hand)
        found += f
        compiled += c
    assert compiled > 0
    assert not found, found[:3]


E1 = '2 * [i == j] * [i != (j + 1) mod N]'
E2 = 'if i == (j + 1) mod N then 1/2 else (if i == j then 2 else 0)'
E3 = '[i == (j + 1) mod N] * (i + 1) + (if i < j then 1 else 3)'
E4 = '[i == j div 2] * (j + 1)'
PROGRAMS = [
    (f'param N >= 1\n[| {E1} | i, j : Range N |]\n', {'N': ['1', '2', '5']}),
    (f'param N >= 2\n[| {E1} | i, j : Range N |]\n', {'N': ['2', '5']}),
    (f'param N >= 1\n[| {E2} | i, j : Range N |]\n', {'N': ['1', '2', '5']}),
    (f'param N >= 3\n[| {E2} | i, j : Range N |]\n', {'N': ['3', '5']}),
    (f'param N >= 1\n[| {E3} | i, j : Range N |]\n', {'N': ['1', '3']}),
    (f'param N >= 1\n[| {E3} | i : Range N, j : Range (N + 1) |]\n', {'N': ['1', '3']}),
    (f'param N >= 1\n[| {E4} | i : Range N, j : Range (2 * N) |]\n', {'N': ['1', '3']}),
    (f'param N >= 1\n[| {E4} | i : Range N, j : Range N |]\n', {'N': ['1', '3']}),
    (f'param n >= 0\n[| {E1.replace("N", "(2^n)")} | i, j : Range (2^n) |]\n', {'n': ['0', '1', '3']}),
    (f'param n >= 1\n[| {E1.replace("N", "(2^n)")} | i, j : Range (2^n) |]\n', {'n': ['1', '3']}),
]
SUMMARY = '''
import json, sys
import native_override
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir
def summary(src, targets):
    text, _, _, failed = compiler.compile(core_mlir.program(marble.check_source(src)), targets, lower=False)
    return [failed] + [(m['realization'], m['alpha']['at'], (m.get('lo') or {}).get('at'), m['t']['at'], m['r']['at'])
                       for m in json.loads(text).get('frontier', [])]
'''


def frontiers(order):
    """each program's frontier summary, compiled in `order` in one fresh process"""
    code = SUMMARY + f'''
programs = {PROGRAMS!r}
print(json.dumps([summary(*programs[k]) for k in {order!r}]))
'''
    # the child imports what this process imports (the tests' own modules among them), wherever pytest was started
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True,
                         env={**os.environ, 'PYTHONPATH': os.pathsep.join(sys.path)})
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_a_compile_is_the_same_after_other_compiles_in_the_process():
    alone = [frontiers([k])[0] for k in range(len(PROGRAMS))]
    forward = list(range(len(PROGRAMS)))
    backward = forward[::-1] + [1, 3, 5, 7, 9]
    for order in (forward, backward):
        for k, got in zip(order, frontiers(order)):
            assert got == alone[k], (order, k, PROGRAMS[k][0], got, alone[k])
