"""A build with assertions computes and charges what one without does, on the runaway's own class: the nested products
and their neighbours (other order, definitions, chains, the Horner form written out, sums, a diagonal whose certification
dominates), close values (alpha 2^-70 apart, past 2^53, past the double range), and refusals at a tight budget, each
compared by steps, nodes held, expressions and the frontier's alpha, T and R.

Generator beside tests/test_checks_charge_nothing.py (the corpus' smallest sizes): the shapes that read the machinery
checks touch most (exact interning of close alphas, check entries kept apart, storage charged on top of work)."""
import json
import subprocess
import sys

import pytest

from native_override import FRONT_END_ENV, TREE

BUILDS = TREE.parent
U = 'param N >= 2\ndef U = [| [i <= j] | i, j : Range N |]\n'
V = 'param N >= 2\ndef V = [| [i == j] * (i + 1) | i, j : Range N |]\n'


def nested(header, name, d):
    return header + f'{name} @ ({name} + ' * d + name + ')' * d + '\n'


def left(d):
    s = 'U'
    for _ in range(d):
        s = f'({s} + U) @ U'
    return U + s + '\n'


PROGRAMS = []
for d in (3, 8):
    PROGRAMS += [(f'nested {d}', nested(U, 'U', d), '4', {}), (f'other order {d}', left(d), '4', {}),
                 (f'definitions {d}', U + 'def T0 = U\n' + ''.join(f'def T{k} = U @ (U + T{k - 1})\n'
                                                                   for k in range(1, d + 1)) + f'T{d}\n', '4', {}),
                 (f'chain {d}', U + ' @ '.join(['U'] * (d + 1)) + '\n', '4', {}),
                 (f'Horner written out {d}', U + ' + '.join(' @ '.join(['U'] * k) for k in range(1, d + 1)) + '\n',
                  '4', {}),
                 (f'nested diagonal {d}', nested(V, 'V', d), '4', {})]
PROGRAMS += [
    ('nested 4 at 2^100', nested(U, 'U', 4), str(2 ** 100), {}),
    ('sqrt(2) nested 4 at 2^30', nested(U.replace('[i <= j]', '[i <= j] * sqrt(2)'), 'U', 4), str(2 ** 30), {}),
    ('chain past the double range', U + ' @ '.join(['U'] * 13) + '\n', str(2 ** 100), {}),
    ('two diagonals 2^-70 apart', V + '(1 + 1/2^70) * V + V\n', '4', {}),
    ('irrationals 2^-70 apart', V + 'sqrt(2) * V + (sqrt(2) + 1/2^70) * V\n', '4', {}),
    ('nested 8 at a tight budget', nested(U, 'U', 8), '4', {'compilation_steps': 3000}),
    ('nested diagonal 5 at a tight budget', nested(V, 'V', 5), '2', {'compilation_steps': 1000}),
]

CHILD = r'''
import json, sys
import native_override
import marble_quantum as marble
from marble_quantum._native import compiler, math as native_math
from marble_quantum.syntax import core_mlir
out = []
for name, source, n, limits in json.loads(sys.stdin.read()):
    budget = native_math.Budget()
    for field, value in limits.items():
        setattr(budget, field, value)
    try:
        text = compiler.compile(core_mlir.program(marble.check_source(source)), {'N': [n]}, {}, False, False, False,
                                budget=budget)[0]
        report = json.loads(text)
        work = report['work']
        out.append({'steps': work['steps'], 'held': work['held'], 'expressions': work['expressions'],
                    'frontier': sorted([m['alpha']['at'], m['t']['at'], m['r']['at'], m['realization']]
                                       for m in report['frontier'])})
    except Exception as error:
        out.append({'refused': str(error).splitlines()[0]})
print(json.dumps(out))
'''


def work_on(build):
    native = next((BUILDS / build / 'bindings').glob('_native*.so'), None)
    if native is None:
        pytest.skip(f'the {build} build beside the tree under test has no native extension')
    done = subprocess.run([sys.executable, '-c', CHILD], input=json.dumps(PROGRAMS), capture_output=True, text=True,
                          env={**FRONT_END_ENV, 'MARBLE_NATIVE': str(native)}, timeout=900)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.splitlines()[-1])


def test_the_runaway_class_is_computed_and_charged_alike_on_both_builds():
    release, dev = work_on('release'), work_on('dev')
    differ = [(name, a, b) for (name, *_), a, b in zip(PROGRAMS, release, dev) if a != b]
    assert not differ, differ
