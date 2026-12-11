"""The runaway's neighbours are stopped by the budget they have: each ends in its result or a refusal of
compilation_steps, within its time guard, whatever its depth.

Generator: the nested products' neighbours (the other order, the product on the other side, deep definitions, a chain,
the Horner form written out, a product of sums, a sum of products, the spellings with a constant, `1 *`, `+ 0 *`, a
diagonal, two alternating triangles, subtraction), each at two depths (40 and 150) under 100,000 steps, one child
process each. Red where a join went on through every remaining pair once the budget was spent, each pair's operands
priced again from nothing: the deeper ones ran past the guard."""
import json
import subprocess
import sys

import pytest

from native_override import FRONT_END_ENV

STEPS = 100_000
H = 'param N >= 2\ndef U = [| [i <= j] | i, j : Range N |]\n'


def left(d):
    s = 'U'
    for _ in range(d):
        s = f'({s} + U) @ U'
    return H + s + '\n'


def right(d):
    s = 'U'
    for _ in range(d):
        s = f'(U + {s}) @ U'
    return H + s + '\n'


def alternating(d):
    s = 'U'
    for k in range(d):
        s = f'{"U" if k % 2 else "W"} @ (U + {s})'
    return H + 'def W = [| [j <= i] | i, j : Range N |]\n' + s + '\n'


FAMILIES = {
    'other order': left,
    'product on the other side': right,
    'definitions': lambda d: H + 'def T0 = U\n' + ''.join(f'def T{k} = U @ (U + T{k - 1})\n'
                                                         for k in range(1, d + 1)) + f'T{d}\n',
    'chain': lambda d: H + ' @ '.join(['U'] * (d + 1)) + '\n',
    'Horner written out': lambda d: H + ' + '.join(' @ '.join(['U'] * k) for k in range(1, d + 1)) + '\n',
    'product of sums': lambda d: H + ' @ '.join(['(U + U)'] * d) + '\n',
    'sum of products': lambda d: H + ' + '.join(['U @ U'] * d) + '\n',
    'with a constant': lambda d: H + 'U @ (2 * U + ' * d + 'U' + ')' * d + '\n',
    'times one': lambda d: H + '(1 * U) @ (U + ' * d + 'U' + ')' * d + '\n',
    'plus zero': lambda d: H + 'U @ (U + 0 * U + ' * d + 'U' + ')' * d + '\n',
    'diagonal': lambda d: ('param N >= 2\ndef V = [| [i == j] * (i + 1) | i, j : Range N |]\n' +
                           'V @ (V + ' * d + 'V' + ')' * d + '\n'),
    'alternating triangles': alternating,
    'subtraction': lambda d: H + 'U @ (U - ' * d + 'U' + ')' * d + '\n',
}

CHILD = r'''
import json, sys
import native_override
import marble_quantum as marble
from marble_quantum._native import compiler, math as native_math
from marble_quantum.syntax import core_mlir
source, steps = sys.stdin.read(), int(sys.argv[1])
budget = native_math.Budget()
budget.compilation_steps = steps
try:
    compiler.compile(core_mlir.program(marble.check_source(source)), {'N': ['2']}, {}, False, False, False,
                     budget=budget)
    outcome = 'result'
except Exception as error:
    outcome = str(error).splitlines()[0]
print(json.dumps({'outcome': outcome}))
'''


def compile_child(source, steps):
    done = subprocess.run(['perl', '-e', 'alarm 120; exec @ARGV', '--', sys.executable, '-c', CHILD, str(steps)],
                          input=source, capture_output=True, text=True, env=FRONT_END_ENV)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.splitlines()[-1])


@pytest.mark.parametrize('depth', (40, 150))
@pytest.mark.parametrize('family', FAMILIES)
def test_a_neighbour_ends_in_its_result_or_its_budgets_refusal(family, depth):
    out = compile_child(FAMILIES[family](depth), STEPS)
    assert out['outcome'] == 'result' or 'compilation_steps' in out['outcome'], out
