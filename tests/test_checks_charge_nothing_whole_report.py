"""A build with assertions computes and charges what one without does, over the whole compile and the whole report,
not only steps and held without lowering.

tests/test_checks_charge_nothing.py compiles with lower=False and compares `steps` and `held` only. Development checks
also run during lowering (the every-result check runs at the end of the frontier; CachesBefore restores seven of the
realization caches by name), and other counters
(expressions, questionsAnsweredFromMemory, joinPairs, labels) and the frontier itself are read by other tests.

Generator: the same programs as test_checks_charge_nothing (every accepted corpus program at its smallest size, the
four partition families at k = 8, the phase polynomial) plus structured neighbours of the runaway (the nested products
in both orders, with a rational and an irrational U, a sum of products, a chain, a Horner form with scalars), each
compiled WITH lowering by the release and dev builds beside the tree under test, and at three small budgets without
lowering; the whole work dict and a hash of the rest of the report must match program by program.

It catches any cache a check makes that lowering or the report reads after the check (a divergence the test of
steps and held without lowering cannot see)."""
import hashlib
import json
import subprocess
import sys

import pytest

import test_checks_charge_nothing as base
from native_override import FRONT_END_ENV

CHILD = r'''
import hashlib, json, sys
import native_override
import marble_quantum as marble
from marble_quantum._native import compiler, math as native_math
from marble_quantum.syntax import core_mlir
steps, lower = int(sys.argv[1]), sys.argv[2] == '1'
out = []
for program in json.loads(sys.stdin.read()):
    kwargs = {}
    if steps:
        budget = native_math.Budget()
        budget.compilation_steps = steps
        kwargs['budget'] = budget
    try:
        report = json.loads(compiler.compile(core_mlir.program(marble.check_source(program['source'])),
                                             program['sizes'], program['consts'], False, False, lower, **kwargs)[0])
        work = report.pop('work')
        work['report'] = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()[:16]
        out.append(work)
    except Exception as error:
        out.append({'refused': str(error).splitlines()[0]})
print(json.dumps(out))
'''
U = 'param N >= 2\ndef U = [| {} | i, j : Range N |]\n'
NEIGHBOURS = {
    'nested d6': U.format('[i <= j]') + 'U @ (U + ' * 6 + 'U' + ')' * 6 + '\n',
    'nested sqrt2 d6': U.format('sqrt(2) * [i <= j]') + 'U @ (U + ' * 6 + 'U' + ')' * 6 + '\n',
    'nested other order d6': U.format('[i <= j]') + '(U + ' * 6 + 'U' + ') @ U' * 6 + '\n',
    'sum of products': U.format('[i <= j]') + ' + '.join(['U @ U'] * 6) + '\n',
    'chain': U.format('[i <= j]') + ' @ '.join(['U'] * 8) + '\n',
    'horner scalar': U.format('[i <= j]') + '(1/2) * (U + (1/3) * (U @ (U + (1/5) * (U @ (U + U)))))\n',
}


def programs():
    out = base.programs()
    for name, source in NEIGHBOURS.items():
        out.append({'name': name, 'source': source, 'sizes': {'N': ['4']}, 'consts': {}})
    return out


def work_on(build, listed, steps, lower):
    native = next((base.BUILDS / build / 'bindings').glob('_native*.so'), None)
    if native is None:
        pytest.skip(f'the {build} build beside the tree under test has no native extension')
    done = subprocess.run([sys.executable, '-c', CHILD, str(steps), '1' if lower else '0'], input=json.dumps(listed),
                          capture_output=True, text=True, env={**FRONT_END_ENV, 'MARBLE_NATIVE': str(native)},
                          timeout=1800)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.splitlines()[-1])


@pytest.mark.parametrize('steps, lower', [(0, True), (300, False), (3000, False), (12000, False)],
                         ids=['lowered', 'budget 300', 'budget 3000', 'budget 12000'])
def test_a_build_with_assertions_reports_what_one_without_does(steps, lower):
    listed = programs()
    release = work_on('release', listed, steps, lower)
    dev = work_on('dev', listed, steps, lower)
    differ = [(program['name'], {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)})
              for program, a, b in zip(listed, release, dev) if a != b]
    assert not differ, differ
