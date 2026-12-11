"""A build with assertions computes and charges what a build without them does. Its development checks (each fast path
of math checked against its reference, every result's prices checked against its whole inventory, a construction's
circuit asked for twice, normalization's reading checks) run in check scopes, charged to no meter; what they intern is
counted where the compilation first asks for it outside them, and what they memoize or cache is forgotten. So a
program is refused at the same budget on both builds, and every test that reads the meter's steps or the nodes held
reads the same numbers on both.

Generator: every accepted corpus program at its smallest size, the four partition families of
test_review_e_partition_neighbours_work at k = 8, and a phase polynomial at a large size, each compiled (no lowering)
by the release build and by the dev build beside the tree under test (native_override.TREE's siblings), one child
process a build: the same steps and the same nodes held, program by program. Red while a check's work was charged to
the compilation (the ladder family: 6273 steps against 6206)."""
import json
import subprocess
import sys

import pytest

import corpus_compile as corpus
import test_review_e_partition_neighbours_work as families
from native_override import FRONT_END_ENV, TREE

BUILDS = TREE.parent
PHASE = 'param N >= 2\n[| phase(x^20 + 3 * x, 12) * [x == y] | x, y : Range N |]\n'
CHILD = r'''
import json, sys
import native_override
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir
out = []
for program in json.loads(sys.stdin.read()):
    try:
        text = compiler.compile(core_mlir.program(marble.check_source(program['source'])), program['sizes'],
                                program['consts'], False, False, False)[0]
        work = json.loads(text)['work']
        out.append({'steps': work['steps'], 'held': work['held']})
    except Exception as error:  # a refusal is compared too: the same on both builds
        out.append({'refused': str(error).splitlines()[0]})
print(json.dumps(out))
'''


def programs():
    out = []
    for name in corpus.names():
        size = corpus.target_points(name)[0]
        out.append({'name': f'corpus {name}', 'source': (corpus.CORPUS / f'{name}.mb').read_text(),
                    'sizes': {k: [str(v)] for k, v in size.items()}, 'consts': corpus.consts(name)})
    for family in families.FAMILIES:
        out.append({'name': family.__name__, 'source': family(8), 'sizes': {'N': [families.BIG]}, 'consts': {}})
    out.append({'name': 'phase polynomial', 'source': PHASE, 'sizes': {'N': [str(2 ** 20)]}, 'consts': {}})
    return out


def work_on(build, listed):
    native = next((BUILDS / build / 'bindings').glob('_native*.so'), None)
    if native is None:
        pytest.skip(f'the {build} build beside the tree under test has no native extension')
    done = subprocess.run([sys.executable, '-c', CHILD], input=json.dumps(listed), capture_output=True, text=True,
                          env={**FRONT_END_ENV, 'MARBLE_NATIVE': str(native)}, timeout=600)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.splitlines()[-1])


def test_a_build_with_assertions_charges_what_one_without_does():
    listed = programs()
    release = work_on('release', listed)
    dev = work_on('dev', listed)
    differ = [(program['name'], a, b) for program, a, b in zip(listed, release, dev) if a != b]
    assert not differ, differ
