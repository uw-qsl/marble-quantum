"""One program compiled in three separate processes gives the same outcome, report and written files (by value, never
the seconds): a fault of the kind (a coroutine read the parts' subnormalizations from dead stack memory, so the D2Q9
omega = 3/2 programs, whose frontier holds a coupled node, compiled to different angles and files from process to
process) varies only between processes, never within one, so no in-process repeat finds it.

The family: the three eval:R05 omega = 3/2 records that showed the fault (the D2Q9 program, and its lattice at n = 1 and
n = 100), two more programs with a coupled node (tests/test_coupling_assembly_families.py's D1Q5 at omega = 3/2 and
1/2), and two without (its D1Q3 at 3/2 and the periodic P1 assembly at n = 2 and 3). Each compiles through the worker
of tools/compare_builds.py, one process a time, with MARBLE_NATIVE as the other tests take it."""
import json
import os
from pathlib import Path

import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import compare_builds
from test_coupling_assembly_families import D1Q3, D1Q5, P1

ROOT = Path(__file__).resolve().parent.parent
PROCESSES = 3
HANG = 300  # seconds a size may take in the worker: a guard against a hang, never a measure
FIELDS = ('outcome', 'report', 'files')  # seconds are never compared
LATTICE = 'lbm_carleman_second_order_d2q9_lattice'


def eval_job(stem, sizes, omega):
    return {'file': str(ROOT / 'eval' / 'programs' / f'{stem}.mb'), 'sizes': sizes, 'consts': {'omega': omega}}


def source_job(source, sizes, consts):
    return {'source': source, 'sizes': sizes, 'consts': consts}


FAMILY = {
    'eval:R05 d2q9 omega=3/2': eval_job('lbm_carleman_second_order_d2q9', [{}], '3/2'),
    'eval:R05 d2q9_lattice omega=3/2 n=1': eval_job(LATTICE, [{'n': '1'}], '3/2'),
    'eval:R05 d2q9_lattice omega=3/2 n=100': eval_job(LATTICE, [{'n': '100'}], '3/2'),
    'coupled: d1q5 omega=3/2': source_job(D1Q5, [{}], {'omega': '3/2'}),
    'coupled: d1q5 omega=1/2': source_job(D1Q5, [{}], {'omega': '1/2'}),
    'uncoupled: d1q3 omega=3/2': source_job(D1Q3, [{}], {'omega': '3/2'}),
    'uncoupled: p1 n=2,3': source_job(P1.format(a='1', b='-1'), [{'n': '2'}, {'n': '3'}], {}),
}


def compile_in_a_new_process(job):
    """The job's records (outcome, report, files of each size) from one new worker process."""
    native = Path(os.environ['MARBLE_NATIVE']) if os.environ.get('MARBLE_NATIVE') else compare_builds.native_of(ROOT)
    lines, stopped = compare_builds.worker(ROOT, native, [], json.dumps({'lower': True, **job}), HANG)
    assert not stopped and len(lines) == len(job['sizes']), f'the worker stopped: {stopped}'
    return [{f: line.get(f) for f in FIELDS} for line in sorted(lines, key=lambda line: line['index'])]


def differences(x, y, path=''):
    """The paths at which two records differ by value."""
    if type(x) != type(y):
        yield path
    elif isinstance(x, dict):
        for k in sorted(set(x) | set(y)):
            if k not in x or k not in y:
                yield f'{path}/{k}'
            else:
                yield from differences(x[k], y[k], f'{path}/{k}')
    elif isinstance(x, list):
        if len(x) != len(y):
            yield path
        else:
            for i, (p, q) in enumerate(zip(x, y)):
                yield from differences(p, q, f'{path}[{i}]')
    elif x != y:
        yield path


@pytest.mark.parametrize('name', FAMILY)
def test_three_processes_compile_to_the_same_result(name):
    runs = [compile_in_a_new_process(FAMILY[name]) for _ in range(PROCESSES)]
    for i, run in enumerate(runs[1:], 1):
        found = list(differences(runs[0], run))
        assert not found, f'process {i} differs from process 0 at {len(found)} paths, e.g. {found[:3]}'
