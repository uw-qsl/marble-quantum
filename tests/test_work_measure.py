"""The work a cost test reads (tests/work_measure.py): the compiler's count of the whole compile in the measure build
(CMake preset `measure`, marble/math/Measure.h), the meter's steps in every other build. In the measure build the
report's `measure` lists the compile's stages in the order they ran, each with its compiler's count and its steps; the
stages after the obligations' check charge exactly the report's `work.steps`. Every other build's report has no
`measure`, so its reports are what they were."""
import json

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler, measure
from marble_quantum.syntax import core_mlir
from work_measure import COMPILER_COUNTS, work

PROGRAMS = {
    'diagonal': ('param N >= 2\n[| [i == j] * (i + 1) | i, j : Range N |]\n', {'N': ['8']}),
    'shift at 2^100': ('param n >= 1\n[| [i == j + 1] | i, j : Qubits n |]\n', {'n': ['100']}),
}
# The pipeline's stages after the reading and the obligations' check, in order (Compile/Pipeline.cpp); lowering only
# where it is asked for.
STAGES = ('reading and verifying the program', 'checking obligations', 'normalization', 'exploration', 'selection')


def compiled(name: str, lower: bool) -> dict:
    source, targets = PROGRAMS[name]
    text, _files, diagnostics, failed = compiler.compile(core_mlir.program(marble.check_source(source)), targets, {},
                                                         False, False, lower)
    assert not failed, diagnostics
    return json.loads(text)


def test_the_build_says_whether_it_counts():
    assert measure.counts() is COMPILER_COUNTS
    if not COMPILER_COUNTS:
        assert measure.count() == 0
        assert measure.write_profile('never-written.profraw') is False


@pytest.mark.parametrize('lower', [False, True])
@pytest.mark.parametrize('name', PROGRAMS)
def test_a_cost_test_reads_the_compilers_count_in_the_measure_build_and_steps_elsewhere(name, lower):
    report = compiled(name, lower)
    if not COMPILER_COUNTS:
        assert 'measure' not in report
        assert work(report) == report['work']['steps']
        return
    stages = report['measure']['stages']
    names = [stage['stage'] for stage in stages]
    assert names == [*STAGES, *(['lowering'] if lower else []), 'reporting the frontier'], names
    assert all(stage['count'] > 0 for stage in stages), stages
    assert report['measure']['count'] == sum(stage['count'] for stage in stages)
    assert report['measure']['steps'] == sum(stage['steps'] for stage in stages)
    assert sum(stage['steps'] for stage in stages[2:]) == report['work']['steps'], (stages, report['work'])
    assert work(report) == report['measure']['count']


def test_the_compilers_count_grows_with_a_compile_in_the_measure_build():
    before = measure.count()
    report = compiled('diagonal', False)
    grew = measure.count() - before
    if COMPILER_COUNTS:
        assert grew >= report['measure']['count'] > 0  # the report's count is the compile's own, inside the call
    else:
        assert grew == 0
