"""The N = 2^100 sweep against its expected file: every program of the language corpus and of
the eval corpus at its 2^100 size, and the eval programs at their report-only sizes, run as tools/sweep_2e100.py runs
them (tools/sweep_one.py, a process each under a time limit), the criteria compared with
tests/programs/sweep/expected-2e100.json. A new break, or a break that changed, fails until it is recorded with its reason
there (`tools/sweep_2e100.py --update` rewrites the file and marks it UNRECORDED); a criterion recorded `ok` that is no
longer ok fails the same way."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

import report_work_cuts
import sweep_2e100 as D
import sweep_table as T

ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.corpus  # left out of the faults' runs (pyproject.toml)

EXPECTED = T.load_expected()
JOBS = D.jobs()


def key(job):
    return f'{D.S.label(*job[:-1])} [{job[-1]}]'


def test_the_expected_file_names_every_program_of_the_sweep():
    assert sorted(EXPECTED) == sorted(key(job) for job in JOBS)


def test_every_break_is_recorded_with_its_reason():
    for name, record in EXPECTED.items():
        for criterion, value in record['criteria'].items():
            if T.needs_reason(value):
                reason = record['reasons'].get(criterion, T.UNRECORDED)
                assert reason != T.UNRECORDED and len(reason) > 20, f'{name}, {criterion}: {value[:100]}'
        assert set(record['reasons']) == {c for c, v in record['criteria'].items() if T.needs_reason(v)}, name


def test_the_sweep_runs_every_program_of_the_corpus_and_the_eval_corpus():
    sys.path.insert(0, str(ROOT / 'tests'))
    import corpus_compile as C
    assert [j[1] for j in JOBS if j[0] == 'corpus'] == C.names()
    runs = json.loads((ROOT / 'eval' / 'expected.json').read_text())['runs']
    for mode, field in (('sweep', 'sweep_2e100'), ('report', 'report_only_2e100')):
        listed = sum(1 for r in runs for p in r['programs'] if p.get(field))
        assert sum(1 for j in JOBS if j[0] == 'eval' and j[-1] == mode) == listed


@pytest.mark.sweep  # about 100 CPU-minutes in all: tools/sweep_2e100.py runs it, at the close, not tools/check.sh
@pytest.mark.parametrize('job', JOBS, ids=key)
def test_a_program_does_what_is_recorded(job):
    cmd = ['perl', '-e', f'alarm {D.SECONDS}; exec @ARGV', sys.executable, str(ROOT / 'tools' / 'sweep_one.py'), *job]
    done = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT / 'frontend')
    assert done.returncode == 0 and done.stdout.strip(), f'{key(job)}: {done.stderr[-300:]}'
    got = json.loads(done.stdout.strip().splitlines()[-1])
    known = report_work_cuts.expected_counts("sweep", programs={(got["program"], got["mode"])})
    assert not report_work_cuts.differences(known, report_work_cuts.sweep_counts([got]))
    assert got['criteria'] == EXPECTED[key(job)]['criteria']
