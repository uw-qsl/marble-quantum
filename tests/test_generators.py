"""The generator suite (tools/generators/, tools/run_generators.py): each generator's programs depend on its
seed alone, the enumerations and the job table are the counts an earlier run recorded, the harness counts work and classifies a
program as its outcomes say (ok, front, long, a refusal by rule, a wrong normal form, a killed run), and a job given no
time covers nothing and says it stopped. The runs of marble-opt are build/dev's; the suite itself is run by
tools/run_generators.py, not here."""
import argparse
import importlib
import io
import json
import re
import stat
from contextlib import redirect_stdout
from pathlib import Path

import pytest

import marble_quantum as marble
from marble_quantum.syntax import core_mlir

from generators import harness
from generators.suite import jobs

from native_override import MARBLE_OPT

needs_opt = pytest.mark.skipif(not MARBLE_OPT.exists(), reason=f'no marble-opt at {MARBLE_OPT}')
GENERATORS = ['enumerated', 'mixed_shapes', 'wide_bodies', 'families', 'copies', 'powers', 'value_sorts', 'anchored',
              'compositions']
IDENTITY = 'param N\n[| [i == j] | i, j : Range N |]\n'
WEIGHTED = 'param N\n[| (i + 1) * [i == j] | i, j : Range N |]\n'


def parsed(module, argv):
    parser = argparse.ArgumentParser()
    harness.common_arguments(parser)
    module.add_arguments(parser)
    return parser.parse_args(argv)


def listed(module, *argv):
    return list(module.programs(parsed(module, list(argv))))


@pytest.mark.parametrize('name, argv', [
    ('mixed_shapes', ['--count', '50']), ('wide_bodies', ['--count', '50']), ('families', ['--count', '50']),
    ('copies', ['--count', '50']), ('powers', ['--count', '50']), ('value_sorts', ['--count', '50']),
    ('anchored', ['--count', '50']), ('compositions', ['--count', '50']),
])
def test_a_generators_programs_depend_on_its_seed_alone(name, argv):
    module = importlib.import_module(f'generators.{name}')
    first, again = listed(module, '--seed', '5', *argv), listed(module, '--seed', '5', *argv)
    other = listed(module, '--seed', '6', *argv)
    assert first == again and len(first) == 50
    assert first != other
    assert listed(module, '--seed', '5', '--count', '20') == first[:20]  # a shorter run is a prefix of a longer one


@pytest.mark.parametrize('kind, count, programs', [('flat', 600, 3972), ('fam', 800, 1788), ('tuple', 600, 1767),
                                                   ('nest', 300, 957), ('asym', 300, 957)])
def test_the_enumerations_are_round_2_5s(kind, count, programs):
    """a op b over every pair of pieces (pieces squared, three operators) and the samples: 32 pieces, 3072 pairs and
    900 samples for flat; the same arithmetic for the others."""
    module = importlib.import_module('generators.enumerated')
    assert len(listed(module, '--kind', kind, '--count', str(count))) == programs


def test_the_job_table_is_round_2_5s():
    table = jobs()
    # 87 base jobs, the anchored families' three and the compositions' three
    assert len(table) == len({job.name for job in table}) == 93
    assert sum(job.module == 'powers' for job in table) == 3 and sum(job.module == 'value_sorts' for job in table) == 3
    assert sum('seed=' in job.name for job in table) == 8 * 9  # eight random orders of nine jobs each
    for job in table:  # every job's arguments are its generator's
        module = importlib.import_module(f'generators.{job.module}')
        assert parsed(module, list(job.args)).builds
    assert {job.module for job in table} == set(GENERATORS)


def test_a_build_names_its_marble_opt_and_its_random_order():
    """Every normalization a generator runs, and its normal form's again, enforces the termination order (a miss an
    error in the builds with assertions): the generators' programs are ours to test."""
    dev = harness.ROOT / 'build' / 'dev' / 'compiler' / 'marble-opt'  # the dev tree's, whichever tree is under test
    assert harness.Build.parse('dev').path == dev or not dev.exists()
    with pytest.raises(SystemExit, match='does not exist'):
        harness.Build.parse('nothing-built-here')
    with pytest.raises(SystemExit, match='only seed=K'):
        harness.Build.parse(f'{MARBLE_OPT}:fork=1')
    if MARBLE_OPT.exists():
        build = harness.Build.parse(f'{MARBLE_OPT}:seed=3')
        assert build.normalize()[-2] == '--marble-normalize=random-seed=3 enforce-termination-order=true'
        assert build.again()[-2] == '--marble-normalize=random-seed=3 enforce-termination-order=true'
        plain = harness.Build.parse(str(MARBLE_OPT))
        assert plain.normalize()[-2] == plain.again()[-2] == '--marble-normalize=enforce-termination-order=true'


def run_generator(argv, programs, **options):
    out = io.StringIO()
    with redirect_stdout(out):
        code = harness.main('test', 'a test generator', argv, lambda parser: None, lambda args: programs, **options)
    return code, json.loads(out.getvalue().rsplit('RESULT ', 1)[1])


@needs_opt
def test_the_harness_counts_programs_and_runs():
    """Three programs through the dev build, sound: each is one run to normalize and one of verify-normal, and the
    denotation is compared; a program the front end refuses is `front` and a long one is `long`, neither run."""
    long = 'param N\n[| ' + ' + '.join(f'(i + {k})' for k in range(200)) + ' | i, j : Range N |]\n'
    programs = [IDENTITY, WEIGHTED, 'param N\n[| i | i, j : Range N |]\n', 'this is no program', long]
    code, result = run_generator(['--builds', 'dev', '--sound'], programs, text_limit=1000)
    assert code == 0 and result['findings'] == {} and not result['stopped']
    assert result['programs'] == 5 and result['planned'] == 5
    assert result['outcomes'] == {'dev ok': 3, 'front': 1, 'long': 1}
    assert result['runs'] == 6  # 3 programs through one build: normalize and verify-normal each
    code, result = run_generator(['--builds', 'dev,dev'], [IDENTITY, WEIGHTED])
    assert result['outcomes'] == {'dev ok': 4} and result['runs'] == 4  # not sound: the normalization alone


@needs_opt
def test_a_job_with_no_time_covers_nothing_and_says_so():
    code, result = run_generator(['--builds', 'dev', '--seconds', '1e-9'], [IDENTITY] * 3)
    assert code == 0 and result['stopped'] and result['programs'] == 0 and result['runs'] == 0


@needs_opt
def test_idempotence_and_verification_are_checked_when_asked(tmp_path):
    code, result = run_generator(['--builds', 'dev', '--sound'], [IDENTITY, WEIGHTED], idempotent=True)
    assert result['runs'] == 6 and result['outcomes'] == {'dev ok': 2}  # normalize, verify-normal, normalize again
    code, result = run_generator(['--builds', 'dev', '--sound'], [IDENTITY, WEIGHTED], verify=False)
    assert result['runs'] == 2


def executable(path: Path, body: str) -> str:
    path.write_text('#!/bin/sh\ncat > /dev/null\n' + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


@needs_opt
def test_the_harness_classifies_what_goes_wrong(tmp_path):
    """A marble-opt that refuses by a rule that did not decrease, one that answers another program's normal form
    (DIFF), and one that never ends (TIMEOUT): each is a finding, with the program's count, and the exit code 1."""
    other = core_mlir.program(marble.check_source('param N\n[| 2 * [i == j] | i, j : Range N |]\n'))
    (tmp_path / 'other.mlir').write_text(harness.run([str(MARBLE_OPT), '--marble-unfold', '--marble-normalize', '-'],
                                                     other).out)
    refuses = executable(tmp_path / 'refuses', "echo 'error: the rule `x` did not decrease' >&2\nexit 1\n")
    answers = executable(tmp_path / 'answers', f"cat {tmp_path / 'other.mlir'}\n")
    hangs = executable(tmp_path / 'hangs', 'exec sleep 30\n')
    code, result = run_generator(['--builds', f'{refuses},{answers}', '--sound'], [IDENTITY])
    assert code == 1 and result['findings'] == {f'{refuses} x': 1, f'{answers} DIFF': 1}
    code, result = run_generator(['--builds', hangs], [IDENTITY], seconds=0.1)
    assert code == 1 and result['findings'] == {f'{hangs} TIMEOUT': 1}


def test_the_anchored_generator_judges_by_simulation():
    """the two wrong circuits of an earlier review are `ok` now (on the old build each was a MISMATCH), and a program the
    front end rejects is `front`"""
    from generators import anchored
    head = 'param n >= 3\nuse pauli(Qubits n)\n'
    assert anchored.judge(head + '(sum k : Range n. Z(k) + (1/2) * [| [i == j] | i, j : Qubits n |])\n')[0] == 'ok'
    assert anchored.judge(head + '(sum k : Range 2. Z(k) @ X(k + (n - 3)) @ X(k))\n')[0] == 'ok'
    assert anchored.judge(head + '(sum k : Range n. Q(k))\n')[0] == 'front'


def test_the_compositions_generator_judges_by_simulation():
    """a product the build before the fix miscounted (its circuit a qubit past its lemma: an ERROR) is `ok` now, and a
    program the front end rejects is `front`"""
    from generators import compositions
    assert compositions.judge('((-1) * (((-1) * [| ((i * j + 1) mod 5) - 2 | i : Range 3, j : Range 8 |]) @ ([| (i + j + '
                              '1) mod 4 | i : Range 8, j : Range 2 |] @ [| [i <= j] | i : Range 2, j : Range 8 |])))\n')[0] == 'ok'
    assert compositions.judge('[| 1 | i : Range 2, j : Range 3 |] @ [| 1 | i : Range 2, j : Range 3 |]\n')[0] == 'front'


def test_the_compositions_generator_writes_sides_with_no_axes_and_scales_by_a_familys_index():
    """the shapes of a refusal it never wrote before (tests/test_sides_with_no_axes.py): among one seed's programs,
    Unit rows and columns, Unit beside an axis, and scales that read a family's index under a sum and under a direct
    sum; and a program of that seed the build before the fix refused ("tuple: takes 2 or more argument(s), not 0", a
    scale by k2 on a Unit output) is `ok` now"""
    from generators import compositions
    written = '\n'.join(listed(compositions, '--seed', '1', '--count', '300'))
    for shape in (r'i : Unit,', r'j : Unit \|\]', r': Unit \* Range 2', r'\(sum k\d : Range 2\. \S+ \*',
                  r'^dsum k\d : Range 2\. \S+ \*'):
        assert re.search(shape, written, re.MULTILINE), shape
    assert compositions.judge('((sum k2 : Range 2. k2 * [| 1 | i : Range 3, j : Unit |]) @ (sum k2 : Range 2. (k2 + 1) '
                              '* ((-1) * [| [0 == j] * (0 + 1) | i : Unit, j : Range 2 |])))\n')[0] == 'ok'
