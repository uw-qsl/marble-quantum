"""Sizes given through definitions' arguments at the command line (marble_quantum/expand/given.py): a program that gives
its sizes compiles byte for byte as the parametric program with those sizes passed by -p; -p and --target cannot set a
given size; eval, normalize and the trace take it from the program; --fixed-sizes compiles one matrix of fixed size, as
before."""
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

import corpus_compile as CC
import marble_quantum as marble
from native_override import FRONT_END, FRONT_END_ENV
import work_measure

pytest.importorskip('marble_quantum._native')

ROOT = Path(__file__).resolve().parent.parent
ADD = 'def Add(N) = [| i + j | i, j : Range N |]\n'
TWO_TO_100 = str(2 ** 100)


def marble_cli(*args, cwd=ROOT) -> subprocess.CompletedProcess:
    return subprocess.run([*FRONT_END, *map(str, args)], cwd=cwd, capture_output=True, text=True, env=FRONT_END_ENV)


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def compiled(tmp_path: Path, name: str, path: Path, *args) -> dict:
    """Every file `marble compile` writes, by name: the circuits' bytes, and the report without the source locations
    of its obligations (where the program wrote each one)."""
    out = tmp_path / name
    run = marble_cli('compile', path, *args, '-o', out)
    assert run.returncode == 0, run.stderr
    files = {p.name: p.read_bytes() for p in sorted(out.iterdir())}
    files['report.json'] = located(work_measure.without_count(json.loads(files['report.json'])))
    return files


def located(x):
    """x without its `location` fields, and its work: the obligations of a given size are decided at that size alone."""
    if isinstance(x, dict):
        return {k: located(v) for k, v in x.items() if k not in ('location', 'work')}
    return [located(v) for v in x] if isinstance(x, list) else x


# ---------------------------------------------------------------- compile: the same files as -p


@pytest.mark.parametrize('given, explicit, sizes', [
    (ADD + 'Add(8)\n', 'param N\n[| i + j | i, j : Range N |]\n', ['N=8']),
    (ADD + 'Add(4) kron Add(8)\n',
     'param N\nparam N_1\n[| i + j | i, j : Range N |] kron [| i + j | i, j : Range N_1 |]\n', ['N=4', 'N_1=8']),
    ('def S(N) = [| (i + j) / N | i, j : Range N |]\nS(4)\n', 'param N\n[| (i + j) / N | i, j : Range N |]\n',
     ['N=4']),
    ('def H(n) = [| (-1)^(i & j) | i, j : Qubits n |]\nH(3)\n', 'param n\n[| (-1)^(i & j) | i, j : Qubits n |]\n',
     ['n=3']),
])
def test_a_given_size_compiles_as_its_parametric_program(tmp_path, given, explicit, sizes):
    ours = compiled(tmp_path, 'ours', write(tmp_path, 'given.mb', given))
    theirs = compiled(tmp_path, 'theirs', write(tmp_path, 'explicit.mb', explicit),
                      *(a for s in sizes for a in ('-p', s)))
    assert f'{",".join(sorted(sizes))}.qasm' in theirs
    assert ours == theirs


def test_a_given_size_and_a_parameter_by_p(tmp_path):
    given = write(tmp_path, 'given.mb', 'param K\n' + ADD + 'Add(8) kron [| i | i, j : Range K |]\n')
    explicit = write(tmp_path, 'explicit.mb', 'param K\nparam N\n[| i + j | i, j : Range N |] kron '
                                               '[| i | i, j : Range K |]\n')
    ours = compiled(tmp_path, 'ours', given, '-p', 'K=2,3')
    theirs = compiled(tmp_path, 'theirs', explicit, '-p', 'K=2,3', '-p', 'N=8')
    assert {'K=2,N=8.qasm', 'K=3,N=8.qasm'} <= set(ours)
    assert ours == theirs
    assert [{'K': '2', 'N': '8'}, {'K': '3', 'N': '8'}] == ours['report.json']['targets']


def test_two_to_the_100_compiles_as_p_does(tmp_path):
    ours = compiled(tmp_path, 'ours', write(tmp_path, 'given.mb', ADD + 'Add(2^100)\n'))
    theirs = compiled(tmp_path, 'theirs', ROOT / 'tests/programs/corpus/L04.mb', '-p', f'N={TWO_TO_100}')
    assert f'N={TWO_TO_100}.qasm' in ours and ours == theirs


def test_with_fixed_sizes_it_compiles_as_the_fixed_program(tmp_path):
    ours = compiled(tmp_path, 'ours', write(tmp_path, 'given.mb', ADD + 'Add(8)\n'), '--fixed-sizes')
    theirs = compiled(tmp_path, 'theirs', write(tmp_path, 'fixed.mb', '[| i + j | i, j : Range 8 |]\n'))
    assert 'program.qasm' in ours and ours == theirs


# ---------------------------------------------------------------- what -p, --target and the errors say


def test_p_cannot_set_a_given_size(tmp_path):
    path = write(tmp_path, 'given.mb', ADD + 'Add(8)\n')
    for command in (('compile', path, '-p', 'N=16', '-o', tmp_path / 'out'), ('eval', path, '-p', 'N=4'),
                    ('reduce', path, '--target', 'N=4')):
        run = marble_cli(*command)
        assert run.returncode == 1 and run.stdout == ''
        flag = '--target' if command[0] == 'reduce' else '-p'
        assert run.stderr.startswith(f'error[usage]: {flag} cannot set `N`: the program gives its size, N = 8, by '
                                     f'`Add(8)` at {path}:2:1'), run.stderr
    assert not (tmp_path / 'out').exists()
    run = marble_cli('eval', path, '--fixed-sizes', '-p', 'N=4')  # no parameter at all
    assert run.returncode == 1 and 'is not a valid value' not in run.stderr


def test_a_given_size_outside_the_domain_is_an_error_at_its_use(tmp_path):
    path = write(tmp_path, 'zero.mb', ADD + 'Add(0)\n')
    run = marble_cli('compile', path, '-o', tmp_path / 'out')
    assert run.returncode == 1
    assert run.stderr.startswith("error[domain]: `Add(0)` gives N = 0, outside the program's domain: `Range N` needs "
                                 f"N >= 1\n  --> {path}:2:1\n"), run.stderr


def test_a_mismatch_with_a_fixed_size_names_the_use(tmp_path):
    path = write(tmp_path, 'mixed.mb', ADD + 'Add(8) + [| i | i, j : Range 8 |]\n')
    run = marble_cli('check', path)
    assert run.returncode == 1 and 'matrix sum needs operands of the same type' in run.stderr
    assert f"= note: `N` is a parameter: `Add(8)` at {path}:2:1 gives its size, 8, through a definition's argument" \
        in run.stderr and '= help: a size given through a definition' in run.stderr
    assert marble_cli('check', path, '--fixed-sizes').returncode == 0


# ---------------------------------------------------------------- check, parse, eval, normalize, ranges, the trace


def test_check_and_parse_show_the_given_size():
    path = 'tests/given_sizes_cases/simpleadd8.mb'
    run = marble_cli('check', path)
    assert run.stdout == ('type: Range N <- Range N\ndomain: N >= 1\n'
                          f'given: N = 8 by `Add(8)` at {path}:11:1\n'), run.stderr
    assert marble_cli('check', path, '--fixed-sizes').stdout == 'type: Range 8 <- Range 8\ndomain: no constraint\n'
    assert marble_cli('parse', path).stdout == 'param N\n[| i + j | i : Range N, j : Range N |]\n'
    assert marble_cli('parse', path, '--fixed-sizes').stdout == '[| i + j | i : Range 8, j : Range 8 |]\n'


def test_eval_takes_the_given_size(tmp_path):
    path = 'tests/given_sizes_cases/simpleadd8.mb'
    ours, fixed = marble_cli('eval', path), marble_cli('eval', path, '--fixed-sizes')
    assert ours.returncode == fixed.returncode == 0
    assert ours.stdout.splitlines()[0] == 'Range N <- Range N, at N = 8: 8 x 8'
    assert fixed.stdout.splitlines()[0] == 'Range 8 <- Range 8: 8 x 8'
    assert ours.stdout.splitlines()[1:] == fixed.stdout.splitlines()[1:]
    assert ours.stdout.splitlines()[1] == 'Exact values.'
    run = marble_cli('eval', path, '--npy', tmp_path / 'm.npy')
    assert run.returncode == 0 and np.array_equal(np.load(tmp_path / 'm.npy', allow_pickle=False), np.add.outer(range(8), range(8)).astype(str))


def test_normalize_cuts_at_the_given_size():
    ours = marble_cli('reduce', 'tests/given_sizes_cases/simpleadd8.mb')
    theirs = marble_cli('reduce', 'tests/programs/corpus/L04.mb', '--target', 'N=8')
    assert ours.returncode == 0 and ours.stdout == theirs.stdout and 'marble.program "N >= 8"' in ours.stdout


def test_ranges_are_symbolic_unless_the_sizes_are_fixed():
    ours = marble_cli('ranges', 'tests/given_sizes_cases/simpleadd8.mb', '-e', 'i + j')
    fixed = marble_cli('ranges', 'tests/given_sizes_cases/simpleadd8.mb', '-e', 'i + j', '--fixed-sizes')
    assert 'range: [0, 2 * N - 2]' in ours.stdout and 'range: [0, 14]' in fixed.stdout


def test_the_trace_says_where_the_size_comes_from(tmp_path):
    run = marble_cli('compile', 'tests/given_sizes_cases/simpleadd8.mb', '--trace', '-o', tmp_path)
    assert run.returncode == 0, run.stderr
    assert run.stdout.startswith('The compilation of simpleadd8.mb at N = 8, stage by stage')
    assert ('Stages 10 and 11 build a circuit at each target size, given by the program (N = 8 by `Add(8)` at '
            'tests/given_sizes_cases/simpleadd8.mb:11:1) or by -p: N = 8.') in run.stdout
    assert 'given: N = 8 by `Add(8)`' in run.stdout  # stage 3, as check prints it
    run = marble_cli('compile', 'tests/programs/corpus/L04.mb', '-p', 'N=8', '--trace', '-o', tmp_path / 'p')
    assert 'at each target size, given by -p: N = 8.' in run.stdout


# ---------------------------------------------------------------- the corpus harness


def test_corpus_points_pin_a_given_size():
    prog = marble.check_source(ADD + 'Add(8)\n')
    assert CC.points(prog) == [{'N': 8}]
    prog = marble.check_source('param K\n' + ADD + 'Add(8) kron [| i | i, j : Range K |]\n')
    assert CC.points(prog) == [{'K': 1, 'N': 8}, {'K': 2, 'N': 8}, {'K': 3, 'N': 8}]
    assert CC.points(marble.check_source('[| 1 | i, j : Range 2 |]\n')) == [{}]
