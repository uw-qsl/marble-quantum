"""The corpus through the compiler: totality, the verdict and determinism.

Totality: every accepted corpus program compiles at its three smallest target sizes (with --lenient where it has an
expected obligation error) and its circuit simulates to the front end's denotation, on every stored entry and 0 on
padding. A size that cannot be simulated is recorded with its reason in tests/programs/corpus/compile-expected.json.
The verdict: that file also records, per size, whether the headline is efficient and the pieces a fallback builds
(warning[fallback]); any difference fails, and `tools/corpus_verdicts.py --update` regenerates the file.
Determinism: two compiles in a process and in two processes give the same report and OpenQASM bytes."""
import filecmp
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

import corpus_compile as C
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir
from native_override import FRONT_END, FRONT_END_ENV

pytestmark = pytest.mark.corpus  # left out of the faults' runs (pyproject.toml)

ROOT = Path(__file__).resolve().parent.parent
EXPECTED = C.load_expected()
# A status that is a bug in the compiler (or in the test), never a state to expect.
BUGS = ('mismatch', 'simulator:')


def test_the_expected_file_names_the_corpus():
    assert sorted(EXPECTED) == C.names()


# Each program observed in its own test, so that check.sh's shards (balanced by each test's time) share the corpus; a
# module fixture computing every program in a pool would run the whole corpus in each shard that held one of these
# tests, six times over on ten cores.
@pytest.mark.parametrize('name', C.names())
def test_a_program_does_what_is_recorded(name):
    got, details = C.observed_program(name)
    assert got == EXPECTED[name], '\n'.join(details)


@pytest.mark.parametrize('name', C.names())
def test_a_recorded_status_is_no_bug(name):
    for size in EXPECTED[name]['sizes']:
        assert not size['status'].startswith(BUGS), f'{name} at {size["targets"]}: {size["status"]}'


def test_every_program_is_checked_at_its_three_smallest_sizes_or_its_one():
    for name in C.names():
        sizes = EXPECTED[name]['sizes']
        assert len(sizes) == (C.SIZES if C.checked(name).parameters else 1), name
        assert [s['targets'] for s in sizes] == [{p: str(v) for p, v in sorted(t.items())}
                                                 for t in C.target_points(name)]


@pytest.mark.parametrize('name, domain_minima', [('L28', {'a': 1, 'b': 1}), ('L27', {'n': 3}), ('L38', {'L': 2, 'd': 2}),
                                                  ('L01', {'n': 0})])
def test_the_sizes_start_at_the_domain_minimum_and_rise_together(name, domain_minima):
    points = C.target_points(name)
    assert points == [{p: m + k for p, m in domain_minima.items()} for k in range(C.SIZES)]


# The register convention, written once (CompileFixture.h): the first component in the highest bits, w(m) bits each.
@pytest.mark.parametrize('value, extent, expected', [
    ((), (), 0),
    ((0,), (1,), 0),
    ((2,), (3,), 2),
    ((2, 1), (3, 2), 0b101),            # w(3) = 2, w(2) = 1
    ((1, 2), (5, 3), 0b001_10),         # w(5) = 3, w(3) = 2
    ((0, 2), (1, 3), 0b10),             # a Range 1 has no bit
    ((4, 0, 3), (5, 1, 4), 0b100_11),   # w(5) = 3, w(1) = 0, w(4) = 2
    (((1, 2), 0), (2, 3, 2), 0b1_10_0),  # a nested value is flat
])
def test_the_register_code_of_a_value(value, extent, expected):
    assert C.code(value, extent) == expected


@pytest.mark.parametrize('extent, widths', [((1,), (0,)), ((2,), (1,)), ((3,), (2,)), ((4,), (2,)), ((5,), (3,)),
                                            ((64,), (6,)), ((65,), (7,))])
def test_a_size_takes_ceil_log2_bits(extent, widths):
    assert tuple(C.width(m) for m in extent) == widths


def test_a_two_axis_matrix_is_read_with_the_first_axis_highest():
    """L28's rows are Range a * Range b: at a = 2, b = 3 the denotation's row (x, y) is code x * 4 + y."""
    prog = C.checked('L28')
    point = {'a': 2, 'b': 3}
    den = C.marble.evaluate_with_doubles(prog, point, {})
    assert den.rows == [(x, y) for x in range(2) for y in range(3)]
    assert list(C.codes(den.rows, C.extents(prog.result_type.out, point))) == [0, 1, 2, 4, 5, 6]
    assert list(C.codes(den.columns, C.extents(prog.result_type.inp, point))) == [0, 1, 2, 3, 4, 5]  # (y, x) over Range 3 * Range 2


def simulate(name, point):
    prog = C.checked(name)
    text, blocks, _, _ = compiler.simulate(core_mlir.program(prog), {p: [str(v)] for p, v in point.items()}, {})
    rows, cols, entries, error, _ = blocks[0]
    assert not error, error
    alpha = float(json.loads(text)['frontier'][0]['alpha']['decimal'][0])
    return prog, np.array(entries, dtype=complex).reshape(rows, cols), alpha


def test_the_comparison_accepts_the_circuit_and_finds_a_wrong_entry_a_swapped_row_and_a_padding_entry():
    point = {'a': 2, 'b': 3}
    prog, block, alpha = simulate('L28', point)
    assert C.compare(prog, point, {}, block, alpha) is None
    wrong = block.copy()
    wrong[0, 0] += 1e-6
    assert 'entry' in C.compare(prog, point, {}, wrong, alpha)
    swapped = block.copy()
    swapped[[1, 2]] = swapped[[2, 1]]  # rows 1 and 2 of the register: the denotation's (0, 1) and (0, 2)
    assert 'entry' in C.compare(prog, point, {}, swapped, alpha)
    padded = block.copy()
    padded[3, 0] = 1e-6  # code 3 is padding for the output Range 2 * Range 3 (w = 1 + 2)
    assert 'padding' in C.compare(prog, point, {}, padded, alpha)


# Determinism: the same bytes, in one process and in two.
DETERMINISTIC = [('L12', {'n': ['3', '4']}, {}), ('L16', {'N': ['2', '3']}, {}), ('W04', {'n': ['2']}, {}),
                 ('L13', {'N': ['3']}, {'v': '1/2', 'w': '1/3'})]


def compile_all(name, targets, consts):
    prog = C.checked(name)
    return compiler.compile(core_mlir.program(prog), targets, consts, False, name == 'W04')


@pytest.mark.parametrize('name, targets, consts', DETERMINISTIC)
def test_two_compiles_in_a_process_give_the_same_bytes(name, targets, consts):
    assert compile_all(name, targets, consts) == compile_all(name, targets, consts)


@pytest.mark.parametrize('name, targets, consts', DETERMINISTIC)
def test_two_processes_give_the_same_bytes(tmp_path, name, targets, consts):
    outs = []
    for k in range(2):
        out = tmp_path / str(k)
        args = [*FRONT_END, 'compile', str(C.CORPUS / f'{name}.mb'), '-o', str(out)]
        for p, sizes in targets.items():
            args += ['-p', f'{p}={",".join(sizes)}']
        for c, v in consts.items():
            args += ['-c', f'{c}={v}']
        if name == 'W04':
            args.append('--lenient')
        run = subprocess.run(args, capture_output=True, text=True, cwd=ROOT, env=FRONT_END_ENV)
        assert run.returncode == 0, run.stderr
        outs.append(out)
    assert sorted(p.name for p in outs[0].iterdir()) == sorted(p.name for p in outs[1].iterdir())
    assert len(list(outs[0].iterdir())) > 1
    for p in outs[0].iterdir():
        assert filecmp.cmp(p, outs[1] / p.name, shallow=False), p.name
