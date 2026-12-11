import pytest

import marble_quantum as marble
from boundary import same_denotation
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir, core_mlir_read
from simulated import applied


@pytest.mark.parametrize('entry, scales', [
    ('i + 3', 1),
    ('i + 1', 0),
    ('3 * i + 5', 2),
    ('j + 7', 1),
    ('(i + 3) * [i < N - 1]', 1),
])
def test_scale_split_extracts_constants_from_each_piece(entry, scales):
    source = f'param N >= 2\n[| {entry} | i, j : Range N |]\n'
    right, applications = applied(source, 'scale split')
    assert applications == 1
    assert right.count('marble.scale') == scales
    assert same_denotation(marble.check_source(source), core_mlir_read.read(right, '<scale split>'), source)


@pytest.mark.parametrize('entry, scales', [
    ('3 * (i + j + 1) * (i + 2)', 2),
    ('(i + j + 1) * ([j > 1] + 2)', 1),
    ('3 * (i + j) * (i + 1) * [i == j]', 2),
    ('(i + j) * ([j < 2] + 2 * [j >= 2]) * 3', 2),
    ('exp(i + j) * (i + 1) * 3', 2),
    ('3 * (i + 1) * (sum k : Range N. [k == i + j] * k)', 2),
])
def test_scale_split_extracts_constants_before_reducing_the_pieces(entry, scales):
    source = f'param N >= 4\n[| {entry} | i, j : Range N |]\n'
    right, applications = applied(source, 'scale split')
    assert applications == 1
    assert right.count('marble.scale') == scales
    assert same_denotation(marble.check_source(source), core_mlir_read.read(right, '<scale split>'), source)


def test_the_constant_piece_reduces_to_the_same_scale():
    prefix = 'param N >= 2\n'
    source = prefix + '[| i + 3 | i, j : Range N |]\n'
    forced, applications = applied(source, 'scale split')
    assert applications == 1
    legacy = prefix + '[| i | i, j : Range N |] + [| 3 | i, j : Range N |]\n'
    legacy_core = core_mlir.program(marble.check_source(legacy))
    assert compiler.normalize(forced, {}) == compiler.normalize(legacy_core, {})


def test_scale_split_declines_a_mixed_sum():
    source = 'param N >= 2\n[| 3 * i + j | i, j : Range N |]\n'
    assert applied(source, 'scale split')[1] == 0
