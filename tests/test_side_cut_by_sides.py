from pathlib import Path

import pytest

import marble_quantum as marble
from boundary import same_denotation
from marble_quantum.syntax import core_mlir_read
from simulated import applied, report


@pytest.mark.parametrize('factor, expected', [
    ('phase(i + j, N)', 1),
    ('phase((i + 1) * j, N)', 1),
    ('phase(i * j, N)', 0),
    ('phase(i * i * j + i, N)', 0),
    ('phase(i + 1, N)', 1),
    ('(-1)^(i + j)', 1),
    ('(-1)^(i + j + 1)', 1),
    ('2 * (-1)^(i + j)', 1),
    ('(i + j) * (-1)^(i + j)', 0),
    ('(i + j) * (-1)^(i * j + j)', 1),
    ('(-1)^(i + N)', 1),
    ('(-1)^((i >> 0) + 1)', 0),
    ('(-1)^((j >> 1) - 3)', 0),
    ('exp(im * (i + j))', 0),
])
def test_the_side_cut_groups_exponents_by_the_sides_they_read(factor, expected):
    source = f'param N >= 2\n[| {factor} | i, j : Range N |]\n'
    after, applications = applied(source, 'side cut')
    assert applications == expected
    assert same_denotation(marble.check_source(source), core_mlir_read.read(after, '<side cut>'), source)


@pytest.mark.parametrize('exponent, cut', [('i + j', 0), ('i * j + i', 1)])
@pytest.mark.parametrize('tail, pending', [
    ('', 0),
    (' * (sum k : Range N. [k == i] * k)', 1),
    (' * (sum k : Range (2 * N). [k == i + j] * k)', 1),
])
def test_side_cut_reads_distributions_pattern_before_its_reduction_waits(exponent, cut, tail, pending):
    source = f'param N >= 4\n[| (-1)^({exponent}) * (i + j + 1){tail} | i, j : Range N |]\n'
    assert applied(source, 'distribution')[1] == 1
    assert applied(source, 'pinned-sum collapse')[1] == pending
    after, applications = applied(source, 'side cut')
    assert applications == cut
    assert same_denotation(marble.check_source(source), core_mlir_read.read(after, '<side cut>'), source)


def test_v14_cut_splits_the_two_signs_and_keeps_the_exponential():
    source = Path('tests/programs/normalize/V14.mb').read_text()
    after, applications = applied(source, 'side cut')
    assert applications == 1
    assert '$i + $j' not in after
    assert 'exp(' in after
    assert not report(source, {'N': 1})['selectionNotFinished']
    assert same_denotation(marble.check_source(source), core_mlir_read.read(after, '<side cut>'), 'V14')
