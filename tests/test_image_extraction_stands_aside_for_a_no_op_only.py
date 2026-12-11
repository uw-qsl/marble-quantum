"""Image extraction (exploration) stands aside from a matrix of a function exactly where its images fill the other
side, where the extraction would write the matrix as itself times an identity, and fires on every other matrix of a
function (the bare wrap-around pin [j == (i + 1) mod N] on N by N + 1 is one: no construction holds it but the
extraction's cyclic shift and embedding). The generator: wrap-around pins, strides and sums of two coordinates, on an
other side one short of, equal to and one longer than the images' extent, written on either side, at two sizes; and a
pin whose images start above 0 (their extent is the other side's, but the rest is a shift, not the identity). The
firings are the report's trace of the rule (trace.explorationRules['image extraction']); a case that fires where the
images fill the side, or stands aside where they do not, shows a condition that is not the no-op test."""
import json

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

# (entry, the extent of its images)
ROW_FUNCTIONS = [
    ('[j == (i + 1) mod N]', 'N'),
    ('[j == (i + 2) mod N]', 'N'),
]


def firings(entry: str, rows: str, columns: str, size: int) -> int:
    source = f'param N >= 1\n[| {entry} | i : Range ({rows}), j : Range ({columns}) |]\n'
    text, _, diagnostics, failed = compiler.compile(core_mlir.program(marble.check_source(source)), {'N': [str(size)]},
                                                    lower=False)
    assert not failed, diagnostics
    report = json.loads(text)
    assert report['selectionNotFinished'] == [], (entry, rows, columns, size)
    return report['trace']['explorationRules']['image extraction']


@pytest.mark.parametrize('size', [3, 4])
@pytest.mark.parametrize('entry,images', ROW_FUNCTIONS)
def test_a_pin_is_extracted_unless_its_images_fill_the_columns(entry, images, size):
    assert firings(entry, 'N', images, size) == 0
    assert firings(entry, 'N', f'{images} + 1', size) > 0
    assert firings(entry, 'N', f'{images} - 1', size) > 0


@pytest.mark.parametrize('size', [3, 4])
@pytest.mark.parametrize('entry,images', [(e.replace('j == (i', 'i == (j'), n) for e, n in ROW_FUNCTIONS])
def test_the_same_through_the_columns(entry, images, size):
    # [i == f(j)]: the images are of the columns and fill the rows
    def fires(rows):
        source = f'param N >= 1\n[| {entry} | i : Range ({rows}), j : Range N |]\n'
        text, _, diagnostics, failed = compiler.compile(core_mlir.program(marble.check_source(source)),
                                                        {'N': [str(size)]}, lower=False)
        assert not failed, diagnostics
        report = json.loads(text)
        assert report['selectionNotFinished'] == []
        return report['trace']['explorationRules']['image extraction']

    assert fires(images) == 0
    assert fires(f'{images} + 1') > 0


@pytest.mark.parametrize('size', [2, 3])
def test_a_sum_of_two_coordinates_fills_its_range_and_no_more(size):
    entry = '[i == j.1 + j.2]'

    def fires(rows):
        source = f'param N >= 1\n[| {entry} | i : Range ({rows}), j : Range N * Range N |]\n'
        text, _, diagnostics, failed = compiler.compile(core_mlir.program(marble.check_source(source)),
                                                        {'N': [str(size)]}, lower=False)
        assert not failed, diagnostics
        report = json.loads(text)
        assert report['selectionNotFinished'] == []
        return report['trace']['explorationRules']['image extraction']

    assert fires('2 * N - 1') == 0
    assert fires('2 * N') > 0
    assert fires('2 * N - 2') > 0


@pytest.mark.parametrize('size', [3, 4])
def test_images_that_start_above_zero_do_not_fill(size):
    # [j == (i + 1) mod (N + 1)] on N rows: the images are 1 .. N, as many as the N + 1 columns' last N
    assert firings('[j == (i + 1) mod (N + 1)]', 'N', 'N + 1', size) > 0
