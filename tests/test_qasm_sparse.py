"""The independent OpenQASM 3 reader's sparse mode (tests/qasm_sparse.py) reads a file as its dense one does: every
corpus program's counted file at each of its target sizes within the dense reader's width, block for block with both
measurement outcomes of the AND uncomputes. The sparse mode reads the eval's written files past that width
(eval/sources, the files against the papers)."""
import json

import numpy as np
import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import corpus_compile as C
from marble_quantum._native import compiler
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import core_mlir
import qasm_sparse
from qasm_sim import Program, block

DENSE_QUBITS = 16  # the dense reader's state, 2^q amplitudes per column: kept small, the test runs every column twice
# The corpus programs none of whose counted files is within that width (at every target size each is wider, or none is
# written): the eval's files past it are read sparsely only, and so are these. test_a_program_past_the_dense_width
# holds each to it.
PAST_THE_DENSE_WIDTH = ('L15', 'L17', 'L38')


def counted_file(name, point):
    prog = C.checked(name)
    report, files, diagnostics, failed = compiler.compile(
        core_mlir.program(prog), {p: [str(v)] for p, v in point.items()}, C.consts(name), False, C.exploratory(name),
        True)
    assert not failed, diagnostics
    counted = [text for file, text in files if file.endswith('.qasm') and not file.endswith('.unitary.qasm')]
    return json.loads(report), counted[0] if counted else None


def within_the_dense_width(name: str):
    """(target size, counted file) of each of the program's target sizes whose file is within DENSE_QUBITS."""
    for point in C.target_points(name):
        try:
            _, text = counted_file(name, point)
        except (compiler.CompilerError, MarbleError):
            continue  # a size refused: nothing written
        if text is not None and len(Program(text).qubits) <= DENSE_QUBITS:
            yield point, text


@pytest.mark.parametrize('name', [name for name in C.names() if name not in PAST_THE_DENSE_WIDTH])
def test_the_sparse_reader_reads_as_the_dense_one(name):
    read = 0
    for point, text in within_the_dense_width(name):
        for outcome in (0, 1):
            dense, sparse = block(text, outcome), qasm_sparse.block(text, outcome)
            assert dense.shape == sparse.shape
            gap = np.abs(dense - sparse).max(initial=0.0)
            assert gap <= 1e-12, (name, point, outcome, gap)
        read += 1
    assert read, f'{name}: no counted file within {DENSE_QUBITS} qubits (PAST_THE_DENSE_WIDTH names such programs)'


@pytest.mark.parametrize('name', PAST_THE_DENSE_WIDTH)
def test_a_program_past_the_dense_width(name):
    assert not list(within_the_dense_width(name))


def test_a_range_of_columns_reads_as_the_whole_block():
    """block(text, outcome, columns) is the whole block's columns there and 0 elsewhere, both outcomes, for ranges
    that split the columns (interleaved, a single one, the last)."""
    _, text = counted_file('L17', {})
    for outcome in (0, 1):
        whole = qasm_sparse.block(text, outcome)
        codes = whole.shape[1]
        for columns in (range(0, codes, 3), range(1, codes, 3), range(codes - 1, codes), range(5, 6)):
            read = qasm_sparse.block(text, outcome, columns)
            assert np.abs(read[:, columns] - whole[:, columns]).max(initial=0.0) <= 1e-12
            rest = np.ones(codes, dtype=bool)
            rest[list(columns)] = False
            assert not read[:, rest].any()


def test_a_read_in_chunks_is_the_read_at_once(monkeypatch):
    """Columns read in chunks whose live entries keep within a budget give the block read in one: a budget so small that
    each chunk is a column or two, both outcomes, every column and a range."""
    _, text = counted_file('L17', {})
    whole = {outcome: qasm_sparse.block(text, outcome) for outcome in (0, 1)}
    monkeypatch.setattr(qasm_sparse, 'BUDGET', 64)
    for outcome in (0, 1):
        assert np.abs(qasm_sparse.block(text, outcome) - whole[outcome]).max(initial=0.0) <= 1e-12
        columns = range(2, whole[outcome].shape[1], 5)
        read = qasm_sparse.columns_of(text, outcome, columns)
        assert np.abs(read - whole[outcome][:, list(columns)]).max(initial=0.0) <= 1e-12


def test_the_pooled_read_is_the_serial_one():
    """block_parallel with a pool of processes, in parts, gives the serial block; with no pool, or more parts than
    half the columns, it reads serially."""
    import concurrent.futures
    _, text = counted_file('L17', {})
    whole = qasm_sparse.block(text)
    with concurrent.futures.ProcessPoolExecutor(2) as pool:
        for parts in (2, 3, 7):
            assert np.abs(qasm_sparse.block_parallel(text, pool=pool, parts=parts) - whole).max(initial=0.0) <= 1e-12
    assert np.array_equal(qasm_sparse.block_parallel(text), whole)


def test_the_sparse_reader_reads_wide_files():
    """L17's 18 qubits, past the dense test's width: its block is the corpus program's matrix (the readback test's
    reference), here only its nonzero entries counted: 722, the D3Q27 moment collision's."""
    _, text = counted_file('L17', {})
    assert len(Program(text).qubits) > DENSE_QUBITS
    assert int((np.abs(qasm_sparse.block(text)) > 1e-12).sum()) == 722
