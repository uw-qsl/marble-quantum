"""tools/eval_columns.py: a block past the dense oracle is checked by a few of its columns against the reference, with
the codes of the register (a component of 3 values takes 2 bits, the fourth code is no value) mapped to the
reference's positions. The cases are small programs, where the columns are checked against the whole block too."""
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import eval_one  # first: the paths of eval/ and tests/
import eval_columns as E
import check_eval
import marble_quantum as marble
from marble_quantum.syntax import core_mlir

ROOT = Path(__file__).resolve().parent.parent


def test_a_position_is_the_registers_value_and_a_code_that_is_no_value_has_none():
    extent = (3, 3)  # two components of 2 bits: code = 4 a + b, the reference position 3 a + b
    assert [E.position(4 * a + b, extent) for a in range(3) for b in range(3)] == list(range(9))
    assert E.position(3, extent) is None and E.position(4 * 3, extent) is None and E.position(16, extent) is None
    assert E.position(5, (1, 3, 2)) == 5 and E.position(1 << 3, (1, 3, 2)) is None  # w(1) = 0 bits; 5 = (0, 2, 1)
    for index in range(18):
        assert E.position(sum(x << s for x, s in zip(E.parts(index, (3, 6)), (3, 0))), (3, 6)) == index


def test_parts_are_the_inverse_of_the_positions_mixed_radix():
    assert E.parts(7, (3, 3)) == (2, 1) and E.parts(0, ()) == () and E.parts(5, (6,)) == (5,)


def _program(name):
    prog = marble.check_file(ROOT / 'eval' / f'programs/{name}.mb')
    return prog, core_mlir.program(prog)


@pytest.mark.parametrize('name,size,consts', [
    ('lbm_bgk_collision_d2q9', {}, {'omega': '3/2'}),       # extents 3 x 3 on each side: padding codes
    ('advection_diffusion_periodic', {'n': 2}, {'a': '4', 'b': '1'}),  # 4 x 4: fewer columns than COLUMNS
    ('fem_q4_poisson_periodic', {'n': 2}, {}),
])
def test_the_columns_agree_with_the_reference_where_the_whole_block_does(name, size, consts):
    prog, text = _program(name)
    got = E.columns(prog, text, name, size, consts)
    assert got['columns'] == 'ok' and got['columnsChecked'] >= 1
    # the reference's own dimensions are the program's
    rows, cols = E.dimensions(prog, size)
    ref = np.asarray(check_eval.RUNS[name][2](size, {c: Fraction(v) for c, v in consts.items()}))
    assert ref.shape == (rows, cols)


def test_a_wrong_reference_column_is_found_and_a_program_without_a_reference_is_said_so(monkeypatch):
    name, size, consts = 'lbm_bgk_collision_d2q9', {}, {'omega': '3/2'}
    prog, text = _program(name)
    consts_, sizes_, oracle = check_eval.RUNS[name]
    wrong = lambda p, c: np.asarray(oracle(p, c)) * 1.0 + np.eye(9) * 0.01
    monkeypatch.setitem(check_eval.RUNS, name, (consts_, sizes_, wrong))
    assert E.columns(prog, text, name, size, consts)['columns'].startswith('differs by')
    assert E.columns(prog, text, 'a program with no oracle', size, consts) == {'columns': 'no column oracle'}


def test_past_the_dense_oracle_the_columns_are_checked_not_the_block(monkeypatch):
    """eval_one simulates the whole block only within DENSEST: with DENSEST below the block's dimensions the record is the
    columns' (a whole block of a tiled operator, 2^18 columns, is too many to simulate)."""
    name, size, consts = 'lbm_bgk_collision_d2q9', {}, {'omega': '3/2'}
    prog, text = _program(name)
    monkeypatch.setattr(eval_one, 'DENSEST', 4)
    out = {'sizes': []}
    eval_one.compile_at(text, prog, name, consts, [size], [size], out)
    assert out['sizes'][0]['simulation'] == {'columns': 'ok', 'columnsChecked': 6}  # COLUMNS below 9, and the last
    monkeypatch.setattr(eval_one, 'DENSEST', 2 ** 12)
    out = {'sizes': []}
    eval_one.compile_at(text, prog, name, consts, [size], [size], out)
    assert out['sizes'][0]['simulation'] == {'denotation': 'ok', 'oracle': 'ok'}


def test_the_carleman_column_reference_is_the_assembled_matrixs():
    """oracles.carleman_column reads a column of carleman_embedded from the blocks, without the matrix: every column of
    the D1Q3 matrix at n = 1, and the D3Q27's checked columns and others at n = 0 (both weightings), against the built
    matrix."""
    import oracles
    A = oracles.carleman_embedded('d1q3', 1, 0.6)
    for j in range(A.shape[1]):
        got = np.zeros(A.shape[0])
        for r, v in oracles.carleman_column('d1q3', 1, 0.6, j).items():
            got[r] = v
        assert np.array_equal(got, A[:, j]), j
    for name, tau in (('d3q27', 0.6), ('d3q27_quarter', 1.0)):
        S = oracles.carleman_embedded(name, 0, tau, sparse=True).tocsc()
        for j in oracles.carleman_columns(name, 0) + [7, 27 ** 3 + 5 * 27 + 26, 2 * 27 ** 3 + 12345]:
            got = np.zeros(S.shape[0])
            for r, v in oracles.carleman_column(name, 0, tau, j).items():
                got[r] = v
            assert np.array_equal(got, S[:, j].toarray().ravel()), (name, j)
    assert oracles.carleman_column('d3q27', 0, 0.6, 27 * 27) == {}  # level 1 with its second slot 1: no level's place


def test_the_third_order_d3q27_carleman_is_checked_by_its_columns_and_a_wrong_entry_is_found(monkeypatch):
    """Past a matrix even as a reference (3 N^3 rows), the circuit's columns are checked against oracles.py's column
    reference, every level's among them; one entry of it off is found."""
    name, size, consts = 'lbm_d3q27_carleman', {'n': 0}, {'tau': '3/5'}
    prog, text = _program(name)
    assert E.columns(prog, text, name, size, consts) == {'columns': 'ok', 'columnsChecked': 12}
    want, positions = E.COLUMN_REFERENCES[name]
    def off(p, k, j):
        col = dict(want(p, k, j))
        if j == positions(p)[-2]:  # a level-3 column: F3, the F2 tensor sums and L^[3] in it
            r = next(iter(col))
            col[r] += 1e-3
        return col
    monkeypatch.setitem(E.COLUMN_REFERENCES, name, (off, positions))
    assert E.columns(prog, text, name, size, consts)['columns'].startswith('differs by')


def test_the_oracle_is_checked_where_the_denotation_is_too_large(monkeypatch):
    """F2 (27 x 729) under the front end's default guard (256): the denotation is refused, but the oracle is compared
    through the type's codes, padding included, so the block is still checked, and a wrong oracle is found."""
    import marble_quantum.semantics.denotation_matrix as dm
    from marble_quantum import limits
    name = 'lbm_d3q27_quadratic'
    prog, text = _program(name)
    for module in (limits, dm):
        monkeypatch.setattr(module, 'MAX_DIM', 2 ** 8)
    assert eval_one.simulation(prog, text, name, {}, {}, {}) == {'denotation': 'no denotation: too-large', 'oracle': 'ok'}
    consts_, sizes_, oracle = check_eval.RUNS[name]
    monkeypatch.setitem(check_eval.RUNS, name, (consts_, sizes_, lambda p, c: np.asarray(oracle(p, c)) * 1.001))
    assert eval_one.simulation(prog, text, name, {}, {}, {})['oracle'].startswith('differs by')


def test_the_raised_guard_reaches_every_module_that_holds_it_and_is_put_back():
    """The eval's guard covers both modules that hold MAX_DIM (a `from ... import` is a copy), loaded or not before it
    is raised: under it F2's denotation is built and checked whole; after it the defaults are back."""
    import marble_quantum.semantics.denotation_matrix as dm
    from marble_quantum import limits
    before = (limits.MAX_DIM, dm.MAX_DIM)
    name = 'lbm_d3q27_quadratic'
    prog, text = _program(name)
    with eval_one.raised_guard():
        assert limits.MAX_DIM >= eval_one.DENSEST and dm.MAX_DIM >= eval_one.DENSEST
        assert eval_one.simulation(prog, text, name, {}, {}, {}) == {'denotation': 'ok', 'oracle': 'ok'}
    assert (limits.MAX_DIM, dm.MAX_DIM) == before
    assert set(eval_one.GUARDED) == {m.__name__ for m in (limits, dm)}


def test_a_nonzero_entry_on_padding_fails_the_oracle_check():
    """The oracle check reads the whole block: an entry at a code that is no value (a component of 3 values in 2 bits)
    must be 0, as the denotation's check requires."""
    from marble_quantum._native import compiler
    import json as _json
    name, consts = 'lbm_bgk_collision_d2q9', {'omega': '3/2'}
    prog, text = _program(name)
    srep, blocks, _, _ = compiler.simulate(text, {}, consts, False, False)
    rows, cols, entries, error, _ = blocks[0]
    block = np.array(entries, dtype=complex).reshape(rows, cols)
    alpha = float(_json.loads(srep)['frontier'][0]['alpha']['decimal'][0])
    assert eval_one.check(prog, name, {}, consts, block, alpha)['oracle'] == 'ok'
    block[3, 0] = 0.5  # row code 3: the first velocity component's fourth code, no value
    assert eval_one.check(prog, name, {}, consts, block, alpha)['oracle'].startswith('differs by')
