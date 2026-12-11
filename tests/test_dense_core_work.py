"""Dense-core synthesis uses the compilation meter and preserves priced results."""
from pathlib import Path

import pytest

from test_meter_guard import compiled as compiled_at_size, core_of
from test_selection_declines import reasons
import work_measure


D2Q9 = (Path(__file__).resolve().parents[1] / 'eval' / 'programs'
        / 'lbm_carleman_second_order_d2q9_lattice.mb')


@pytest.mark.parametrize('size', (1, 100))
def test_carleman_dense_cores_work_within_the_default_budget(size):
    core, param = core_of(D2Q9.read_text())
    report, _, failed = compiled_at_size(core, param, [size], consts={'omega': '3/2'})
    assert not failed
    unfinished = reasons(report)
    assert ('dense core', 'attempt_steps') not in unfinished
    assert ('dense core', 'compilation_steps') not in unfinished


@pytest.mark.parametrize('entry', (1, (1 << (12 * 64)) + 5), ids=('writable', 'large'))
def test_block_diagonal_dense_work_grows_with_the_program(entry):
    # Independent copies of a nonsymmetric block. One ladder has writable
    # angles; the large literal also exposes charging all pivots at the largest size.
    from selection_coverage import compiled

    work = []  # the meter's steps, which the budget below reads
    measured = []  # the work the growth reads (tests/work_measure.py)
    for size in (4, 8, 16, 32):
        source = (
            f'[| [i div 2 == j div 2] * ({entry} + (i mod 2) * (1 + (j mod 2)))'
            f' | i, j : Range {size} |]'
        )
        report = compiled(source)
        assert not any(attempt == 'dense core' and setting.endswith('_steps')
                       for attempt, setting in reasons(report))
        if entry == 1:
            assert not any(attempt == 'dense core' for attempt, _ in reasons(report))
            assert any(point['realization'] == 'dense⟨σ₁⟩' for point in report['frontier'])
        work.append(report['work']['steps'])
        measured.append(work_measure.work(report))
        # A preflight requiring over twice the charged compile work would
        # reject this request even though every completed phase fits.
        fitted = compiled(source, {'compilation_steps': 2 * work[-1]})
        assert not any(attempt == 'dense core' and setting.endswith('_steps')
                       for attempt, setting in reasons(fitted))
        assert fitted['frontier'] == report['frontier']
    # The input block is read as a table, so doubling its side can quadruple
    # that work. Allow one extra factor of two for the other compile phases.
    assert measured[-1] <= 8 * measured[-2], measured


@pytest.mark.parametrize('stride', (1, 2))
@pytest.mark.parametrize('columns', (3, 5))
def test_dense_blocks_preserve_interleaving_and_padding(stride, columns):
    import numpy as np
    from selection_coverage import checked_circuits

    rows = columns + 1
    group = 'mod 2' if stride == 2 else 'div 2'
    source = (
        f'[| [i {group} == j {group}] * (1 + i + 2 * j)'
        f' | i : Range {rows}, j : Range {columns} |]'
    )
    i, j = np.arange(rows)[:, None], np.arange(columns)[None, :]
    same = (i % 2 == j % 2) if stride == 2 else (i // 2 == j // 2)
    checked_circuits(source, same * (1 + i + 2 * j))


@pytest.mark.parametrize('steps', (7, 8, 9))
def test_stencil_attempt_cut_preserves_the_compilation(steps):
    from test_symbol_route import frontier_at, native_math

    frontier = frontier_at('advection_diffusion_periodic.mb', {'a': '4', 'b': '1'}, 3,
                           native_math.Budget(attempt_steps=steps))
    # A small candidate allowance can leave only the loader. Its bound must
    # still cover the exact norm of the stencil, 8 / sqrt(3).
    assert float(frontier[0]['alpha']['decimal'][0]) >= 4.618802154


@pytest.mark.parametrize('side', (43, 46))
def test_full_rank_compression_needs_no_exact_orthogonalization(side):
    import json
    from marble_quantum._native import compiler

    shape = f'!marble.matrix<["{side}"], ["{side}"]>'
    text = f'''marble.program "" {{
        %0 = marble.comp "i", "j" (#marble.scalar<"3 ^ (30 * $i * $j)">) : {shape}
        marble.return %0 : {shape}
    }}'''
    raw, _, _, failed = compiler.compile(text, {}, lower=False)
    assert not failed
    report = json.loads(raw)
    assert report['frontier'][0]['realization'] == 'entry loader⟨per-value loader⟩'
    assert not any(reason.endswith('_steps') and attempt in {'candidate', 'compression'}
                   for attempt, reason in reasons(report))


def test_rank_one_table_growth_and_dense_bounds():
    from marble_quantum._native import compiler
    import json
    import sys

    # The bit lengths distinguish the coordinates before either the outer product or
    # the Gram matrix is evaluated. Include both signs and unevenly scaled factors.
    sizes = (12500, 25000, 50000, 100000)
    measured = []
    previous = sys.get_int_max_str_digits()
    try:
        sys.set_int_max_str_digits(0)
        for bits in sizes:
            tables = []
            for name, salt in (('u', 1), ('v', 3)):
                entries = [(-1 if (i + salt) % 3 == 0 else 1) *
                           ((1 << (bits - (i * i + salt * i) % 31 * 8)) + 2 * i + salt)
                           for i in range(16)]
                values = ', '.join(f'"{entry}"' for entry in entries)
                tables.append(f'marble.table @{name} : scalar ["16"] = [{values}]')
            shape = '!marble.matrix<["16"], ["16"]>'
            text = ('marble.program "" {\n' + '\n'.join(tables) +
                    f'\n%0 = marble.comp "i", "j" (#marble.scalar<"@u{{$i}} * @v{{$j}}">) : {shape}\n'
                    f'marble.return %0 : {shape}\n}}')
            raw, _, _, failed = compiler.compile(text, {}, lower=False)
            report = json.loads(raw)
            assert not failed and report['frontier'][0]['realization'] == 'rank one⟨table ⊗ table⟩'
            assert not any(setting.endswith('_steps') for _, setting in reasons(report))
            measured.append(work_measure.work(report))
    finally:
        sys.set_int_max_str_digits(previous)
    # The upper half doubles the digit count. Allow 25% slack on the linear ratio.
    assert measured[-1] <= 2.5 * measured[-2], measured
