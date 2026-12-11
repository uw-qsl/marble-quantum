"""A comprehension written with its row alone, `[| e | i : t |]`, compiles as the one with a Unit column."""
import filecmp

import pytest

from marble_quantum.cli import main

PROGRAMS = [
    ('param N >= 1\n', 'i', 'Range N', ['-p', 'N=1048576']),
    ('param n >= 1\n', '2 * i + 1', 'Qubits n', ['-p', 'n=100']),
    ('param n >= 1\n', 'phase(i, 2^n)', 'Qubits n', ['-p', 'n=40']),
    ('', '[i < 3] + 1/2', 'Range 8', []),
    # rows only the per-value loader builds: their results name the piece it loads, with its binders
    ('param N >= 1\n', 'sqrt(i + 2)', 'Range N', ['-p', 'N=8']),
    ('', 'sqrt(i + 2) * [i < 5]', 'Range 8', []),
]


@pytest.mark.parametrize('decls,body,row,args', PROGRAMS)
def test_the_row_alone_compiles_as_the_unit_column(tmp_path, capsys, decls, body, row, args):
    outs = []
    for name, binders in (('alone', f'i : {row}'), ('unit', f'i : {row}, u : Unit')):
        src = tmp_path / f'{name}.mb'
        src.write_text(f'{decls}[| {body} | {binders} |]\n')
        out = tmp_path / name
        assert main(['compile', str(src), *args, '-o', str(out)]) == 0, capsys.readouterr()
        outs.append((out, str(src)))
    (alone, alone_src), (unit, unit_src) = outs
    files = sorted(p.name for p in alone.iterdir())
    assert files == sorted(p.name for p in unit.iterdir())
    circuits = [f for f in files if f.endswith('.qasm')]
    assert circuits
    same, different, errors = filecmp.cmpfiles(alone, unit, circuits, shallow=False)
    assert (different, errors) == ([], []), different
    # the report too, but for the source file each names in its locations
    assert (alone / 'report.json').read_text().replace(alone_src, 'P') == \
        (unit / 'report.json').read_text().replace(unit_src, 'P')
