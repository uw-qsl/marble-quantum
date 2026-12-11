"""The FABLE comparison (tools/fable_compare.py) and the scaling study (tools/scaling_study.py): each family's dense
matrix, FABLE's input, is the matrix MARBLE's program means; FABLE's alpha is d · max|a| and its circuit encodes the
matrix; MARBLE's side is one compile per size; the committed measurements hold what the tools write. No time is
asserted (the tests count work, never seconds)."""
import json
from pathlib import Path

import numpy as np
import pytest

import fable_compare as F
import scaling_study
import marble_quantum as marble

ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / 'eval' / 'results'


def denotation(program, sizes, consts):
    prog = marble.check_file(ROOT / 'eval' / 'programs' / f'{program}.mb')
    return np.real(marble.evaluate_with_doubles(prog, sizes, consts).matrix)


@pytest.mark.parametrize('family, k, program, sizes, consts', [
    ('carleman', 1, 'lbm_carleman_second_order_d2q9_lattice', {'n': 1}, {'omega': 1.5}),
    ('mm1', 1, 'queue_mm1', {'b': 1}, {'lam': 1.0, 'mu': 1.5}),
    ('mm1', 4, 'queue_mm1', {'b': 4}, {'lam': 1.0, 'mu': 1.5}),
    ('tfim', 3, 'tfim_ring', {'n': 3}, {'J': 1.0, 'h': 1.0}),
    ('tfim', 5, 'tfim_ring', {'n': 5}, {'J': 1.0, 'h': 1.0}),
])
def test_each_familys_dense_matrix_is_the_programs(family, k, program, sizes, consts):
    assert np.array_equal(F.DENSE[family](k), denotation(program, sizes, consts))


def test_fables_alpha_is_the_padded_dimension_times_the_largest_entry_and_its_block_is_the_matrix():
    fable = pytest.importorskip('fable')
    from qiskit.quantum_info import Operator
    for a in (F.mm1(2), F.tfim(3), np.array([[0.5, -2.0, 0.0], [1.0, 0.0, 0.25], [0.0, 3.0, -1.0]])):
        circuit, scale = fable.fable(a)
        d = 1 << int(np.ceil(np.log2(a.shape[0])))
        block = Operator(circuit).data[:a.shape[0], :a.shape[1]] * scale * d
        assert np.abs(block - a).max() < 1e-12
        assert scale == pytest.approx(np.abs(a).max(), rel=1e-6)


def test_a_fable_run_reports_the_alpha_and_the_rotations(tmp_path):
    pytest.importorskip('fable')
    a = F.mm1(2)
    np.save(tmp_path / 'm.npy', a)
    result = F.fable_once(tmp_path / 'm.npy', tmp_path)
    assert result['alpha'] == pytest.approx(4 * 2.5, rel=1e-6) and result['dim'] == 4
    assert 0 < result['rotations'] <= 16 and result['cnot'] > 0


def test_marbles_side_is_one_compile_per_size(monkeypatch):
    monkeypatch.setattr(F, 'MARBLE_SIZES', [1, 100])
    side = F.marble_side('mm1')
    assert [p['b'] for p in side['points']] == [1, 100]
    assert all(p['alpha'] == '5.000000000' and p['efficient'] for p in side['points'])


def test_the_committed_comparison_has_marble_at_every_size_and_fable_until_its_limit():
    committed = json.loads((RESULTS / 'fable-compare.json').read_text())
    assert set(committed['marble']) == set(F.FAMILIES)
    for family, f in F.FAMILIES.items():
        points = committed['marble'][family]['points']
        assert [p[f['param']] for p in points] == [k for k in F.MARBLE_SIZES if k >= f['least']]
        assert all(p['efficient'] for p in points)
        runs = [r for r in committed['fable'] if r['family'] == family]
        assert [r[f['param']] for r in runs] == list(f['fable'])[:len(runs)]
        assert all('failed' not in r for r in runs[:-1]) and 'failed' in runs[-1]
        for r in runs:  # FABLE's alpha is d · max|a|, checked where the matrix is small
            if 'alpha' in r and r['rows'] <= 512:
                assert r['alpha'] == pytest.approx(r['dim'] * np.abs(F.DENSE[family](r[f['param']])).max(), rel=1e-6)


@pytest.mark.parametrize('file,family', [('scaling.json', 'carleman'), ('scaling-mm1.json', 'mm1'),
                                         ('scaling-tfim.json', 'tfim')])
def test_the_committed_scaling_study_has_each_size_timed_five_times(file, family):
    """tools/fable_compare.py writes each with --family: the family's program at its MARBLE sizes (the Carleman
    lattice's is the default program, at fable_compare's sizes, not the default list's)."""
    committed = json.loads((RESULTS / file).read_text())
    f = F.FAMILIES[family]
    assert committed['program'] == f['program'] and committed['consts'] == f['consts']
    assert [r[f['param']] for r in committed['rows']] == [k for k in F.MARBLE_SIZES if k >= f['least']]
    for r in committed['rows']:
        assert r['code'] == 0 and len(r['seconds']) == committed['runs'] and r['min'] <= r['median'] <= r['max']
    assert not Path(committed['environment']['native']).is_absolute()


def test_the_scaling_studys_command_is_marble_compile_at_one_size(tmp_path):
    from compile_times import command
    row = {'program': scaling_study.PROGRAM, 'size': {'n': 64}, 'consts': scaling_study.CONSTS}
    assert command(row, tmp_path) == ['compile', f'eval/programs/{scaling_study.PROGRAM}.mb', '-o', str(tmp_path),
                                      '-p', 'n=64', '-c', 'omega=3/2']


def test_the_comparison_pairs_fable_runs_by_family_and_size_and_reports_rotations_without_failing(tmp_path, capsys):
    # one run stops a size earlier than the other: the next family's runs must still be compared size by size
    marble = {f: {'points': []} for f in ('carleman', 'mm1')}
    ran = lambda family, k, rotations: {'family': family, 'n' if family == 'carleman' else 'b': k, 'alpha': 2.0 ** k,
                                        'rotations': rotations, 'median': 0.1}  # noqa: E731
    old = {'marble': marble, 'fable': [ran('carleman', 1, 10), ran('carleman', 2, 40), {'family': 'carleman', 'n': 3,
           'failed': 'time past 300 s'}, ran('mm1', 1, 3), ran('mm1', 2, 16)]}
    stopped = {'family': 'carleman', 'n': 2, 'failed': 'memory past 8 GB'}
    new = {'marble': marble, 'fable': [ran('carleman', 1, 10), stopped, ran('mm1', 1, 4), ran('mm1', 2, 16)]}
    (tmp_path / 'old.json').write_text(json.dumps(old))
    (tmp_path / 'new.json').write_text(json.dumps(new))
    F.compare(tmp_path / 'old.json', tmp_path / 'new.json')
    out = capsys.readouterr().out
    assert 'FABLE carleman at 2^2: ran, now memory past 8 GB' in out
    assert 'FABLE carleman at 2^3: time past 300 s, now not run' in out
    assert "FABLE mm1 at 2^1: alpha as committed, rotations 4, committed 3 (this platform's rounding" in out
    assert "rotation count differs from the committed one in 1 run. This is expected across" in out
    assert 'FABLE mm1 at 2^2: alpha as committed, rotations as committed' in out
    assert 'DIFFERS' not in out
