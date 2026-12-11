"""Every evaluation program at its declared minimum, including the documented refusals."""
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum.cli import main

EVAL = Path(__file__).resolve().parents[2] / 'eval'
sys.path.insert(0, str(EVAL))
import check_eval


def numeric_cell(text):
    real, imaginary = Fraction(0), Fraction(0)
    if text.endswith('*im'):
        parts = text[:-3].replace(' - ', ' + -').split(' + ')
        imaginary = Fraction(parts.pop())
        real = Fraction(parts[0]) if parts else real
    else:
        real = Fraction(text)
    return complex(real, imaginary)


@pytest.mark.parametrize('path', sorted((EVAL / 'programs').glob('*.mb')), ids=lambda path: path.stem)
def test_exact_display_at_minimum_size(path, tmp_path, capsys):
    if path.stem in check_eval.REFUSED:
        assert main(['eval', str(path)]) == 1
        assert f'error[{check_eval.REFUSED[path.stem]}]' in capsys.readouterr().err
        return
    program = marble.check_file(path)
    params = {p: program.domain().minima.get(p, 0) for p in program.parameters}
    consts = (check_eval.RUNS | check_eval.CARLEMAN_TYPED)[path.stem][0]
    args = [option for flag, values in [('-p', params), ('-c', consts)]
            for name, value in values.items() for option in [flag, f'{name}={value}']]
    target = tmp_path / 'matrix.npy'
    code = main(['eval', str(path), *args, '--digits', '15', '--npy', str(target)])
    diagnostic = capsys.readouterr().err
    try:
        reference = marble.evaluate_with_doubles(program, params, consts).matrix
    except marble.MarbleError as refusal:
        assert refusal.site == 'fe.dimension', refusal
        assert code == 1 and 'error[too-large]' in diagnostic and 'smaller' in diagnostic
        return
    assert code == 0, diagnostic
    saved = np.load(target, allow_pickle=False)
    assert saved.shape == reference.shape and saved.dtype.kind == 'U'
    actual = np.array([numeric_cell(s) for s in saved.flat]).reshape(saved.shape)
    np.testing.assert_allclose(actual, reference, atol=1e-14, rtol=1e-14)
