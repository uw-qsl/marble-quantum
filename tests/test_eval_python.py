"""Every evaluation program written in Python (eval/python/) is its .mb file (eval/programs/), by eval/python/check.py:
the same matrix, exactly, at each size the evaluation simulates and every set of consts it uses, and the same result at
each row of the evaluation table (alpha, its lower bound, and the counts of the circuit of least alpha and of the
cheapest one). A program has a Python file exactly when the front end's printer has a Python form of it. Each
comparison is its own test, so that a slow or failing one names itself."""
import importlib.util
from pathlib import Path

import pytest

CHECK = Path(__file__).resolve().parent.parent / 'eval' / 'python' / 'check.py'
_spec = importlib.util.spec_from_file_location('eval_python_check', CHECK)
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)

WRITTEN = [name for name in check.programs() if check.no_python_form(name) is None]


@pytest.mark.parametrize('name', check.programs())
def test_a_program_has_a_python_file_exactly_when_it_has_a_python_form(name):
    why = check.no_python_form(name)
    assert check.python_file(name).is_file() == (why is None), \
        f'{name}: ' + (f'no Python form ({why}), yet eval/python/{name}.py exists' if why else
                       f'the printer writes a Python form, and eval/python/{name}.py is missing')


@pytest.mark.parametrize('point', check.simulated(WRITTEN), ids=lambda p: f'{p[0]}-{p[1]}-{p[2]}')
def test_the_python_program_has_the_matrix_of_its_mb_file(point):
    name, sizes, consts = point
    difference = check.matrix_difference(name, sizes, consts)
    assert difference is None, f'{name} at {sizes} {consts}: {difference}'


@pytest.mark.parametrize('row', check.rows(WRITTEN), ids=lambda row: f'row{row["row"]}-{row["program"]}')
def test_the_python_program_compiles_as_its_mb_file(row):
    difference = check.row_difference(row)
    assert difference is None, f'row {row["row"]} ({row["program"]}): {difference}'


def test_every_python_file_is_an_evaluation_program():
    extra = sorted(p.stem for p in CHECK.parent.glob('*.py') if p.name != 'check.py' and p.stem not in check.programs())
    assert not extra, f'eval/python has files that are no program of the table: {extra}'
