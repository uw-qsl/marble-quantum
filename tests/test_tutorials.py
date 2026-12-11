"""The program tutorials (tutorials/01_circulant.ipynb, 02_toeplitz.ipynb and 03_qft.ipynb) run as a reader runs them:
every code cell of a notebook, in order, in one namespace, in a process of its own with the extension under test
(native_override first, as FRONT_END loads it), in a copy of tutorials/ so that what the cells write stays out of the
tree. A cell that raises fails the test, naming the cell; so does a notebook with no code cell. The cells compile
small programs at sizes up to 2^100 and simulate the circuits at 8 rows, so each notebook runs in seconds.

The notebooks write their programs in Python (@marble.program) and point the reader to the same matrix as a .mb file
beside them: after its cells, each notebook's program is held to that file, entry by entry and exactly, at the sizes
below, so that the two cannot drift apart. And the files a notebook's text links to are there once it has run.

The quickstart (tutorials/00_quickstart.ipynb) is the notebook a reader changes and runs again: its cells run the
same way, and they run unchanged when the one cell that holds the program holds another program."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from native_override import FRONT_END_ENV

TUTORIALS = Path(__file__).resolve().parent.parent / 'tutorials'
NOTEBOOKS = ('01_circulant.ipynb', '02_toeplitz.ipynb', '03_qft.ipynb')
QUICKSTART = '00_quickstart.ipynb'
# notebook: (its program's name in the cells, the .mb file beside it, the consts given, the folder of its files)
PROGRAMS = {'01_circulant.ipynb': ('circulant', 'circulant.mb', {'a': 2, 'b': 1, 'c': 3}, 'out/circulant'),
            '02_toeplitz.ipynb': ('toeplitz', 'toeplitz.mb', {'a': 2, 'b': 1, 'c': 3}, 'out/toeplitz'),
            '03_qft.ipynb': ('qft', 'qft.mb', {}, 'out/qft')}
SIZES = (1, 2, 3)  # n: matrices of 2, 4 and 8 rows
LINKED = ('report.json', 'trace.txt', 'n=3.qasm', 'n=3.unitary.qasm')
HANG = 60  # a hung notebook fails here, by name, instead of holding the suite; a run takes seconds

# Each code cell, in order, in one namespace; the extension under test is loaded before the first cell imports marble.
RUN_CELLS = r'''
import ast, json, linecache, sys
from pathlib import Path
import native_override  # noqa: F401  (MARBLE_NATIVE's extension, before the cells load one)
notebook = json.loads(open(sys.argv[1], encoding='utf-8').read())
cells = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
if not cells:
    sys.exit(f'{sys.argv[1]} has no code cell')
namespace = {'__name__': '__main__'}
for number, source in enumerate(cells, 1):
    # the cell's text where Python keeps a file's lines, as Jupyter registers it: @marble.program reads the function
    # it decorates from there
    name = f'<code cell {number}>'
    linecache.cache[name] = (len(source), None, source.splitlines(True), name)
    try:
        # each top-level statement compiled alone, as IPython runs a cell (a last expression in 'single' mode, which
        # shows its value): what Python's compiler makes of a statement can depend on what else it compiles with it
        body = ast.parse(source, name).body
        for number_in_cell, statement in enumerate(body, 1):
            last_expression = number_in_cell == len(body) and isinstance(statement, ast.Expr)
            unit = ast.Interactive([statement]) if last_expression else ast.Module([statement], [])
            exec(compile(unit, name, 'single' if last_expression else 'exec'), namespace)
    except BaseException:
        print(f'{sys.argv[1]}: code cell {number} raised', file=sys.stderr)
        raise
if len(sys.argv) == 2:  # a notebook with no .mb file beside it (the quickstart): its cells ran
    sys.exit(0)
program, file, consts, folder, sizes, linked = json.loads(sys.argv[2])
import marble_quantum as marble
from marble_quantum.python.exact import Exact
checked = marble.check_file(file)
for n in sizes:
    written = marble.evaluate(checked, {'n': n}, consts).matrix
    python = namespace[program].matrix(n=n, **consts)
    same = len(python) == len(written) and all(
        len(row) == len(other) and all(entry == Exact(None, value) for entry, value in zip(row, other))
        for row, other in zip(python, written))
    if not same:  # each entry compared exactly, as marble_math decides two exact values equal
        sys.exit(f'{sys.argv[1]}: {program} at n = {n} is not the matrix of {file}')
missing = [name for name in linked if not Path(folder, name).is_file()]
if missing:
    sys.exit(f'{sys.argv[1]}: its text links to {missing} in {folder}, which its cells did not write')
'''

# What the quickstart's program cell is replaced by, to show that no other cell depends on the program it holds:
# another matrix, with another name for its size and no numbers.
ANOTHER_PROGRAM = '''import marble_quantum as marble


@marble.program
def my_matrix(m: marble.Size):
    size = 2 ** m
    return [[2 * (i == j) - (j == i + 1) - (i == j + 1) for j in range(size)] for i in range(size)]


numbers = dict()
print_at = dict(m=2)
compile_at = [dict(m=3), dict(m=40)]
'''


def code_cells(notebook: Path) -> list[str]:
    return [''.join(cell['source']) for cell in json.loads(notebook.read_text(encoding='utf-8'))['cells']
            if cell['cell_type'] == 'code']


@pytest.mark.parametrize('notebook', NOTEBOOKS)
def test_every_code_cell_runs_and_the_program_is_its_mb_file(notebook, tmp_path):
    copy = tmp_path / 'tutorials'
    shutil.copytree(TUTORIALS, copy, ignore=shutil.ignore_patterns('out', 'new_rules', 'new_constructions'))
    run = subprocess.run([sys.executable, '-c', RUN_CELLS, notebook, json.dumps([*PROGRAMS[notebook], SIZES, LINKED])],
                         cwd=copy, env=FRONT_END_ENV, capture_output=True, text=True, timeout=HANG)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-6000:]


def run_quickstart(folder: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, '-c', RUN_CELLS, QUICKSTART], cwd=folder, env=FRONT_END_ENV,
                          capture_output=True, text=True, timeout=HANG)


def test_the_quickstart_runs_and_writes_its_circuit(tmp_path):
    copy = tmp_path / 'tutorials'
    shutil.copytree(TUTORIALS, copy, ignore=shutil.ignore_patterns('out', 'new_rules', 'new_constructions'))
    run = run_quickstart(copy)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-6000:]
    assert (copy / 'my_matrix.qasm').read_text().startswith('OPENQASM 3.0;')


def test_the_quickstarts_other_cells_run_unchanged_for_another_program(tmp_path):
    """The quickstart is the notebook a reader changes: the program and what it is run at are in one cell, and no
    other cell names a parameter, a number or a size of it. Here that cell holds another program, and every other
    cell runs as it stands and prints that program's matrix."""
    copy = tmp_path / 'tutorials'
    shutil.copytree(TUTORIALS, copy, ignore=shutil.ignore_patterns('out', 'new_rules', 'new_constructions'))
    notebook = json.loads((copy / QUICKSTART).read_text(encoding='utf-8'))
    holding = [cell for cell in notebook['cells']
               if cell['cell_type'] == 'code' and '@marble.program' in ''.join(cell['source'])]
    assert len(holding) == 1, 'the quickstart has one cell that holds its program'
    holding[0]['source'] = ANOTHER_PROGRAM.splitlines(keepends=True)
    (copy / QUICKSTART).write_text(json.dumps(notebook), encoding='utf-8')
    run = run_quickstart(copy)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-6000:]
    assert run.stdout.startswith('2 -1 0 0\n-1 2 -1 0\n0 -1 2 -1\n0 0 -1 2\nm = 3 -> Result('), run.stdout[:400]
    assert '\nm = 40 -> Result(' in run.stdout and 'param m\n' in run.stdout, run.stdout


@pytest.mark.parametrize('notebook', (*NOTEBOOKS, QUICKSTART))
def test_cells_need_no_shell(notebook):
    # A reader may run the cells without IPython: no `!command` or `%magic` lines, plain Python only.
    for number, source in enumerate(code_cells(TUTORIALS / notebook), 1):
        for line in source.splitlines():
            assert not line.lstrip().startswith(('!', '%')), f'{notebook}: code cell {number}: {line}'
