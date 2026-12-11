"""A Python program's own text in MARBLE's language (`Program.mb_text`, `Program.write_mb_files`) is the program: the
`.mb` files it writes check to the program that the Python function checks to (its inputs, its tables, its domain and
its matrix's formula), for every evaluation program written in Python and for the forms a program text has no literal
for (a fraction with no finite decimal, a table whose kind the check settles, a library class). A written file is
never overwritten by another text unless the caller says so."""
import importlib.util
import sys
import textwrap
import warnings
from pathlib import Path

import pytest

import marble_quantum as marble
from marble_quantum.syntax import core_text

CHECK = Path(__file__).resolve().parent.parent / 'eval' / 'python' / 'check.py'
_spec = importlib.util.spec_from_file_location('eval_python_check_to_mb', CHECK)
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)

WRITTEN = [name for name in check.programs() if check.no_python_form(name) is None]


def meaning(checked) -> tuple:
    """What a checked program is, whichever file it was read from: no position in a source is part of it."""
    return (checked.parameters, checked.constants,
            tuple((t.name, str(t.index_type), t.kind, tuple(core_text.text(e) for e in t.entries))
                  for t in checked.tables),
            tuple(sorted((str(c.expression), c.bound) for c in checked.constraints)),
            core_text.text(checked.result))


def held_to_its_files(program, directory: Path):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        path = program.write_mb_files(directory)
        assert path.read_text() == program.mb_text()
        assert meaning(marble.check_file(path)) == meaning(program._checked(None)[2])
    return path


def loaded(directory: Path, source: str, name: str):
    """The program `name` of a module with this source, imported from a file in `directory`."""
    path = directory / f'{name}_module.py'
    path.write_text(textwrap.dedent(source))
    spec = importlib.util.spec_from_file_location(f'{name}_module', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[f'{name}_module'] = module
    spec.loader.exec_module(module)
    return getattr(module, name)


@pytest.mark.parametrize('name', WRITTEN)
def test_an_evaluation_program_in_python_writes_the_mb_files_of_the_same_program(name, tmp_path):
    held_to_its_files(check.python_program(name), tmp_path)


def test_the_text_is_a_program_of_the_language(tmp_path):
    circulant = loaded(tmp_path, '''
        import marble_quantum as marble

        @marble.program
        def circulant(n: marble.Size, a: marble.Number, b: marble.Number, c: marble.Number):
            N = 2 ** n
            return [[a * (i == j) + c * (j == (i + 1) % N) + b * (i == (j + 1) % N) for j in range(N)]
                    for i in range(N)]
        ''', 'circulant')
    assert circulant.mb_text() == ('param n\nconst a\nconst b\nconst c\ndef N = 2^n\n'
                                     '[| a * [i == j] + c * [j == (i + 1) mod N] + b * [i == (j + 1) mod N] '
                                     '| i : Range N, j : Range N |]\n')
    assert held_to_its_files(circulant, tmp_path / 'out').name == 'circulant.mb'


FORMS = {
    'a_fraction_with_no_finite_decimal': '''
        import marble_quantum as marble
        from fractions import Fraction
        w = [Fraction(1, 3), Fraction(-45, 91), Fraction(1, 2)]

        @marble.program
        def p(n: marble.Size):
            N = 2 ** n
            return [[w[i % 3] * (i == j) + Fraction(2, 7) ** 2 * (i < j) - Fraction(1, 3) * (i > j)
                     for j in range(N)] for i in range(N)]
        ''',
    'a_table_whose_kind_the_check_settles': '''
        import marble_quantum as marble

        @marble.program
        def p(n: marble.Size):
            N = 2 ** n
            weight = [1, 2 ** (n - 1), 3]
            return [[weight[i % 3] * (i == j) for j in range(N)] for i in range(N)]
        ''',
    'a_table_of_whole_numbers_read_in_an_index': '''
        import marble_quantum as marble
        cx = [0, 1, 0, -1]

        @marble.program
        def p(n: marble.Size):
            N = 2 ** n
            return [[(j == (i + cx[i % 4]) % N) * 1 for j in range(N)] for i in range(N)]
        ''',
    'a_helper_and_a_least_size': '''
        import marble_quantum as marble

        def hop(i, j, N):
            return (j == (i + 1) % N) * 1

        @marble.program
        def p(n: marble.Size, a: marble.Number):
            marble.require(n >= 2)
            N = 2 ** n
            return [[a * hop(i, j, N) + hop(j, i, N) for j in range(N)] for i in range(N)]
        ''',
    'an_integer_input': '''
        import marble_quantum as marble

        @marble.program
        def p(n: marble.Size, k: marble.Integer):
            N = 2 ** n
            return [[(j == (i + k) % N) * 1 for j in range(N)] for i in range(N)]
        ''',
    'pairs_and_a_named_index_set': '''
        import itertools
        import marble_quantum as marble

        @marble.program
        def p(L: marble.Size):
            Site = [(x, y) for x in range(L) for y in range(L)]
            return [[(t[0] == (s[0] + 1) % L) * (t[1] == s[1]) for s in Site] for t in Site]
        ''',
    'a_numpy_program': '''
        import marble_quantum as marble
        import numpy as np

        @marble.program
        def p(n: marble.Size, a: marble.Number):
            N = 2 ** n
            return a * np.eye(N) + 3 * np.eye(N, k=1) + np.roll(np.eye(N), 1, axis=1)
        ''',
}


@pytest.mark.parametrize('form', FORMS)
def test_the_written_file_is_the_program(form, tmp_path):
    held_to_its_files(loaded(tmp_path, FORMS[form], 'p'), tmp_path / 'out')


LIBRARY = '''
    import marble_quantum as marble

    class Pauli(marble.Library):
        def __init__(self, R):
            self.R = R

        def Z(self, p):
            return marble.Matrix([[(-1) ** ((j >> p) & 1) * (i == j) for j in self.R] for i in self.R])

        def X(self, p):
            return marble.Matrix([[(i == j ^ 1 << p) for j in self.R] for i in self.R])

    @marble.program
    def ising(n: marble.Size, J: marble.Number, h: marble.Number):
        marble.require(n >= 3)
        q = Pauli(range(2 ** n))
        return sum(-J * q.Z(k) @ q.Z((k + 1) % n) - h * q.X(k) for k in range(n))
    '''


def test_a_library_class_is_written_as_its_own_file_beside_the_program(tmp_path):
    ising = loaded(tmp_path, LIBRARY, 'ising')
    path = held_to_its_files(ising, tmp_path / 'out')
    assert sorted(p.name for p in path.parent.iterdir()) == ['Pauli.mb', 'ising.mb']
    assert (path.parent / 'Pauli.mb').read_text().startswith('library Pauli(R)\n')
    assert 'use Pauli(Qubits n) as q\n' in ising.mb_text()


def test_a_file_holding_another_text_is_kept_unless_overwriting_is_asked_for(tmp_path):
    ising = loaded(tmp_path, LIBRARY, 'ising')
    out = tmp_path / 'out'
    ising.write_mb_files(out)
    ising.write_mb_files(out)                                   # the same text again is no overwrite
    for name in ('ising.mb', 'Pauli.mb'):
        written = (out / name).read_text()
        (out / name).write_text(written + '# edited by hand\n')
        with pytest.raises(marble.MarbleError, match='overwrite=True') as refused:
            ising.write_mb_files(out)
        assert name in str(refused.value)
        assert (out / name).read_text() == written + '# edited by hand\n'
        (out / name).write_text(written)
    (out / 'ising.mb').write_text('# edited by hand\n')
    ising.write_mb_files(out, overwrite=True)
    assert (out / 'ising.mb').read_text() == ising.mb_text()


def test_a_refused_program_has_no_text(tmp_path):
    refused = loaded(tmp_path, '''
        import marble_quantum as marble

        @marble.program
        def p(n: marble.Size):
            return [[i.real for j in range(n)] for i in range(n)]
        ''', 'p')
    with pytest.raises(marble.MarbleError):
        refused.mb_text()
    with pytest.raises(marble.MarbleError):
        refused.write_mb_files(tmp_path / 'out')
    assert not (tmp_path / 'out').exists()
