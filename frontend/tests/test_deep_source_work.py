"""The front end's work on deep source, counted in calls (helpers.steps): what `check` does (check, the never warnings,
the MLIR text) grows linearly in the nesting, the order taken over the upper half of a ladder; and a use of a
definition costs the same however long the types its binders are written with, since a definition's body is one term
at every use and its types are read once."""
import gc
import sys
from pathlib import Path

import pytest

import marble_quantum as marble
from marble_quantum import cli
from marble_quantum.analysis.scoped import range_in_program
from marble_quantum.analysis.warnings import find_warnings
from marble_quantum.syntax import core_mlir
from helpers import steps

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from growth_targets import order  # noqa: E402  (the repository's growth order, one owner for every ladder)

HEADER = 'param N >= 2\n'
MATRIX = '[| [i <= j] | i, j : Range N |]'


def deep_source(shape: str, depth: int) -> str:
    """The shapes of tests/test_deep_frontend.py: a formula nested `depth` deep, products over sums nested `depth`
    deep, and the same through a chain of `depth` definitions."""
    if shape == 'formula':
        return HEADER + '[| ' + '1 + 2 * (' * depth + 'i' + ')' * depth + ' | i, j : Range N |]\n'
    header = HEADER + f'def U = {MATRIX}\n'
    if shape == 'matrix':
        return header + 'U @ (U + ' * depth + 'U' + ')' * depth + '\n'
    definitions = ''.join(f'def T{k} = U @ (U + T{k - 1})\n' for k in range(1, depth + 1))
    return header + 'def T0 = U\n' + definitions + f'T{depth}\n'


def front_end(text: str) -> None:
    """What `check` asks of the front end: the checked program, its never warnings and its MLIR text."""
    program = marble.check_source(text)
    find_warnings(program, frozenset({'never'}))
    core_mlir.program(program)


# Linear is order 1; the slack holds the names' lengths (T100 to T1000: their characters grow with the log of the depth).
LINEAR_ORDER = 1.15
# Depths a factor of about √2 apart, so that the order over the ladder's upper half (from its geometric middle, 181,
# up) is judged on four points, not two.
LADDER = (64, 91, 128, 181, 256, 362, 512)


@pytest.mark.parametrize('shape', ['formula', 'matrix', 'definitions'])
def test_the_front_ends_work_on_deep_source_grows_linearly(shape):
    front_end(deep_source(shape, 2))  # the grammar and the caches the first program fills
    # formula: the MLIR text refuses a formula nested past its reader's depth (400), as `check` reports it
    run = (lambda text: marble.check_source(text)) if shape == 'formula' else front_end
    ladder = [(depth, steps(lambda: run(deep_source(shape, depth)))) for depth in LADDER]
    assert order(ladder) <= LINEAR_ORDER, ladder


def big_range(terms: int) -> str:
    return 'Range (' + ' + '.join(['N'] * terms) + ')'


def uses_program(shape: str, terms: int, uses: int) -> str:
    """A program that uses one definition (or a type alias) `uses` times, its binders' types written with a size of
    `terms` terms."""
    t = big_range(terms)
    if shape == 'comprehension':
        return HEADER + f'def V = [| [i <= j] | i, j : {t} |]\n' + ' + '.join(['V'] * uses) + '\n'
    if shape == 'sum':
        return HEADER + f'def V = sum k : {t}. [| [i == k] | i, j : {t} |]\n' + ' + '.join(['V'] * uses) + '\n'
    if shape == 'subset':
        return HEADER + f'def V = [| 1 | i, j : {{x : {t} | x < N}} |]\n' + ' + '.join(['V'] * uses) + '\n'
    if shape == 'arguments':
        return HEADER + f'def V(M) = [| [i <= j] * M | i, j : {t} |]\n' + ' + '.join(['V(2)'] * uses) + '\n'
    assert shape == 'alias'
    return HEADER + f'type T = {t}\n' + ' + '.join(['[| [i <= j] | i, j : T |]'] * uses) + '\n'


@pytest.mark.parametrize('shape', ['comprehension', 'sum', 'subset', 'arguments', 'alias'])
def test_a_uses_work_does_not_grow_with_its_definitions_types(shape):
    """Eight more uses cost the same with a binder type of one term or of 64: before, each use read the types its
    binders are written with again (U @ (U + ...) nested 100,000 deep: 420 calls a use)."""
    front_end(uses_program(shape, 1, 1))

    def added(terms):
        return steps(lambda: front_end(uses_program(shape, terms, 16))) - \
            steps(lambda: front_end(uses_program(shape, terms, 8)))

    short, long = added(1), added(64)
    assert long <= 1.25 * short, (short, long)


LIBRARY_USE = 'use pauli(Qubits 2) as q\nq.Z(0) + q.X(1)\n'


@pytest.mark.parametrize('text, files', [(deep_source('definitions', 50), 1), (LIBRARY_USE, 2)],
                         ids=['definitions', 'a-library'])
def test_each_file_is_lexed_once(monkeypatch, text, files):
    """The parser's tokens give the names a file writes, which fresh names avoid (A.Program.names_written): the
    expander does not lex the file a second time to find them, nor a library it loads."""
    from marble_quantum.syntax import lexer
    runs = []
    original = lexer._Lexer.run

    def counted(self):
        runs.append(self.file)
        return original(self)

    monkeypatch.setattr(lexer._Lexer, 'run', counted)
    marble.check_source(text, 'program.mb')
    assert len(runs) == files, runs


def test_the_names_a_file_writes_are_its_name_tokens():
    from marble_quantum.syntax.parser import parse_program
    program = parse_program('use pauli(Qubits 2) as p\ndef A_1 = p.X(0)\n# words in a comment\nA_1 + p.Z(1)\n')
    assert program.names_written == {'pauli', 'p', 'A_1', 'p.X', 'X', 'p.Z', 'Z'}


def entry_points(tmp_path):
    """Each entry point of the front end, called on one deep program: the file ones on its file; the ones that take a
    checked program on one checked before the call."""
    text = deep_source('matrix', 2000)
    path = tmp_path / 'deep.mb'
    path.write_text(text)
    return {
        'parse_file': lambda: marble.parse_file(path),
        'expand_file': lambda: marble.expand_file(path),
        'check_source': lambda: marble.check_source(text),
        'check_file': lambda: marble.check_file(path),
        'core_mlir.program': (lambda checked: lambda: core_mlir.program(checked))(marble.check_source(text)),
        'find_warnings': (lambda checked: lambda: find_warnings(checked, frozenset({'never'})))(marble.check_source(text)),
        'cli.main': lambda: cli.main(['check', str(path)]),
        'range_in_program': lambda: range_in_program(text, '<deep>', 'N'),
    }


ENTRY_POINTS = ('parse_file', 'expand_file', 'check_source', 'check_file', 'core_mlir.program', 'find_warnings',
                'cli.main', 'range_in_program')


@pytest.mark.parametrize('enabled', [True, False])
@pytest.mark.parametrize('entry', ENTRY_POINTS)
def test_the_front_end_runs_with_the_cycle_collector_paused(entry, enabled, tmp_path, capsys):
    """The front end's trees hold no cycles, so the collector, which would traverse them at each full collection while
    they grow, is paused for the call of each entry point (marble.cycle_collection) and left as the caller had it."""
    call = entry_points(tmp_path)[entry]
    was = gc.isenabled()
    (gc.enable if enabled else gc.disable)()
    try:
        before = [s['collections'] for s in gc.get_stats()]
        call()
        assert [s['collections'] for s in gc.get_stats()] == before, entry
        assert gc.isenabled() == enabled
    finally:
        (gc.enable if was else gc.disable)()
    capsys.readouterr()  # cli.main's text
