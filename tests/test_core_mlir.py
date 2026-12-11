"""The boundary: every program that checks prints as the marble dialect, which the compiler
parses and verifies; the text is as large as the program: a term used twice is one operation, so a
result doubled k times through definitions prints k operations more, not 2^k times as many. Reading the text back is
test_core_mlir_read's, and --marble-unfold test_unfold's.

A formula's text is a tree: each formula's printed size over its graph's
is reported, the ten largest over the corpus, the fuzzed programs and their normal forms, and a corpus program's formula
over 10 times its graph, or a corpus program refused for its text, fails the test. A refusal in a round trip is a
listed skip (LISTED_SKIPS), never a pass."""
import json
import re

import pytest

import marble_quantum as marble
from marble_quantum._native import math
from marble_quantum.cli import main
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import core_mlir
from marble_quantum.syntax.lexer import tokenize
from boundary import PROGRAMS, ROOT, needs_opt, operations, printable, printed, programs, unfolded

DOUBLINGS = 8
RATIO = 10  # a corpus program's formula printed past 10 times its graph fails the test
# The programs whose round trip is refused for a text past the text budget, by name, with why: none so far.
LISTED_SKIPS: dict[str, str] = {}
REPORT = ROOT / 'build' / 'reports' / 'formula-sizes.txt'
FORMULA = re.compile(r'#marble\.(?:index|scalar)<("(?:[^"\\]|\\.)*")>')


@needs_opt
def test_every_program_prints_and_verifies():
    texts, _ = printed()
    assert len(texts) >= 237  # the kept programs that check, and the fuzzed ones


def test_a_refused_text_is_a_listed_skip():
    """A program refused for its text is listed, never passed over; a corpus one fails the test."""
    refused = printable()[1]
    assert refused.keys() == LISTED_SKIPS.keys(), refused


def test_a_formula_past_the_text_budget_is_refused_before_it_is_printed():
    """`def sq(e) = e * e` nested 40 deep is a graph of 47 nodes and a tree of 2^40: refused at its
    use, with both sizes, counted on the graph without building the text."""
    source = ('param N\ndef sq(e) = e * e\ndef f = ' + 'sq(' * 40 + 'N' + ')' * 40
              + '\n[| f * [i == j] | i, j : Range N |]\n')
    with pytest.raises(MarbleError) as refused:
        core_mlir.program(marble.check_source(source, '<squares>'))
    err = refused.value
    assert err.code == 'too-large' and (err.located().line, err.located().col) == (4, 4)
    assert f'a tree of at least {2 ** 40 + 4} nodes on 47 distinct ones, past the text_size limit ({math.Budget().text_size})' \
        in err.message

UNIT_NEGATIONS = ['-(sum k : Unit. -3.5)', '-(sum k : Unit. sum m : Unit. -3)', '-(sum k : Unit. -(sum m : Unit. 3))',
                  '-(prod k : Unit. -2)', '-(sum k : Unit. 2)', '-(sum k : Unit. -(-(sum m : Unit. -7)))',
                  '-(sum k : Unit * Unit. -3)']


@pytest.mark.parametrize('body', ['sum ' + 'k' * 4000 + ' : Range 2. ' + 'sq(' * 9 + 'k' * 4000 + ')' * 9, '--3',
                                  *UNIT_NEGATIONS],
                         ids=['a long bound name', 'a negated literal', *UNIT_NEGATIONS])
def test_the_front_ends_count_is_marble_maths(body):
    """A variable a binder of the formula binds is printed by its binder's depth, as marble_math prints it,
    so a long name at 512 uses is counted once,
    and a negated literal is folded as marble_math's reader folds it (--3 is 3), through the binders over
    Unit, which print as their bodies (-(sum k : Unit. -3.5) is --3.5)."""
    from marble_quantum.syntax import formula_size, formula_text
    prog = marble.check_source(f'param N\ndef sq(e) = e * e\ndef f = {body}\n[| f * [i == j] | i, j : Range N |]\n',
                               '<counted>')
    formula = prog.result.body
    read = math.parse_formula(math.Formulas(), formula_text.text(formula, {}), math.Budget())
    assert formula_size._size(formula, {})[0] == math.text_size(read)[0]  # the trees; the graphs are the two sides' own


def test_a_unary_chain_is_counted_before_it_is_printed():
    """A text's leaves bound its tree only without unary nodes; sqrt 50 deep inside
    `sq` nested 16 deep is 3.3 million nodes of text from a 455-byte program, which marble_math would refuse only after building it. Each
    node counts, on the graph, so the refusal is the front end's, with the sizes it counted."""
    source = ('param N\ndef sq(e) = e * e\ndef u = ' + 'sqrt(' * 50 + 'N' + ')' * 50 + '\ndef f = ' + 'sq(' * 16 + 'u'
              + ')' * 16 + '\n[| f * [i == j] | i, j : Range N |]\n')
    with pytest.raises(MarbleError) as refused:
        core_mlir.program(marble.check_source(source, '<unary chain>'))
    assert refused.value.code == 'too-large'
    assert 'a tree of at least 3342340 nodes on 73 distinct ones, past the text_size limit' in refused.value.message


def test_a_projection_prints_only_its_component():
    """(i, big).1 is i: its count and its print cover that component alone, not big too."""
    source = ('param N >= 1\ndef sq(e) = e * e\ndef big = ' + 'sq(' * 17 + 'N' + ')' * 17
              + '\n[| [(i, big).1 == j] | i, j : Range N |]\n')
    assert '"[$i == $j]"' in core_mlir.program(marble.check_source(source, '<projection>'))


def formula_sizes(text: str) -> list[tuple[float, int, int, str]]:
    """Each formula attribute of a dialect text: its printed size over its graph's, its tree's nodes and its graph's
    distinct nodes as marble_math counts them (math.text_size), and its text."""
    arena = math.Formulas()
    out = []
    for quoted in sorted(set(FORMULA.findall(text))):
        formula = json.loads(quoted)
        tree, dag = math.text_size(math.parse_formula(arena, formula))
        out.append((tree / dag, tree, dag, formula))
    return out


@needs_opt
def test_a_formula_prints_near_its_graph():
    """Per formula, the printed size over the graph's, over every program and its normal form
    (until N, the unfolded program); the ten largest are written to REPORT, and a corpus program's past RATIO fails."""
    found: dict[tuple[str, str], list] = {}  # by program and formula: its sizes, and the forms that hold it
    for (name, text), normal, (_, _, _, path) in zip(printed()[0], unfolded(), printable()[0]):
        for form, t in (('printed', text), ('normal', normal)):
            for ratio, tree, dag, formula in formula_sizes(t):
                row = found.setdefault((name, formula), [ratio, tree, dag, formula, name, [], path is not None])
                row[5].append(form)
    rows = sorted(found.values(), key=lambda row: row[:3], reverse=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(f'{len(rows)} formulas; the ten largest printed over graph sizes:\n' + ''.join(
        f'{ratio:.2f}  tree {tree}  graph {dag}  {name} ({" and ".join(forms)}): {formula[:160]}\n'
        for ratio, tree, dag, formula, name, forms, _ in rows[:10]))
    over = [row for row in rows if row[-1] and row[0] > RATIO]
    assert not over, over[:10]


def doubled(source: str, k: int) -> str:
    """The program with its result R written as X0 = R and X_i = X_(i-1) + X_(i-1): the same value times 2^k, from a
    source k lines longer."""
    # A declaration's expression span can end inside its closing parentheses.
    start = max((t.end_pos for t in tokenize(source) if t.type == 'DECL_END'), default=0)
    lines = [f'def Doubled0 = (\n{source[start:]}\n)']
    lines += [f'def Doubled{i} = Doubled{i - 1} + Doubled{i - 1}' for i in range(1, k + 1)]
    return source[:start] + '\n' + '\n'.join(lines) + f'\nDoubled{k}\n'


def test_the_text_grows_as_the_source():
    """5.3: over the corpus and fuzzed programs, each definition that doubles the result adds one operation."""
    for name, source, _, path in programs():
        counts = [operations(core_mlir.program(marble.check_source(doubled(source, k), name, path=path)))
                  for k in range(DOUBLINGS + 1)]
        assert counts == [counts[0] + k for k in range(DOUBLINGS + 1)], (name, counts)


def test_equal_terms_built_apart_are_one_operation():
    """Two equal chains that share no node are one, found in time linear in them (a dataclass's ==
    walks both trees)."""
    lines = ['param N >= 1', 'def A0 = [| i + j | i, j : Range N |]', 'def B0 = [| i + j | i, j : Range N |]']
    lines += [f'def {x}{i} = {x}{i - 1} @ {x}{i - 1}' for i in range(1, 31) for x in 'AB']
    text = core_mlir.program(marble.check_source('\n'.join(lines + ['A30 + B30']) + '\n'))
    assert operations(text) == 32  # A0, 30 products, one add of A30 to itself


def test_a_type_prints_once():
    """A value of k axes used k times printed its type at each use, k^2; each type is an alias."""
    sizes = []
    for k in (50, 100):
        kron = ' kron '.join(f'[| [i == j] | i, j : Range {a + 2} |]' for a in range(k))
        source = f'param N >= 1\ndef X = {kron}\n' + ' @ '.join(['X'] * k) + '\n'
        sizes.append(len(core_mlir.program(marble.check_source(source))) / len(source))
    assert sizes[1] < 1.1 * sizes[0], sizes


def test_a_formula_past_the_readers_nesting_is_refused():
    """Marble_math reads a formula 400 levels deep at most, so a deeper one is error[too-large]."""
    source = 'param N >= 1\n[| ' + '(' * 420 + 'i' + ' mod 7)' * 420 + ' * [i == j] | i, j : Range N |]\n'
    with pytest.raises(MarbleError) as refused:
        core_mlir.program(marble.check_source(source))
    assert refused.value.code == 'too-large' and 'nests deeper than 400 levels' in refused.value.message


def test_the_command_prints_the_program(capsys):
    assert main(['core', str(PROGRAMS / 'corpus' / 'L02.mb')]) == 0
    out = capsys.readouterr().out
    assert out.startswith('!m = !marble.matrix<') and '\nmodule {\n  marble.program "' in out  # a type's alias first
    assert re.search(r'^    marble\.return %0 : !m loc\("[^"]*L02\.mb":\d+:\d+\)$', out, re.M)  # a location on each line
