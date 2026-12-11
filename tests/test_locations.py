"""Locations through the front end's half of the pipeline: `marble core` prints the source location of
every operation, the location in a definition's body and the chain of its uses for one from an expanded definition
(as MLIR's call-site location); marble-opt parses them and prints them back; --marble-unfold keeps them; and a
compiler diagnostic at one renders as the front end's own do, with the source line, a caret, and the chain of uses."""
import re
import subprocess

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler, math
from marble_quantum.cli import main
from marble_quantum.compiler_errors import render_compiler
from marble_quantum.diagnostics import Sources
from marble_quantum.compiler_errors import is_compiler_fault
from marble_quantum.syntax import core_mlir
from boundary import MARBLE_OPT, needs_opt, needs_statistics, opt, printable, unlocated

POSITION = re.compile(r'"((?:[^"\\]|\\.)*)":(\d+):(\d+)')
ALIAS = re.compile(r'^(#loc\d+) = loc\((.*)\)$')
STRUCTURE = ('!', '#', 'module {', '  marble.program ', '}')  # lines that are not operations (or close a region)


def expanded(text: str) -> str:
    """`text` with each location alias replaced by its definition: a location as one string, aliased or not."""
    aliases = {}
    for line in text.splitlines():
        if m := ALIAS.match(line):
            aliases[m.group(1)] = re.sub(r'#loc\d+', lambda a: aliases[a.group(0)], m.group(2))
    return re.sub(r'#loc\d+', lambda a: aliases[a.group(0)], '\n'.join(l for l in text.splitlines() if not ALIAS.match(l)))


def located(text: str) -> list[tuple[str, str]]:
    """Each operation's line and its location, aliases expanded; a line that is not one, or an operation with no
    location, fails the test that asks."""
    out = []
    for line in expanded(text).splitlines():
        if line.startswith(STRUCTURE[:2]) or line.rstrip().endswith('{') or not line.strip():
            continue
        head, found, tail = line.rpartition(' loc(')
        assert found, f'no location: {line}'
        out.append((head, tail.removesuffix(')')))
    return out


def positions(location: str) -> list[tuple[str, int, int]]:
    return [(f, int(l), int(c)) for f, l, c in POSITION.findall(location)]


def test_every_operation_of_every_program_has_a_location_in_its_source():
    """The corpus's and the fuzzer's programs: each operation, its binders' yields, the consts and tables, the return and
    the program's own and the module's, ends in a location in a file of the program, at a line and a column of its
    text."""
    programs, _ = printable()
    assert len(programs) >= 237
    for name, text, prog, _ in programs:
        ops = located(text)
        assert len(ops) >= 2, name
        for head, location in ops:
            for file, line, col in positions(location):
                source = prog.sources.get(file)
                assert source is not None, (name, file, head)
                lines = source.split('\n')
                assert 1 <= line <= len(lines) and 1 <= col <= len(lines[line - 1]) + 1, (name, head, location)


def test_a_comprehension_is_located_at_its_own_brackets():
    """Not at the program: a comprehension written in the source, in the program or in a definition's body, begins at its
    `[|`; one from a definition of the standard library is placed in that library's text."""
    checked = 0
    for name, text, prog, _ in printable()[0]:
        for head, location in located(text):
            if ' = marble.comp ' not in head:
                continue
            file, line, col = positions(location)[0]
            at = prog.sources.get(file).split('\n')[line - 1][col - 1:]
            assert at.startswith('[|'), (name, head, location, at[:20])
            checked += 1
    assert checked > 400


EXPANDED = '''param N >= 1
const c
table t : Range 3 -> Value = (1, 2, 3)
def sq(e) = e @ e
def sqq(e) = sq(e) + sq(e)
type R = Range N
def D = [| c * [i == j] | i, j : R |]
sqq(D) + sq(sqq(D))
'''


def test_a_definitions_construct_has_a_call_site_location_with_the_chain_of_its_uses():
    """The location in the definition's body, and the uses that led to it, the outermost last."""
    text = core_mlir.program(marble.check_source(EXPANDED, 'x.mb'))
    ops = dict(located(text))
    # sq's body `e @ e` (4:13), used in sqq's body at 5:14, which is used at 8:1
    assert 'callsite("x.mb":4:13 at callsite("x.mb":5:14 at "x.mb":8:1))' in ops.values()
    # sqq's body (5:14) used at 8:1; and written in the main text, the result's add at 8:1 alone
    assert 'callsite("x.mb":5:14 at "x.mb":8:1)' in ops.values()
    assert any(v == 'callsite("x.mb":4:13 at "x.mb":8:10)' for v in ops.values())  # sq(...) used in the program's text
    assert ops[next(h for h in ops if h.strip().startswith('marble.return'))] == '"x.mb":8:1'
    assert ops[next(h for h in ops if h.strip().startswith('marble.const'))] == '"x.mb":2:1'
    assert ops[next(h for h in ops if h.strip().startswith('marble.table'))] == '"x.mb":3:1'


@needs_opt
def test_marble_opt_parses_the_locations_and_prints_them_back():
    """Each program of the corpus: --mlir-print-debuginfo prints the locations the front end printed (inline, aliases
    expanded), one for one, and the call-site chain of an expanded definition is the one written."""
    programs = [(name, text) for name, text, _, _ in printable()[0]]
    printed = opt(programs, '--mlir-print-debuginfo', '--mlir-print-local-scope')
    for (name, text), back in zip(programs, printed):
        want = [loc for _, loc in located(text)]
        # marble-opt prints the module and the program last, ending their regions: the same set of locations
        got = [loc for _, loc in located(back)]
        assert sorted(want) == sorted(got), name
    text = core_mlir.program(marble.check_source(EXPANDED, 'x.mb'))
    [back] = opt([('expanded', text)], '--mlir-print-debuginfo', '--mlir-print-local-scope')
    assert 'loc(callsite("x.mb":4:13 at callsite("x.mb":5:14 at "x.mb":8:1)))' in back


@needs_opt
def test_unfold_keeps_the_locations_of_every_program():
    """Every operation unfold builds has the location of one it rewrites: over the corpus, the locations after unfold are
    among those before."""
    programs = [(name, text) for name, text, _, _ in printable()[0]]
    before = opt(programs, '--mlir-print-debuginfo', '--mlir-print-local-scope')
    after = opt(programs, '--marble-unfold', '--mlir-print-debuginfo', '--mlir-print-local-scope')
    changed = 0
    for (name, _), b, a in zip(programs, before, after):
        known = {loc for _, loc in located(b)}
        assert {loc for _, loc in located(a)} <= known, name
        changed += 'marble.adjoint' in b or 'marble.transpose' in b
    assert changed >= 10  # programs unfold rewrote


@pytest.mark.catches('drop-locations')
@needs_opt
def test_normalization_keeps_the_locations_of_every_program():
    """Every operation of every normal form has a location in its program's source, among those of the
    operations it came from, and not only the program's own: a term imported carries its operation's location, and a
    rule's build the fused location of the terms it matched, with the rule's name. Fault `drop-locations`, a build at the
    program's location, fails it."""
    programs = [(name, text) for name, text, _, _ in printable()[0]]
    flags = ('--mlir-print-debuginfo', '--mlir-print-local-scope')
    before = opt(programs, '--marble-unfold', *flags)
    after = opt(programs, '--marble-unfold', '--marble-normalize', *flags)
    fused = 0
    for (name, _), b, a in zip(programs, before, after):
        sources = {p for head, loc in located(b) if head.strip() != '}' for p in positions(loc)}
        for head, loc in located(a):
            if head.strip() == '}':  # the program's own and the module's
                continue
            assert set(positions(loc)) & sources, (name, head, loc)
            fused += loc.startswith('fused<')
    assert fused >= 1000  # operations a rule built


SQUARES = ('param N >= 1\ndef sq(M) = M @ M\ndef K = [| [i <= j] | i, j : Range N |] kron [| i + j | i, j : Range 2 |]\n'
           'sq(sq(K))\n')


def test_a_normalization_refusal_is_at_the_terms_its_rule_matched():
    text = core_mlir.program(marble.check_source(SQUARES, 'sq.mb'))
    refusal = None
    for limit in range(1, 1024):
        try:
            compiler.normalize(text, {}, math.Budget(compilation_steps=limit))
        except compiler.CompilerError as error:
            message = str(error)
            first = message.splitlines()[0]
            if first.startswith('sq.mb:2:13: error:') and 'during normalization (`' in first:
                refusal = message
                break
        else:
            break
    assert refusal is not None
    assert 'compilation_steps' in refusal
    assert 'sq.mb:4:1: note: called from' in refusal


def test_a_lowered_budget_never_reaches_the_dev_check_of_the_termination_order():
    """The check of the order is dev-only, so a budget that a program lowers changes what it refuses, never what the
    check may read: at every budget below the least that normalizes the program (found here, from the build under
    test), the refusal is the normalization's, names compilation_steps, and is no fault."""
    text = core_mlir.program(marble.check_source(SQUARES, 'sq.mb'))

    def refusal(limit):
        try:
            compiler.normalize(text, {}, math.Budget(compilation_steps=limit))
        except compiler.CompilerError as error:
            return str(error)
        return None

    refusals = []
    for limit in range(1, math.Budget().compilation_steps):
        message = refusal(limit)
        if message is None:
            break
        refusals.append(message)
    assert refusals, 'the program normalizes at a budget of one step'
    for message in refusals:
        assert 'compilation_steps' in message and 'termination order' not in message, message
        assert not is_compiler_fault(message), message
    assert 'marble.program' in compiler.normalize(text, {})
    for bits in (8, 64):
        try:
            compiler.normalize(text, {}, math.Budget(number_bits=bits))
        except compiler.CompilerError as err:
            assert 'termination order' not in str(err), (bits, str(err)[:200])


@needs_opt
@needs_statistics
@pytest.mark.parametrize('source', [SQUARES, 'param N >= 1\n[| i * j + 1 | i, j : Range N |] @ [| [i <= j] | i, j : Range N |]\n'])
def test_fork_checks_do_not_raise_the_normalization_steps_needed(source):
    text = core_mlir.program(marble.check_source(source, 'b.mb'))

    def run(steps, fork_check):
        return subprocess.run([str(MARBLE_OPT), '--marble-unfold', f'--marble-normalize=fork-check={fork_check}',
                               '--mlir-pass-statistics', '--budget', f'compilation_steps={steps}', '-'],
                              input=text, capture_output=True, text=True, timeout=120)

    low, high = 0, math.Budget().compilation_steps
    assert run(low, 'false').returncode != 0
    assert run(high, 'false').returncode == 0
    while low + 1 < high:
        middle = (low + high) // 2
        result = run(middle, 'false')
        if result.returncode:
            assert 'compilation_steps' in result.stderr, result.stderr
            low = middle
        else:
            high = middle

    checked = run(high, 'true')
    assert checked.returncode == 0, checked.stderr
    assert 'marble.program' in checked.stdout
    assert re.search(r'[1-9][0-9]* +order-steps', checked.stderr), checked.stderr
    refused = run(low, 'true')
    assert refused.returncode != 0 and 'compilation_steps' in refused.stderr


TWO = ('param N >= 1\nparam n >= 1\n\n[| [(n + 1) * i == j] | i, j : Range N |] @ '
       '[| [i <= (n + 1) * j] * (i + j) ^ 2 | i, j : Range N |]\n')


def test_every_refusal_of_normalization_is_at_a_term():
    """Under a work budget too small, normalization refuses at the term whose question
    ran out, the import's writing as it reads included, and so does check_normal; never at the program (q.mb:1:1)."""
    text = core_mlir.program(marble.check_source(TWO, 'q.mb'))
    normal = compiler.normalize(text, {})  # printed without locations: its operations are at its own lines
    program_line = next(k for k, line in enumerate(normal.splitlines(), 1) if 'marble.program' in line)
    refused = 0
    for work in range(1, 400, 3):
        for run, program in ((lambda: compiler.normalize(text, {}, math.Budget(compilation_steps=work)), 'q.mb:1:1:'),
                             (lambda: compiler.check_normal(normal, math.Budget(compilation_steps=work)), f'<marble>:{program_line}:')):
            try:
                run()
            except compiler.CompilerError as err:
                first = str(err).splitlines()[0]
                if 'cannot normalize' not in first and 'not a normal form' not in first:
                    continue  # the reader's verifier, before normalization begins
                assert not first.startswith(program), (work, first)
                refused += 1
    assert refused >= 20  # budgets the sweep refused at


def test_a_program_without_definitions_has_no_call_site():
    text = core_mlir.program(marble.check_source('param N >= 1\n[| [i == j] | i, j : Range N |]\n', 'p.mb'))
    assert 'callsite' not in text and '#loc' not in text
    assert ' loc("p.mb":2:1)' in text


# ------------------------------------------------------------ a compiler diagnostic rendered at its source

@needs_opt
def test_a_compiler_error_is_rendered_at_its_source_with_the_chain_of_uses():
    """The text names @nope, which the program does not declare: the compiler's verifier reports it at the comprehension's
    location, a call-site in sq's expansion; the front end shows that source line with a caret and the uses, as for
    its own errors."""
    source = EXPANDED.replace('def D = [| c *', 'def D = [| c * c *')
    prog = marble.check_source(source, 'x.mb')
    prog.sources.add('x.mb', source)
    text = core_mlir.program(prog).replace('@c * @c', '@nope')
    with pytest.raises(compiler.CompilerError) as raised:
        compiler.verify(text)
    shown = render_compiler(str(raised.value), prog.sources)
    assert shown.splitlines()[0] == ("error[compiler]: 'marble.comp' op the body names @nope, which is not a declared "
                                     'const')
    assert shown == (
        "error[compiler]: 'marble.comp' op the body names @nope, which is not a declared const\n"
        '  --> x.mb:8:1\n'
        '   |\n'
        ' 8 | sqq(D) + sq(sqq(D))\n'
        '   | ^^^\n'
        '   |\n'
        '   = note: in the expansion of `sqq`, used here\n'
        '   = note: in the expansion of `sq`, used at x.mb:5:14\n'
        '   = note: in the expansion of `D`, used at x.mb:8:5\n'
        '   = note: the expression is at x.mb:7:9')


@needs_opt
def test_a_compiler_error_at_no_definition_is_rendered_at_its_construct():
    source = 'param N >= 1\nconst c\n[| c * [i == j] | i, j : Range N |]\n'
    prog = marble.check_source(source, 'p.mb')
    text = core_mlir.program(prog).replace('@c *', '@nope *')
    with pytest.raises(compiler.CompilerError) as raised:
        compiler.verify(text)
    assert render_compiler(str(raised.value), prog.sources) == (
        "error[compiler]: 'marble.comp' op the body names @nope, which is not a declared const\n"
        '  --> p.mb:3:1\n'
        '   |\n'
        ' 3 | [| c * [i == j] | i, j : Range N |]\n'
        '   | ^^')


@needs_opt
def test_the_command_shows_a_compiler_error_at_its_source(monkeypatch, capsys, tmp_path):
    """`marble reduce` renders the compiler's error as the front end renders its own: through the bindings, the error
    carries the locations `marble core` printed, so the command shows the source line and the chain."""
    path = tmp_path / 'q.mb'
    path.write_text(EXPANDED)
    real = compiler.normalize

    def corrupt(text, minima, *rest):
        return real(text.replace('@c *', '@nope *'), minima, *rest)
    monkeypatch.setattr(compiler, 'normalize', corrupt)
    assert main(['reduce', str(path)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error[compiler]: 'marble.comp' op the body names @nope")
    assert f'--> {path}:8:1' in err and ' 8 | sqq(D) + sq(sqq(D))\n' in err
    assert f'= note: in the expansion of `D`, used at {path}:8:5' in err
