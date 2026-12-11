"""A message says what the user needs in a length that does not depend on the size of a number in the program. A number
of more than 40 digits is written by its first ten digits, its last ten and its count of digits
(`3980276840...3406309376 (6021 digits)`), or, where the message is about a type and has it as the program wrote it,
as written (`Range (2^20000)`); a number of at most 40 digits (2^130 has 40) is written in full, as before. A table over
`Range (2^20000)` once said it needs a 6,021-digit number of entries, twice.

Each site below is a message of the front end (an error, a warning, a refusal, the report of `check` and `ranges`, a line
of the compile trace) that writes a number of the program, with a program that makes that number 2^k. At 2^10000 and at
2^20000 (3,011 and 6,021 digits) the text has no run of more than 40 digits and names every number it is about
recoverably; from the one to the other its length grows by at most a character for each shortened number (its count of
digits gains at most a digit); at 2^130 it holds the line the front end wrote before. The compiler's own messages and
the programs' text (`marble core`, `marble reduce`, and the trace's stages that print them) are not the front end's to
shorten."""
import contextlib
import io
import json
import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import pytest

import marble_quantum as marble
from marble_quantum.cli import main
from marble_quantum.diagnostics import MarbleError, Sources, render

# The most digits a message writes a number in full with (the bound these tests state), the digits a longer one keeps at
# each end, and the exponents of the programs' 2^k: the longest number written in full, and two long ones.
MOST_DIGITS_IN_FULL = 40
DIGITS_KEPT_AT_EACH_END = 10
TODAY = 130
LONG = (10_000, 20_000)
SHORTENED = re.compile(r'(-?)(\d+)\.\.\.(\d+) \((\d+) digits\)')


def command(*words: str) -> Callable[[int], str]:
    """What `marble WORDS[0] p.mb WORDS[1:]` prints, to stdout and stderr, run in the current folder, {k} in a word
    the exponent of the program's 2^k."""
    def run(k: int) -> str:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            main([words[0], 'p.mb', *(word.format(k=k) for word in words[1:])])
        return out.getvalue() + err.getvalue()
    return run


def warnings(k: int) -> str:
    """Every warning of p.mb, rendered (marble.analysis.warnings; `check` prints only `never` warnings)."""
    from marble_quantum.analysis.warnings import find_warnings
    sources = Sources()
    prog = marble.check_file('p.mb', (), sources)
    return '\n'.join(render(w, sources) for w in find_warnings(prog))


def grid(k: int) -> str:
    """The refusal of the denotation's grid of p.mb's entry over its row and column (the range tests' grid)."""
    from marble_quantum.semantics.denotation import Evaluator
    sources = Sources()
    prog = marble.check_file('p.mb', (), sources)
    evaluator = Evaluator(prog, {}, {})
    evaluator.setup()
    try:
        evaluator.grid(prog.result.body.operand, {'i': prog.result.row_type, 'j': prog.result.col_type})
    except MarbleError as err:
        return render(err, sources)
    return ''


def trace(k: int) -> str:
    """The compile trace of p.mb, but the lines that print the text the compiler reads and returns (stage 4, the typed
    core, and stage 6, the reduced form), which hold every number in full."""
    text = command('compile', '--trace', '--no-lower', '-o', 'out')(k)
    kept, stage = [], 0
    for line in text.split('\n'):
        heading = re.match(r'(\d+)\. ', line)
        stage = int(heading[1]) if heading else stage
        if not (stage in (4, 6) and line.startswith('    ')):
            kept.append(line)
    return '\n'.join(kept)


def frontier_lines(k: int) -> str:
    """The lines of the compile trace that give each frontier member's α and its counts at the size (the compiler's
    own sentences around them, as an unfinished attempt's reason, are not the front end's)."""
    text = command('compile', '--trace', '--no-lower', '-o', 'out')(k)
    return '\n'.join(line for line in text.split('\n') if re.match(r'    (α = |at |not efficient)', line))


def frontier_values(k: int) -> tuple:
    """The first frontier member's R at the size and the numerator of its α, in full, from the report the compiler
    wrote beside the trace."""
    member = json.loads(Path('out/report.json').read_text())['frontier'][0]
    alpha = re.fullmatch(r'(\d+)/\d+', member['alpha']['expression'])
    return (int(member['r']['at'][0]),) + ((int(alpha[1]),) if alpha else ())


@dataclass(frozen=True)
class Site:
    """A message that writes a number of the program. `program` makes the number 2^k ({k}, and {k1} for k + 1);
    `numbers(k)` are the numbers the text names at 2^k, each an int or the text of a type as the program wrote it;
    `today` is the text's line that holds them at 2^today_exponent, where each has at most 40 digits, as the front end
    wrote it before."""
    where: str
    program: str
    run: Callable[[int], str]
    numbers: Callable[[int], tuple]
    today: str
    today_exponent: int = TODAY

    def text(self, k: int) -> str:
        Path('p.mb').write_text(self.program.format(k=k, k1=k + 1))
        return self.run(k)


GIVEN = 'def F(N) = [| 1 | i, j : Range N |]\n'
# the trace's frontier member at 2^60, whose R has 37 digits
TODAY_FRONTIER = ('    α = 115292150460684697600/101\n    at its one size: α = 1.141506440e+18, T = 0, '
                  'R = 1329227995784915872903807060280344576, qubits = 121: priced upper bounds '
                  '(the circuit as built has at most this T + R and these qubits)')
SITES = [
    Site('types/check.py: table-length, the index type as written and the count',
         'table t : Range (2^{k}) -> Value = (1, 2, 3)\n[| t[i] | i, j : Range 2 |]\n', command('check'),
         lambda k: (2 ** k, f'`Range (2^{k})`'),
         'error[table-length]: table `t` on `Range 1361129467683753853853498429727072845824` needs '
         '1361129467683753853853498429727072845824 entries, one per value, but lists 3'),
    Site('types/check.py: table-size, the label of a table that grows with a parameter',
         'param n\ntable t : Range (n + 2^{k}) -> Value = (1, 2, 3)\n[| t[i] | i, j : Range 2 |]\n', command('check'),
         lambda k: (f'`Range (n + 2^{k})`',),
         '^^^^^^^^^^^^^^^^^ one entry per value of `Range (n + 1361129467683753853853498429727072845824)`'),
    Site('types/operators.py: the types of a matrix product',
         '[| 1 | i : Range (2^{k}), j : Range 2 |] @ [| 1 | i : Range 3, j : Range 2 |]\n', command('check'),
         lambda k: (2 ** k,),
         'error[type]: matrix product of `Range 1361129467683753853853498429727072845824 <- Range 2` and `Range 3 <- '
         'Range 2`: the column type `Range 2` of the left factor differs from the row type `Range 3` of the right factor'),
    Site('types/operators.py: the types of a matrix sum',
         '[| 1 | i, j : Range (2^{k}) |] + [| 1 | i, j : Range 2 |]\n', command('check'),
         lambda k: (2 ** k,),
         'error[type]: matrix sum needs operands of the same type: `Range 1361129467683753853853498429727072845824 <- '
         'Range 1361129467683753853853498429727072845824` and `Range 2 <- Range 2`'),
    Site('types/program.py: a matrix type described in a message',
         '[| [| 1 | i, j : Range (2^{k}) |] | i, j : Range 2 |]\n', command('check'),
         lambda k: (2 ** k,),
         'error[type]: the body of a comprehension must be a Value, but it is a matrix `Range '
         '1361129467683753853853498429727072845824 <- Range 1361129467683753853853498429727072845824`'),
    Site('types/operators.py: the note of a size given through a definition\'s argument',
         GIVEN + 'F(2^{k}) + [| 1 | i, j : Range 2 |]\n', command('check'),
         lambda k: (2 ** k,),
         "= note: `N` is a parameter: `F(2^130)` at p.mb:2:1 gives its size, 1361129467683753853853498429727072845824, "
         "through a definition's argument"),
    Site('cli_report.py and types/domain.py: the type and the domain `check` prints',
         'param n\n[| 1 | i, j : Range (n - 2^{k}) |]\n', command('check'),
         lambda k: (2 ** k, 2 ** k + 1),
         'type: Range (n - 1361129467683753853853498429727072845824) <- Range (n - 1361129467683753853853498429727072845824)'
         '\ndomain: n >= 1361129467683753853853498429727072845825'),
    Site('types/domain.py: an empty domain',
         'param n\n[| 1 | i : Range (n - 2^{k}), j : Range (2^{k} - n) |]\n', command('check'),
         lambda k: (2 ** k,),
         "error[domain]: the program's domain is empty: no parameter value satisfies every constraint, `Range (n - "
         "2^130)` needs n - 1361129467683753853853498429727072845824 >= 1, `Range (2^130 - n)` needs "
         "1361129467683753853853498429727072845824 - n >= 1"),
    Site('types/domain.py: a target outside the domain',
         'param n\n[| 1 | i, j : Range (n - 2^{k}) |]\n', command('eval', '-p', 'n=5'),
         lambda k: (2 ** k,),
         "error[domain]: n = 5 is outside the program's domain: `Range (n - 2^130)` needs n - "
         "1361129467683753853853498429727072845824 >= 1"),
    Site('types/domain.py: a target outside the domain beside a given size',
         'param m\ndef F(N) = [| 1 | i : Range N, j : Range (m - N) |]\nF(2^{k})\n',
         command('compile', '-p', 'm=5', '-o', 'out'),
         lambda k: (2 ** k,),
         "error[domain]: N = 1361129467683753853853498429727072845824, m = 5 are outside the program's domain: "
         "`Range (m - N)` needs 0 - N + m >= 1"),
    Site('types/check.py: a given size outside the domain',
         'def F(N) = [| 1 | i : Range N, j : Range (2^{k} - N) |]\nF(2^{k1})\n', command('check'),
         lambda k: (2 ** (k + 1), 2 ** k),
         "error[domain]: `F(2^131)` gives N = 2722258935367507707706996859454145691648, outside the program's domain: "
         "`Range (2^130 - N)` needs 1361129467683753853853498429727072845824 - N >= 1"),
    Site('types/check.py: the least value that makes an exponent natural',
         'param n\ntable t : Range 1 -> Index = (2^(n - 2^{k}))\n[| t[0] | i, j : Range 2 |]\n', command('check'),
         lambda k: (2 ** k,),
         'error[type]: an entry of the Index table `t` holds a power whose exponent is not proved at least 0 on the '
         'domain; `param n >= 1361129467683753853853498429727072845824` gives it'),
    Site('types/sizes.py: a negative exponent of a size',
         '[| 1 | i, j : Range (2^(0 - 2^{k})) |]\n', command('check'),
         lambda k: (-2 ** k,),
         'error[type]: a size has a negative exponent, -1361129467683753853853498429727072845824: c^m needs m >= 0'),
    Site('cli_report.py: a given size, as `check` prints it',
         GIVEN + 'F(2^{k})\n', command('check'),
         lambda k: (2 ** k,),
         'given: N = 1361129467683753853853498429727072845824 by `F(2^130)` at p.mb:2:1'),
    Site('cli_report.py: a value given to a parameter whose size the program gives',
         GIVEN + 'F(2^{k})\n', command('eval', '-p', 'N=3'),
         lambda k: (2 ** k,),
         'error[usage]: -p cannot set `N`: the program gives its size, N = 1361129467683753853853498429727072845824, '
         'by `F(2^130)` at p.mb:2:1; change it there, or write `param N` in its place'),
    Site('semantics/denotation_matrix.py and diagnostics.py: a matrix too large to evaluate, and the amount used',
         '[| 1 | i : Range (2^{k}), j : Range 1 |]\n', command('eval'),
         lambda k: (2 ** k,),
         'error[too-large]: this matrix is 1361129467683753853853498429727072845824 x 1; the denotation refuses '
         'matrices with more than 256 rows or columns; choose a smaller size [out of a resource: dimension: used '
         '1361129467683753853853498429727072845824, allowed 256]'),
    Site('semantics/matrix_traversal.py: a sum over too many values',
         '[| sum x : Range (2^{k}). 1 | i, j : Range 1 |]\n', command('eval'),
         lambda k: (2 ** k,),
         'error[too-large]: this `sum` ranges over 1361129467683753853853498429727072845824 values; the denotation is '
         'for testing at small sizes [out of a resource: values: used 1361129467683753853853498429727072845824, '
         'allowed 65536]'),
    Site('semantics/denotation.py: a grid too large for the range tests',
         '[| i | i : Range (2^{k}), j : Range 2 |]\n', grid,
         lambda k: (2 ** k,),
         'error[too-large]: the variables of this expression take 1361129467683753853853498429727072845824 values '
         'together; the denotation is for testing at small sizes [out of a resource: grid: used '
         '1361129467683753853853498429727072845824, allowed 4194304]'),
    Site('analysis/warning_checks.py and analysis/ranges.py: the range in a warning',
         '[| 1 / (i * 2^{k}) | i, j : Range 2 |]\n', warnings,
         lambda k: (2 ** k,),
         'warning[zero]: this division is not guarded, and its argument may be 0 (the range of the converted Index is '
         '[0, 1361129467683753853853498429727072845824]); s / 0 = 0. Guard it, as in [i != j] / (i - j)'),
    Site('cli.py: the range `ranges` prints',
         '[| 1 | i, j : Range 2 |]\n', command('ranges', '-e', 'i * 2^{k}'),
         lambda k: (2 ** k,),
         'expression: i * 2^130\n  i : Range 2\ndomain: no constraint\nrange: [0, 1361129467683753853853498429727072845824]'),
    Site('cli.py: the types and the range `ranges` prints',
         '[| 1 | i, j : Range (2^{k}) |]\n', command('ranges', '-e', 'i'),
         lambda k: (2 ** k, 2 ** k - 1),
         '  i : Range 1361129467683753853853498429727072845824\ndomain: no constraint\n'
         'range: [0, 1361129467683753853853498429727072845823]'),
    Site('trace_stages.py and cli_compile.py: the sizes, the cut and the given sizes of the compile trace',
         GIVEN + 'F(2^{k})\n', trace,
         lambda k: (2 ** k,),
         'Stages 1 to 9 are symbolic in the parameters: one result for every size in the cut domain (N ≥ '
         '1361129467683753853853498429727072845824). Stages 10 and 11 build a circuit at each target size, given by the '
         'program (N = 1361129467683753853853498429727072845824 by `F(2^130)` at p.mb:2:1) or by -p: N = '
         '1361129467683753853853498429727072845824.'),
    Site('trace.py and trace_stages.py: a frontier member\'s α and counts in the compile trace',
         '[| ((137 * i * i + 59 * j + 11) mod 101) / 101 | i, j : Range (2^{k}) |]\n', frontier_lines,
         frontier_values, TODAY_FRONTIER, today_exponent=60),
]


def recovered(text: str, number) -> bool:
    """Whether `text` names `number`: a type as the program wrote it, verbatim; an int of at most 40 digits, in full;
    a longer one, by a shortened form whose sign, first and last ten digits and count of digits are its own."""
    if isinstance(number, str) or len(str(abs(number))) <= MOST_DIGITS_IN_FULL:
        return str(number) in text
    digits = str(abs(number))
    want = ('-' if number < 0 else '', digits[:DIGITS_KEPT_AT_EACH_END], digits[-DIGITS_KEPT_AT_EACH_END:],
            str(len(digits)))
    return want in SHORTENED.findall(text)


def longest_digit_run(text: str) -> int:
    return max((len(run) for run in re.findall(r'\d+', text)), default=0)


@pytest.mark.parametrize('site', SITES, ids=lambda site: site.where)
def test_a_message_names_a_long_number_in_a_length_that_does_not_grow_with_it(site, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    texts = []
    for k in LONG:
        text = site.text(k)
        assert longest_digit_run(text) <= MOST_DIGITS_IN_FULL, (k, text[:2000])
        missing = [str(n)[:50] for n in site.numbers(k) if not recovered(text, n)]
        assert not missing, (k, missing, text[:2000])
        texts.append(text)
    assert len(texts[1]) - len(texts[0]) <= len(SHORTENED.findall(texts[1])), texts


@pytest.mark.parametrize('site', SITES, ids=lambda site: site.where)
def test_a_number_of_at_most_40_digits_is_written_as_before(site, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    text = site.text(site.today_exponent)
    assert site.today in text, text
    assert all(str(n) in text for n in site.numbers(site.today_exponent) if isinstance(n, int))


# ---------------------------------------------------------------- the owner: marble.diagnostics.number_in_message

def test_a_number_is_written_in_full_up_to_40_digits_and_shortened_past():
    from marble_quantum import limits
    from marble_quantum.diagnostics import number_in_message
    assert (limits.MOST_DIGITS_IN_FULL, limits.DIGITS_KEPT_AT_EACH_END) == (MOST_DIGITS_IN_FULL, DIGITS_KEPT_AT_EACH_END)
    assert number_in_message(10 ** 40 - 1) == '9' * 40
    assert number_in_message(10 ** 40) == '1000000000...0000000000 (41 digits)'
    assert number_in_message(-10 ** 40 - 7) == '-1000000000...0000000007 (41 digits)'
    assert number_in_message(2 ** 20000) == '3980276840...3406309376 (6021 digits)'
    assert number_in_message(Fraction(10 ** 40, 3)) == '1000000000...0000000000 (41 digits)/3'
    for value in (0, 7, -7, 2 ** 64, Fraction(-1, 3), Fraction(2 ** 100, 3 ** 50)):
        assert number_in_message(value) == str(value)


def test_a_shortened_number_is_recovered_from_its_text():
    from marble_quantum.diagnostics import number_in_message
    generator = random.Random(20261118)
    for _ in range(200):
        value = generator.randrange(10 ** MOST_DIGITS_IN_FULL, 10 ** 300) * generator.choice((1, -1))
        text = number_in_message(value)
        assert len(text) <= MOST_DIGITS_IN_FULL and recovered(text, value), (value, text)


def test_the_numbers_of_a_size_or_type_text_are_shortened_and_its_names_kept():
    from marble_quantum.diagnostics import shorten_long_numbers
    long, name = str(2 ** 200), 'x' + '1' * 50
    assert shorten_long_numbers(f'Range ({name} - {long})') == f'Range ({name} - 1606938044...2835301376 (61 digits))'
    assert shorten_long_numbers(f'ceil(log2(n + {long}))') == 'ceil(log2(n + 1606938044...2835301376 (61 digits)))'
    for text in ('Range (n - 1361129467683753853853498429727072845824)', 'Qubits (2 * L * L)', '{x : Range 4 | ...}'):
        assert shorten_long_numbers(text) == text


def test_the_text_of_a_program_keeps_every_number_in_full(tmp_path, monkeypatch):
    # what the compiler reads and what re-parses is no message: `marble parse`, `marble core` and a type's text
    monkeypatch.chdir(tmp_path)
    Path('p.mb').write_text('param n\n[| 1 | i : Range (n - 2^200), j : Range (2^200) |]\n')
    full = str(2 ** 200)
    assert full in command('core')(200) and '2^200' in command('parse')(200)
    row, column = marble.check_file('p.mb').result_type.out, marble.check_file('p.mb').result_type.inp
    assert marble.show_type(column) == f'Range {full}' and full in marble.show_type(row)
    assert marble.show_type(marble.type_from_text(marble.show_type(row))) == marble.show_type(row)


def test_no_message_about_a_program_of_the_corpora_writes_a_number_past_40_digits():
    # each program of the repository, checked as `check` checks it: its type, its domain, the sizes it gives, its
    # warnings and any error, rendered, but the lines of the program that a diagnostic quotes (the user's own text)
    from marble_quantum.analysis.warnings import find_warnings
    from marble_quantum.cli_report import typed
    root = Path(__file__).resolve().parents[2]
    programs = sorted(p for folder in ('tests', 'eval/programs', 'frontend/tests') for p in (root / folder).rglob('*.mb'))
    assert len(programs) > 900
    for path in programs:
        sources = Sources()
        try:
            prog = marble.check_file(path, (), sources)
            text = typed(prog) + '\n'.join(render(w, sources) for w in find_warnings(prog))
        except MarbleError as err:
            text = render(err, sources)
        said = '\n'.join(line for line in text.split('\n') if not re.match(r' *\d* \|', line))
        assert longest_digit_run(said) <= MOST_DIGITS_IN_FULL, (path, said[:2000])
