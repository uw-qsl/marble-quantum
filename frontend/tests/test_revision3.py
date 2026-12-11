"""Ranges of powers e^k, and `warning[zero]` read through
a power; and `check` on high powers at the default recursion limit (F01-F03).
"""
import subprocess
import sys

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum.analysis.ranges import Interval
from marble_quantum.analysis.scoped import range_in_program
from marble_quantum.types.decide import Unknown
from marble_quantum.analysis.warnings import find_warnings
from marble_quantum.cli import main
from marble_quantum.diagnostics import MarbleError
from marble_quantum.semantics.denotation import Evaluator
from marble_quantum.syntax import core as C
from marble_quantum.types.sizes import parameter_size
from helpers import PROGRAMS, ROOT

N = parameter_size('N')
PROGRAM = 'param N\n[| 1 | i, j : Range N |]\n'


def rng(expr: str, decls: str = 'param N\n'):
    return range_in_program(decls + '[| 1 | i, j : Range N |]\n', '<t>', expr).range


def same(r, lo, hi) -> bool:
    return isinstance(r, Interval) and r.lower - lo == 0 and r.upper - hi == 0


def warnings_of(body: str) -> list:
    return [w.code for w in find_warnings(marble.check_source(f'param N\n[| {body} | i, j : Range N |]\n'))]


# ---------------------------------------------------------------- the table of powers

def test_division_by_a_square_that_may_be_zero_warns():
    assert warnings_of('1 / (i - 2)^2') == ['zero']


def test_guarded_division_by_a_square_does_not_warn():
    assert warnings_of('[i != 2] / (i - 2)^2') == []


@pytest.mark.parametrize('expr,lo,hi', [
    ('(i - j)^2', 0, (N - 1) ** 2),
    ('(i + 1)^3', 1, N ** 3),
    ('(i - N)^2', 1, N ** 2),          # ours: an even power of a range entirely below 0, [-N, -1], gives [hi^2, lo^2]
])
def test_ranges_of_powers(expr, lo, hi):
    assert same(rng(expr), lo, hi)


def test_range_of_a_power_whose_case_is_not_decided():
    # i - 2 lies in [-2, N - 3], and the sign of N - 3 is not decided for N >= 1
    assert rng('(i - 2)^2') is Unknown


@pytest.mark.parametrize('expr,want', [
    ('(i - j)^2', 'range: [0, N * N - 2 * N + 1]'),
    ('(i + 1)^3', 'range: [1, N * N * N]'),
    ('(i - 2)^2', 'range: unknown'),
    ('(i - N)^2', 'range: [1, N * N]'),
])
def test_ranges_command(expr, want, tmp_path, capsys):
    f = tmp_path / 'p.mb'
    f.write_text(PROGRAM)
    assert main(['ranges', str(f), '-e', expr]) == 0
    assert want in capsys.readouterr().out.splitlines()


# ---------------------------------------------------------------- the rule's other cases

def test_odd_powers_keep_their_order():
    assert same(rng('(i - N)^3'), -N ** 3, -1)
    assert same(rng('(i - j)^3'), -(N - 1) ** 3, (N - 1) ** 3)


def test_even_power_across_zero_takes_the_larger_end():
    assert same(rng('(i - N + 1)^2'), 0, (N - 1) ** 2)   # [1 - N, 0]: the case hi <= 0
    assert same(rng('(2 * i - N)^2', 'param N >= 2\n'), 0, N ** 2)  # [-N, N - 2]: max(N^2, (N - 2)^2) = N^2
    assert same(rng('((i - j)^2)^3'), 0, (N - 1) ** 6)
    assert same(rng('(i - 3)^2', 'param N >= 7\n'), 0, (N - 4) ** 2)  # [-3, N - 4], and (N - 4)^2 >= 9 for N >= 7


def test_undecided_cases_are_unknown():
    assert rng('(i - 3)^2', 'param N >= 4\n') is Unknown     # [-3, N - 4]: max(9, (N - 4)^2) depends on N
    assert rng('(2 * i - N)^2') is Unknown                     # [-N, N - 2]: N - 2 < 0 at N = 1 only


def test_powers_that_stay_unknown():
    assert rng('i^j') is Unknown                 # no literal exponent, and a base that is not a literal
    assert rng('(i - 1)^0') is Unknown           # k must be positive
    assert rng('(i - j)^(1 + 1)') is Unknown     # k must be a literal


def test_earlier_power_rules_are_unchanged():
    assert same(rng('(-1)^2'), -1, 1)
    assert same(rng('2^i'), 1, 2 ** (N - 1))
    assert same(rng('N^2', 'param N >= 1\n'), N ** 2, N ** 2)


POWERS = ['(i - j)^2', '(i + 1)^3', '(i - N)^2', '(i - N)^3', '(i - j)^3', '((i - j)^2)^3', '(i - N + 1)^2',
          '(j - i)^4']
# Exercise the same signed symbolic ends with both parities and wider powers.
POWERS += [f'({base})^{exponent}' for base in ('i - j', 'i - N') for exponent in (5, 64)]


@pytest.mark.parametrize('expr', POWERS)
def test_ranges_of_powers_are_sound(expr):
    """Every value at N = 1..6 lies in the range, and both ends are reached."""
    r = rng(expr)
    assert isinstance(r, Interval), expr
    prog = marble.check_source(f'param N\n[| [{expr} == 0] | i, j : Range N |]\n')
    e = prog.result.body.cond.left
    for size in range(1, 7):
        ev = Evaluator(prog, {'N': size}, {})
        ev.setup()
        names = sorted(C.free_vars(e))
        values = {int(v) for v in np.asarray(ev.grid(e, {x: prog.result.row_type for x in names})).ravel()}
        lo, hi = r.at_parameters({'N': size}).lower, r.at_parameters({'N': size}).upper
        assert min(values) == lo and max(values) == hi, (expr, size, sorted(values), lo, hi)


# ---------------------------------------------------------------- warning[zero] through a power

@pytest.mark.parametrize('body', ['1 / (i - 2)^2', '1 / (i - j)^2', 'log((i - 2)^2)', '1 / ((i - 2)^2)^3',
                                  '1 / (3 * (i - j)^2)', '1 / ((i - 2) * 0.5)^2', '1 / (i - 2)^3'])
def test_zero_reads_a_power_through_its_base(body):
    assert warnings_of(body) == ['zero'], body


@pytest.mark.parametrize('body', ['[i != 2] / (i - 2)^2', '[i != j] / (i - j)^2', 'if i == j then 0 else 1 / (i - j)^4',
                                  '1 / (i + 1)^2', '[i != j] / ((i - j) * 0.5)^2', '1 / (i - 2)^(1 + 1)'])
def test_zero_through_a_power_respects_guards_and_literals(body):
    # the last: (1 + 1) is not a literal, so the power is not read through, and its own range is unknown
    assert warnings_of(body) == [], body


def test_zero_message_names_the_base():
    ws = find_warnings(marble.check_source('param N\n[| 1 / (i - 2)^2 | i, j : Range N |]\n'))
    assert len(ws) == 1 and 'power' in ws[0].message and '[-2, N - 3]' in ws[0].message


CHECK = r'''
import sys
sys.path.insert(0, sys.argv[1])
from marble_quantum.cli import main
from marble_quantum.diagnostics import MarbleError
sys.setrecursionlimit(int(sys.argv[3]))
sys.exit(main(['check', sys.argv[2]]))
'''


@pytest.mark.parametrize('name', ['F01_power_200', 'F02_power_1000', 'F03_power_bivariate'])
def test_the_decider_on_high_powers(name):
    """`check` (types, domain and warnings) at the default recursion limit. Its time is not asserted: the front end's
    decider is marble_math's, under its work meter."""
    res = subprocess.run([sys.executable, '-c', CHECK, str(ROOT), str(PROGRAMS / 'revision4' / f'{name}.mb'), '1000'],
                         capture_output=True, timeout=120)
    assert res.returncode == 0, res.stderr.decode()[-2000:]


RANGE_POWERS = PROGRAMS / 'revision4' / 'F04_range_powers.mb'


@pytest.mark.parametrize('offset', [2, 3, 5])
@pytest.mark.parametrize('exponent', [2, 64, 10**6])
def test_undecided_power_spends_no_work_raising_ends(monkeypatch, offset, exponent):
    from marble_quantum.types.size import Size
    powers = []
    original = Size.__pow__

    def record_power(base, exponent):
        powers.append(exponent)
        return original(base, exponent)

    monkeypatch.setattr(Size, '__pow__', record_power)
    expression = f'centered_power(i, {offset}, {exponent})'
    assert range_in_program(RANGE_POWERS.read_text(), str(RANGE_POWERS), expression).range is Unknown
    assert powers == []


@pytest.mark.parametrize('exponent', [10**6, 2**32, 10**50])
def test_required_symbolic_power_refuses_at_the_power(exponent):
    expression = f'i^{exponent}'
    with pytest.raises(MarbleError) as caught:
        range_in_program(PROGRAM, '<program>', f'1 + {expression}')
    error = caught.value
    assert error.code == 'too-large' and error.site in ('math.nodes', 'math.exponent')
    assert error.span is not None and error.span.file == '<-e>'
    assert f'1 + {expression}'[error.span.start:error.span.end] == expression


@pytest.mark.parametrize('offset', [0, 2, 6])
@pytest.mark.parametrize('exponent', [2, 3, 4])
def test_literal_power_ends_are_attained(offset, exponent):
    result = range_in_program('[| 1 | i, j : Range 5 |]', '<program>', f'(i - {offset})^{exponent}').range
    values = [(i - offset)**exponent for i in range(5)]
    assert same(result, min(values), max(values))


@pytest.mark.parametrize('exponent', [2, 64, 10**6])
def test_even_power_uses_only_the_farther_end(monkeypatch, exponent):
    from marble_quantum.types.size import Size
    powers = []
    original = Size.__pow__

    def record_power(base, exponent):
        powers.append(base.text())
        return original(base, exponent)

    monkeypatch.setattr(Size, '__pow__', record_power)
    # i - j spans [1 - N, N - 1]. The two endpoint magnitudes are equal.
    # At large k the necessary binomial itself meets the nodes budget.
    try:
        result = rng(f'(i - j)^{exponent}')
    except MarbleError as error:
        assert error.site == 'math.nodes' and exponent == 10**6
    else:
        assert same(result, 0, original(N - 1, exponent))
    assert len(powers) == 1


def test_type_checking_a_large_polynomial_exponent_uses_the_same_budget():
    source = 'param N\n[| 2^((N - 1)^4294967296 - 1) | i, j : Range 2 |]'
    # The integer exponent is not known natural by form. A budget met by its
    # optional sign proof leaves this a number power.
    assert isinstance(marble.check_source(source).result.body, C.VPow)


@pytest.mark.parametrize('exponent', [2**32, 10**50])
def test_wide_literal_keeps_exact_constant_ends(exponent):
    result = range_in_program('[| 1 | i, j : Range 3 |]', '<t>', f'i^{exponent}').range
    assert result.lower == 0
    from marble_quantum.types.size import Size
    assert result.upper == Size.power(2, Size.from_value(exponent))
