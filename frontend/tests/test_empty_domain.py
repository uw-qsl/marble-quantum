"""A program whose domain is empty is error[domain] at `check`: no parameter value
satisfies its constraints, so there is nothing to compute, and the message names the constraints that leave none. The
first case is in tests/programs/fuzz-regressions/."""
import pytest

import marble_quantum as marble
from marble_quantum.cli import main
from marble_quantum.diagnostics import MarbleError


def refused(source: str) -> MarbleError:
    with pytest.raises(MarbleError) as e:
        marble.check_source(source, '<empty>')
    assert e.value.code == 'domain'
    return e.value


@pytest.mark.parametrize('source, named', [
    # -2n is below 1 at every n
    ('param n\n[| 1 | i : Range 2, j : Range (n - n * 3) |]\n', ['`Range (n - n * 3)` needs 0 - 2 * n >= 1']),
    ('param n\n[| 1 | i : Range 2, j : Range (n - 3 * n) |]\n', ['`Range (n - 3 * n)` needs 0 - 2 * n >= 1']),
    # a `param` bound and a size that exclude each other
    ('param n >= 5\n[| 1 | i : Range (5 - n), j : Range 2 |]\n',
     ['`Range (5 - n)` needs 5 - n >= 1', '`param n >= 5` needs n >= 5']),
    ('param n >= 1\n[| 1 | i : Range (1 - n), j : Range 2 |]\n', ['`Range (1 - n)` needs 1 - n >= 1']),
    # two parameters: only m is constrained out
    ('param n\nparam m\n[| 1 | i : Range (n - m - n - m), j : Range 2 |]\n', ['`Range (n - m - n - m)` needs 0 - 2 * m >= 1']),
    # the size in a library's type, and under a definition
    ('param n >= 3\ndef Z = [| 1 | i, j : Range (2 - n) |]\nZ\n', ['`Range (2 - n)` needs 2 - n >= 1']),
    # a Qubits size, a sum's range
    ('param n\nsum k : Range (n - 2 * n). [| 1 | i, j : Range 2 |]\n', ['`Range (n - 2 * n)` needs 0 - n >= 1']),
])
def test_an_empty_domain_is_error_domain_naming_its_constraints(source, named):
    e = refused(source)
    assert e.message.startswith("the program's domain is empty: no parameter value satisfies every constraint, ")
    for text in named:
        assert text in e.message
    assert e.span is not None  # where the first of them is written


@pytest.mark.parametrize('source, minima', [
    ('param n >= 2\n[| 1 | i : Range (n - 1), j : Range 2 |]\n', {'n': 2}),
    ('param n\n[| 1 | i : Range (n - 3), j : Range 2 |]\n', {'n': 4}),
    ('param n >= 5\n[| 1 | i : Range (n - 4), j : Range 2 |]\n', {'n': 5}),
    ('param n\n[| 1 | i : Range (n * n - 3 * n - 2), j : Range 2 |]\n', {'n': 4}),
    ('param n\nparam m\n[| 1 | i : Range (n - m), j : Range 2 |]\n', {}),  # some values have n > m: a constraint, not empty
    ('param n >= 0\n[| 1 | i : Range (n + 1), j : Range 2 |]\n', {}),
])
def test_a_domain_with_a_value_is_still_accepted(source, minima):
    domain = marble.check_source(source, '<ok>').domain()
    assert not domain.empty
    assert {p: k for p, k in domain.minima.items() if k > 0} == minima


def test_the_constant_cases_keep_their_own_error():
    """A size that is a constant below its minimum is error[type] (no parameter value could fix it), as before."""
    with pytest.raises(MarbleError) as e:
        marble.check_source('[| 1 | i : Range (1 - 1), j : Range 2 |]\n')
    assert e.value.code == 'type'


def test_the_command_line_reports_it(capsys, tmp_path):
    (tmp_path / 'p.mb').write_text('param n >= 5\n[| 1 | i : Range (5 - n), j : Range 2 |]\n')
    assert main(['check', str(tmp_path / 'p.mb')]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error[domain]: the program's domain is empty") and 'p.mb:2' in err
