"""A table indexed by a type with no axes (Unit, or a product of Units) has no index that could look its entry up, and
the compiler's tables are over one axis or more. The type check refuses such a table at its declaration, the index type
underlined, with advice that works: applied where the error points, the program checks and has the matrix it was written
for. The compiler's verifier refused these programs, with no advice (tests/programs/boundary/P13.mb). Tables with an
axis beside their Units check (tests/test_tables_without_axes.py compiles them)."""
import random
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

import marble_quantum as marble
from helpers import PROGRAMS, ROOT
from marble_quantum.diagnostics import MarbleError
from marble_quantum.types import rtypes

sys.path.insert(0, str(ROOT / 'tools'))
from fuzzing.normal_checks import normal_form  # noqa: E402
from fuzzing.programs import INDEX_TYPES_AROUND_UNIT, RandomPrograms  # noqa: E402

SQUARE = 'i, j : Range 2'


@dataclass(frozen=True)
class TableOverNoAxes:
    """A program whose table `w` is over a type with no axes; `entry`, the matrix's entries once the table is over
    Range 1 (an entry that reads the table reads its only value)."""
    source: str
    written: str  # the index type as the error should underline it
    entry: Callable[[int, int], complex]
    library: str = ''  # a library file beside the program, for a table declared there

    def checked(self, source: str, tmp_path: Path):
        if self.library:
            (tmp_path / 'units.mb').write_text(self.library)
        return marble.check_source(source, str(tmp_path / 'main.mb'), lib_dirs=[str(tmp_path)])


TABLES_OVER_NO_AXES = [
    TableOverNoAxes(f'table w : Unit -> Value = (5)\n[| 1 | {SQUARE} |]\n', 'Unit', lambda i, j: 1),
    TableOverNoAxes(f'table w : Unit -> Index = (3)\n[| w[0] + i | {SQUARE} |]\n', 'Unit', lambda i, j: 3 + i),
    TableOverNoAxes(f'table w : Unit * Unit -> Value = (1/2)\n[| w[0] * [i == j] | {SQUARE} |]\n', 'Unit * Unit',
                    lambda i, j: 0.5 * (i == j)),
    TableOverNoAxes(f'table w : (Unit * Unit) * Unit -> Value = (5)\n[| [i < j] | {SQUARE} |]\n',
                    '(Unit * Unit) * Unit', lambda i, j: i < j),
    TableOverNoAxes(f'table w : Unit * (Unit * Unit) -> Index = (2)\n[| w[0] * j | {SQUARE} |]\n',
                    'Unit * (Unit * Unit)', lambda i, j: 2 * j),
    # through a type's name: the error is at the name's definition, and at its use in the declaration
    TableOverNoAxes(f'type U = Unit\ntable w : U -> Value = (1/4)\n[| w[0] | {SQUARE} |]\n', 'Unit',
                    lambda i, j: 0.25),
    # a library's table at the type the use gives it: the error is at that type
    TableOverNoAxes('use units(Unit)\nM\n', 'Unit', lambda i, j: i == j,
                    library=f'library units(T)\ntable w : T -> Value = (5)\ndef M = [| [i == j] | {SQUARE} |]\n'),
]


def error_of(case: TableOverNoAxes, tmp_path: Path) -> tuple[MarbleError, str]:
    """The error the case's program gets, and the text of the file it points into."""
    with pytest.raises(MarbleError) as e:
        case.checked(case.source, tmp_path)
    err = e.value
    text = case.library if err.span.file.endswith('units.mb') else case.source
    return err, text


@pytest.mark.parametrize('case', TABLES_OVER_NO_AXES, ids=[c.source.split('\n')[0] for c in TABLES_OVER_NO_AXES])
def test_a_table_over_no_axes_is_refused_at_its_index_type(case, tmp_path):
    err, text = error_of(case, tmp_path)
    assert err.code == 'type', err.message
    assert 'table `w`' in err.message and 'which has no axes' in err.message, err.message
    assert text[err.span.start:err.span.end] == case.written, (err.span, err.message)


@pytest.mark.parametrize('case', TABLES_OVER_NO_AXES, ids=[c.source.split('\n')[0] for c in TABLES_OVER_NO_AXES])
def test_the_advice_applied_where_the_error_points_gives_the_intended_matrix(case, tmp_path):
    """Each quoted suggestion of the message and its help, written in place of the underlined type: one of them checks
    and has the matrix the program was written for."""
    err, text = error_of(case, tmp_path)
    assert not err.span.file.endswith('units.mb'), 'the error points into the library, which the user may not own'
    advice = ' '.join((err.message, *err.helps))
    for suggestion in re.findall(r'`([^`]+)`', advice):
        replaced = text[:err.span.start] + suggestion + text[err.span.end:]
        try:
            checked = case.checked(replaced, tmp_path)
        except MarbleError:
            continue
        matrix = marble.evaluate_with_doubles(checked, {}).matrix
        if np.allclose(matrix, [[case.entry(i, j) for j in range(2)] for i in range(2)]):
            break
    else:
        pytest.fail(f'no quoted suggestion gives the intended matrix: {advice}')


def test_no_axes_is_refused_before_the_count_of_entries():
    """Unit has one value, so two entries are one too many; but no number of entries makes the table readable, so the
    type is what the error is about."""
    with pytest.raises(MarbleError) as e:
        marble.check_source(f'table w : Unit -> Value = (5, 6)\n[| 1 | {SQUARE} |]\n')
    assert e.value.code == 'type' and 'which has no axes' in e.value.message


def test_the_boundary_program_that_showed_it_is_refused():
    with pytest.raises(MarbleError) as e:
        marble.check_file(PROGRAMS / 'boundary' / 'P13.mb')
    assert e.value.code == 'type' and 'which has no axes' in e.value.message


def test_the_fuzzer_writes_tables_around_unit_and_none_it_checks_fails_in_the_compiler():
    """The fuzzer's random programs declare tables over types around Unit. Those over no axes are refused by the type
    check; the others check, and the compiler reads them: its `normal` check raises a Finding on any compiler error
    that is not a refusal within a budget."""
    outcomes: dict[str, str] = {}
    generate = RandomPrograms()
    for k in range(1000):
        source = generate(random.Random(f'tables-around-unit/{k}'))
        written = next((t for t in INDEX_TYPES_AROUND_UNIT if f'table u : {t} ->' in source), None)
        if written is None or written in outcomes:
            continue
        try:
            checked = marble.check_source(source)
        except MarbleError as err:
            outcomes[written] = err.code
            continue
        normal_form(checked)
        outcomes[written] = 'checked'
        if len(outcomes) == len(INDEX_TYPES_AROUND_UNIT):
            break
    assert outcomes == {t: 'checked' if rtypes.axes(marble.type_from_text(t)) else 'type'
                        for t in INDEX_TYPES_AROUND_UNIT}
