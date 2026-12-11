"""The round trip translate(print(p)) == p over every program of tests/programs/corpus and eval/programs: each printed
as Python (marble.python.printer), imported, and translated back by the decorator, compared in the canonical form
(marble.python.python_form). MARBLE's text language does not change: a program whose round trip is not exact is pinned
here with its reason. The canonical form keeps the meaning: where MARBLE accepts the program, it accepts its canonical
form with the same type and domain."""
from fractions import Fraction
from pathlib import Path

import pytest

import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError, Sources
from marble_quantum.expand.defs import expand
from marble_quantum.python.printer import NoPythonForm
from marble_quantum.python.printer_programs import program_text
from marble_quantum.python.python_form import canonical
from marble_quantum.syntax.parser import parse_library, parse_program
from marble_quantum.types.check import check
from python_programs import library_of, load

ROOT = Path(__file__).resolve().parent.parent.parent
FILES = sorted([*(ROOT / 'tests' / 'programs' / 'corpus').glob('*.mb'), *(ROOT / 'eval' / 'programs').glob('*.mb')])

# Not programs: the parser refuses them (the corpus's parse errors, and a library file).
NOT_PROGRAMS = {'E05', 'E12', 'E16', 'E17', 'E22', 'E25', 'E26', 'hop', 'mod-as-call'}
# No Python form, and why (the printer's refusal).
NO_PYTHON_FORM = {
    'L20': 'a subset type has no Python form here',                     # a filter as a matrix axis is refused
    'fem_q4_elasticity_beam': 'a subset type has no Python form here',
    'syk_q4': 'is indexed by a type whose size is no literal',          # a Python list has its literal length
    'heisenberg_random_field': 'is indexed by a type whose size is no literal',
    'E01': 'is indexed by a type whose size is no literal',
    'E02': 'has 3 entries for 2 values',
    'L36': "a library's UseDecl has no Python form",                    # a library class holds methods only
    'E14': 'no library',                                                # the library does not exist
}
# Python reads what MARBLE refuses: the translation renames the name MARBLE would declare twice.
RENAMED = {
    'E10': 'def A = [| 1 | i, j : Range 2 |]\ndef A_1 = [| 2 | i, j : Range 2 |]\nA_1',
    'E11': 'const t\n[| 1 | t_1 : Range 2, j : Range 2 |]',
}
# Refused by the translator as Python would raise, where MARBLE refuses too.
REFUSED = {
    'E04': '`B` is read before it is assigned',
    'E09': '`f` takes 1 argument (`x`), but 2 are given',   # Python's TypeError at the call
    'E15': '`t` as a condition is not part of the Python that a @marble.program reads',
    'E19': 'the library `pauli` has no method `W`',
}


def _library(beside):
    def find(name):
        try:
            return library_of(name, beside)
        except FileNotFoundError:
            raise NoPythonForm(f'no library {name}') from None
    return find


def _exposed(beside):
    return lambda name: [d.name for d in _library(beside)(name).decls]


@pytest.mark.parametrize('path', FILES, ids=[p.stem for p in FILES])
def test_the_round_trip(tmp_path, path):
    name = path.stem
    try:
        program = parse_program(path.read_text(), str(path))
    except MarbleError:
        assert name in NOT_PROGRAMS
        return
    assert name not in NOT_PROGRAMS
    try:
        text = program_text(program, 'p', _library(path.parent))
    except NoPythonForm as err:
        assert name in NO_PYTHON_FORM and NO_PYTHON_FORM[name] in str(err), str(err)
        return
    assert name not in NO_PYTHON_FORM
    module = load(tmp_path, text)
    try:
        back = module.p._surface()[0]
    except MarbleError as err:
        assert name in REFUSED and REFUSED[name] in err.message, err.message
        return
    assert name not in REFUSED
    exposed = _exposed(path.parent)
    if name in RENAMED:
        assert canonical(back, exposed) == canonical(parse_program(RENAMED[name] + '\n'), exposed)
        return
    assert canonical(back, exposed) == canonical(program, exposed)


def _checked(program, path):
    return check(expand(program, Sources(), path, (), False))


# MARBLE refuses these for a clash of unqualified names, which the Python form, whose every library use is an
# instance under its own name, does not have: two uses of one library at different types, a binder named like a name a
# use brings in. Each with MARBLE's refusal, pinned: no other refusal stands in for it.
QUALIFIED_IN_PYTHON = {
    'E18': ('def', '`Z` is declared twice: this `use` brings it in again'),
    'E23': ('def', 'the bound variable `X` reuses the name `X`'),
}


def _refusal(run):
    try:
        run()
    except MarbleError as err:
        return err
    return None


def _denotation(checked, sizes, consts):
    try:
        return [[x.text() for x in row] for row in marble.evaluate(checked, sizes, consts).matrix]
    except MarbleError as err:
        return err.code


@pytest.mark.parametrize('path', FILES, ids=[p.stem for p in FILES])
def test_the_canonical_form_keeps_the_meaning(path):
    """Where MARBLE accepts a program it accepts its canonical form with the same type, domain and entries (at the
    least sizes and at each size one above, each const 1/3; or the denotation refuses both alike); where MARBLE
    refuses it, the canonical form is refused alike, but for the clashes the Python form does not have."""
    name = path.stem
    try:
        program = parse_program(path.read_text(), str(path))
    except MarbleError:
        assert name in NOT_PROGRAMS
        return
    try:
        canonical_form = canonical(program, _exposed(path.parent))
    except NoPythonForm as err:
        assert name in NO_PYTHON_FORM and NO_PYTHON_FORM[name] in str(err), str(err)
        return
    refused = _refusal(lambda: _checked(program, path))
    if refused is not None:
        again = _refusal(lambda: _checked(canonical_form, path))
        if name in QUALIFIED_IN_PYTHON:
            code, reason = QUALIFIED_IN_PYTHON[name]
            assert refused.code == code and reason in refused.message, refused
            assert again is None
        else:
            assert again is not None and again.code == refused.code, again
        return
    assert name not in QUALIFIED_IN_PYTHON
    written, form = _checked(program, path), _checked(canonical_form, path)
    assert str(form.result_type) == str(written.result_type)
    assert form.domain().describe() == written.domain().describe()
    least = {p: written.domain().minima.get(p, 0) for p in written.parameters}
    consts = {c: Fraction(1, 3) for c in written.constants}
    for sizes in (least, {p: n + 1 for p, n in least.items()}):   # at the least sizes, an entry can hide a change
        assert _denotation(form, sizes, consts) == _denotation(written, sizes, consts), sizes


# ---------------------------------------------------------------- forms the corpus does not hold

def test_a_table_indexed_by_a_nested_product_keeps_its_entries(tmp_path):
    # The index runs ((0,0),0), ((0,0),1), ((0,1),0), ...: t[(i,j),1] is the 2nd, 4th, 6th and 8th entry.
    source = 'table t : (Range 2 * Range 2) * Range 2 -> Index = (1,2,3,4,5,6,7,8)\n[| t[(i,j),1] | i,j : Range 2 |]'
    want = [['2', '4'], ['6', '8']]
    program = parse_program(source)
    assert _denotation(_checked(program, None), {}, {}) == want
    assert _denotation(_checked(canonical(program), None), {}, {}) == want
    p = load(tmp_path, program_text(program, 'p')).p
    assert [[repr(x) for x in row] for row in p.matrix()] == want


def test_a_nested_product_index_read_through_a_variable_keeps_its_entries(tmp_path):
    # a runs over (0,0), (0,1), (1,0), (1,1): t[a, k] is entry 2a + k, a read as a pair.
    source = ('table t : (Range 2 * Range 2) * Range 2 -> Index = (1,2,3,4,5,6,7,8)\n'
              '[| t[a, k] | a : Range 2 * Range 2, k : Range 2 |]')
    program = parse_program(source)
    want = _denotation(_checked(program, None), {}, {})
    assert _denotation(_checked(canonical(program), None), {}, {}) == want == [['1', '2'], ['3', '4'], ['5', '6'],
                                                                               ['7', '8']]


@pytest.mark.parametrize('set_name', ['One', 'Two', 'Three'])
def test_a_qualified_definition_without_arguments_is_a_method_call(tmp_path, set_name):
    # w.W is 2 I at Range 3; in Python it is the method call w.W().
    lib = parse_library(f'library weights({set_name})\ndef W = [| [i == j] * 2 | i, j : {set_name} |]')
    text = program_text(parse_program('use weights(Range 3) as w\nw.W'), 'p', lambda _: lib)
    assert 'w.W()' in text
    p = load(tmp_path, text).p
    assert [[repr(x) for x in row] for row in p.matrix()] == [['2' if i == j else '0' for j in range(3)]
                                                               for i in range(3)]


@pytest.mark.parametrize('declarations', ['type A = A', 'type A = B\ntype B = A', 'type A = B\ntype B = C\ntype C = B',
                                          'type A = A * Range 2', 'type A = B * Range 2\ntype B = Range 2 * A',
                                          'type A = B\ntype B = A * Range 2'])
def test_a_cycle_of_index_aliases_has_no_python_form(monkeypatch, declarations):
    # The printer refuses it (MARBLE refuses the cycle too, a name used before its declaration); it never loops, also
    # through a product: each alias is read once, from the ones declared before it.
    from marble_quantum.python import table_axes
    program = parse_program(f'{declarations}\ntable w : A -> Index = (1)\n[| 1 | i, j : Unit |]')
    with pytest.raises(MarbleError):
        marble.check_source(f'{declarations}\ntable w : A -> Index = (1)\n[| 1 | i, j : Unit |]')
    reads, read, most = [0], table_axes.resolved, 2 * len(declarations.splitlines()) + 2

    def counted(*args):
        reads[0] += 1
        assert reads[0] <= most, 'an alias read again and again'
        return read(*args)
    monkeypatch.setattr(table_axes, 'resolved', counted)
    with pytest.raises(NoPythonForm):
        program_text(program)


@pytest.mark.parametrize('width', [1, 2, 3])
def test_a_library_file_is_found_once_to_load_it_and_used_without_another_search(tmp_path, monkeypatch, width):
    from marble_quantum.expand.libraries import Libraries
    path = tmp_path / 'example.mb'
    (tmp_path / 'weights.mb').write_text('library weights(R)\ndef weight = 2\n')
    body = '\n'.join(f'use weights(Range {k + 1}) as w{k}' for k in range(width))
    body += '\n[| ' + ' + '.join(f'w{k}.weight' for k in range(width)) + ' | i, j : Unit |]'
    found, find = [0], Libraries.find_library

    def counted(self, use, directory):
        found[0] += 1
        return find(self, use, directory)
    monkeypatch.setattr(Libraries, 'find_library', counted)
    checked = check(expand(parse_program(body, str(path)), Sources(), path))
    assert found[0] == 1        # once for the name and the directory it is used from, whatever the uses
    assert _denotation(checked, {}, {}) == [[str(2 * width)]]


@pytest.mark.parametrize('uses', [1, 2])
@pytest.mark.parametrize('depth', [8, 16, 32])
def test_a_chain_of_libraries_each_reexporting_the_last_is_found_once_a_library(tmp_path, monkeypatch, uses, depth):
    # layer d uses layer d - 1 (once or twice) without a qualifier, down to layer0's weight 2: the program is 2 I. Each
    # library's file is looked for once, however many paths reach it.
    from marble_quantum.expand.libraries import Libraries
    (tmp_path / 'layer0.mb').write_text('library layer0(R)\ndef weight = 2\n')
    for d in range(1, depth + 1):
        (tmp_path / f'layer{d}.mb').write_text(f'library layer{d}(R)\n' + f'use layer{d - 1}(R)\n' * uses)
    path = tmp_path / 'entry.mb'
    path.write_text(f'use layer{depth}(Range 2)\n[| [i == j] * weight | i, j : Range 2 |]')
    found, find = [0], Libraries.find_library

    def counted(self, use, directory):
        found[0] += 1
        return find(self, use, directory)
    exposed, expose = [0], Libraries.exposed_names

    def made(self, *args, **kwargs):  # a library's exposed names are made once (a remembered one is not counted)
        key = args[0] if args else None
        if key not in self.exposed:
            exposed[0] += 1
        return expose(self, *args, **kwargs)
    monkeypatch.setattr(Libraries, 'find_library', counted)
    monkeypatch.setattr(Libraries, 'exposed_names', made)
    checked = check(expand(parse_program(path.read_text(), str(path)), Sources(), path))
    assert _denotation(checked, {}, {}) == [['2', '0'], ['0', '2']]
    assert found[0] <= depth + 1
    assert exposed[0] <= depth + 1, exposed


def _library_program(tmp_path, definitions: str, use: str, expression: str):
    """MARBLE's library `weights` (its definitions) and a program that uses it, with the matrix MARBLE gives it and the
    Python module the printer writes for it."""
    text = 'library weights(R)\n' + definitions
    (tmp_path / 'weights.mb').write_text(text)
    lib = parse_library(text, str(tmp_path / 'weights.mb'))
    program = parse_program(f'{use}\n[| [i == j] * {expression} | i, j : Range 2 |]', str(tmp_path / 'p.mb'))
    want = _denotation(_checked(program, tmp_path / 'p.mb'), {}, {})
    return want, program_text(program, 'p', lambda _: lib)


@pytest.mark.parametrize('definitions, expression, arguments, number', [
    ('def W = 2\ndef f(W) = W + 1', 'q.f(7)', (7,), 8),          # f's W is its parameter, 7: 8
    ('def W = 2\ndef f(V) = V * W', 'q.f(7)', (7,), 14),         # the member W, as written: 14
    ('def W = 2\ndef f(W) = sum k : R . W', 'q.f(7)', (7,), 14),  # f's W read in a sum over R = 0, 1: 14
])
def test_a_printed_method_reads_its_parameter_and_its_members_in_their_own_scopes(tmp_path, definitions, expression,
                                                                                    arguments, number):
    want, text = _library_program(tmp_path, definitions, 'use weights(Range 2) as q', expression)
    assert want == [[str(number), '0'], ['0', str(number)]]
    module = load(tmp_path, text)
    receiver = object.__new__(module.weights)       # a library class is never made in Python but here, to run f
    module.weights.__init__(receiver, range(2))
    assert receiver.f(*arguments) == number
    assert [[repr(x) for x in row] for row in module.p.matrix()] == want


@pytest.mark.parametrize('member', ['len', 'raise', 'range', 'print'])
@pytest.mark.parametrize('use, expression', [('use weights(Range 2) as q', 'q.{}'), ('use weights(Range 2)', '{}')])
def test_a_renamed_member_is_called_by_its_printed_name(tmp_path, member, use, expression):
    # A member Python cannot name as written is renamed in the class and at every use: 3 on the diagonal.
    want, text = _library_program(tmp_path, f'def {member} = 3', use, expression.format(member))
    assert want == [['3', '0'], ['0', '3']]
    assert [[repr(x) for x in row] for row in load(tmp_path, text).p.matrix()] == want


_NESTED = 'table t : (Range 2 * Range 2) * Range 2 -> Index = (1,2,3,4,5,6,7,8)\n'


@pytest.mark.parametrize('key', ['(i,j),1,0', '(i,j),1,1', '(i,j,1)', '(i,j),(1,0)'])
def test_a_nested_table_key_marble_refuses_is_refused_alike_in_its_canonical_form(key):
    # A surplus subscript, or a tuple of the wrong length, is no key of the table: never dropped to make one.
    program = parse_program(_NESTED + f'[| t[{key}] | i,j : Range 2 |]')
    refused = _refusal(lambda: _checked(program, None))
    again = _refusal(lambda: _checked(canonical(program), None))
    assert refused is not None and again is not None and again.code == refused.code


@pytest.mark.parametrize('key', ['a', '((a.1.1, a.1.2), a.2)', '(a.1.1, a.1.2), a.2', 'a.1, a.2'])
def test_a_nested_table_s_whole_key_reads_every_entry(tmp_path, key):
    # a runs over the eight keys in order: t[a] is entry 1 to 8, however the key is spelled.
    program = parse_program(_NESTED + f'[| t[{key}] | a : (Range 2 * Range 2) * Range 2, j : Unit |]')
    want = [[str(k)] for k in range(1, 9)]
    assert _denotation(_checked(program, None), {}, {}) == want
    assert _denotation(_checked(canonical(program), None), {}, {}) == want
    assert [[repr(x) for x in row] for row in load(tmp_path, program_text(program, 'p')).p.matrix()] == want


def test_the_meaning_check_finds_a_change_that_vanishes_at_the_least_size(tmp_path, monkeypatch):
    # A canonical form that wrote 0 for the entry 1.0 * i agrees at n = 1 (i = 0) and differs at n = 2: the check
    # above must fail on it.
    import sys
    from dataclasses import replace
    from marble_quantum.syntax import ast as A
    path = tmp_path / 'row.mb'
    path.write_text('param n >= 1\n[| 1.0 * i | i, j : Range n |]\n')
    suite, right = sys.modules[__name__], canonical

    def wrong(program, *args):
        form = right(program, *args)
        return replace(form, result=replace(form.result, body=A.Dec(Fraction(0))))
    monkeypatch.setattr(suite, 'canonical', wrong)
    with pytest.raises(AssertionError):
        test_the_canonical_form_keeps_the_meaning(path)


@pytest.mark.parametrize('name', sorted(QUALIFIED_IN_PYTHON))
def test_the_meaning_check_pins_each_clash_s_own_refusal(monkeypatch, name):
    # Another refusal of the original (an input error) in place of MARBLE's clash must fail the check.
    import sys
    path = next(p for p in FILES if p.stem == name)
    suite, real, first = sys.modules[__name__], _checked, [True]

    def changed(*args):
        if first[0]:
            first[0] = False
            raise MarbleError('usage', 'unrelated input error')
        return real(*args)
    monkeypatch.setattr(suite, '_checked', changed)
    with pytest.raises(AssertionError):
        test_the_canonical_form_keeps_the_meaning(path)
