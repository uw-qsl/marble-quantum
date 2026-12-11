"""Sizes given through definitions' arguments (marble_quantum/expand/given.py): `def Add(N) = [| i + j | i, j : Range N
|]` then `Add(8)` is the parameter N at the size 8, the program `param N` then the comprehension, and with fixed_sizes
it is one 8 x 8 matrix, as before. Each case is checked three ways: the expanded program, the sizes given, and the
denotation, which is the fixed program's matrix at the given sizes."""
import numpy as np
import pytest
from hypothesis import HealthCheck, settings
from hypothesis import given as hyp_given
from hypothesis import strategies as st

import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError, Sources
from marble_quantum.expand.defs import expand
from marble_quantum.expand.given import closed_value
from marble_quantum.syntax import printer
from marble_quantum.syntax.parser import parse_expr, parse_program
from marble_quantum.types.check import check

ADD = 'def Add(N) = [| i + j | i, j : Range N |]\n'
MUL = 'def Mul(M) = [| i * j | i, j : Range M |]\n'


def expanded(text: str, fixed_sizes: bool = False, lib_dirs=()):
    sources = Sources()
    sources.add('<t>', text)
    return expand(parse_program(text, '<t>'), sources, None, lib_dirs, fixed_sizes)


def checked(text: str, fixed_sizes: bool = False, lib_dirs=()):
    return check(expanded(text, fixed_sizes, lib_dirs))


def shown(text: str, fixed_sizes: bool = False) -> str:
    return printer.program(expanded(text, fixed_sizes).program)


def given(text: str) -> dict:
    return {p: (g.value, g.call) for p, g in checked(text).given.items()}


def same_matrix(text: str, consts=None):
    """The program's matrix at its given sizes is the fixed program's."""
    ours, fixed = checked(text), checked(text, fixed_sizes=True)
    assert fixed.given == {}
    a = marble.evaluate_with_doubles(ours, {}, consts).matrix
    b = marble.evaluate_with_doubles(fixed, {}, consts).matrix
    assert a.shape == b.shape and np.array_equal(a, b)
    return a


def error(text: str, fixed_sizes: bool = False) -> MarbleError:
    with pytest.raises(MarbleError) as e:
        checked(text, fixed_sizes)
    return e.value


# ---------------------------------------------------------------- the rule


def test_a_closed_size_argument_is_the_parameter_at_that_size():
    text = ADD + 'Add(8)\n'
    assert shown(text) == 'param N\n[| i + j | i : Range N, j : Range N |]\n'
    assert given(text) == {'N': (8, 'Add(8)')}
    prog = checked(text)
    assert prog.parameters == ('N',) and prog.domain().describe() == 'N >= 1'
    assert prog.given['N'].span.line == 2 and prog.given['N'].span.col == 1
    assert same_matrix(text).shape == (8, 8)


def test_the_program_is_the_parametric_one():
    ours, theirs = checked(ADD + 'Add(8)\n'), checked('param N\n[| i + j | i, j : Range N |]\n')
    assert ours.result_type == theirs.result_type and ours.domain().describe() == theirs.domain().describe()
    assert np.array_equal(marble.evaluate_with_doubles(ours, {}).matrix,
                          marble.evaluate_with_doubles(theirs, {'N': 8}).matrix)


def test_with_fixed_sizes_the_argument_is_substituted_as_before():
    text = ADD + 'Add(8)\n'
    assert shown(text, fixed_sizes=True) == '[| i + j | i : Range 8, j : Range 8 |]\n'
    prog = checked(text, fixed_sizes=True)
    assert prog.parameters == () and prog.given == {} and prog.domain().describe() == 'no constraint'


@pytest.mark.parametrize('arg, value', [('8', 8), ('2^100', 2 ** 100), ('3 * 4', 12), ('(2 + 2)^2', 16),
                                        ('2^3 - 1', 7), ('2^10 * 2^10', 2 ** 20), ('1', 1)])
def test_a_closed_argument_is_given_at_its_exact_value(arg, value):
    assert given(ADD + f'Add({arg})\n') == {'N': (value, f'Add({arg})')}


@pytest.mark.parametrize('arg, value', [('8', 8), ('2^100', 2 ** 100), ('2^3 - 1', 7), ('0', 0), ('2 - 3', None),
                                        ('2.5', None), ('1/2', None), ('-1', None), ('x', None), ('2^(2^100)', None)])
def test_closed_values(arg, value):
    """A natural number as a size reads it, else None (substituted, and the Range it reaches says why)."""
    assert closed_value(parse_expr(arg, '<e>')) == value


def test_a_huge_closed_size_that_is_no_number_stays_fixed():
    text = ADD + 'Add(2^(2^100))\n'
    assert shown(text) == shown(text, fixed_sizes=True) and checked(text).given == {}


def test_a_size_that_is_not_a_natural_number_keeps_its_error():
    for arg in ('2.5', '-1', '2 - 3', '1/2'):
        text = ADD + f'Add({arg})\n'
        ours, before = error(text), error(text, fixed_sizes=True)
        assert (ours.code, str(ours)) == (before.code, str(before)), arg


def test_equal_values_are_one_parameter():
    text = ADD + MUL + 'Add(8) + Mul(2^3)\n'
    assert shown(text) == 'param N\n[| i + j | i : Range N, j : Range N |] + [| i * j | i : Range N, j : Range N |]\n'
    assert given(text) == {'N': (8, 'Add(8)')}
    same_matrix(text)
    assert given(ADD + 'Add(8) + Add(8)\n') == {'N': (8, 'Add(8)')}
    assert np.array_equal(same_matrix(ADD + 'Add(8) + Add(8)\n'), 2 * same_matrix(ADD + 'Add(8)\n'))


def test_different_values_are_different_parameters():
    text = ADD + 'Add(4) kron Add(8)\n'
    assert shown(text) == ('param N\nparam N_1\n'
                           '[| i + j | i : Range N, j : Range N |] kron [| i + j | i : Range N_1, j : Range N_1 |]\n')
    assert given(text) == {'N': (4, 'Add(4)'), 'N_1': (8, 'Add(8)')}
    assert same_matrix(text).shape == (32, 32)


def test_three_values_and_a_repeat():
    text = ADD + 'Add(2) kron Add(3) kron Add(2) kron Add(4)\n'
    assert given(text) == {'N': (2, 'Add(2)'), 'N_1': (3, 'Add(3)'), 'N_2': (4, 'Add(4)')}
    assert same_matrix(text).shape == (48, 48)


def test_an_argument_that_mentions_a_parameter_is_already_symbolic():
    text = 'param K\n' + ADD + 'Add(2 * K)\n'
    assert shown(text) == shown(text, fixed_sizes=True) == 'param K\n[| i + j | i : Range (2 * K), j : Range (2 * K) |]\n'
    assert checked(text).given == {}


def test_a_value_argument_is_substituted():
    text = 'def Sc(t) = t * [| i | i, j : Range 3 |]\nSc(2)\n'
    assert shown(text) == shown(text, fixed_sizes=True) and checked(text).given == {}
    text = 'def Sh(k) = [| [j == (i + k) mod 4] | i, j : Range 4 |]\nSh(1)\n'
    assert shown(text) == shown(text, fixed_sizes=True) and checked(text).given == {}


def test_only_the_size_argument_of_a_definition_is_given():
    text = 'def P(N, k) = [| [j == (i + k) mod N] | i, j : Range N |]\nP(8, 3)\n'
    assert shown(text) == 'param N\n[| [j == (i + 3) mod N] | i : Range N, j : Range N |]\n'
    assert given(text) == {'N': (8, 'P(8, 3)')}
    same_matrix(text)


def test_a_size_used_as_a_value_too():
    text = 'def S(N) = [| (i + j) / N | i, j : Range N |]\nS(4)\n'
    assert given(text) == {'N': (4, 'S(4)')}
    assert np.allclose(same_matrix(text), np.add.outer(range(4), range(4)) / 4)


def test_through_nested_definitions():
    text = 'def B(M) = [| i + j | i, j : Range M |]\ndef A(N) = B(N + 1)\nA(8)\n'
    assert shown(text) == 'param N\n[| i + j | i : Range (N + 1), j : Range (N + 1) |]\n'
    assert given(text) == {'N': (8, 'A(8)')}
    assert same_matrix(text).shape == (9, 9)


def test_a_closed_use_inside_a_definition_is_given_where_the_definition_is_used():
    text = ADD + 'def W(N) = Add(4) kron [| 1 | i, j : Range N |]\nW(2)\n'
    assert given(text) == {'N': (4, 'Add(4)'), 'N_1': (2, 'W(2)')}
    assert same_matrix(text).shape == (8, 8)


def test_a_closed_use_in_an_unused_definition_declares_nothing():
    text = ADD + 'def U = Add(8)\nAdd(4)\n'
    assert shown(text) == 'param N\n[| i + j | i : Range N, j : Range N |]\n'
    assert given(text) == {'N': (4, 'Add(4)')}


def test_a_size_reached_through_qubits():
    text = 'def H(n) = [| (-1)^(i & j) | i, j : Qubits n |]\nH(3)\n'
    assert given(text) == {'n': (3, 'H(3)')}
    assert same_matrix(text).shape == (8, 8)


def test_a_size_reached_in_a_sum_inside_a_fixed_comprehension():
    text = 'def T(N) = [| sum k : Range N. k * [i == j] | i, j : Range 2 |]\nT(5)\n'
    assert given(text) == {'N': (5, 'T(5)')}
    assert np.array_equal(same_matrix(text), 10 * np.eye(2))


def test_a_size_in_a_subset_type():
    text = 'def E(N) = [| 1 | i : {x : Range N | x mod 2 == 0}, j : Range N |]\nE(6)\n'
    assert given(text) == {'N': (6, 'E(6)')}
    same_matrix(text)


def test_a_given_size_and_a_fixed_table():
    text = ('table t : Range 4 -> Value = (1, 2, 3, 4)\n'
            'def M(N) = [| t[i] * [i == j] | i, j : Range N |]\nM(4)\n')
    assert given(text) == {'N': (4, 'M(4)')}
    assert np.array_equal(same_matrix(text), np.diag([1, 2, 3, 4]))


def test_with_a_const():
    text = 'const c\n' + ADD + 'c * Add(3)\n'
    assert given(text) == {'N': (3, 'Add(3)')}
    same_matrix(text, {'c': 0.5})


# ---------------------------------------------------------------- names


@pytest.mark.parametrize('program', [
    'param N\n' + ADD + 'Add(8) kron [| 1 | i, j : Range N |]\n',                 # a parameter N
    ADD + 'Add(8) kron [| sum N : Range 2. N | i, j : Range 2 |]\n',              # a binder N
    'const N\n' + ADD + 'Add(8) * N\n',                                           # a const N
    'table N : Range 2 -> Value = (1, 2)\n' + ADD + 'Add(8) * N[0]\n',            # a table N
])
def test_a_name_in_use_is_not_taken(program):
    prog = checked(program)
    assert list(prog.given) == ['N_1'] and prog.given['N_1'].value == 8
    again = printer.program(expanded(program).program)
    assert printer.program(expand(parse_program(again, '<again>'), Sources(), None).program) == again


def test_the_next_free_name_is_taken():
    text = 'param N\nparam N_1\n' + ADD + 'Add(8) kron [| 1 | i : Range N, j : Range N_1 |]\n'
    assert list(checked(text).given) == ['N_2']


def test_names_follow_each_definitions_argument():
    text = ADD + MUL + 'Add(2) kron Mul(3)\n'
    assert given(text) == {'N': (2, 'Add(2)'), 'M': (3, 'Mul(3)')}


def test_given_names_are_taken_for_the_checkers_fresh_names():
    ex = expanded(ADD + 'Add(8)\n')
    assert 'N' in ex.taken


def test_the_expanded_program_parses_back_and_is_deterministic():
    for text in (ADD + 'Add(8)\n', ADD + MUL + 'Add(4) kron Mul(8) + Add(4) kron Mul(8)\n',
                 'param N\n' + ADD + 'Add(8) kron [| 1 | i, j : Range N |]\n'):
        out = shown(text)
        assert out == shown(text)
        assert printer.program(expand(parse_program(out, '<again>'), Sources(), None).program) == out


def test_a_library_definition_used_with_a_closed_size(tmp_path):
    (tmp_path / 'adds.mb').write_text('library adds()\n' + ADD + 'def Add8 = Add(8)\n')
    text = 'use adds()\nAdd8 + Add(2^3)\n'
    prog = checked(text, lib_dirs=(tmp_path,))
    assert list(prog.given) == ['N'] and prog.given['N'].value == 8
    assert np.array_equal(marble.evaluate_with_doubles(prog, {}).matrix,
                          marble.evaluate_with_doubles(checked(text, True, (tmp_path,)), {}).matrix)


# ---------------------------------------------------------------- the domain and type errors


def test_a_given_size_outside_the_domain_is_an_error_at_its_use():
    e = error(ADD + 'Add(0)\n')
    assert e.code == 'domain' and e.span.line == 2 and e.span.col == 1
    assert str(e) == "error[domain]: `Add(0)` gives N = 0, outside the program's domain: `Range N` needs N >= 1"
    e = error('def T(N) = [| i | i, j : Range (N - 3) |]\nT(2)\n')
    assert e.code == 'domain' and '`T(2)` gives N = 2' in str(e) and '`Range (N - 3)` needs N - 3 >= 1' in str(e)
    assert checked('def T(N) = [| i | i, j : Range (N - 3) |]\nT(4)\n').given['N'].value == 4


def test_a_given_size_against_a_fixed_one_is_a_type_error_with_a_note():
    e = error(ADD + 'Add(8) + [| i | i, j : Range 8 |]\n')
    assert e.code == 'type' and 'matrix sum needs operands of the same type' in str(e)
    assert e.notes == ("`N` is a parameter: `Add(8)` at <t>:2:1 gives its size, 8, through a definition's argument",)
    [help_] = e.helps
    assert '--fixed-sizes' in help_ and 'the same expression of the parameters' in help_
    e = error(ADD + 'Add(4) @ [| 1 | i, j : Range 4 |]\n')
    assert 'matrix product' in str(e) and len(e.notes) == 1
    assert checked(ADD + 'Add(8) + [| i | i, j : Range 8 |]\n', fixed_sizes=True).given == {}


def test_a_mismatch_without_a_given_size_has_no_note():
    e = error('[| 1 | i, j : Range 3 |] + [| 1 | i, j : Range 4 |]\n')
    assert e.code == 'type' and e.notes == () and e.helps == ()
    e = error(ADD + 'Add(4) kron Add(8) + [| 1 | i, j : Range 3 |]\n')
    assert len(e.notes) == 2 and len(e.helps) == 1  # both given parameters are in the mismatched types


def test_sizes_equal_only_at_the_given_values_are_different_types():
    """`Add(2)` is `Range N`, and G(1) `Range (N_1 + 1)`: equal at the given sizes, but no one type, so the sum is an
    error that names both uses; with fixed sizes both are Range 2."""
    text = ADD + 'def G(M) = Add(M + 1)\nAdd(2) + G(1)\n'
    e = error(text)
    assert e.code == 'type' and [n.split(':')[0] for n in e.notes] == ['`N` is a parameter', '`M` is a parameter']
    assert checked(text, fixed_sizes=True).result_type == checked(ADD + 'Add(2)\n', fixed_sizes=True).result_type
    assert given(ADD + 'def G(M) = Add(M + 1)\nAdd(3) kron G(1)\n') == {'N': (3, 'Add(3)'), 'M': (1, 'G(1)')}


# ---------------------------------------------------------------- the API


def test_evaluate_defaults_given_sizes_and_takes_others():
    prog = checked(ADD + 'Add(8)\n')
    assert marble.evaluate_with_doubles(prog, {}).matrix.shape == (8, 8)
    assert marble.evaluate_with_doubles(prog, {'N': 3}).matrix.shape == (3, 3)  # the family at another size


def test_check_file_and_check_source_take_fixed_sizes(tmp_path):
    path = tmp_path / 'a.mb'
    path.write_text(ADD + 'Add(8)\n')
    assert marble.check_file(path).given_values() == {'N': 8}
    assert marble.check_file(path, fixed_sizes=True).given_values() == {}
    assert marble.check_source(ADD + 'Add(8)\n').given_values() == {'N': 8}
    assert marble.check_source(ADD + 'Add(8)\n', fixed_sizes=True).parameters == ()
    assert marble.expand_file(path).given['N'].call == 'Add(8)'


def test_a_multiline_use_is_written_on_one_line():
    text = ADD + 'Add(\n  8\n)\n'
    assert given(text) == {'N': (8, 'Add( 8 )')}


# ---------------------------------------------------------------- random programs: the matrix at the given sizes

DEFS = ('def A(N) = [| i + j | i, j : Range N |]\n'
        'def B(N) = [| (i * j) mod N | i, j : Range N |]\n'
        'def C(N) = [| [j == (i + 1) mod N] | i, j : Range N |]\n'
        'def D(N, k) = [| [j == (i + k) mod N] | i, j : Range N |]\n'
        'def E(N) = [| sum t : Range N. t * [i == j] | i, j : Range 2 |]\n'
        'def F(n) = [| (-1)^(i & j) | i, j : Qubits n |]\n'
        'def G(N) = A(N + 1)\n')


def written(s: int):
    """A closed expression of the value s, in one of several forms."""
    return st.sampled_from([f'{s}', f'({s} - 1) + 1', f'2 * {s} - {s}', f'{s}^1', f'(1 + 1)^0 * {s}'])


@st.composite
def factor(draw):
    """A matrix of one size from uses of the definitions, and the values its uses give."""
    kind = draw(st.sampled_from(['group', 'group', 'group', 'E', 'F']))
    if kind == 'E':
        s = draw(st.integers(1, 4))
        return f'E({draw(written(s))})', {s}
    if kind == 'F':
        n = draw(st.integers(1, 2))
        return f'F({draw(written(n))})', {n}
    s = draw(st.integers(1, 4))
    terms, values = [], set()
    for _ in range(draw(st.integers(1, 3))):
        d = draw(st.sampled_from('ABCDG' if s >= 2 else 'ABCD'))
        if d == 'G':
            terms.append(f'G({draw(written(s - 1))})')
            values.add(s - 1)
        else:
            k = f', {draw(st.integers(0, 3))}' if d == 'D' else ''
            terms.append(f'{d}({draw(written(s))}{k})')
            values.add(s)
    ops = [draw(st.sampled_from([' + ', ' @ ', ' - '])) for _ in terms[1:]]
    return '(' + terms[0] + ''.join(o + t for o, t in zip(ops, terms[1:])) + ')', values


@st.composite
def program(draw):
    factors = draw(st.lists(factor(), min_size=1, max_size=2))
    return DEFS + ' kron '.join(f for f, _ in factors) + '\n', set().union(*(v for _, v in factors))


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@hyp_given(program())
def test_random_programs_denote_the_fixed_matrix_at_their_given_sizes(case):
    text, values = case
    try:
        prog = checked(text)
    except MarbleError as e:
        # sizes equal only at the given values (A(2) and G(1)'s Range (N + 1)) are different types: the error names
        # each given parameter, and the program is one matrix with fixed sizes
        assert e.code == 'type' and e.notes and e.helps and all('is a parameter: ' in n for n in e.notes)
        assert 'G(' in text
        checked(text, fixed_sizes=True)
        return
    assert set(prog.given_values().values()) == values  # one parameter for each value
    assert len(prog.given) == len(values) and set(prog.given) <= set(prog.parameters)
    same_matrix(text)
    out = shown(text)
    assert printer.program(expand(parse_program(out, '<again>'), Sources(), None).program) == out
