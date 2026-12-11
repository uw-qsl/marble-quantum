"""The 2^100 sweep's tools (tools/sweep_*.py): the sizes of the ladder, the register codes, and the denotation at one
entry (against the front end's dense one)."""
from fractions import Fraction

import pytest

import corpus_compile as C
import marble_quantum as marble

import sweep_denotation as D
import sweep_sizes as S


# ---------------------------------------------------------------- the ladder

@pytest.mark.parametrize('name, bits, sizes', [
    ('L02', 8, {'N': 256}), ('L02', 100, {'N': 2 ** 100}),            # Range N
    ('L01', 8, {'n': 8}), ('L01', 100, {'n': 100}),                   # Qubits n
    ('L16', 100, {'N': 2 ** 100}),                                    # Range (N + 1): N = 2^k
    ('L18', 100, {'L': 8}),                                           # Qubits (2 * L * L): 128 bits at L = 8
    ('L30', 100, {'n': 64}),                                          # 3^n values
    ('L28', 8, {'a': 256, 'b': 256}),                                 # two registers
    ('L38', 100, {'L': 100, 'd': 2}),                                 # d^L: d at its minimum
    ('L17', 100, {}),                                                 # no parameter
])
def test_the_ladders_sizes(name, bits, sizes):
    assert S.at_bits(C.checked(name), bits) == sizes


def test_a_parameter_that_sizes_no_register_is_two_to_the_bits():
    assert S.at_bits(C.checked('W09'), 16) == {'N': 2 ** 16, 'M': 2 ** 16}


@pytest.mark.parametrize('name', C.names())
def test_every_corpus_programs_register_has_the_bits_at_every_rung(name):
    prog = C.checked(name)
    for bits in S.RUNGS:
        sizes = S.at_bits(prog, bits)
        if prog.parameters:
            assert max(S.count(a, sizes) for a in S.registers(prog)) >= 2 ** bits, (name, bits, sizes)


@pytest.mark.parametrize('text, value', [('2^100', 2 ** 100), ('100', 100), (100, 100), ('3^4', 81),
                                         ('1267650600228229401496703205376', 2 ** 100)])
def test_expected_sizes_are_expanded(text, value):
    assert S.expand(text) == value


def test_the_ladder_ends_at_the_listed_size():
    out = S.ladder(C.checked('L02'), {'N': '2^64'})
    assert [k for k, _ in out] == list(S.RUNGS) and out[-1][1] == {'N': 2 ** 64} and out[0][1] == {'N': 256}


# ---------------------------------------------------------------- the register codes

@pytest.mark.parametrize('extents', [(5,), (3, 2), (5, 3), (1, 3), (4, 1, 3), (2, 3, 2)])
def test_a_code_round_trips_and_padding_decodes_to_none(extents):
    total = D.size(extents)
    codes = set()
    for flat in range(total):
        code = D.encode(flat, extents)
        assert D.decode(code, extents) == flat
        codes.add(code)
    assert len(codes) == total
    for code in range(1 << sum(D.widths(extents))):
        if code not in codes:
            assert D.decode(code, extents) is None


def test_the_codes_are_the_corpus_convention():
    prog = C.checked('L28')
    point = {'a': 2, 'b': 3}
    den = marble.evaluate_with_doubles(prog, point, {})
    extents = C.extents(prog.result_type.out, point)
    assert [D.encode(k, extents) for k in range(len(den.rows))] == list(C.codes(den.rows, extents))


def test_a_hundred_bit_code_round_trips():
    extents = (2 ** 100,)
    for flat in (0, 1, 2 ** 100 - 1, 12345678901234567890123456789):
        assert D.decode(D.encode(flat, extents), extents) == flat


# ---------------------------------------------------------------- the denotation at one entry

@pytest.mark.parametrize('name', C.names())
def test_the_pointwise_denotation_is_the_dense_one(name):
    prog = C.checked(name)
    point = C.target_points(name)[0]
    values = {c: complex(Fraction(v)) for c, v in C.consts(name).items()}
    den = marble.evaluate_with_doubles(prog, point, values)
    rows, cols = den.matrix.shape
    if rows * cols > 1024:
        pytest.skip('past the entries compared')
    pointwise = D.Pointwise(prog, point, values)
    for r in range(rows):
        for c in range(cols):
            assert abs(pointwise.result(r, c) - den.matrix[r, c]) < 1e-9


def test_a_sum_over_a_hundred_bit_register_is_unchecked():
    prog = marble.check_source('param N\n[| (sum k : Range N. 1.0) * [i == j] | i, j : Range N |]\n')
    pointwise = D.Pointwise(prog, {'N': 2 ** 100}, {})
    with pytest.raises(D.Unchecked):
        pointwise.result(0, 0)


def test_a_comprehension_at_hundred_bit_indices_is_evaluated_exactly():
    prog = marble.check_source('param N\n[| [i == j + 1] | i, j : Range N |]\n')
    pointwise = D.Pointwise(prog, {'N': 2 ** 100}, {})
    big = 2 ** 100 - 2
    assert pointwise.result(big + 1, big) == 1 and pointwise.result(big, big) == 0 and pointwise.result(1, 0) == 1
