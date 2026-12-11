"""The growth families of tools/growth.py: programs that grow along one axis, a literal exponent k, the value M of an
extent, a factor count m or a register width n (the size N = 2^n), each member compiled at one point. A family is
(axis, point, members): members in increasing order, each (x, source); `parameter` names the parameter set to x where
the source is the same at every member (the value families in M, the size families in n, and the symbolic twins, a
parameter m in a literal family's exponent compiled at m = k). The sweep stops a family at its first member that is
refused or passes its step ceiling, so the lists run past what the compiler compiles.

`valued` marks the families whose source has O(log x) symbols in a value x (k or M): their work must not grow with
x, which tests/test_growth_orders.py checks against tests/ledger/growth_orders.tsv. A family whose source grows with k
(SOURCE_GROWS) is not one: writing out what the user wrote is input-sized."""
from __future__ import annotations

DOUBLING = [1, 2, 3, 4] + [2 ** e for e in range(3, 21)]  # k = 1 .. 2^20
TWOS = [2 ** e for e in range(21)]                        # k = 2^L: L levels of halves
LARGE = [2 ** e for e in (20, 22, 24, 26, 28, 32, 36)] + [10 ** 12]  # past the bits budget (2^24) to 10^12
COPIES = [1, 2, 3, 4] + [2 ** e for e in range(3, 13)]    # k written-out factors, to 4096 (the source grows with k)
FACTORS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
WIDTHS = [3, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 100]  # register widths n: sizes 2^3 .. 2^100
SQUARE = 'def sq(x) = x * x\n'


def diagonal(weight: str, parameters: str = 'param n', register: str = 'Qubits n', indices: str = 'i, j',
             condition: str = 'i == j', definitions: str = '') -> str:
    """A program whose matrix is `weight` on the diagonal (`condition`) of `register`, after its `parameters` and
    `definitions` lines."""
    return f'{parameters}\n{definitions}[| [{condition}] * {weight} | {indices} : {register} |]\n'


def nested(base: str, levels: int, write=lambda s: f'({s})^2') -> str:
    """`write` applied `levels` times to the sum `base`; at no level, the base in parentheses."""
    if levels == 0:
        return f'({base})'
    for _ in range(levels):
        base = write(base)
    return base


def levels(k: int) -> int:
    return k.bit_length() - 1


# ---- literal powers in k

POWERS = {
    'power_of_index_plus_one': lambda k: diagonal(f'(i + 1)^{k}'),
    'power_of_index': lambda k: diagonal(f'i^{k}'),  # selection's Bounder: an expanded endpoint (N - 1)^k
    'power_of_two_to_the_index': lambda k: diagonal(f'(2^i)^{k}'),
    'power_of_phase': lambda k: diagonal(f'phase(i, 8)^{k}'),
    'power_of_imaginary_index': lambda k: diagonal(f'(a * im)^{k} * (1 + a)', indices='a, b', condition='a == b'),
    'power_of_index_times_its_reflection': lambda k: diagonal(f'(i * (2^n - 1 - i))^{k}'),
    # power_of_two_to_the_index's matrix and power_of_phase's, each one leaf
    'power_of_two_to_the_index_folded': lambda k: diagonal(f'2^({k} * i)'),
    'power_of_phase_folded': lambda k: diagonal(f'phase({k} * i, 8)'),
    'power_of_signed_index': lambda k: diagonal(f'(2 * i - 2^n + 1)^{k}'),  # a sign-varying base, odd and even k
    'power_of_index_difference': lambda k: f'param n\n[| (i - j)^{k} | i, j : Qubits n |]\n',  # dense, sign-varying
    'even_power_in_a_bracket': lambda k: diagonal(f'[(2 * i - 2^n + 1)^{2 * k} >= 0] * (i + 1)'),  # the bracket is 1
    'quotient_of_powers': lambda k: diagonal(f'(i + 1)^{k + 1} / (i + 1)^{k}'),  # x^(k+1) / x^k = x
    'scaled_quotient_of_powers': lambda k: diagonal(f'2 * (i + 1)^{k} / (i + 1)^{k}'),  # (c x^k) / x^k = c
    'power_of_size_as_scale': lambda k: diagonal(f'(i + 1) * (n + 1)^{k}'),  # a closed scale's power
    # the bases of a power: (i + 1)'s values reversed, on both registers; a base
    # across 0 (review M5's); a slope with an odd part. α = lo = (max |base|)^k: 16^k, 4^k, 2^k, 50^k
    'power_of_reflected_index': lambda k: diagonal(f'(2^n - i)^{k}'),
    'power_of_reflected_index_on_range': lambda k: diagonal(f'(N - i)^{k}', 'param N', 'Range N'),
    'power_of_shifted_index': lambda k: diagonal(f'(i - 2)^{k}', 'param N', 'Range N'),
    'power_of_index_with_slope': lambda k: diagonal(f'(50 - 3 * i)^{k}', 'param N', 'Range N'),
    # quadratic bases ((i·i + 1)^1024 expanded formally to the comparison's limit, 7.6M steps),
    # and the bases on a literal extent, where the dense construction reads the values (9 s at 2^20 on Range 8)
    'power_of_square_plus_one': lambda k: diagonal(f'(i * i + 1)^{k}', 'param N', 'Range N'),
    'power_of_quadratic': lambda k: diagonal(f'(i * i - 5 * i + 3)^{k}', 'param N', 'Range N'),
    'power_of_index_with_slope_on_literal_extent': lambda k: diagonal(f'(50 - 3 * i)^{k}', 'param n', 'Range 8'),
    'power_of_shifted_index_on_literal_extent': lambda k: diagonal(f'(i - 2)^{k}', 'param n', 'Range 4'),
    'power_of_quadratic_on_literal_extent': lambda k: diagonal(f'(i * i - 5 * i + 3)^{k}', 'param n', 'Range 8'),
    # a sum of two powers (review R5-B 2: 8.4 s at k = 512, the entries' constants prime powers' atoms past the number
    # bits; lo's corner and α two forms, the Ritz bounds multiplied the atoms' sums out), on Range N, on a literal
    # extent, and as two literal diagonals summed: σ₁ = 50^k + 47^k
    'sum_of_two_powers': lambda k: diagonal(f'((50 - 3 * i)^{k} + (47 - 3 * i)^{k})', 'param N', 'Range N'),
    'sum_of_two_powers_on_literal_extent':
        lambda k: diagonal(f'((50 - 3 * i)^{k} + (47 - 3 * i)^{k})', 'param n', 'Range 8'),
    'sum_of_two_powers_as_two_diagonals': lambda k: (f'param n\n[| [i == j] * (50 - 3 * i)^{k} | i, j : Range 8 |] + '
                                                     f'[| [i == j] * (47 - 3 * i)^{k} | i, j : Range 8 |]\n'),
    # the dense rank two a·1ᵀ + 1·bᵀ of the same powers (the dense follow-on: its class matrix multiplied the halves
    # into k-bit numbers for the compressions and couplings, 5 s at k = 16384), on Range N and on a literal extent
    'dense_sum_of_two_powers': lambda k: f'param N\n[| (50 - 3 * i)^{k} + (47 - 3 * j)^{k} | i, j : Range N |]\n',
    'dense_sum_of_two_powers_on_literal_extent':
        lambda k: f'param n\n[| (50 - 3 * i)^{k} + (47 - 3 * j)^{k} | i, j : Range 8 |]\n',
    # a full-rank literal class on a literal extent of 32 (review R7-A, CERT-2): its compression's frames reduced by
    # their values, each entry as one canonical sum, grew threefold in bits a column (85 s at k = 12, compression⟨13⟩
    # lost; main 2.0 s); the family runs to the compression's and the dense core's recipes from k = 16, as main. Its
    # base (i + 2)(j + 1) + 1 is a bilinear form in the two indices, of full rank on the extent
    'power_of_full_rank_bilinear_on_literal_extent':
        lambda k: f'param n\n[| (i * j + i + 2 * j + 3)^{k} | i, j : Range 32 |]\n',
}
POINTS = {'power_of_index_difference': {'n': 3}, 'power_of_reflected_index_on_range': {'N': 4},
          'power_of_shifted_index': {'N': 4}, 'power_of_index_with_slope': {'N': 8},
          'power_of_square_plus_one': {'N': 8}, 'power_of_quadratic': {'N': 8}, 'sum_of_two_powers': {'N': 8},
          'dense_sum_of_two_powers': {'N': 8}}
# the same values as power_of_index_plus_one and power_of_size_as_scale at k = 2^L, written through halves, copies and
# a definition
SPELLED = {
    'nested_squares': (TWOS, lambda k: diagonal(nested('i + 1', levels(k)))),
    'nested_squares_by_definition':
        (TWOS, lambda k: diagonal(nested('i + 1', levels(k), lambda s: f'sq({s})'), definitions=SQUARE)),
    'written_out_copies': (COPIES, lambda k: diagonal(' * '.join(['(i + 1)'] * k))),
    'nested_squares_of_size_as_scale':
        (TWOS, lambda k: diagonal('(i + 1) * ' + nested('n + 1', levels(k), lambda s: f'sq({s})'), definitions=SQUARE)),
    # power_of_signed_index's program past Budget::number_bits = 2^24, where the α check's exact tower gave up
    'power_of_signed_index_past_bits_budget': (LARGE, lambda k: diagonal(f'(2 * i - 2^n + 1)^{k}')),
}
SOURCE_GROWS = {'written_out_copies'}  # k written-out factors: the source itself grows with k

# The k-census's probes, on a Range N at N = 4: one per power question that grew.
RANGE = ('param N >= 2', 'Range N')
RANGED = {
    'sum_of_powers_on_diagonal': lambda k: diagonal(f'(sum t : Range N. (t + 1)^{k})', *RANGE),  # c·I, c = Σ (t + 1)^k
    'sum_of_powers_dense': lambda k: f'param N >= 2\n[| sum t : Range N. (i + t + 1)^{k} | i, j : Range N |]\n',
    'difference_of_powers': lambda k: diagonal(f'((i + 2)^{k} - (i + 2)^{k - 1})', *RANGE),  # (i + 1)·(i + 2)^(k − 1)
    'product_of_powers': lambda k: diagonal(f'(i + 1)^{k} * (i + 2)^{k}', *RANGE),  # ((i + 1)(i + 2))^k
    'comparison_of_powers':  # [i >= j]
        lambda k: f'param N >= 2\n[| [(i + 1)^{k} >= (j + 1)^{k}] | i, j : Range N |]\n',
    'negative_power_plus_one': lambda k: diagonal(f'(i + 1)^(-{k}) + 1', *RANGE),  # in (1, 2], 2 at i = 0
    'power_of_reflected_index_from_bound': lambda k: diagonal(f'(N - i)^{k}', *RANGE),  # N^k at i = 0
    # a sum whose base changes sign, at odd exponents 2k + 1: its sign by its pieces
    # about the root, the odd terms cancelled: Σ_(t<8) (t - 3)^(2k+1) = 4^(2k+1), Σ_(t<6) (2t - 5)^(2k+1) = 0
    'odd_power_sum_changing_sign': lambda k: diagonal(f'(sum t : Range 8. (t - 3)^{2 * k + 1})', *RANGE),
    'odd_power_sum_cancelling_to_zero': lambda k: diagonal(f'(sum t : Range 6. (2 * t - 5)^{2 * k + 1})', *RANGE),
}

# A sum of a power over an extent of value M: a scalar sum's spellings, read as their
# canonical form at a point (power_sum), never the binder iterated over M terms; at N = 4, M = 2^10 .. 2^60, beside the
# index sum (2t + 1)^k they were slower than by 10^4.
VALUES = [2 ** e for e in (10, 12, 14, 16, 20, 24, 32, 40, 60)]
VALUED_RANGE = ('param N >= 2\nparam M >= 2', 'Range N')
VALUED = {
    'sum_value_index': lambda: diagonal('(sum t : Range M. (2 * t + 1)^1000)', *VALUED_RANGE),
    'sum_value_half': lambda: diagonal('(sum t : Range M. (t + 1/2)^3)', *VALUED_RANGE),
    'sum_value_half_large': lambda: diagonal('(sum t : Range M. (t + 1/2)^1000)', *VALUED_RANGE),
    'sum_value_scaled': lambda: diagonal('(sum t : Range M. 0.5 * (t + 1)^1000)', *VALUED_RANGE),
    'sum_value_quotient': lambda: diagonal('(sum t : Range M. ((t + 1) / 2)^1000)', *VALUED_RANGE),
    'sum_value_center': lambda: diagonal('(sum t : Range M. (t - M / 2)^1001)', *VALUED_RANGE),
    # a divisor its guard makes piecewise constant in t, 2 at t = 0 and 1 after it:
    # its sum is 7 div 2 + 7 (M - 1), yet it is read at every one of its M values
    'sum_value_guarded_divisor': lambda: diagonal('(sum t : Range M. 7 div ((1 + [t < 1]) div 1))', *VALUED_RANGE),
}

# The fused sum of two rank-one terms on a literal extent k (its source O(log k)): two disjoint columns (1, c/2, 1),
# real (c = 1) and complex (c = im). The fused sum evaluates each component's vectors at every value of its extent and
# its changes of basis walk every row, so its work grows with k on both (tests/test_fused_complex_vectors.py: the
# complex path within a constant of the real path's)
# The ladder ends at 2^16, the default of the setting construction_plan_size: past it the fused sum's vectors are
# not planned (the report says which setting to raise), and a member would measure that cut and not the sum.
EXTENTS = [2 ** e for e in range(3, 17)]  # k = 8 .. 2^16


def fused_columns(k: int, entry: str) -> str:
    return (f'[| ([i == 0] + {entry} * [i == 1] / 2 + [i == 2]) * [j == 0] + ([i == 4] + {entry} * [i == 5] / 2 '
            f'+ [i == 6]) * [j == 1] | i, j : Range {k} |]\n')


FUSED_ON_EXTENT = {
    'fused_sum_on_literal_extent': lambda k: fused_columns(k, '1'),
    'fused_sum_of_complex_vectors_on_literal_extent': lambda k: fused_columns(k, 'im'),
}


# ---- products and sums of m factors


def factor_product(m: int, parameters: str = 'param n', register: str = 'Qubits n') -> str:
    """(i + 1)(i + 2)…(i + m): polynomial sums multiply out multiplicatively, composed by @ (classes 3m + 1)."""
    return diagonal(' * '.join(f'(i + {t})' for t in range(1, m + 1)), parameters, register)


def complementary_brackets_product(m: int, parameters: str = 'param n >= 3', register: str = 'Qubits n') -> str:
    """Π ([j < 4] + (q + 2)·[j ≥ 4]): complementary bracket sums, which multiply out additively (classes 4m + 2)."""
    return diagonal(' * '.join(f'([j < 4] + {q + 2} * [j >= 4])' for q in range(m)), parameters, register)


def overlapping_brackets_product(m: int, parameters: str = 'param n >= 3', register: str = 'Qubits n') -> str:
    """Π_k ([j < k + 1] + (k + 1)·[j > k − 1]): overlapping bracket sums, intervals counted by their brackets."""
    return diagonal(' * '.join(f'([j < {k + 1}] + {k + 1} * [j > {k - 1}])' for k in range(1, m + 1)), parameters,
                    register)


def disjoint_bracket_pieces(m: int, parameters: str = 'param n >= 8') -> str:
    """Σ (q + 1)·[4q ≤ j < 4q + 4]: disjoint bracket pieces summed."""
    return diagonal('(' + ' + '.join(f'{q + 1} * [j >= {4 * q}] * [j < {4 * q + 4}]' for q in range(m)) + ')',
                    parameters)


def overlapping_bracket_windows(m: int, parameters: str = 'param n >= 8') -> str:
    """Σ (q + 1)·[q ≤ j < q + 3]: overlapping bracket windows summed."""
    return diagonal('(' + ' + '.join(f'{q + 1} * [j >= {q}] * [j < {q + 3}]' for q in range(m)) + ')', parameters)


def sums_of_one_guarded_divisor(m: int) -> str:
    """Σ_(e = 1..m) Σ_(t < e) 7 div ((1 + [t < 1]) div 1): one subformula under m binders of different extents, each
    read under its own binder; its sums are read at every one of their m (m + 1) / 2
    values, work growing faster than the program."""
    return diagonal('(' + ' + '.join(f'(sum t : Range {e}. 7 div ((1 + [t < 1]) div 1))' for e in range(1, m + 1))
                    + ')')


FACTOR_FAMILIES = {'product_of_factors': (factor_product, {'n': 4}),
                   'product_of_complementary_brackets': (complementary_brackets_product, {'n': 8}),
                   'product_of_overlapping_brackets': (overlapping_brackets_product, {'n': 8}),
                   'sum_of_disjoint_bracket_pieces': (disjoint_bracket_pieces, {'n': 10}),
                   'sum_of_overlapping_bracket_windows': (overlapping_bracket_windows, {'n': 10}),
                   'sums_of_one_guarded_divisor': (sums_of_one_guarded_divisor, {'n': 4})}

# ---- sizes: a few shapes at n = 3 .. 100

SHAPES = {
    'product_of_three_factors': factor_product(3, 'param n >= 3'),
    'cube_of_index_plus_one': diagonal('(i + 1)^3', 'param n >= 3'),
    'eighth_power_of_two_to_the_index': diagonal('(2^i)^8', 'param n >= 3'),
    'product_of_two_complementary_brackets': complementary_brackets_product(2),
    'shift': 'param n >= 3\n[| [i == (j + 1) mod 2^n] * (j + 2) | i, j : Qubits n |]\n',
    # past a double: BoundValues drops lo to 1
    'two_to_a_large_multiple_of_index': diagonal('2^(99999 * i)', 'param n >= 3'),
}


# ---- the exponent map's families, each measured at n = 3 (N = 8) or on Range N at N = 8, beside the ones
# above that write the same matrix: a constant base, a 0/1 or sign base, a power of a square, negative exponents,
# products of copies, and a product over a literal extent

QUBITS3, RANGE8 = {'n': 3}, {'N': 8}
MAPPED = {
    'power_of_three_to_the_index_folded': (lambda k: diagonal(f'3^({k} * i)', 'param n >= 1'), QUBITS3),
    'power_of_constant_phase': (lambda k: diagonal(f'phase(1, 7)^{k} * (i + 1)', 'param n >= 1'), QUBITS3),
    'power_of_algebraic_constant': (lambda k: diagonal(f'(1 + sqrt(2))^{k} * (i + 1)', 'param n >= 1'), QUBITS3),
    'power_of_rational_constant': (lambda k: diagonal(f'(2/3)^{k} * (i + 1)', 'param n >= 1'), QUBITS3),
    'power_of_bracket_dense': (lambda k: f'param n >= 1\n[| [i <= j]^{k} | i, j : Qubits n |]\n', QUBITS3),
    'power_of_parity': (lambda k: diagonal(f'(i mod 2)^{k}', 'param n >= 1'), QUBITS3),
    'power_of_sign': (lambda k: diagonal(f'((-1)^i)^{k} * (i + 1)', 'param n >= 1'), QUBITS3),
    'power_in_pauli_weights': (lambda k: f'param n >= 1\nuse pauli(Qubits n)\nsum t : Range n. (t + 2)^{k} * Z(t)\n',
                               QUBITS3),
    'product_of_powers_of_one_base': (lambda k: diagonal(f'(i + 1)^{k} * (i + 1)^{k}', 'param n >= 1'), QUBITS3),
    'power_of_square': (lambda k: diagonal(f'((i + 1)^2)^{k}', 'param n >= 1'), QUBITS3),
    'negative_power': (lambda k: diagonal(f'(i + 1)^(-{k})', 'param n >= 1'), QUBITS3),
    'negative_power_of_two_to_the_index': (lambda k: diagonal(f'(2^i)^(-{k})', 'param n >= 1'), QUBITS3),
    'product_over_extent': (lambda k: diagonal(f'(prod t : Range {k}. (i + 1))', 'param n >= 1'), QUBITS3),
}
# k copies of one matrix multiplied (the language has no M^k): the source grows with k
MATRIX_PRODUCT_COPIES = {
    'matrix_product_of_copies_diagonal': ('D', 'def D = [| [i == j] * (i + 1) | i, j : Qubits n |]\n'),
    'matrix_product_of_copies_shift': ('S', 'def S = [| [i == (j + 1) mod 2^n] | i, j : Qubits n |]\n'),
}
SOURCE_GROWS |= set(MATRIX_PRODUCT_COPIES)

# The symbolic twins: a literal family's exponent written as a parameter m, compiled at m = k (the same matrix as
# the literal member): where a value in the exponent already keeps the work flat
EXPONENT = 'param m >= 1\n'
TWINS = {
    'power_of_index_plus_one': (diagonal('(i + 1)^m', 'param n >= 1\n' + EXPONENT), QUBITS3),
    'power_of_index_difference': ('param n >= 1\n' + EXPONENT + '[| (i - j)^m | i, j : Qubits n |]\n', QUBITS3),
    'power_of_reflected_index_from_bound': (diagonal('(N - i)^m', 'param N >= 2\n' + EXPONENT, 'Range N'), RANGE8),
    'power_of_index': (diagonal('i^m', 'param n >= 1\n' + EXPONENT), QUBITS3),
    'power_of_two_to_the_index': (diagonal('(2^i)^m', 'param n >= 1\n' + EXPONENT), QUBITS3),
    'power_of_three_to_the_index_folded': (diagonal('3^(m * i)', 'param n >= 1\n' + EXPONENT), QUBITS3),
    'power_of_phase': (diagonal('phase(i, 8)^m', 'param n >= 1\n' + EXPONENT), QUBITS3),
    'power_of_constant_phase': (diagonal('phase(1, 7)^m * (i + 1)', 'param n >= 1\n' + EXPONENT), QUBITS3),
    'power_of_imaginary_index':
        (diagonal('(a * im)^m * (1 + a)', 'param n >= 1\n' + EXPONENT, indices='a, b', condition='a == b'), QUBITS3),
    'power_of_algebraic_constant': (diagonal('(1 + sqrt(2))^m * (i + 1)', 'param n >= 1\n' + EXPONENT), QUBITS3),
    'power_of_rational_constant': (diagonal('(2/3)^m * (i + 1)', 'param n >= 1\n' + EXPONENT), QUBITS3),
    'power_of_bracket_dense': ('param n >= 1\n' + EXPONENT + '[| [i <= j]^m | i, j : Qubits n |]\n', QUBITS3),
    'power_of_parity': (diagonal('(i mod 2)^m', 'param n >= 1\n' + EXPONENT), QUBITS3),
    'power_of_sign': (diagonal('((-1)^i)^m * (i + 1)', 'param n >= 1\n' + EXPONENT), QUBITS3),
    'sum_of_powers_on_diagonal':
        (diagonal('(sum t : Range N. (t + 1)^m)', 'param N >= 2\n' + EXPONENT, 'Range N'), RANGE8),
    'sum_of_powers_dense':
        ('param N >= 2\n' + EXPONENT + '[| sum t : Range N. (i + t + 1)^m | i, j : Range N |]\n', RANGE8),
    'power_in_pauli_weights':
        ('param n >= 1\n' + EXPONENT + 'use pauli(Qubits n)\nsum t : Range n. (t + 2)^m * Z(t)\n', QUBITS3),
    'product_of_powers': (diagonal('(i + 1)^m * (i + 2)^m', 'param n >= 1\n' + EXPONENT), QUBITS3),
    'quotient_of_powers': (diagonal('(i + 1)^(m + 1) / (i + 1)^m', 'param n >= 1\n' + EXPONENT), QUBITS3),
    'product_of_powers_of_one_base': (diagonal('(i + 1)^m * (i + 1)^m', 'param n >= 1\n' + EXPONENT), QUBITS3),
    'power_of_square': (diagonal('((i + 1)^2)^m', 'param n >= 1\n' + EXPONENT), QUBITS3),
    'negative_power': (diagonal('(i + 1)^(-m)', 'param n >= 1\n' + EXPONENT), QUBITS3),
    'negative_power_of_two_to_the_index': (diagonal('(2^i)^(-m)', 'param n >= 1\n' + EXPONENT), QUBITS3),
    'product_over_extent': (diagonal('(prod t : Range m. (i + 1))', 'param n >= 1\n' + EXPONENT), QUBITS3),
}


# ---- the anchored family's complicated terms on an L x L torus (tests/test_anchored_complications.py's class, and
# the diagonalization's route cases): a weight that varies with the index, qubit positions at a stride, a sign inside a
# factor; each at L = 2 .. 32, its counts polynomial in the qubits (2 L^2 at most) on an efficient route

LATTICE = [2, 4, 8, 16, 32]
_TORUS = ('param L >= 2\nuse pauli(Qubits ({qubits}))\ndef m(x, y) = {mode}\n'
          'table dx : Range 4 -> Index = (1, -1, 0, 0)\ntable dy : Range 4 -> Index = (0, 0, 1, -1)\n')
_SIGNED = ('def signed(p) = [| (-1)^(parity(j & ((1 << p) - 1)) + bit(j, p)) * [i == j] | i, j : Qubits ({qubits}) '
           '|]\n')
_HOP = ('sum x, y : Range L, d : Range 4. {w}(-im / 2) * gamma0(m(x, y)) @ '
        'gamma1(m((x + dx[d]) mod L, (y + dy[d]) mod L))')


def torus(body: str, spaced: bool = False, signed: bool = False) -> str:
    qubits = '2 * L * L' if spaced else 'L * L'
    head = _TORUS.format(qubits=qubits, mode='2 * x * L + 2 * y' if spaced else 'x * L + y')
    return head + (_SIGNED.format(qubits=qubits) if signed else '') + body + '\n'


LATTICE_TERMS = {
    'lattice_field_polynomial_weight': torus('sum x, y : Range L. (x + 1) * 1/2 * Z(m(x, y))'),
    'lattice_field_staggered_weight': torus('sum x, y : Range L. (-1)^(x + y) * Z(m(x, y))'),
    'lattice_field_indicator_weight': torus('sum x, y : Range L. [x == 0] * Z(m(x, y))'),
    'lattice_field_sign_spaced': torus('sum x, y : Range L. 1/2 * signed(m(x, y))', spaced=True, signed=True),
    'lattice_hopping_polynomial_weight': torus(_HOP.format(w='(x + 1) * ')),
    'lattice_hopping_spaced': torus(_HOP.format(w=''), spaced=True),
    'lattice_hopping_staggered_weight_spaced': torus(_HOP.format(w='(-1)^(x + y) * '), spaced=True),
    'lattice_staggered_mu': torus('(' + _HOP.format(w='') + ') + (sum x, y : Range L. (-1)^(x + y) * Z(m(x, y)))'),
    'lattice_stride_expanded': ('param L >= 2\ntype Fock = Qubits (2 * L * L)\nuse pauli(Fock)\n'
                                'def mode(x,y) = 2 * x * L + 2 * y\n'
                                '(sum x,y : Range L. (-im / 2) * gamma0(mode(x,y)) @ gamma1(mode(x,y)))\n'
                                '+ (sum x,y : Range L. (-im / 2) * gamma0(mode(x,y)) @ gamma1(mode((x+1) mod L,y)))\n'
                                '+ (sum x,y : Range L. (-im / 2) * gamma0(mode(x,y)) @ gamma1(mode((x-1) mod L,y)))\n'),
}


def families() -> dict[str, dict]:
    out = {name: {'axis': 'k', 'point': POINTS.get(name, {'n': 4}), 'members': [(k, make(k)) for k in DOUBLING]}
           for name, make in POWERS.items()}
    out.update({name: {'axis': 'k', 'point': {'n': 4}, 'members': [(k, make(k)) for k in ks]}
                for name, (ks, make) in SPELLED.items()})
    out.update({name: {'axis': 'k', 'point': {'N': 4}, 'members': [(k, make(k)) for k in DOUBLING]}
                for name, make in RANGED.items()})
    out.update({name: {'axis': 'k', 'point': point, 'members': [(k, make(k)) for k in DOUBLING]}
                for name, (make, point) in MAPPED.items()})
    out.update({name: {'axis': 'k', 'point': QUBITS3,
                       'members': [(k, f'param n >= 1\n{define}{" @ ".join([matrix] * k)}\n') for k in COPIES]}
                for name, (matrix, define) in MATRIX_PRODUCT_COPIES.items()})
    out.update({name + '_symbolic': {'axis': 'k', 'point': point, 'parameter': 'm',
                                     'members': [(k, source) for k in DOUBLING]}
                for name, (source, point) in TWINS.items()})
    out.update({name: {'axis': 'm', 'point': point, 'members': [(m, make(m)) for m in FACTORS]}
                for name, (make, point) in FACTOR_FAMILIES.items()})
    for name, source in SHAPES.items():
        out['width_' + name] = {'axis': 'n', 'point': {}, 'parameter': 'n', 'members': [(n, source) for n in WIDTHS]}
    out.update({name: {'axis': 'M', 'point': {'N': 4}, 'parameter': 'M', 'members': [(m, make()) for m in VALUES]}
                for name, make in VALUED.items()})
    out.update({name: {'axis': 'k', 'point': {}, 'members': [(k, make(k)) for k in EXTENTS]}
                for name, make in FUSED_ON_EXTENT.items()})
    for name, family in out.items():
        family['valued'] = family['axis'] in ('k', 'M') and name not in SOURCE_GROWS
    return out


def lattice_families() -> dict[str, dict]:
    """LATTICE_TERMS as families in the side L. They are measured by `tools/growth.py run --only NAME` and by
    tests/test_anchored_complications_growth.py, and kept out of families(): the baseline
    (tools/growth/baseline-main.json) holds the other families, and these need routes the baseline build does not
    have."""
    return {name: {'axis': 'L', 'point': {}, 'parameter': 'L', 'members': [(n, source) for n in LATTICE],
                   'valued': False} for name, source in LATTICE_TERMS.items()}


def point_of(family: dict, x: int) -> dict:
    """The member's parameter values: the family's point, its `parameter` (if any) set to x."""
    return {**family['point'], family['parameter']: x} if 'parameter' in family else dict(family['point'])
