"""Powers in normal forms. A formula written as it reads keeps its sort, so a scalar power's
base stays scalar and the normal form has the program's denotation: the scalar 2N written 2 * N is an index, and
(2 * N)^-1 is 0, not 1/(2N). And the exponential split decreases the termination order for every shape its groups
take: a closed or one-sided group split off a mixed factor, mixed groups each with a one-sided summand, a split that
index-map extraction makes, a factor that occurs inside another, a sign's exponent read through an even modulus. The
dev and asan builds check every application against the order, and with --marble-normalize's enforce-termination-order
(ENFORCED) a shape that breaks it fails as error.internal."""
import pytest

import marble_quantum as marble
from marble_quantum.syntax import core_mlir, core_mlir_read
from boundary import needs_opt, opt, same_denotation

# a miss of the termination order an error (in the builds with assertions; without them the option does nothing)
ENFORCED = 'enforce-termination-order=true'


def normal(source: str):
    """The checked program and its normal form, read back."""
    prog = marble.check_source(source)
    text = opt([('p', core_mlir.program(prog))], '--marble-unfold', f'--marble-normalize={ENFORCED}')[0]
    return prog, core_mlir_read.read(text, 'p')


def comp(body: str, axes: str = 'i, j : Range N') -> str:
    return f'param N >= 1\ntable w : Range 2 -> Value = (0.5, 3)\n[| {body} | {axes} |]\n'


SCALAR_BASES = [
    comp('(j - j + 2.0 * N)^(i - 1) * [i == j]'),  # the scalar 2.0 * N keeps its sort, so this is no index power
    'param N >= 1\nsum a : Range 2. [| (2.0 + a - a)^(j - 1) * [i == j] | i, j : Range N |]\n',
    comp('((2.0 + i - i) - 1.5)^(N - 2) * w[0]^((i - i + 2) - N)'),  # 0.5^(N - 2) is 4 * 2^-N, a Laurent power
    comp('(j - j + 1.0 * N)^(i - 2)'),  # the scalar N, 1.0 * N
    comp('(i - i + 3.0)^(j - N) * (j - j + 0.5)^(i - 1)'),
    comp('(2.0 * 0 + N)^(i - 1)'),  # a scalar product's 0 is 0.0: pruning keeps 0.0 + N scalar
    comp('(i * 0 + 2.0 * N * 0 + N)^(j - 1)'),
    comp('(N * (i - i + 1.5) - 0.5 * N)^(j - 2)'),  # the scalar N again, by cancellation
    comp('((w[0] / w[0]) * ((i * 0) + j) + 2.0 * (i - i))^((j - N) - 1)'),
    comp('exp(2.0 * (i - i) + 1) * (j - j + 2.0)^(i - N)'),
]


@needs_opt
@pytest.mark.parametrize('source', SCALAR_BASES)
def test_a_scalar_base_keeps_its_sort(source):
    prog, read = normal(source)
    assert same_denotation(prog, read, 'p', wider=True) == 3



# A parameter's power whose exponent is -1 at the domain's least size, (1.0 * d)^(L - 1) at L = 0: its base has no
# valuation, and the shift a prime's power takes must not divide the coefficient by 0 (a FLINT abort).
PARAMETER_BASES = [
    'param L\nparam d >= 2\n[| [i == j] / (1.0 * d) ^ (L - 1) | i, j : Range 2 |]\n',
    'param L\nparam d >= 2\n[| [i == j] * (1.0 * d) ^ (L - 1) | i, j : Range 2 |]\n',
    'param L\nparam d >= 2\n[| 3.0 * [i == j] * (1.0 * d) ^ (2 * L - 1) | i, j : Range 2 |]\n',
    'param L >= 1\nparam d >= 2\n[| [i == j] / (1.0 * d) ^ (L - 1) | i, j : Range 2 |]\n',
]


@needs_opt
@pytest.mark.parametrize('source', PARAMETER_BASES)
def test_a_parameter_base_takes_no_shift(source):
    prog, read = normal(source)
    assert same_denotation(prog, read, 'p', wider=True) == 3

SPLITS = [
    ('(j - 1)^(i + 1)', None),  # a one-sided exponent's closed group: (j - 1)^1 a group of the product's own
    ('(j + 1)^(i + 1)', None),
    ('(1.5 + 0.5) * (j - 1)^((i + 2) - 1)', None),  # the sort fuzzer's: after constant extraction
    ('(i + 1)^(N * j + N)', None),
    ('exp(i * j + i + 1)', None),  # a mixed group and a closed one
    ('(-1)^(i * j + i + 1)', None),
    ('exp(i * j + 1)', None),
    ('2.0^(i * j + 1)', None),
    ('exp(i + j)', None),
    ('(i + j)^(i + 1)', None),
    ('(i + 1)^(2 * (j + 1))', None),  # index-map extraction makes (i + 1)^(k + 2), which splits
    ('exp(i * j + 2 * (j + 1))', None),
    ('(-1)^(i * j + 2 * (j + 1))', None),
    ('2.0^(i * j + 2 * (j + 1))', None),
    ('phase(i * j + 2 * (j + 1), N)', None),
    ('2^(i + j) * [2^(i + j) < N]', None),  # the split factor inside another: split there too
    ('(j - 1)^(i + 1) * [(j - 1)^(i + 1) < N]', None),
    ('exp(i.1 * j.1 + i.1 + i.2 * j.2 + i.2)', 'i : Range N * Range 2, j : Range N * Range 2'),  # two mixed groups
    ('(-1)^(i.1 * j.1 + i.1 + i.2 * j.2 + i.2 + 1)', 'i : Range N * Range 2, j : Range N * Range 2'),
    ('exp(i.1 * j.1 + i.2 * (2 * j.1 + 1))', 'i : Range N * Range 2, j : Range N * Range 2'),
    ('(j + 1)^(i.1 + i.2)', 'i : Range N * Range 2, j : Range N'),
    ('(-1)^(i.1 * j + i.1 + i.2 * j + i.2)', 'i : Range N * Range 2, j : Range N'),
    # a split factor inside another split factor's pieces, split there too (the rewrite walks its images)
    ('2^(i.1 + j.1) * 3^(2^(i.1 + j.1) + j.1 + i.1 * j.1 + i.2 + i.2 * i.2) * [3^(2^(i.1 + j.1) + j.1 + i.1 * j.1 + i.2'
     ' + i.2 * i.2) < N]', 'i : Range N * Range 2, j : Range N * Range 2'),
    ('exp(i.1 + j.1) * exp(exp(i.1 + j.1) + j.1 + i.2) / (1 + exp(exp(i.1 + j.1) + j.1 + i.2))',
     'i : Range 2 * Range 2, j : Range 2 * Range 2'),
    ('2^(i.1 + j.1 + N) * 3^(2^(i.1 + j.1 + N) + j.1 + i.2) * [3^(2^(i.1 + j.1 + N) + j.1 + i.2) < N]',
     'i : Range 2 * Range 2, j : Range 2 * Range 2'),
]


@needs_opt
@pytest.mark.parametrize('body, axes', SPLITS)
def test_the_exponential_split_decreases_the_order(body, axes):
    prog, read = normal(comp(body, axes or 'i, j : Range N'))
    assert same_denotation(prog, read, 'p', wider=True) == 3


# A sign's exponent under a modulus that is even at every size: the split reads the sum inside it, since
# (-1)^(e mod 2m) = (-1)^e (math::components), so the order's splits count must read those summands too
# (MeasureCounts.cpp). Under an odd modulus, or one that is not even at every size (2^(N - 1) is 1 at N = 1), the split
# reads nothing through and the sign stays whole. The sums: a part that is no bare axis beside a column part, the same
# beside a closed part, two bare parts, and an even summand beside a column part and a closed one.
EVEN_MODULI = ['2', '4', '2^N', '(2 * N)', '2^(N + 1)']
MODULI_NOT_EVEN_AT_EVERY_SIZE = ['3', '2^(N - 1)']
SUMS_UNDER_A_MODULUS = ['i * i + j', 'i * i + N', 'i + j', '2 * i + j + 1']


@needs_opt
@pytest.mark.parametrize('modulus', EVEN_MODULI + MODULI_NOT_EVEN_AT_EVERY_SIZE)
@pytest.mark.parametrize('exponent', SUMS_UNDER_A_MODULUS)
def test_the_exponential_split_of_a_sign_under_a_modulus_decreases_the_order(exponent, modulus):
    prog, read = normal(comp(f'(-1)^(({exponent}) mod {modulus})'))
    assert same_denotation(prog, read, 'p', wider=True) == 3


def scale_factor(source: str) -> str:
    """The normal form's text and its scale's factor: the program normalized whole."""
    text = opt([('p', core_mlir.program(marble.check_source(source)))], '--marble-unfold',
               f'--marble-normalize={ENFORCED}')[0]
    factors = [line.split('"')[1] for line in text.splitlines() if line.startswith('#f') and '^' in line]
    return text, factors


@needs_opt
@pytest.mark.parametrize('k', [4, 10, 20, 40])
def test_a_scale_of_a_power_of_a_sum_stays_a_power(k):
    """A scale's factor must not be expanded to its canonical form (a + ... + h)^10 past the text budget;
    written as its
    factors' powers, the power stays, and the text is its program's."""
    source = f'param a >= 1\nparam b >= 1\nparam c >= 1\nparam d >= 1\n({"+".join("abcd")})^{k} * [| [i <= j] | i, j : Range a |]\n'
    text, factors = scale_factor(source)
    assert factors == [f'(a + b + c + d) ^ {k}'] and len(text) < 400


@needs_opt
@pytest.mark.parametrize('k, base', [(12, '(N + 1)'), (16, '(N + 1)'), (20, '2')])
def test_a_scale_shared_k_deep_is_one_power(k, base):
    """def X0 = s·U, X(k + 1) = Xk @ Xk floats a factor of 2^k copies of s; written as powers it is
    s ^ 2^k, whatever s is (the canonical form of (N + 1)^4096 must not take the work budget)."""
    lines = ['param N >= 1', f'def X0 = {base} * [| [i <= j] | i, j : Range N |]']
    lines += [f'def X{m + 1} = X{m} @ X{m}' for m in range(k)] + [f'X{k}']
    text, factors = scale_factor('\n'.join(lines) + '\n')
    assert len(factors) == 1 and len(factors[0]) < 40 and len(text) < 2000, factors
    prog, read = normal('\n'.join(lines[:2] + lines[2:4] + ['X2']) + '\n')  # small enough to evaluate
    assert same_denotation(prog, read, 'p', wider=True) == 3


U = '[| [i <= j] | i, j : Range N |]'
SCALES = [  # (the program's matrix, its scale's factor, None where it scales nothing)
    (f'(1 + 2) * {U}', '3'),
    ('[| (1 + 2) * [i <= j] | i, j : Range N |]', '3'),
    (f'(1 + 1 + 1 + 1) * {U}', '4'),
    ('[| (2 - 2) | i, j : Range N |]', '0'),
    (f'((N + 1) * (N + 1) - (N + 1) ^ 2) * {U}', '0'),
    (f'((N + 1) - N) * {U}', None),
    (f'exp(0) * {U}', None),
    (f'(N ^ 0) * {U}', None),
    (f'((-1) ^ (2 * N)) * {U}', None),
    (f'(0.5 * 2) * {U}', None),
    (f'(0.5 * 2 * N) * {U}', '1.0 * N'),  # of the scale's sort: N alone is an index
    (f'(2.0 * N * 0.5) * {U}', '1.0 * N'),
    (f'((N + N) * N) * {U}', '2 * N ^ 2'),
    (f'(1 / 2 ^ 100) * {U}', '1 / 2 ^ 100'),  # its value's text is longer: kept
    (f'((N + 1) * (N + 1)) * {U}', '(N + 1) ^ 2'),  # never the product's form, which expands it
    (f'((N + 1) ^ 14 + 1) * {U}', '(N + 1) ^ 14 + 1'),  # its form expands, so it is not made
    (f'(((-1) ^ N) ^ 2) * {U}', None),  # 1 as a power of a sign, as a product of its copies
    (f'((-1) ^ N * (-1) ^ N) * {U}', None),
    (f'((-1) ^ N * (-1) ^ (N + 2) * N) * {U}', 'N'),  # an index product: its sort
]


def scale_of(text: str):
    """The text of the normal form's one scale's factor, or None where it has no scale."""
    attrs = {line.split(' = ')[0]: line.split('"')[1] for line in text.splitlines() if line.startswith('#f')}
    scales = [line.split('(')[1].split(')')[0] for line in text.splitlines() if 'marble.scale' in line]
    assert len(scales) <= 1, text
    return attrs[scales[0]] if scales else None


@needs_opt
@pytest.mark.parametrize('matrix, factor', SCALES)
def test_a_scale_factor_is_simplified(matrix, factor):
    """A scale's factor written as its factors' powers must not keep them as built, 1 + 2 and (N + 1) - N; each
    distinct factor is its canonical form where no longer, and the literals fold, of the scale's sort."""
    source = f'param N >= 1\n{matrix}\n'
    text = opt([('p', core_mlir.program(marble.check_source(source)))], '--marble-unfold',
               f'--marble-normalize={ENFORCED}')[0]
    assert scale_of(text) == factor, text
    prog, read = normal(source)
    assert same_denotation(prog, read, 'p', wider=True) == 3


ORDERS = [  # programs whose normal forms another order of the rules must reach (the random strategies)
    'param N >= 1\n[| (-1)^((N - i)) * (-1)^((2 + N)) * (1 - 1 + [i < N]) | i, j : Range N |]\n',  # a generated program (seed 1)
    'param N >= 1\n[| (-1)^(N - i) * (-1)^(N + j) * [i <= j] | i, j : Range N |]\n',
    'param N >= 1\n((-1)^N * 2) * [| (-1)^(N + i) * [i == j] | i, j : Range N |]\n',
]


@needs_opt
@pytest.mark.parametrize('source', ORDERS)
def test_every_random_order_reaches_the_strategy_s_normal_form(source):
    """A random order must not leave the scale ((-1) ^ N) ^ 2, which is 1, where the strategy leaves none: the
    canonical form of a sign's power must reduce as the product of its copies does; marble-opt compares each
    random order's normal form with the strategy's and fails where they differ."""
    text = core_mlir.program(marble.check_source(source))
    for seed in range(1, 9):
        opt([('p', text)], '--marble-unfold', f'--marble-normalize=random-seed={seed} {ENFORCED}')
