"""Normalizing a normal form changes nothing, byte for byte, where the program nests Kronecker and matrix products
whose operands are shared values. A rule's right side keeps the factors its copies share as one group of a Kronecker
product (Terms::make, Term::keepsKroneckerGroups), so that a prefix shared by many copies is written once; the normal
form must not show that group: its ⊗ is flat and its sharing invisible, so that read back it
is the same normal form. A fuzz finding: (X + 2J) ⊗ (X + 2J), X a Kronecker product, was printed as
%3 = kron %2, %2 with %2 = kron %0, %1, and flattened only when normalized again.

The programs are generated in seeded random orders of their operands; each normal form is normalized again by the
strategy and by seeded random orders of the rules, and must come back unchanged."""
import random
import re

import pytest

import marble_quantum as marble
from boundary import needs_opt, opt
from marble_quantum.syntax import core_mlir

ENFORCED = 'enforce-termination-order=true'
NORMALIZE = ('--marble-unfold', f'--marble-normalize=fork-check=true {ENFORCED}')
RULE_ORDERS = range(1, 5)

DEFINITIONS = '''param N >= 2
def A = [| [i <= j] | i, j : Range N |]
def B = [| [j == i + 1] | i, j : Range N |]
def D = [| [i == j] * (i + 1) | i, j : Range N |]
def P = [| [j == i + 1] | i : Range 2, j : Range 3 |]
def Q = [| 2 | i : Range 2, j : Range 3 |]
def R = [| i + j | i, j : Range 2 |]
def S = P + Q
def T = A + B
def K = A kron R
def L = (sum k : Range 2. [| [i.1 == k] * [j == k + 1] + 2 | i : Range 2 * Range 2, j : Range 3 |])
def M = A @ B
'''
# Values a Kronecker product may take, shared wherever a program names them twice; and the square ones a matrix
# product may take. S, T and L are sums, so that matrix distribution copies the factors around them; K is itself a
# Kronecker product, the group a copy shares.
KRON_OPERANDS = ['S', 'T', 'K', 'L', 'R', 'P', 'M', '(S kron K)', '(K + K)']
SQUARE_OPERANDS = ['A', 'B', 'D', 'T', 'M', '(A + D)']
PROGRAMS = 48


def nest(rng: random.Random) -> str:
    """One nest, its operands drawn with repetition in a random order: a Kronecker product, a matrix product, a
    Kronecker product with a matrix product as a factor, or a shared nest used twice."""
    kind = rng.randrange(4)
    if kind == 0:
        return ' kron '.join(rng.choices(KRON_OPERANDS, k=rng.randint(2, 3)))
    if kind == 1:
        return ' @ '.join(rng.choices(SQUARE_OPERANDS, k=rng.randint(2, 3)))
    if kind == 2:
        product = '(' + ' @ '.join(rng.choices(SQUARE_OPERANDS, k=2)) + ')'
        factors = [product, *rng.choices(KRON_OPERANDS, k=rng.randint(1, 2))]
        rng.shuffle(factors)
        return ' kron '.join(factors)
    if rng.randrange(2):
        return '(' + ' kron '.join(rng.choices(KRON_OPERANDS, k=2)) + ')'
    return '(' + ' @ '.join(rng.choices(SQUARE_OPERANDS, k=2)) + ')'


def program(seed: int) -> str:
    rng = random.Random(seed)
    shared = nest(rng)
    square = not re.search(r'\bkron\b', shared) and shared.count('@') > 0
    use = rng.choice(['U @ U', 'U @ A @ U']) if square else rng.choice(['U kron U', 'U kron S kron U', 'K kron U'])
    return f'{DEFINITIONS}def U = {shared}\n{use}\n'


def texts() -> list[tuple[str, str]]:
    return [(f'nest {seed}', core_mlir.program(marble.check_source(program(seed), f'nest{seed}.mb')))
            for seed in range(PROGRAMS)]


def kronecker_operands_that_are_kronecker_products(normal: str) -> list[str]:
    """Each kron whose operand is the value of another kron: a group the normal form shows."""
    made_by_kron = set(re.findall(r'(%\w+) = marble\.kron ', normal))
    nested = []
    for operands in re.findall(r'= marble\.kron ([^:]+):', normal):
        nested += [o for o in re.findall(r'%\w+', operands) if o in made_by_kron]
    return nested


@needs_opt
def test_a_normal_form_of_shared_nests_shows_no_kronecker_group():
    for (name, _), normal in zip(texts(), opt(texts(), *NORMALIZE)):
        assert not kronecker_operands_that_are_kronecker_products(normal), (name, normal)


@needs_opt
def test_normalizing_a_normal_form_of_shared_nests_gives_it_again():
    programs = texts()
    normal = opt(programs, *NORMALIZE)
    named = [(name, text) for (name, _), text in zip(programs, normal)]
    again = opt(named, f'--marble-normalize={ENFORCED}')
    for (name, _), first, second in zip(programs, normal, again):
        assert second == first, (name, first, second)


@needs_opt
@pytest.mark.parametrize('order', RULE_ORDERS)
def test_a_random_order_of_the_rules_leaves_a_normal_form_of_shared_nests_unchanged(order):
    programs = texts()
    normal = opt(programs, *NORMALIZE)
    named = [(name, text) for (name, _), text in zip(programs, normal)]
    again = opt(named, f'--marble-normalize=random-seed={order} fork-check=false {ENFORCED}')
    for (name, _), first, second in zip(programs, normal, again):
        assert second == first, (name, first, second)
