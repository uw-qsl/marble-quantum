"""A side with no axes (the Unit type) under every operation that can hold a matrix: every case compiles, and every
circuit its frontier writes is the matrix the program denotes, on every column (tests/frontier_soundness.py).

Unit is the product of no types: one value, the empty tuple, and no axes; a matrix with Unit rows is a row vector,
with Unit columns a column vector, with both a single number. The compiler writes a value over a side's axes (the
variable over them, a pin [x = y] of two such variables, a run of axes) as the axis itself over one axis and as a
tuple over two or more. Over no axes there is nothing to write: the one value, which no formula reads. A builder that
wrote a tuple whatever the count refused `sum k : Range 2. k * [| 1 | i : Unit |]` with "tuple: takes 2 or more
argument(s), not 0": a scale that reads a family's index is built as a diagonal on its output, here Unit
(tests/programs/boundary/P10.mb, P11.mb).

The family: rows and columns each Unit, Range 1 (one axis, of one value), Range 2, or Unit * Range 2 (one axis, inside
a product with Unit); a body that is constant, or that reads every axis there is; under each operation below; and a
scale that reads a family's index of each kind of type (one axis, two, one beside Unit, nested families). The cases
with an axis on both sides were right before the fix and are its neighbours."""
import itertools

import pytest

import frontier_soundness as F
import marble_quantum as marble

# A side's type, and how a body reads its axis ({v} the variable; None for Unit, which has no axis to read).
SIDES = {'Unit': None, 'Range 1': '{v}', 'Range 2': '{v}', 'Unit * Range 2': '{v}.2'}
BODIES = ('constant', 'reads its axes')
Z = '[| [i == j] * (-1)^i | i, j : Range 2 |]'
TABLE = 'table w : Range 2 -> Value = (1, 3)\n'
# Each operation on the matrix {m}; {other} is the matrix of the same type with the other body, {reads_k} the matrix
# with the family's index k added to its body.
OPERATIONS = {
    'alone': '{m}',
    'scaled': '3 * {m}',
    'scaled by a bound index under a sum': 'sum k : Range 2. k * {m}',
    'scaled by a bound index under a direct sum': 'dsum k : Range 2. k * {m}',
    'scaled by a table at a bound index under a sum': TABLE + 'sum k : Range 2. w[k] * {m}',
    'scaled by a table at a bound index under a direct sum': TABLE + 'dsum k : Range 2. w[k] * {m}',
    'reading a bound index under a sum': 'sum k : Range 2. {reads_k}',
    'reading a bound index under a direct sum': 'dsum k : Range 2. {reads_k}',
    'summed over Unit': 'sum u : Unit. {m}',
    'direct-summed over Unit': 'dsum u : Unit. {m}',
    'added to another': '{m} + {other}',
    'Kronecker-multiplied on the right': f'{{m}} kron {Z}',
    'Kronecker-multiplied on the left': f'{Z} kron {{m}}',
    'Kronecker-multiplied by another': '{m} kron {other}',
    'transposed': 'transpose({m})',
    'multiplied through its columns': '{m} @ transpose({m})',
    'multiplied through its rows': 'transpose({m}) @ {m}',
    'Kronecker-multiplied, scaled by a bound index under a sum': f'sum k : Range 2. (k + 1) * ({{m}} kron {Z})',
    'Kronecker-multiplied by another, scaled by a bound index under a sum': 'sum k : Range 2. k * ({m} kron {other})',
    'Kronecker-multiplied, direct-summed over Unit': f'dsum u : Unit. ({{m}} kron {Z})',
    'transposed, scaled by a bound index under a sum': 'sum k : Range 2. k * transpose({m})',
    'multiplied, scaled by a bound index under a sum': 'sum k : Range 2. k * ({m} @ transpose({m}))',
}


def matrix(rows: str, cols: str, body: str, reads_k: bool = False) -> str:
    """The comprehension of type `rows` <- `cols` with the body named (BODIES), plus k where `reads_k`."""
    axes = [SIDES[side].format(v=v) for side, v in ((rows, 'i'), (cols, 'j')) if SIDES[side] is not None]
    value = '2' if body == 'constant' else ' + '.join(['1'] + [f'{c} * {a}' for c, a in zip((1, 2), axes)])
    return f'[| {value}{" + k" if reads_k else ""} | i : {rows}, j : {cols} |]'


def program(rows: str, cols: str, body: str, operation: str) -> str:
    other = BODIES[1 - BODIES.index(body)]
    return OPERATIONS[operation].format(m=matrix(rows, cols, body), other=matrix(rows, cols, other),
                                        reads_k=matrix(rows, cols, body, reads_k=True)) + '\n'


CASES = list(itertools.product(SIDES, SIDES, BODIES, OPERATIONS))


def compiles_to_its_matrix(observed: F.Observed, what) -> None:
    assert observed.status == 'compiled' and not observed.findings, (what, observed.status, observed.message,
                                                                     observed.findings)
    assert observed.compared >= 1, (what, observed.unchecked)


@pytest.mark.parametrize('rows, cols, body, operation', CASES,
                         ids=[f'{r} <- {c}, {b}, {o}' for r, c, b, o in CASES])
def test_a_side_with_no_axes_compiles_to_its_matrix(rows, cols, body, operation):
    source = program(rows, cols, body, operation)
    compiles_to_its_matrix(F.check_at(marble.check_source(source), {}, {}), source)


# A family's index type, and a weight that reads each of its axes.
INDICES = {'Range 1': 'k + 2', 'Range 2': 'k', 'Range 2 * Range 3': 'k.1 + 2 * k.2', 'Range 2 * Unit': 'k.1 + 1',
           'Unit * Range 2': 'k.2'}
FAMILIES = [f'{kind} k : {index}. ({weight}) * {{m}}' for kind in ('sum', 'dsum') for index, weight in INDICES.items()]
FAMILIES += ['sum k : Range 3. sum l : Range 2. (k + l) * {m}', 'dsum k : Range 3. sum l : Range 2. (k * l + 1) * {m}']
SCALED = list(itertools.product(SIDES, SIDES, FAMILIES))


@pytest.mark.parametrize('rows, cols, family', SCALED, ids=[f'{r} <- {c}, {f}' for r, c, f in SCALED])
def test_a_scale_by_a_familys_index_of_any_type_compiles_to_its_matrix(rows, cols, family):
    source = family.format(m=matrix(rows, cols, 'reads its axes')) + '\n'
    compiles_to_its_matrix(F.check_at(marble.check_source(source), {}, {}), source)


@pytest.mark.parametrize('name', ['P10', 'P11'])
def test_the_programs_that_showed_it_compile_to_their_matrices_at_each_size(name):
    whole, observed = F.check_program(F.ROOT / 'tests' / 'programs' / 'boundary' / f'{name}.mb')
    assert whole is None and observed, (name, whole)
    for at_size in observed:
        compiles_to_its_matrix(at_size, (name, at_size.point))
