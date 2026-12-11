"""A rule writes the right side its header declares (no rule changes meaning outside its header).

ScaleSplit.h declares rhs() = Σ_summand ⟦before · summand · after⟧, a sum of comprehensions (Lean: Rules/Exploration/
ScaleSplit.lean, ⟦(p + q)·s⟧ → ⟦p·s⟧ + ⟦q·s⟧). Its when() (multiply_out_additively →
preparePartitionProduct) stores Scope::preparedRight, and Rule.h's savedRight writes that instead: on two or more
partitions of one index it writes diag(Π partitions) @ ⟦rest⟧, a matrix product, under scale split's name. Separately,
Writing.cpp's writeRightSide passes every rule's written right side through groupIntervalPartitionFactors, so
diagonal factors no longer writes the split its header declares either."""
import pytest

from simulated import applied

ENTRIES = [
    '[| (3 * [j < 2] + 4 * [2 <= j]) * (5 * [j < 5] + 6 * [5 <= j]) * [i == ((j + 1) mod N)] | i, j : Range N |]',
    '[| [i == j] * (3 * [j < 2] + 4 * [2 <= j]) * (5 * [j < 5] + 6 * [5 <= j]) | i, j : Range N |]',
    '[| (3 * [j < N - 1] + 4 * [N - 1 <= j]) * (5 * [j < N - 2] + 6 * [N - 2 <= j]) | i, j : Range N |]',
]


@pytest.mark.parametrize('entry', ENTRIES)
def test_scale_split_writes_a_sum_of_comprehensions(entry):
    text, applications = applied(f'param N >= 8\n{entry}\n', 'scale split')
    assert applications == 1
    written = [line for line in text.splitlines() if ' = marble.' in line]
    assert any('marble.add' in line for line in written), written
    assert not any('marble.matmul' in line for line in written), written


@pytest.mark.parametrize('entry', ENTRIES[1:2])
def test_diagonal_factors_splits_its_first_factor_apart(entry):
    text, applications = applied(f'param N >= 8\n{entry}\n', 'diagonal factors')
    assert applications == 1, text
    written = [line for line in text.splitlines() if ' = marble.' in line]
    assert any('marble.matmul' in line for line in written), written
