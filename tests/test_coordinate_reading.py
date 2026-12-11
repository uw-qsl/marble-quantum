"""Equivalent bit predicates and diagonals projected through whole coordinates."""

import pytest

from simulated import circuits_match, diagonal, stored_dense


@pytest.mark.parametrize("source", [
    "[bit(i, 1) == 1]",
    "[0 != bit(j, 1)]",
    "[bit(j, 1) >= 1]",
    "[0 < bit(i, 1)]",
    "[((i >> 1) mod 2) == 1]",
    "1 - [bit(j, 1) <= 0]",
])
@pytest.mark.parametrize(("extent", "size", "sizes", "domain"), [
    ("(2 + 1)", 3, {}, ""),
    ("N", 5, {"N": 5}, "param N >= 5\n"),
    ("(2^n)", 8, {"n": 3}, "param n >= 2\n"),
])
def test_equal_bit_tests_on_expression_and_parameter_extents(source, extent, size, sizes, domain):
    entry = f"{domain}[| [i == j] * ({source}) | i,j : Range {extent} |]"
    circuits_match(entry, sizes, diagonal([(coordinate >> 1) & 1 for coordinate in range(size)]))


@pytest.mark.parametrize("weight", [
    "(2 + t) * (i.2 - 2*t) * (j.1 + 1)",
    "(2 + t) * (j.2 - 2*t) * (i.1 + 1)",
])
def test_projected_factors_agree_after_row_column_identification(weight):
    source = f"dsum t : Range 3. [| [i == j] * ({weight}) | i,j : Range 2 * Range 3 |]"

    def entry(row, column):
        t, a, b = row
        return (2 + t) * (b - 2*t) * (a + 1) if row == column else 0

    circuits_match(source, {}, stored_dense(entry, (3, 2, 3)))
