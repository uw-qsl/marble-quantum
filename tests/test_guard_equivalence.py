"""Guard support follows exact values in the compiler and in both evaluators."""
import itertools
import operator
from fractions import Fraction

import marble_quantum as marble
import numpy as np
import pytest
from marble_quantum._native import math

from growth_targets import order
from simulated import circuits_match, costs, report
import work_measure


COMPARISONS = {
    "==": (operator.eq, "==", "!="),
    "!=": (operator.ne, "!=", "=="),
    "<": (operator.lt, ">", ">="),
    "<=": (operator.le, ">=", ">"),
    ">": (operator.gt, "<", "<="),
    ">=": (operator.ge, "<=", "<"),
}
EXTENTS = (8, 2**32, 2**60, 2**100)
VALUE_ONES = ("1", "1.0", "1.000", "(2/2)", "(2 div 2)", "(2-1)")
INDEX_ONES = ("1", "(2 div 2)", "(2-1)")
COMPOUND_GUARD = "param N >= 2\n[| [i != j and N != 8] * (i+j) | i,j : Range N |]"


def spell_guard(op, left, right, spelling, reverse):
    _, reversed_op, complement = COMPARISONS[op]
    if spelling == "direct":
        written_op = op
    else:
        written_op = complement
    if reverse:
        left, right = right, left
        written_op = COMPARISONS[written_op][1]
    comparison = f"{left} {written_op} {right}"
    if spelling == "direct":
        return f"[{comparison}]"
    if spelling == "not":
        return f"[not ({comparison})]"
    return f"({spelling} - [{comparison}])"


def check_guarded_zero(source, matrix, hits, code):
    checked = marble.check_source(source)
    doubles = marble.evaluate_with_doubles(checked, {}, {})
    exact = marble.evaluate(checked, {}, {})
    assert sum(doubles.hits.values()) == sum(exact.hits.values()) == hits
    np.testing.assert_allclose(np.asarray(doubles.matrix, dtype=complex), matrix, atol=1e-12)
    exact_entries = np.array([[float(entry.rational()) for entry in row] for row in exact.matrix])
    np.testing.assert_allclose(exact_entries, matrix, atol=1e-12)
    result = report(source, {})
    obligations = [site for site in result["obligations"]["obligations"] if site["code"] == code]
    assert obligations
    assert sum(site["state"] == "witnessed" for site in obligations) == bool(hits)
    assert all(site["state"] in {"proved", "witnessed"} for site in obligations)
    assert bool(result["frontier"]) == (hits == 0)
    if not hits:
        circuits_match(source, {}, matrix, frontier="⟨")


@pytest.mark.parametrize("op", COMPARISONS)
@pytest.mark.parametrize("spelling", ("direct", "not", *VALUE_ONES))
@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("guard_first", (False, True))
def test_value_guards_at_a_shifted_pole(op, spelling, reverse, guard_first):
    extent = 4
    active = COMPARISONS[op][0]
    guard = spell_guard(op, "i", "j + 1", spelling, reverse)
    reciprocal = "(1 / (j + 1 - i))"
    body = f"{guard} * {reciprocal}" if guard_first else f"{reciprocal} * {guard}"
    source = f"[| {body} | i,j : Range {extent} |]"
    matrix = np.array([[float(Fraction(active(i, j + 1), j + 1 - i)) if i != j + 1 else 0
                        for j in range(extent)] for i in range(extent)])
    check_guarded_zero(source, matrix, (extent - 1) * active(1, 1), "zero")


@pytest.mark.parametrize("op", COMPARISONS)
@pytest.mark.parametrize("spelling", ("direct", "not", *INDEX_ONES))
@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("guard_first", (False, True))
def test_index_guards_at_a_pole(op, spelling, reverse, guard_first):
    extent = 4
    active = COMPARISONS[op][0]
    guard = spell_guard(op, "j", "0", spelling, reverse)
    div = "(1 div j)"
    product = f"{guard} * {div}" if guard_first else f"{div} * {guard}"
    source = f"[| [i == j + {product}] | i,j : Range {extent} |]"
    rows = [j + (active(j, 0) * (1 // j) if j else 0) for j in range(extent)]
    matrix = np.array([[i == row for row in rows] for i in range(extent)], dtype=float)
    check_guarded_zero(source, matrix, extent * active(0, 0), "modulus")


@pytest.mark.parametrize("guard,active", [
    ("1.01 - [i == j]", lambda i, j: Fraction(101, 100) - (i == j)),
    ("2.0 - [i == j]", lambda i, j: 2 - (i == j)),
    ("1.0 - [i == j + 1]", lambda i, j: i != j + 1),
    ("1.0 - [i != j]", lambda i, j: i == j),
])
def test_a_value_guard_does_not_mask_a_reachable_pole(guard, active):
    source = f"[| ({guard}) / (i-j) | i,j : Range 4 |]"
    matrix = np.array([[float(active(i, j) / (i - j)) if i != j else 0 for j in range(4)]
                       for i in range(4)])
    check_guarded_zero(source, matrix, sum(bool(active(i, i)) for i in range(4)), "zero")


@pytest.mark.parametrize("guard", ("2 - [j == 0]", "1 - [j == 1]", "1 - [j != 0]"))
def test_an_index_guard_does_not_mask_a_reachable_pole(guard):
    source = f"[| [i == ({guard}) * (1 div j)] | i,j : Range 4 |]"
    checked = marble.check_source(source)
    for evaluate in (marble.evaluate, marble.evaluate_with_doubles):
        assert sum(evaluate(checked, {}, {}).hits.values()) == 4
    [obligation] = report(source, {})["obligations"]["obligations"]
    assert obligation["state"] == "witnessed"


def test_a_guard_on_a_shadowed_binder_does_not_mask_the_outer_zero():
    source = "[| (sum i : Range 2. (1.0 - [i == 0])) / i | i,j : Range 4 |]"
    matrix = np.array([[1 / i if i else 0 for _ in range(4)] for i in range(4)])
    check_guarded_zero(source, matrix, 4, "zero")


def test_guards_with_different_shifts_and_signs_coexist():
    source = """def pole(j, k) = (1.0 - [j == k]) / (j - k)^3
[| pole(i, j + 1) - pole(j, i + 1) | i,j : Range 4 |]"""
    def reciprocal(value):
        return 1 / value**3 if value else 0
    matrix = np.array([[reciprocal(i - j - 1) - reciprocal(j - i - 1) for j in range(4)]
                       for i in range(4)])
    check_guarded_zero(source, matrix, 0, "zero")


@pytest.mark.parametrize("op", ("<", "<=", ">", ">="))
@pytest.mark.parametrize("extent", EXTENTS)
def test_ordered_guard_spellings_share_offset_work(op, extent):
    def source(spelling, reverse):
        guard = spell_guard(op, "i", "j", spelling, reverse)
        return f"param N >= 2\n[| {guard} / (1+(i-j)^2) | i,j : Range N |]"

    def frontier(result):
        return sorted((tuple(member["alpha"]["decimal"]), costs(member)) for member in result["frontier"])

    sizes = {"N": extent}
    plain = report(source("direct", False), sizes)
    offsets = plain["trace"]["explorationRules"]["offsets"]
    assert offsets > 0
    for spelling in ("direct", "not", *VALUE_ONES):
        for reverse in (False, True):
            program = source(spelling, reverse)
            result = report(program, sizes)
            # The subtraction spelling can also offer the unmasked reciprocal and its opposite restriction.
            # Their offset registers and common pieces must be shared with the requested restriction.
            assert result["trace"]["explorationRules"]["offsets"] <= 2 * offsets
            assert result["work"]["steps"] <= 2 * plain["work"]["steps"]
            assert frontier(result) == frontier(plain)
            if extent == 8:
                active = COMPARISONS[op][0]
                matrix = np.array([[active(i, j) / (1 + (i - j)**2) for j in range(extent)]
                                   for i in range(extent)])
                _, checked = circuits_match(program, sizes, matrix, frontier="⟨")
                assert any("Σ " in name for name in checked)


@pytest.mark.parametrize("op", ("<", "<=", ">", ">="))
@pytest.mark.parametrize("extent", (8, 2**100))
def test_offset_families_of_an_ordered_guard_keep_a_unit_weight_bound(op, extent):
    # Each opened family's weight [d op 0] / (1 + d^2) lies in [0, 1] however it is spelled, so the per-value loader
    # over the at most N offsets of one family has alpha at most N. A spelling that splits the restriction into a
    # difference of two reciprocals would be bounded by the sum of their bounds (alpha 2N).
    def source(spelling, reverse):
        guard = spell_guard(op, "i", "j", spelling, reverse)
        return f"param N >= 2\n[| {guard} / (1+(i-j)^2) | i,j : Range N |]"

    for spelling in ("direct", "not", "1", "1.0"):
        for reverse in (False, True):
            result = report(source(spelling, reverse), {"N": extent})
            # a member built on offset families: one family, or (where the guard keeps the diagonal on the side the
            # Toeplitz split does not) the diagonal's family plus the strict side's
            offsets = [member for member in result["frontier"] if "offset1." in member["realization"]]
            assert offsets, result["frontier"]
            for member in offsets:
                assert int(member["alpha"]["at"][0]) <= extent, (spelling, reverse, member["alpha"])


def least_offsets_allowance(source, extent):
    """The offsets attempt's own work at this extent: the least attempt_steps under which it finishes, found here."""
    for steps in itertools.count():
        bounded = report(source, {"N": extent}, budget=math.Budget(attempt_steps=steps))
        if all(cut["attempt"] != "offsets" for cut in bounded.get("explorationNotFinished", ())):
            return steps


def test_ordinary_guarded_division_has_flat_work():
    source = "param N\n[| [i == j+1] / (i+j+1) | i,j : Range N |]"
    work, allowance = [], []
    for extent in EXTENTS:
        result = report(source, {"N": extent})
        assert not result.get("explorationNotFinished")
        work.append((extent, work_measure.work(result)))
        allowance.append((extent, least_offsets_allowance(source, extent)))
    assert order(work) <= 0.02, work
    assert order(allowance) <= 0.02, allowance


def test_compound_guard_work_stays_within_the_neighboring_programs():
    plain = "param N >= 2\n[| [i != j] * (i+j) | i,j : Range N |]"
    work = []
    for extent in (4, 8, 16, *EXTENTS[1:]):
        result = report(COMPOUND_GUARD, {"N": extent})
        control = report(plain, {"N": extent})
        assert result["work"]["steps"] <= 2 * control["work"]["steps"]
        if extent != 8:
            assert result["trace"]["explorationRules"]["offsets"] > 0
        work.append((extent, work_measure.work(result)))
    assert order(work) <= 0.02, work


@pytest.mark.parametrize("extent", (4, 8, 16))
def test_compound_guard_offsets_preserve_the_matrix(extent):
    matrix = np.array([[(i + j) if i != j and extent != 8 else 0 for j in range(extent)]
                       for i in range(extent)])
    circuits_match(COMPOUND_GUARD, {"N": extent}, matrix, frontier="⟨")


@pytest.mark.parametrize("spelling", ("direct", "not", *VALUE_ONES))
@pytest.mark.parametrize("reverse", (False, True))
def test_equal_guard_support_builds_the_identity_diagonal(spelling, reverse):
    guard = spell_guard("==", "i", "j", spelling, reverse)
    source = f"param N >= 2\n[| {guard} | i,j : Range N |]"
    result = report(source, {"N": 2**32})
    assert any(member["efficient"] and member["realization"] == "diagonal⟨identity⟩"
               for member in result["frontier"])
    _, simulated = circuits_match(source, {"N": 4}, np.eye(4), frontier="⟨")
    assert "diagonal⟨identity⟩" in simulated


@pytest.mark.parametrize(("body", "expected"), [
    ("([not (j >= i)] + 2 * [i <= j]) / (1+(i-j)^2)",
     lambda i, j: ((i > j) + 2 * (i <= j)) / (1 + (i - j)**2)),
    ("[not (j >= i)] / (i-j)", lambda i, j: Fraction(1, i - j) if i > j else 0),
    ("[not (j <= i)] / (i-j)", lambda i, j: Fraction(1, i - j) if i < j else 0),
    ("[not (j >= i+1)] / (1+(i-j)^2)", lambda i, j: Fraction(i + 1 > j, 1 + (i - j)**2)),
    ("[i >= j] / (1+(i-j)^2) - [not (i < j)] / (1+(i-j)^2)", lambda i, j: 0),
])
def test_shared_offset_families_preserve_the_matrix(body, expected):
    source = f"[| {body} | i,j : Range 4 |]"
    matrix = np.array([[float(expected(i, j)) for j in range(4)] for i in range(4)])
    circuits_match(source, {}, matrix, frontier="⟨")


@pytest.mark.parametrize(("left_rows", "middle", "right_columns"), [("N", "N", "2"), ("N", "2", "N")])
def test_entry_loader_coordinates_across_shapes(left_rows, middle, right_columns):
    source = f"""param N >= 2
def A = [| (i mod 2) * (j mod 3) + [i > j] | i : Range {left_rows}, j : Range {middle} |]
def B = [| (i mod 3) * (j mod 2) + [i < j] | i : Range {middle}, j : Range {right_columns} |]
A @ B"""
    sizes = {"N": 4}
    def extent(text):
        return sizes[text] if text in sizes else int(text)

    matrix = np.array([[sum((i % 2 * (k % 3) + (i > k)) * (k % 3 * (j % 2) + (k < j))
                            for k in range(extent(middle)))
                        for j in range(extent(right_columns))] for i in range(extent(left_rows))])
    circuits_match(source, sizes, matrix, frontier="⟨")
