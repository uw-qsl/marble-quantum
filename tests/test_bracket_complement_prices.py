"""By-value regressions for complements of simple rectangular column masks."""
import pytest

import native_override
import compare_builds_judge as judge
from compare_builds_reports import normal_member
from marble_quantum._native.math import Budget
from simulated import report


def program(entry):
    return f"[| {entry} | i : Range 4, j : Range 8 |]"


def compare_prices(entry, cap=512):
    """The frontier's members at the size, as the record judge reads them (exact α and α·(T + R), the efficiency the
    report gives)."""
    result = report(program(entry), {}, budget=Budget(candidates_per_class=cap))
    assert result["work"]["passes"] == 0
    assert not any(note["reason"] in {"cycle", "candidates_per_class"} for note in result["selectionNotFinished"])
    return [normal_member(member, 0) for member in result["frontier"]]


def covered(members, reference):
    """Whether a member matches or beats the efficient reference price (α, T, R, qubits, gates) in the published
    frontier's order: efficient, no larger in α, α·(T + R) and qubits."""
    alpha, t, r, qubits = reference[:4]
    return any(judge.beats(member, judge.priced(alpha, t, r, qubits)) is True for member in members)


def test_column_complement_keeps_both_fused_tradeoffs():
    # A repeats (1,0,1,1,1,1,1,1) four times. Its norm and both fused alphas are exactly 2 sqrt(7).
    stated_sum = compare_prices("1 + (-[j==1])")
    folded = compare_prices("1-[j==1]")
    old = [("2 * sqrt(7)", 50, 6, 11, 21),
           ("2 * sqrt(7)", 56, 6, 7, 18)]
    assert all(covered(stated_sum, point) for point in old)
    assert all(covered(folded, point) for point in old), folded


def test_an_excluded_column_in_a_short_interval_covers_the_split():
    # J on three columns less J on the middle column. The sum-of-norms alpha is exactly 2+2 sqrt(3); the split's zero T
    # at 22 R is matched or beaten in alpha, alpha*(T + R) and qubits.
    old = ("2 + 2 * sqrt(3)", 0, 22, 8, 35)
    for entry in ("[j!=1] * [j<3]", "[j<3] * [j!=1]"):
        points = compare_prices(entry)
        assert covered(points, old), (entry, points)


def test_members_the_report_marks_inefficient_cover_no_efficient_price(monkeypatch):
    """Coverage reads each member's efficiency from the report: with every member marked inefficient, neither fused
    tradeoff is covered."""
    import test_bracket_complement_prices as prices
    read = prices.report

    def every_member_inefficient(*args, **kwargs):
        result = read(*args, **kwargs)
        for member in result["frontier"]:
            member["efficient"] = False
        return result

    monkeypatch.setattr(prices, "report", every_member_inefficient)
    with pytest.raises(AssertionError):
        prices.test_column_complement_keeps_both_fused_tradeoffs()
