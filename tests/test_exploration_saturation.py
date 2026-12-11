"""Exploration feeds newly constructed forms back to earlier rules."""
import json
from decimal import Decimal
from pathlib import Path

import pytest

import compare_builds_judge as judge
from compare_builds_reports import normal_member
from simulated import report


def costs(point):
    return (Decimal(point['alpha']['decimal'][0]),
            *(int(point[field]['at'][0]) for field in ('t', 'r', 'qubits')))


def published_early_split_frontiers(name, sizes=None, consts=None):
    """The reports with and without the rule, each with completed exploration and published points."""
    source = (Path(__file__).resolve().parents[1] / 'eval' / 'programs' / f'{name}.mb').read_text()
    result = report(source, sizes or {}, consts)
    without = report(source, sizes or {}, consts, without=('early split',))
    for run in (result, without):
        assert 'explorationStopped' not in run and not run.get('explorationNotFinished'), run.get('explorationStopped')
        assert run.get('frontier'), 'a compilation published no frontier'
    return result, without


def frontier_members(report):
    return [normal_member(point, 0) for point in report['frontier']]


@pytest.mark.parametrize('name', ['lbm_d3q27_quadratic', 'lbm_d3q27_quadratic_tiled'])
def test_early_split_reads_terms_exposed_by_merging(name):
    """The rule reads the terms merging exposes, and the frontier with it keeps every point the frontier without it
    has (matched or beaten in the published frontier's order, decided exactly by the record judge)."""
    result, without = published_early_split_frontiers(name)
    members, previous = (frontier_members(run) for run in (result, without))
    assert result['trace']['explorationRules']['early split'] > 0
    assert all(any(judge.beats(member, other) is True for member in members) for other in previous)


# Three queues with routing at b = 1 have a headline at the same α with a smaller α·(T + R) and fewer qubits.
EARLY_SPLIT_GAINS = [
    ('queue_jackson3', {'b': 1},
     {'lam': '1', 'r12': '4/5', 'r13': '2/5', 'r23': '7/10', 'r3': '1/2', 'r31': '3/10'}),
]


@pytest.mark.parametrize('name, sizes, consts', EARLY_SPLIT_GAINS, ids=[case[0] for case in EARLY_SPLIT_GAINS])
def test_early_split_gives_a_published_gain(name, sizes, consts):
    """A gain: a member no member found without the rule matches or beats in the published frontier's order (an
    undecided comparison is no gain), and nothing found without the rule is lost."""
    result, control = published_early_split_frontiers(name, sizes, consts)
    for run in (result, control):
        assert not run.get('selectionNotFinished'), run['selectionNotFinished']
    assert_published_frontier_improves(result, control)


def test_early_split_preserves_the_published_laplacian_points():
    """At n = 100 the periodic 3-D Laplacian publishes points with fewer qubits at a larger α·(T + R).
    The reports record scope restrictions. Compare the points they published."""
    result, without = published_early_split_frontiers('laplacian_periodic_3d', {'n': 100})
    assert_published_frontier_improves(result, without)


def assert_published_frontier_improves(result, without):
    members, previous = (frontier_members(run) for run in (result, without))
    assert result['trace']['explorationRules']['early split'] > 0
    assert any(all(judge.beats(other, member) is False for other in previous) for member in members)
    assert all(any(judge.beats(member, other) is True for member in members) for other in previous)


@pytest.mark.parametrize("size", [4, 8, 16, 2**20, 2**100])
@pytest.mark.parametrize("power", [2, 4])
def test_offsets_keep_the_original_offset_family(size, power):
    def families(guard):
        source = f"[| [{guard}] / (1 + (i-j)^{power}) | i : Range {size}, j : Range {size} |]"
        points = report(source, {})["frontier"]
        return {costs(point) for point in points if point["realization"].startswith("Σ")
                and point["realization"].count("Σ") == 1}

    assert families("i >= j")


@pytest.mark.parametrize("product", ["@", "kron"])
@pytest.mark.parametrize("extent", [2, 3, 5])
def test_order_split_requires_each_factor_to_read_at_most_one_index(product, extent):
    def applications(address):
        source = f"""param m >= 2
type Fock = Qubits m
use pauli(Fock)
sum k, l : Range m. gamma0(k) {product} gamma1({address})
"""
        return report(source, {"m": extent})["trace"]["explorationRules"]["order split"]

    assert applications("l") > 0
    assert applications("(k + l) mod m") == 0


OFFSET_PRODUCT_FRONTIERS = json.loads(
    (Path(__file__).with_name("ledger") / "offset_product_frontiers.json").read_text()
)


@pytest.mark.parametrize("axes", [int(axes) for axes in OFFSET_PRODUCT_FRONTIERS])
def test_offsets_keep_every_base_point_for_products_of_independent_offsets(axes):
    ranges = " * ".join(["Range 8"] * axes)
    entries = [f"([i.{axis} <= j.{axis}] / (2 + (i.{axis} - j.{axis})^2))"
               for axis in range(1, axes + 1)]
    result = report(f"[| {' * '.join(entries)} | i,j : {ranges} |]", {})
    # each recorded price (α, T, R, qubits, gates, all efficient) matched or beaten by a member, efficient as the report
    # marks it, in the published frontier's order as the record judge decides it exactly
    previous = OFFSET_PRODUCT_FRONTIERS[str(axes)]
    members = [normal_member(point, 0) for point in result["frontier"]]
    uncovered = [reference for reference in previous
                 if not any(judge.beats(member, judge.priced(*reference[:4])) is True for member in members)]
    assert not uncovered, (axes, len(uncovered), uncovered)
    assert not any(cut["attempt"] == "candidate enumeration" for cut in result["selectionNotFinished"])


def test_members_the_report_marks_inefficient_cover_no_recorded_offset_price(monkeypatch):
    """Coverage reads each member's efficiency from the report: with every member marked inefficient, the recorded
    efficient prices are not covered."""
    import test_exploration_saturation as saturation
    read = saturation.report

    def every_member_inefficient(*args, **kwargs):
        result = read(*args, **kwargs)
        for member in result["frontier"]:
            member["efficient"] = False
        return result

    monkeypatch.setattr(saturation, "report", every_member_inefficient)
    with pytest.raises(AssertionError):
        saturation.test_offsets_keep_every_base_point_for_products_of_independent_offsets(
            int(next(iter(OFFSET_PRODUCT_FRONTIERS))))


@pytest.mark.parametrize('cut', ['stopped', 'not finished', 'selection not finished', 'empty'])
def test_a_control_run_cut_short_or_empty_is_no_early_split_gain(monkeypatch, cut):
    """The run without the rule stopped by a limit, with an attempt not finished, or with no frontier at all: the
    comparison has no control, and the gain test fails rather than count the other run's members as gains."""
    import test_exploration_saturation as saturation

    def member(alpha):
        return {"alpha": {"at": [alpha], "decimal": [alpha]}, "t": {"at": ["1"]}, "r": {"at": ["0"]},
                "qubits": {"at": ["4"]}, "alphaCost": {"at": [alpha]}, "efficient": True}

    def reported(source, sizes, consts=None, without=()):
        if not without:
            return {"frontier": [member("1")], "trace": {"explorationRules": {"early split": 1}}}
        # a gain over each control, and no loss, were the control evidence
        return {"stopped": {"frontier": [], "explorationStopped": {"limit": "exploration_nodes"}},
                "not finished": {"frontier": [member("2")], "explorationNotFinished": [EXPLORATION_ATTEMPT_CUT]},
                "selection not finished": {"frontier": [member("2")], "selectionNotFinished": [
                    {"attempt": "selection", "reason": "attempt_steps", "advice": "Raise attempt_steps."}]},
                "empty": {"frontier": []}}[cut]

    monkeypatch.setattr(saturation, "report", reported)
    with pytest.raises(AssertionError):
        saturation.test_early_split_gives_a_published_gain(*saturation.EARLY_SPLIT_GAINS[0])


EXPLORATION_ATTEMPT_CUT = {"attempt": "side cut", "reason": "attempt_steps", "advice": "Raise attempt_steps."}


def test_trading_t_for_r_at_the_same_alpha_cost_is_no_early_split_gain(monkeypatch):
    """With and without the rule, one member each at α 2, qubits 4 and α·(T + R) 16, T and R exchanged: no gain."""
    import test_exploration_saturation as saturation

    def reported(source, sizes, consts=None, without=()):
        t, r = (8, 0) if without else (0, 8)
        return {"frontier": [{"alpha": {"at": ["2"], "decimal": ["2"]}, "t": {"at": [str(t)]}, "r": {"at": [str(r)]},
                              "qubits": {"at": ["4"]}, "alphaCost": {"at": ["16"]}, "efficient": True}],
                "trace": {"explorationRules": {"early split": 0 if without else 1}}}

    monkeypatch.setattr(saturation, "report", reported)
    with pytest.raises(AssertionError):
        saturation.test_early_split_gives_a_published_gain(*saturation.EARLY_SPLIT_GAINS[0])


class SummandOrderDifference(AssertionError):
    """The old selector's recorded change in exact T counts."""


@pytest.mark.xfail(strict=True, raises=SummandOrderDifference, reason="The old selector groups summands in written order")
def test_price_of_a_disjunction_after_entry_sum_in_both_operand_orders():
    """The switch-over must retain the same points for P+Q-PQ and Q+P-PQ."""
    from marble_quantum._native import compiler
    from simulated import applied

    p, q = "[i == 0]", "[j == 1]"
    prices = []
    for left, right in ((p, q), (q, p)):
        source = f"param n >= 1\n[| {left} + {right} - {p} * {q} | i, j : Range (2 ^ n) |]"
        split, count = applied(source, "entry sum")
        assert count == 1
        result = json.loads(compiler.compile(split, {"n": ["1"]}, {}, False, False, False,
                                            without_rules=compiler.exploration_rule_names())[0])
        assert result["frontier"] and not result.get("explorationStopped")
        prices.append({(point["efficient"], *(point[field]["at"][0] for field in
                       ("alpha", "t", "r", "qubits", "gates")), point["countsAre"][0])
                       for point in result["frontier"]})

    missing = {(True, "5", "60", "6", "10", "16", "exact"), (True, "6", "92", "2", "12", "20", "exact")}
    added = {(True, "5", "56", "6", "10", "16", "exact"), (True, "6", "88", "2", "12", "20", "exact")}
    if prices[0] - prices[1] == missing and prices[1] - prices[0] == added:
        raise SummandOrderDifference("Preserve both prices of entry sum when its two indicator terms change order.")
    assert prices[0] == prices[1]


@pytest.mark.parametrize("direct,complemented", [
    ("i == 0 or j == 1", "not (i != 0 and j != 1)"),
    ("i mod 2 == 0 or j == 1", "not (i mod 2 != 0 and j != 1)"),
    ("i == -1 or j == 1", "not (i != -1 and j != 1)"),
    ("(i == 0 or j == 1) or i < j", "not ((i != 0 and j != 1) and i >= j)"),
    ("i == 0 or (j == 1 and (i < j or j == 0))", "not (i != 0 and (j != 1 or (i >= j and j != 0)))"),
])
@pytest.mark.parametrize("n", [1, 2])
def test_bracket_complement_prices_nested_conditions_in_both_spellings(direct, complemented, n):
    from marble_quantum._native import compiler

    without = [name for name in compiler.exploration_rule_names() if name != "bracket complement"]

    def priced(condition):
        source = f"param n >= 1\n[| [{condition}] | i, j : Range (2 ^ n) |]"
        result = report(source, {"n": n}, without=without)
        assert result["frontier"] and not result.get("explorationStopped")
        return {(point["efficient"], *(point[field]["at"][0] for field in ("alpha", "t", "r", "qubits", "gates")),
                 point["countsAre"][0]) for point in result["frontier"]}

    prices = priced(direct)
    assert prices == priced(complemented), (direct, complemented, n)
    if direct == "i == 0 or j == 1" and n == 1:
        assert any(point[0] for point in prices), "Keep the efficient factored complement for both spellings."
