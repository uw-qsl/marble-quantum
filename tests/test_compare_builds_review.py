"""Regression cases for the two-build comparison."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from test_compare_builds import by_verdict, judge

DATA = json.loads(Path(__file__).with_name("compare_builds_review_data.json").read_text(encoding="utf-8"))


def report(run):
    return run["records"][0]["report"]


def member(run, index=0):
    return report(run)["frontier"][index]


@pytest.mark.parametrize("contradiction", ["crossed bounds", "lo above sigma", "hi below sigma"])
def test_impossible_matrix_certificate_fails_first_in_either_direction(contradiction):
    old, new = copy.deepcopy(DATA["hi-impossible-improvement-2I"])
    if contradiction == "lo above sigma":
        member(new)["lo"]["decimal"] = ["3"]
        member(new)["hi"]["decimal"] = ["4"]
    elif contradiction == "hi below sigma":
        for row in report(new)["frontier"]:
            row["lo"]["decimal"] = ["0"]
    new["records"][0]["report"]["saturationStopped"] = {"limit": "exploration_nodes"}
    old["records"][0]["report"]["saturationStopped"] = False

    comparisons = [(old, new), (new, old)]
    if contradiction == "crossed bounds":
        comparisons.append((new, new))
    for before, after in comparisons:
        entries = judge.judge(before, after)
        assert judge.status(entries) == 1
        finding = entries[0]
        assert finding.verdict == "worse" and "contradictory σ₁ certificate" in finding.why
        assert not any(e.field in ("report.lo.at", "report.hi.at") for e in entries)
        ledger = [{"base": "*", **{field: getattr(finding, field) for field in
                   ("program", "size", "field", "old", "new")}, "reason": "an acknowledged change"}]
        assert judge.status(judge.judge(before, after, ledger)) == 1


def test_bounds_outside_their_proved_sizes_do_not_count_as_contradictions():
    old, new = copy.deepcopy(DATA["hi-impossible-improvement-2I"])
    member(new)["hi"]["validFrom"] = [{"N": "5"}]
    findings = by_verdict(old, new)
    assert not any("contradictory σ₁ certificate" in e.why for e in findings["worse"])
    assert any(e.field == "report.hi.at" for e in findings["worse"])

    member(new)["lo"]["decimal"] = ["5"]
    member(new)["lo"]["validFrom"] = [{"N": "5"}]
    assert not any("contradictory σ₁ certificate" in e.why for e in by_verdict(old, new)["worse"])


def test_cost_headline_compares_alpha_of_the_same_realization():
    old, new = copy.deepcopy(DATA["hi-with-cost-headline-alpha-up"])
    field = "least α·(T + R): alpha.at"
    up, = (e for e in by_verdict(old, new)["worse"] if e.field == field)
    assert (up.old, up.new) == ("2", "4")
    assert any(e.field == field for e in by_verdict(new, old)["better"])
    assert not any(e.field == "frontier: a point lost" for e in by_verdict(old, new)["worse"])

    member(new, 1)["realization"] = "a different cost headline realization"
    assert any(e.field == field for e in by_verdict(old, new)["neither"])
    assert not any(e.field == field for e in by_verdict(old, new)["worse"])


def test_legacy_symbolic_exactness_survives_unknown_prices():
    old, new = copy.deepcopy(DATA["legacy-symbolic-exactness-lost"])
    for before, after, verdict in ((old, new, "worse"), (new, old, "better")):
        found = by_verdict(before, after)
        assert any("symbolic" in e.why for e in found[verdict])
        assert not any(e.field.endswith((".at", ".decimal")) for e in found[verdict])

    member(old)["exact"] = False
    assert judge.judge(old, new) == []
    member(old)["exact"] = True
    for run in (old, new):
        for count in ("t", "r", "qubits", "gates"):
            member(run)[count]["expression"] = "cost_of_stars(N)"
    assert judge.judge(old, new) == []


def test_an_available_upper_bound_price_does_not_replace_symbolic_exactness():
    old, new = copy.deepcopy(DATA["legacy-symbolic-exactness-lost"])
    member(new)["countsAre"] = ["upper bounds"]
    member(new)["t"]["at"] = ["4"]
    found = by_verdict(old, new)
    assert any(e.field.endswith("t.symbolicExactness") for e in found["worse"])
    assert any(e.field.endswith("t.at") for e in found["better"])
    assert any(e.field.endswith("t.symbolicExactness") for e in by_verdict(new, old)["better"])


@pytest.mark.parametrize("count", ["t", "r", "qubits", "gates"])
@pytest.mark.parametrize("cell", ["at", "decimal"])
def test_price_loss_is_judged_at_the_shared_target_in_each_report_order(count, cell):
    old, new = copy.deepcopy(DATA["priced-shared-target-count-lost"])
    if (count, cell) != ("t", "at"):
        member(new)["t"]["at"] = member(old)["t"]["at"][:]
        member(old)[count][cell] = ["2", "7"]
        member(new)[count][cell] = ["2", "unknown"]
    report(new)["targets"].reverse()
    for price in member(new).values():
        if isinstance(price, dict):
            for values in price.values():
                if isinstance(values, list):
                    values.reverse()
    for before, after, verdict in ((old, new, "worse"), (new, old, "better")):
        found = by_verdict(before, after)[verdict]
        assert any(e.field.endswith(f"{count}.{cell}") and e.size == "N = 8" for e in found)


@pytest.mark.parametrize("field", ["t.at", "countsAre"])
def test_pricing_on_a_non_headline_is_judged_even_if_another_point_covers_it(field):
    old, new = copy.deepcopy(DATA["priced-shared-target-count-lost"])
    for run in (old, new):
        del report(run)["targets"][1]
        member(run)["headline"] = None
        covering = copy.deepcopy(member(run))
        covering["realization"] = "another route"
        covering["headline"] = "both"
        covering["t"]["at"][0] = "1"
        report(run)["frontier"].append(covering)
    if field == "t.at":
        member(new)["t"]["at"][0] = "unknown"
    else:
        member(old)["exact"] = True
        del member(new)["exact"]
        member(new)["countsAre"] = ["upper bounds"]
        member(new)["t"]["at"][0] = "1"
    found = by_verdict(old, new)["worse"]
    assert any(e.field == f"member same route: {field}" and e.size == "N = 4" for e in found)
    assert not any(e.field == "frontier: a point lost" for e in found)


def test_shared_route_loss_is_judged_even_when_its_cost_formula_is_unavailable():
    old, new = copy.deepcopy(DATA["formula-shared-target-route-lost"])
    for before, after, verdict in ((old, new, "worse"), (new, old, "better")):
        found = by_verdict(before, after)[verdict]
        assert any("route" in e.why and e.size == "N = 8" for e in found)
        assert not any(e.field.endswith("gates.expression") for e in found)
    member(old)["excludedAtSize"] = member(new)["excludedAtSize"][:]
    found = by_verdict(old, new)
    assert not found["worse"] and not found["better"]


def test_renamed_shared_route_uses_matching_construction_evidence_or_is_not_judged():
    old, new = copy.deepcopy(DATA["formula-shared-target-route-renamed"])
    found = by_verdict(old, new)["worse"]
    assert any(e.field.endswith("gates.expression") and "N = 8" in e.why for e in found)
    assert any(e.field.endswith("gates.expression") for e in by_verdict(new, old)["better"])

    member(new)["t"]["at"][1] = "unknown"
    member(new)["t"]["decimal"][1] = "unknown"
    assert any(e.field.endswith("t.at") and e.size == "N = 8" for e in by_verdict(old, new)["worse"])
    member(new)["parts"] = ["a different construction"]
    assert any(e.size == "N = 8" and "route" in e.why for e in by_verdict(old, new)["not judged"])


def test_own_target_formulas_use_each_reports_fixed_sizes():
    old, new = copy.deepcopy(DATA["formula-own-target-extra-fixed-size"])
    for replacement in ("2 * N", "K * N"):
        member(new)["gates"]["expression"] = replacement
        assert any(e.field.endswith("gates.expression") and "N = 1" in e.why
                   for e in by_verdict(old, new)["worse"])
        assert any(e.field.endswith("gates.expression") for e in by_verdict(new, old)["better"])


@pytest.mark.parametrize("unmatched", [[{"N": "2", "K": "2"}],
                                      [{"N": "1", "K": "2"}, {"N": "1", "K": "3"}]])
def test_own_target_without_a_unique_requested_match_is_not_judged(unmatched):
    old, new = copy.deepcopy(DATA["formula-own-target-extra-fixed-size"])
    report(new)["targets"] = unmatched
    found = judge.judge(old, new)
    assert judge.status(found) == 3
    assert any(e.verdict == "not judged" and "target" in e.why for e in found)


def test_nested_build_root_keeps_the_path_from_the_source_checkout():
    old, new = copy.deepcopy(DATA["location-hidden-by-nested-roots"])
    location, = (e for e in by_verdict(old, new)["neither"] if e.field.endswith("location"))
    assert location.old == 'loc("eval/input.mb":12:1)'
    assert location.new == 'loc("nested/eval/input.mb":12:1)'


@pytest.mark.parametrize("scope, field", [("both", "written"), ("unitaryFile", "unitaryFile")])
def test_circuit_and_file_presence_use_the_same_verdict_rule(scope, field, monkeypatch):
    old, new = copy.deepcopy(DATA[f"circuit-loss-{scope}"])
    compared = []
    presence = judge.circuit_presence

    def track(before, after):
        verdict = presence(before, after)
        if verdict:
            compared.append(verdict[0])
        return verdict

    monkeypatch.setattr(judge, "circuit_presence", track)
    for before, after, verdict in ((old, new, "worse"), (new, old, "better")):
        found, = by_verdict(before, after)[verdict]
        assert found.field.endswith(f": {field}")
        expected = "a circuit file" if scope == "unitaryFile" else "the circuit"
        assert expected in found.why
    assert compared == ["worse", "better"]
