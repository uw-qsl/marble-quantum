"""L20, R26 and L06 from the study reruns, L26 from its summary, and a location from its R32 report."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from test_compare_builds import by_verdict, judge, run

DATA = json.loads(Path(__file__).with_name("compare_builds_data.json").read_text(encoding="utf-8"))


def test_finding_24_circuit_files_are_judged_before_counts():
    old, new = (run(copy.deepcopy(record)) for record in DATA["24"])
    assert not by_verdict(old, new)["worse"]
    assert any("circuit " in e.field for e in by_verdict(old, new)["better"])
    lost = by_verdict(new, old)
    assert any("circuit " in e.field for e in lost["worse"])
    assert not lost["better"]

    no_files = copy.deepcopy(new)
    no_files["records"][0]["files"].clear()
    assert any("circuit " in e.field for e in by_verdict(new, no_files)["worse"])
    assert not by_verdict(no_files, old)["worse"] and not by_verdict(no_files, old)["better"]

    no_unitary = copy.deepcopy(new)
    circuit = no_unitary["records"][0]["report"]["circuits"][0]
    del no_unitary["records"][0]["files"][circuit["unitaryFile"]]
    assert any(e.field.endswith("unitaryFile") for e in by_verdict(no_unitary, new)["better"])
    assert any(e.field.endswith("unitaryFile") for e in by_verdict(new, no_unitary)["worse"])

    higher = copy.deepcopy(new)
    higher["records"][0]["report"]["circuits"][0]["afterPasses"]["gates"] += 1
    assert any(e.field.endswith("afterPasses.gates") for e in by_verdict(new, higher)["worse"])


def test_finding_33_legacy_count_claim_needs_a_priced_cell():
    old, new = (run(copy.deepcopy(record)) for record in DATA["33"])
    assert not by_verdict(old, new)["worse"] and not by_verdict(old, new)["better"]

    old_member = old["records"][0]["report"]["frontier"][0]
    new_member = new["records"][0]["report"]["frontier"][0]
    old_member["t"]["expression"] = "L"
    new_member["t"]["expression"] = "2 * L"
    assert any(e.field.endswith("t.expression") for e in by_verdict(old, new)["worse"])
    new_member["t"]["expression"] = old_member["t"]["expression"]
    old_member["headline"] = new_member["headline"] = "both"
    old_member["t"]["at"] = ["0"]
    worse = by_verdict(old, new)["worse"]
    assert any(e.field.endswith("t.at") for e in worse)
    assert any(e.field.endswith("countsAre") for e in worse)


def test_finding_6_strongest_valid_hi_is_judged_for_the_matrix():
    old, new = (run(copy.deepcopy(record)) for record in DATA["6"])
    assert not by_verdict(old, new)["worse"] and not by_verdict(old, new)["better"]

    members = new["records"][0]["report"]["frontier"]
    members[0]["hi"]["validFrom"] = [{"N": "4294967297"}]
    worse = by_verdict(old, new)["worse"]
    assert len(worse) == 1 and worse[0].field == "report.hi.at"
    assert worse[0].new == members[1]["hi"]["decimal"][0]

    members[1]["alphaCost"]["decimal"] = ["6e+29"]
    assert any(e.field.endswith("alphaCost.at") and "unavailable" in e.why
               for e in by_verdict(old, new)["not judged"])
    old["records"][0]["report"]["frontier"][1]["alphaCost"]["at"] = ["594211350600000000000000000000"]
    members[1]["alphaCost"]["at"] = ["6e+29"]
    assert any(e.field.endswith("alphaCost.at") for e in by_verdict(old, new)["worse"])


def test_finding_1_formula_uses_targets_of_its_compiled_family():
    old, new = (run(*copy.deepcopy(records)) for records in DATA["1"])
    better = by_verdict(old, new)["better"]
    assert any(e.field.endswith("gates.expression") and e.size == "n = 1" for e in better)
    assert not by_verdict(old, new)["worse"]

    # Both expressions are now reported for the same route at both targets in one family.
    old_family, new_family = (r["records"][0]["report"] for r in (old, new))
    same_route = old_family["frontier"][0]["realization"]
    for family in (old_family, new_family):
        family["leastRequestedSizes"] = {"n": "1"}
        family["targets"].append({"n": "8"})
        family["frontier"][0]["realization"] = same_route
    assert any(e.field.endswith("gates.expression") and "n = 8" in e.why
               for e in by_verdict(old, new)["worse"])
    new_family["frontier"][0]["excludedAtSize"] = [None, "the route is unavailable at this target"]
    worse = by_verdict(old, new)["worse"]
    assert any(e.field.endswith("availability") and e.size == "n = 8" for e in worse)
    assert all(e.field.endswith("availability") or e.field == "frontier: a point lost" for e in worse)
    del new_family["frontier"][0]["excludedAtSize"]
    new_family["leastRequestedSizes"] = {"n": "0"}
    assert not by_verdict(old, new)["worse"]


def test_finding_5_locations_are_relative_to_each_checkout():
    roots = ("/checkout-on-mac/MARBLE", "/checkout on Linux/MARBLE")
    old, new = (run({"program": "erlang", "size": {}, "outcome": "compiled",
                     "report": {"obligations": copy.deepcopy(DATA["locations"])},
                     "message": f"{root}/eval/programs/queue_erlang3.mb:12:1: diagnostic"})
                for root in roots)
    for recording, root in zip((old, new), roots, strict=True):
        recording["build"]["tree"] = root
        for obligation in recording["records"][0]["report"]["obligations"]["obligations"]:
            obligation["location"] = obligation["location"].replace("loc(\"", f"loc(\"{root}/")
    assert judge.judge(old, new) == []

    # One invocation can take its program files from a different checkout from the build.
    new["build"]["sourceTree"] = new["build"]["tree"]
    new["build"]["tree"] = "/checkout-built-elsewhere/MARBLE"
    assert judge.judge(old, new) == []

    # A line change still shows. A path in an external directory keeps its identity.
    obligations = new["records"][0]["report"]["obligations"]["obligations"]
    obligations[0]["location"] = obligations[0]["location"].replace(":12:1", ":13:1")
    obligations[1]["location"] = obligations[1]["location"].replace(roots[1], "/external" + roots[1])
    changes = judge.judge(old, new)
    assert len(changes) == 2 and all(e.field.endswith("location") for e in changes)
    assert any(e.new.endswith(".mb\":13:1)") for e in changes)
    assert any("/external" + roots[1] in e.new for e in changes)
