"""Check shadow selection against complete fixed-offer enumeration. Exact selection is a feature in progress: off by default,
it adds `exactSelection` to a report and changes nothing else in it."""

from fractions import Fraction
import json
from math import log

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir


DEFINITIONS = """param N >= 2
def A = [| [i == j + 1] | i, j : Range N |]
def B = [| [i == j] * (1 + [i > 0]) | i, j : Range N |]
def C = [| [i + j < N - 1] | i, j : Range N |]
def D = [| if i == j then 0 else 1 / (i - j) | i, j : Range N |]
"""


def compile_expression(source, targets, *, mode=None, cost="t+r", lower=True, bounds=True, budget=None):
    text = core_mlir.program(marble.check_source(source))
    options = {} if mode is None else {"exact_selection": mode}
    report, files, diagnostics, failed = compiler.compile(text, targets, cost=cost, lower=lower, bound_sums=bounds, budget=budget, **options)
    return json.loads(report), files, diagnostics, failed


# Exact selection is a feature in progress. Its reference (every_candidate_considered) lists every derivation, and
# inside a cyclic component of k classes every path of at most k^2 - 1 steps. A bracket that is no equality has a
# complement cycle of four classes (E = R - X, -X, X = R - E, -E: 15 steps), in which a class of two direct offers
# ends with 510, every one a different derivation (none repeats by content). A sum holding one such class is listed
# (2,045 offers for A + B); a product or a second sum multiplies them (2,045 x 18,405 offers at the root of
# (A + B) @ (B + C)), and the list and its comparison of every pair pass any work budget. The selector's own three
# orders run on these programs; there is no reference to hold them to until the space inside a cycle is settled.
REFERENCE_PAST_ANY_BUDGET = pytest.mark.xfail(
    strict=True, reason="exact selection (in progress): the reference of a product of complement cycles does not finish")


@pytest.mark.parametrize("expression", [
    "A", "A + B", "A + D", "C @ D",
    pytest.param("(A + B) @ (B + C)", marks=REFERENCE_PAST_ANY_BUDGET),
    pytest.param("(A kron B) + (B kron A)", marks=REFERENCE_PAST_ANY_BUDGET),
])
@pytest.mark.parametrize("cost", ["t+r", "t@1/16", "clifford+t@1/16"])
def test_fixed_offers_agree_in_all_orders(expression, cost):
    source = DEFINITIONS + expression
    targets = {"N": ["2", "3"]}
    default = compile_expression(source, targets, cost=cost)
    reference = compile_expression(source, targets, mode="every_candidate_considered", cost=cost)
    expected = [(target["frontier"], target["headlines"]) for target in reference[0]["exactSelection"]]
    assert len(expected) == 2
    assert all(frontier and len(headlines) == 3 for frontier, headlines in expected)
    for mode in ("forward", "reverse", "shuffle"):
        actual = compile_expression(source, targets, mode=mode, cost=cost)
        exact = actual[0].pop("exactSelection")
        assert actual == default
        assert all("stopped" not in target for target in exact)
        assert [(target["frontier"], target["headlines"]) for target in exact] == expected


@pytest.mark.parametrize("expression", ["A + B", "A @ B", "A kron B"])
def test_zero_is_decided_per_target(expression):
    source = """param N >= 2
def A = [| (N - 2) * [i == j + 1] | i, j : Range N |]
def B = [| [i == j] | i, j : Range N |]
""" + expression
    report, *_ = compile_expression(source, {"N": ["2", "3"]}, mode="forward")
    zero_side, positive_side = report["exactSelection"]
    assert zero_side["frontier"] and positive_side["frontier"]
    assert "stopped" not in zero_side and "stopped" not in positive_side
    want_zero = expression != "A + B"
    assert all((point["alpha"] == "0") == want_zero for point in zero_side["frontier"])
    assert all(point["alpha"] != "0" for point in positive_side["frontier"])


def test_nested_control_work_grows_with_the_graph():
    definitions = """param N >= 2
def S = [| [i == ((j+3) mod N)] | i, j : Range N |]
"""
    measurements = []
    for depth in (8, 12, 16, 20, 24, 28, 32):
        expression = "(sum k : Range 2. [| [i == ((j+k+1) mod N)] * (1 + [i == k]) | i,j : Range N |])"
        for level in range(depth):
            diagonal = f"[| [i == j] * (1 + {1 + level % 3} * [i == {3 + level}]) | i, j : Range N |]"
            sibling = f"((N-37) * ({diagonal}))" if level % 2 else f"({diagonal})"
            expression = f"(({expression} @ S) + {sibling})"
        report, _, diagnostics, failed = compile_expression(
            definitions + expression, {"N": ["37"]}, mode="forward", lower=False)
        assert not failed, diagnostics
        [target] = report["exactSelection"]
        assert not target.get("stopped") and target["frontier"]
        measurements.append((report["work"]["nodes"], target["work"]))
    upper = measurements[len(measurements) // 2:]
    sizes = [log(size) for size, _ in upper]
    center = sum(sizes) / len(sizes)
    spread = sum((size - center) ** 2 for size in sizes)
    for measure in ("states", "prices", "steps"):
        counted = [work[measure] for _, work in upper]
        slope = sum((size - center) * log(count) for size, count in zip(sizes, counted, strict=True))
        assert slope / spread <= 1.1, (measure, counted)


def test_shared_nonzero_control_work_grows_with_the_graph():
    definitions = """param N >= 2
def S = [| [i == ((j+5) mod N)] | i,j : Range N |]
def I = [| [i == j] | i,j : Range N |]
"""
    measurements = []
    for depth in (4, 8, 12, 16, 20, 24, 28, 32):
        shared = "I"
        for level in range(depth):
            diagonal = f"[| [i == j] * (1 + {1 + level % 3} * [i == {level + 1}]) | i,j : Range N |]"
            shared = f"(({shared} @ S) + ({diagonal}))"
        expression = "I"
        for _ in range(depth):
            expression = f"(({expression} @ S) + B)"
        source = f"{definitions}def B = {shared}\n{expression}"
        program = core_mlir.program(marble.check_source(source))
        raw, _, diagnostics, failed = compiler.compile(
            program, {"N": [str(2 * depth + 7)]}, exact_selection="forward", lower=False,
            without_rules=compiler.exploration_rule_names())
        assert not failed, diagnostics
        report = json.loads(raw)
        [target] = report["exactSelection"]
        assert not target.get("stopped") and len(target["frontier"]) == 1
        measurements.append((report["work"]["nodes"], target["work"]))
    upper = measurements[len(measurements) // 2:]
    sizes = [log(size) for size, _ in upper]
    center = sum(sizes) / len(sizes)
    spread = sum((size - center) ** 2 for size in sizes)
    for measure in ("states", "prices", "steps"):
        counted = [work[measure] for _, work in upper]
        slope = sum((size - center) * log(count) for size, count in zip(sizes, counted, strict=True)) / spread
        assert slope <= 1.1, (measure, slope, counted)


def test_context_pricing_preserves_the_result_for_large_open_powers():
    source = """param n >= 1
def A = [| [i == j] * 8^n | i, j : Qubits n |]
def B = [| [i == j xor 1] | i, j : Qubits n |]
A + B
"""
    targets = {"n": ["4", str(2**100)]}
    expected, *_ = compile_expression(source, targets, mode="every_candidate_considered")
    for mode in ("forward", "reverse", "shuffle"):
        actual, *_ = compile_expression(source, targets, mode=mode)
        for got, want in zip(actual["exactSelection"], expected["exactSelection"], strict=True):
            assert "stopped" not in got and "stopped" not in want
            assert got["frontier"] and got["frontier"] == want["frontier"]
            assert got["headlines"] == want["headlines"]



def test_pair_bounds_prune_without_changing_the_frontier_or_headlines():
    source = DEFINITIONS + "(A + B) @ (B + C)"
    targets = {"N": ["2", "3"]}
    bounded, *_ = compile_expression(source, targets, mode="forward")
    complete, *_ = compile_expression(source, targets, mode="forward", bounds=False)
    for actual, unbounded in zip(bounded["exactSelection"], complete["exactSelection"], strict=True):
        assert "stopped" not in actual and "stopped" not in unbounded
        assert actual["frontier"] == unbounded["frontier"]
        assert actual["headlines"] == unbounded["headlines"]
    assert sum(t["work"]["pairOffers"] for t in bounded["exactSelection"]) < sum(
        t["work"]["pairOffers"] for t in complete["exactSelection"])
    assert sum(t["work"]["bounds"] for t in bounded["exactSelection"]) > 0


@pytest.mark.parametrize("expression", ["A kron A", "A + I", "I + A", "A"])
def test_shadow_preserves_tradeoffs_under_ordinary_thinning(expression):
    source = """
def A = [| [i == j + 1] | i, j : Range 3 |]
def I = [| [i == j] | i, j : Range 3 |]
""" + expression
    complete, *_ = compile_expression(source, {}, lower=False)
    thinned, *_ = compile_expression(source, {}, mode="forward", lower=False,
                                     budget=math.Budget(candidates_per_class=1))
    [exact] = thinned["exactSelection"]
    assert "stopped" not in exact
    for point in complete["frontier"]:
        if not point["efficient"]:
            continue
        alpha = Fraction(point["alpha"]["at"][0])
        t, r, width = (int(point[k]["at"][0]) for k in ("t", "r", "qubits"))
        assert any(other["efficient"] and other["alpha"] != "unknown" and Fraction(other["alpha"]) <= alpha and
                   Fraction(other["alpha"]) * (int(other["t"]) + int(other["r"])) <= alpha * (t + r) and
                   int(other["qubits"]) <= width for other in exact["frontier"]), (point["realization"], exact)


REQUEST_DEFINITIONS = """param N >= 2
def I = [| [i == j] | i, j : Range N |]
def X = [| [i == ((j+1) mod N)] | i, j : Range N |]
def P = [| [i == j] * [i == 0] | i, j : Range N |]
def Q = [| [i == j] * [i > 0] | i, j : Range N |]
def Z = [| (N-2) * [i == j] | i, j : Range N |]
"""
RECTANGULAR_DEFINITIONS = """param N >= 2
def A = [| [i == j] * [i == 0] | i : Range N, j : Range (N+1) |]
def B = [| [i == j] * [i > 0] | i : Range N, j : Range (N+1) |]
def C = [| [i == j] | i : Range (N+1), j : Range N |]
def D = [| [i == j] + [i == 0] | i, j : Range N |]
"""


def assert_reference_budget_stop(target):
    stop = target["stopped"]
    assert "steps of work (the budget)" in stop
    assert "--budget compilation_steps=" in stop
    assert not target["frontier"]
    assert not target["headlines"]


@pytest.mark.parametrize(("definitions", "expression"), [
    pytest.param(RECTANGULAR_DEFINITIONS, "(A kron B) + (B kron A)", id="rectangular-tensor-sum"),
    pytest.param(RECTANGULAR_DEFINITIONS, "D @ ((A + B) @ C)", id="rectangular-product"),
    pytest.param(REQUEST_DEFINITIONS, "(I + X) kron (I + X) kron (I + X)", id="repeated-tensor"),
])
def test_reference_materialization_stops_at_the_work_budget(definitions, expression):
    report, _, diagnostics, failed = compile_expression(
        definitions + expression, {"N": ["2"]}, mode="every_candidate_considered", lower=False)
    assert not failed, diagnostics
    [target] = report["exactSelection"]
    assert_reference_budget_stop(target)


def requested_parts():
    for operand in ("X", "X @ P", "X kron P", "2 * X", "X + Q"):
        expression = operand
        identity = "(I kron I)" if "kron" in operand else "I"
        for depth in range(4):
            yield pytest.param(REQUEST_DEFINITIONS + expression, id=f"controls-{operand}-{depth}")
            expression = f"({expression}) + ({depth + 2} * {identity})"
    for expression in ("X + Z", "Z + X", "P @ Z", "Z @ P", "P kron Z", "Z kron P", "(P + Z) @ (X + Z)"):
        yield pytest.param(REQUEST_DEFINITIONS + expression, id=f"zero-{expression}")
    for left, right in (("1", "1"), ("2 + sqrt(2)", "2 - sqrt(2)"), ("5/4", "1/7")):
        expression = f"({left}) * X + ({right}) * Q"
        for depth in range(4):
            yield pytest.param(REQUEST_DEFINITIONS + expression, id=f"angle-{left}-{right}-{depth}")
            expression = f"({expression}) + ({depth + 4} * P)"
    for expression in ("(I + X + P + Q) @ (I + X + 2 * P + 3 * Q)",
                       "(I @ X @ P @ Q) + (I @ X @ (2 * P) @ (3 * Q))"):
        yield pytest.param(REQUEST_DEFINITIONS + expression, id=f"shared-{expression}")
    for operation, rungs in (("+", (2, 3, 4)), ("@", (2, 3, 4)), ("kron", (2, 3))):
        for factors in rungs:
            expression = f" {operation} ".join(["(I + X)"] * factors)
            yield pytest.param(REQUEST_DEFINITIONS + expression, id=f"repeated-{operation}-{factors}")
    for expression in ("(A + B) @ C", "D @ ((A + B) @ C)", "A kron B kron C", "(A kron B) + (B kron A)",
                       "2 * (D @ (B @ C))", "(D @ A) @ C @ D"):
        yield pytest.param(RECTANGULAR_DEFINITIONS + expression, id=f"rectangular-{expression}")


@pytest.mark.parametrize("source", list(requested_parts()))
@pytest.mark.parametrize("cost", ["t+r", "t@1/16", "clifford+t@1/16"])
def test_generated_requests_keep_the_reference_prices_in_every_order(source, cost):
    assert_generated_orders(source, cost, {"N": ["2", "3"]})


@pytest.mark.parametrize(("definitions", "expression"), [
    pytest.param(
        REQUEST_DEFINITIONS, "(I + X + P + Q) @ (I + X + 2 * P)", id="shared-product-one-fewer-summand",
        marks=REFERENCE_PAST_ANY_BUDGET),
    pytest.param(
        RECTANGULAR_DEFINITIONS.replace("[i == j] * [i > 0]", "[i == j]"),
        "(A kron B) + (B kron A)", id="rectangular-tensor-sum-one-fewer-predicate"),
    pytest.param(
        RECTANGULAR_DEFINITIONS.replace("[i == j] + [i == 0]", "[i == j] * (i + 1)"),
        "D @ ((A + B) @ C)", id="rectangular-product-one-fewer-summand", marks=REFERENCE_PAST_ANY_BUDGET),
    pytest.param(
        RECTANGULAR_DEFINITIONS.replace("[i == j] + [i == 0]", "[i == j] * (i + 1)"),
        "2 * (D @ (B @ C))", id="scaled-rectangular-product-diagonal-factor"),
])
@pytest.mark.parametrize("cost", ["t+r", "t@1/16", "clifford+t@1/16"])
def test_smaller_requests_keep_a_complete_reference(definitions, expression, cost):
    assert_generated_orders(definitions + expression, cost, {"N": ["3"]}, require_complete_reference=True)


def assert_generated_orders(source, cost, targets, *, require_complete_reference=False):
    def prices(target):
        def price(point):
            return tuple((name, value) for name, value in point.items() if name != "realization")
        return {price(point) for point in target["frontier"]}, tuple(map(price, target["headlines"]))

    reference, _, diagnostics, failed = compile_expression(
        source, targets, cost=cost, mode="every_candidate_considered", lower=False)
    assert not failed, diagnostics
    expected = reference["exactSelection"]
    assert len(expected) == len(targets["N"])
    for target in expected:
        if "stopped" in target:
            assert not require_complete_reference, target["stopped"]
            assert_reference_budget_stop(target)
        else:
            assert target["frontier"] and len(target["headlines"]) == 3
    answers = []
    for mode in ("forward", "reverse", "shuffle"):
        report, _, diagnostics, failed = compile_expression(source, targets, cost=cost, mode=mode, lower=False)
        assert not failed, diagnostics
        actual = report["exactSelection"]
        for got, want in zip(actual, expected, strict=True):
            assert "stopped" not in got
            assert got["frontier"] and len(got["headlines"]) == 3
            if "stopped" not in want:
                assert prices(got) == prices(want)
        answers.append([(target["frontier"], target["headlines"]) for target in actual])
    assert answers[0] == answers[1] == answers[2]
