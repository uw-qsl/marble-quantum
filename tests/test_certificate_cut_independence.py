"""Completed proofs and priced circuits survive cuts in other certificate work."""
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from functools import cache

import json

import pytest

from test_meter_guard import M, ROOT, certificate_at, compiled, compiler, core_of


QUEUE = (ROOT / "eval/programs/queue_erlang3.mb").read_text()
QUEUES = {
    2: QUEUE.replace("Range 3", "Range 2").replace("(3, 3, 3)", "(3, 3)").replace("(1, 1, 0)", "(1, 0)"),
    3: QUEUE,
}
STENCIL = """param b
[| 3 * [i == j] - 2 * [i == j + 1] - 2 * [j == i + 1] | i,j : Range (2^b - 1) |]
"""


def report_for(source, size, budget=None, consts=None):
    core, param = core_of(source)
    return compiled(core, param, [size], budget, consts=consts)[0]


def assert_tight(member, proof, size, norm_lower):
    tight = proof["verdicts"]["tight"]
    assert tight["verdict"] == "yes"
    assert all(int(start) <= size for start in tight["from"].values())
    assert Fraction(member["alpha"]["at"][0]) <= Fraction(tight["constant"]) * Fraction(norm_lower)


def stencil_norm(diagonal, neighbour, extent):
    # The extremal eigenvector is the alternating sine vector on Range (N - 1).
    # For these arguments the alternating Taylor series encloses cos(π/N).
    with localcontext() as ctx:
        ctx.prec = 80
        pi_below = Decimal("3.14159265358979323846264338327950288419716939937510")
        pi_above = Decimal("3.14159265358979323846264338327950288419716939937511")
        low_angle, high_angle = pi_below / extent, pi_above / extent
        upper = 1 - low_angle**2 / 2 + low_angle**4 / 24
        lower = 1 - high_angle**2 / 2 + high_angle**4 / 24 - high_angle**6 / 720
        return (diagonal + 2 * neighbour * lower).next_minus(), (diagonal + 2 * neighbour * upper).next_plus()


def assert_entry_proof(report, budget_field, size, norm_lower):
    member = report["frontier"][0]
    assert budget_field in member["verdicts"]["stoppedBy"][0]
    assert any(w["code"] == "certificate" and f"Raise {budget_field}" in w["message"] for w in report["warnings"])
    proof = certificate_at(member, 0)
    assert proof["lo"]["decimal"] != "unknown"
    assert Decimal(3) <= Decimal(proof["lo"]["decimal"]) <= norm_lower
    assert_tight(member, proof, size, norm_lower)


@pytest.mark.parametrize("phases", QUEUES)
def test_queue_entry_survives_a_cut_at_a_symbolic_buffer(phases):
    budget = M.Budget(compilation_steps=18_000,
                      certificate_steps_per_size=18_000, attempt_steps=9_000, decision_steps=9_000)
    report = report_for(QUEUES[phases], 2**100, budget, {"lam": "0.8"})
    assert_entry_proof(report, "decision_steps", 2**100, queue_norm_lower(phases))


def test_stencil_entry_survives_a_cut_at_a_symbolic_extent():
    budget = M.Budget(certificate_steps_per_size=18_000)
    assert_entry_proof(report_for(STENCIL, 2**100, budget), "certificate_steps_per_size", 2**100,
                       stencil_norm(3, 2, 2**64)[0])


@pytest.mark.parametrize("prefix, squares", [
    ("", 6),
    ("-", 6),
    ("dsum k : Range 2. ", 4),
])
def test_optional_certificate_cannot_take_away_a_priced_circuit(prefix, squares):
    def program(scale):
        return f"""param n
def sq(x) = x * x
{prefix}[| [i == j] * (i + 1) * {scale} | i,j : Qubits n |]
"""

    nested = "sq(" * squares + "n + 1" + ")" * squares
    core, param = core_of(program(nested))

    def allowance(steps):
        return M.Budget(compilation_steps=100_000, certificate_steps_per_size=steps)

    def certificate_cut(report):
        return any(w["code"] == "certificate" and "Raise " in w["message"] for w in report["warnings"])

    # Locate the first certificate cut as the certificate's steps are reduced. Select by the warning alone,
    # leaving the file and price assertions to check the result at that allowance.
    enough = 100_000
    full, _, _ = compiled(core, param, [4], allowance(enough), lower=True)
    assert not certificate_cut(full)
    too_little = 0
    while enough - too_little > 1:
        steps = (enough + too_little) // 2
        try:
            report, _, _ = compiled(core, param, [4], allowance(steps), lower=True)
        except compiler.CompilerError:
            too_little = steps
        else:
            if certificate_cut(report):
                too_little = steps
            else:
                enough = steps

    budget = allowance(too_little)
    report, files, failed = compiled(core, param, [4], budget, lower=True)
    assert certificate_cut(report)
    assert files and not failed
    report_only, _, _ = compiled(core, param, [4], budget)
    # The positive scalar cancels against α in the written block encoding.
    # Give the unscaled control's certificate room and derive the priced objective independently.
    reference_core = core_of(program("1"))[0]
    reference, reference_files, reference_failed = compiled(reference_core, param, [4], lower=True)
    priced_reference, _, priced_failed = compiled(reference_core, param, [4])
    assert reference_files and not reference_failed and not priced_failed
    assert not any(w["code"] == "certificate" for w in reference["warnings"])
    assert files == reference_files
    [circuit] = report["circuits"]
    for actual, basis, measured in ((report, reference, circuit["afterPasses"]),
                                    (report_only, priced_reference, circuit)):
        head, expected = actual["frontier"][0], basis["frontier"][0]
        for key in ("t", "r", "qubits", "gates"):
            assert head[key]["at"] == expected[key]["at"]
            assert int(head[key]["at"][0]) == measured[key]
        with localcontext() as ctx:
            ctx.prec = 10
            ctx.rounding = ROUND_HALF_EVEN
            objective = Decimal(expected["alphaCost"]["decimal"][0]) * Decimal(5**(2**squares))
        assert Decimal(head["alphaCost"]["decimal"][0]) == objective
        assert head["countsAre"] == expected["countsAre"]
    assert report_only["frontier"][0]["countsAre"] == ["exact"]


def queue_norm_lower(phases):
    # The uniform-in-customers vector alternating in phase (two phases), or the
    # vector alternating in both indices (three phases). Each missing transition
    # at the buffer boundary changes the quotient by at most a rate / buffer size.
    return (Decimal(6) if phases == 2 else Decimal("7.6")) - Decimal(16) / 2**64


@pytest.mark.parametrize("phases", [2, 3, None])
def test_witness_work_grows_with_description_and_size_bits(phases):
    sizes = (64, 1024, 2**20, 2**60, 2**100)
    source = STENCIL if phases is None else QUEUES[phases]
    consts = None if phases is None else {"lam": "0.8"}
    norm_lower = stencil_norm(3, 2, 2**64)[0] if phases is None else queue_norm_lower(phases)
    steps = []
    for size in sizes:
        report = report_for(source, size, consts=consts)
        steps.append(report["work"]["steps"])
        member = report["frontier"][0]
        proof = certificate_at(member, 0)
        lo = Decimal(proof["lo"]["decimal"])
        assert norm_lower - Decimal("1e-8") <= lo <= norm_lower
        assert_tight(member, proof, size, norm_lower)
        if phases is None and size >= 1024:
            fallback = next(m for m in report["frontier"] if m["realization"].startswith("entry loader"))
            ratios = certificate_at(fallback, 0)["ratio"]
            # The entry loader prices α=7(N-1), and 7-2π²/N² <= σ₁ <= 7.
            # Thus N-1 <= α/σ₁ <= N. Compare mantissas without ever constructing N=2^b.
            with localcontext() as ctx:
                ctx.prec = 80
                log_n = size * Decimal(2).log10()
                exponent = int(log_n)
                scaled_n = Decimal(10) ** (log_n - exponent)
                mantissas = {}
                for side, value in ratios.items():
                    mantissa, power = value.split("e")
                    assert int(power) == exponent
                    mantissas[side] = Decimal(mantissa)
                assert mantissas["low"] <= scaled_n * (1 - Decimal(1) / 2**64)
                assert scaled_n <= mantissas["high"]
                assert mantissas["high"] - mantissas["low"] <= scaled_n * Decimal("3e-9")
    slack = 2 if phases is None else 4
    assert max(steps) <= slack * steps[0], dict(zip(sizes, steps, strict=True))


@pytest.mark.parametrize("diagonal, neighbour", [(2, 1), (3, 2)])
def test_stencil_witnesses_at_more_index_bits_cost_bounded_work(diagonal, neighbour):
    source = f"""param N
[| {diagonal} * [i == j] - {neighbour} * [i == j + 1] - {neighbour} * [j == i + 1]
 | i,j : Range (N - 1) |]
"""
    sizes = (65, 2**32 + 1, 2**64 + 1, 2**100 + 1)
    steps = []
    upper = Decimal(diagonal + 2 * neighbour)
    for size in sizes:
        report = report_for(source, size)
        steps.append(report["work"]["steps"])
        lo = Decimal(certificate_at(report["frontier"][0], 0)["lo"]["decimal"])
        # The alternating vector has a Rayleigh quotient of upper − 2·neighbour/(N − 1).
        rayleigh = upper - Decimal(2 * neighbour) / Decimal(size - 1)
        norm_lower, _ = stencil_norm(diagonal, neighbour, size)
        assert rayleigh - upper * Decimal("1e-9") <= lo <= norm_lower
        assert lo < upper
        assert_tight(report["frontier"][0], certificate_at(report["frontier"][0], 0), size, norm_lower)
    assert max(steps) <= 2 * steps[0], dict(zip(sizes, steps, strict=True))


@pytest.mark.parametrize("diagonal, neighbour", [(2, 1), (3, 2)])
def test_a_cut_later_in_witness_search_keeps_the_trace(diagonal, neighbour):
    source = f"""param N
[| {diagonal} * [i == j] - {neighbour} * [i == j + 1] - {neighbour} * [j == i + 1]
 | i,j : Range (N - 1) |]
"""
    report = report_for(source, 1025, M.Budget(attempt_steps=10_000, decision_steps=10_000))
    head = report["frontier"][0]
    assert "decision_steps" in head["verdicts"]["stoppedBy"][0]
    proof = certificate_at(head, 0)
    norm_lower, _ = stencil_norm(diagonal, neighbour, 1025)
    assert Decimal(diagonal) < Decimal(proof["lo"]["decimal"]) <= norm_lower
    assert_tight(head, proof, 1025, norm_lower)


@pytest.mark.parametrize("power", [1, 2, 4])
@pytest.mark.parametrize("prefix", ["", "dsum k : Range 2. "])
def test_entry_proofs_use_the_certificate_allowance(power, prefix):
    source = f"param n\n{prefix}[| (i + 1) * (n + 1)^{power} * [i == j] | i,j : Qubits n |]"
    norm = 16 * 5**power
    for attempt in (0, 1):
        report = report_for(source, 4, M.Budget(attempt_steps=attempt, decision_steps=attempt))
        proof = certificate_at(report["frontier"][0], 0)
        assert Decimal(proof["lo"]["decimal"]) == norm
        assert Decimal(proof["ratio"]["high"]) == 1


def test_priced_upper_bound_survives_a_cut_collecting_class_facts():
    nested = "sq(" * 6 + "n + 1" + ")" * 6
    source = f"param n\ndef sq(x) = x*x\n[| [i == j] * (i + 1) * {nested} | i,j : Qubits n |]"
    norm = Decimal(16 * 5**64)

    knob = "certificate_steps_per_size"

    def proof_with(steps):
        return certificate_at(report_for(source, 4, M.Budget(**{knob: steps}))["frontier"][0], 0)

    # Locate the cut for this representation, then check three neighbouring step settings.
    cut, complete = 0, getattr(M.Budget(), knob)
    assert knob not in proof_with(complete)["verdicts"].get("stoppedBy", ())
    while cut + 1 < complete:
        steps = (cut + complete) // 2
        try:
            proof = proof_with(steps)
        except compiler.CompilerError as error:
            assert knob in str(error)
            cut = steps
            continue
        if knob in proof["verdicts"].get("stoppedBy", ()):
            cut = steps
        else:
            complete = steps

    for steps in range(cut - 2, cut + 1):
        proof = proof_with(steps)
        assert knob in proof["verdicts"]["stoppedBy"], steps
        assert norm <= Decimal(proof["hi"]["decimal"]) <= norm * Decimal("1.000000001"), steps
        assert Decimal(proof["ratio"]["low"]) == 1, steps


OBJECTIVE = "param N\n[| (i+1) * 3^N * [i == j] | i,j : Range 8 |]"


@cache
def objective_at(steps):
    try:
        return report_for(OBJECTIVE, 4096, M.Budget(compilation_steps=steps))
    except compiler.CompilerError as error:
        assert "Raise compilation_steps" in str(error), error
        return None


@cache
def objective_allowance(field):
    expected = report_for(OBJECTIVE, 4096)
    members = {member["realization"] for member in expected["frontier"]}

    def complete(steps):
        report = objective_at(steps)
        return (report and {member["realization"] for member in report["frontier"]} == members
                and all(member[field]["decimal"][0] != "unknown" for member in report["frontier"]
                        if field == "alpha" or member["realization"] == "diagonal⟨table⟩"))

    missing, priced = 0, 2 * expected["work"]["steps"]
    assert complete(priced)
    while missing + 1 < priced:
        middle = (missing + priced) // 2
        if complete(middle):
            priced = middle
        else:
            missing = middle
    return priced


def test_an_unfinished_objective_names_its_pricing_allowance():
    report = objective_at(objective_allowance("alpha"))
    priced = [m for m in report["frontier"] if m["alphaCost"]["at"][0] != "unknown"]
    unfinished = [m for m in priced if m["alphaCost"]["decimal"][0] == "unknown"]
    assert unfinished, report["warnings"]
    assert all(m["alpha"]["at"][0] != "unknown" for m in unfinished)
    assert any(w["code"] == "pricing" and "Raise compilation_steps" in w["message"] for w in report["warnings"])
    assert all(m["alphaCost"]["decimal"][0] != "unknown" for m in report_for(OBJECTIVE, 4096)["frontier"])


@pytest.mark.parametrize("shift", [1, 2])
def test_wide_diagonal_keeps_the_prices_already_computed(shift):
    source = f"param N\n[| [i == j] * (i * i + {shift})^1024 | i,j : Range N |]"
    norm = (7**2 + shift)**1024  # the largest (last) diagonal entry
    report = report_for(source, 8)
    headline = report["frontier"][0]
    assert headline["countsAre"] == ["exact"]
    for member in report["frontier"]:
        cost = int(member["t"]["at"][0]) + int(member["r"]["at"][0])
        with localcontext() as ctx:
            ctx.prec = 10
            ctx.rounding = ROUND_HALF_EVEN
            assert Decimal(member["alpha"]["decimal"][0]) == +Decimal(norm)
            assert Decimal(member["alphaCost"]["decimal"][0]) == +Decimal(norm * cost)
        proof = certificate_at(member, 0)
        if proof["lo"]["decimal"] != "unknown":
            assert Decimal(proof["lo"]["decimal"]) <= norm
        if proof["hi"]["decimal"] != "unknown":
            assert norm <= Decimal(proof["hi"]["decimal"])


@pytest.mark.parametrize("perturbation", ["+", "-"])
def test_decimal_boundary_proofs_grow_with_exponent_bits(perturbation):
    source = f"param b >= 64\n(1 + 1/10^9 {perturbation} 1/10^b) * [| [i == j] | i,j : Range 2 |]"
    sizes = (64, 1024, 2**20, 2**60, 2**100)
    reports = [report_for(source, size) for size in sizes]
    steps = [r["work"]["steps"] for r in reports]
    for report in reports:
        member = report["frontier"][0]
        proof = certificate_at(member, 0)
        expected = ("1.000000001", "1.000000002") if perturbation == "+" else ("1.000000000", "1.000000001")
        assert (proof["lo"]["decimal"], proof["hi"]["decimal"]) == expected
        assert not proof["verdicts"].get("stoppedBy")
    assert max(steps) <= 4 * steps[0], dict(zip(sizes, steps, strict=True))


@pytest.mark.parametrize("sign", ["", "-"])
def test_wide_exact_bounds_do_not_require_a_finite_binary64_value(sign):
    source = f"param n\n{sign}3^n * [| [i == j] | i,j : Range 2 |]"
    proof = certificate_at(report_for(source, 1024)["frontier"][0], 0)
    norm = Decimal(3**1024)
    assert norm * Decimal("0.999999999") <= Decimal(proof["lo"]["decimal"]) <= norm
    assert norm <= Decimal(proof["hi"]["decimal"]) <= norm * Decimal("1.000000001")
    assert Decimal(proof["ratio"]["low"]) == Decimal(proof["ratio"]["high"]) == 1


def test_principal_square_root_neighbours():
    expressions = M.ExactExpressions(M.Budget())
    one = expressions.number(1)
    zero = expressions.number(0)
    imaginary = expressions.imag()
    positive = one + expressions.number(2).sqrt()
    complex_value = one + imaginary
    for base, root in [(zero, zero), (positive, positive), (-positive, positive),
                       (imaginary, imaginary), (-imaginary, imaginary),
                       (complex_value, complex_value), (-complex_value, complex_value)]:
        assert (base * base).sqrt().equals(root) == M.Tri.true_


def test_equal_family_minimum_and_permuted_targets_preserve_published_facts():
    source = "param N\n[| 3*[i == j]-2*[i == j + 1]-2*[j == i + 1] | i,j : Range (N - 1) |]"
    core, param = core_of(source)
    orders = ([65, 1025], [1025, 129, 65], [65, 1025, 65])
    by_target = []
    for sizes in orders:
        report = compiled(core, param, sizes)[0]
        member = report["frontier"][0]
        index = sizes.index(1025)
        proof = certificate_at(member, index)
        norm_below, norm_above = stencil_norm(3, 2, 1025)
        assert Decimal(proof["lo"]["decimal"]) <= norm_below <= norm_above <= Decimal(proof["hi"]["decimal"])
        by_target.append((proof["lo"]["decimal"], proof["hi"]["decimal"], proof["ratio"],
                          member["alphaCost"]["decimal"][index], member["countsAre"][index]))
    assert all(row == by_target[0] for row in by_target)


@pytest.mark.parametrize("certificate_steps", [0, 1])
def test_an_exhausted_certificate_cannot_remove_priced_displays(certificate_steps):
    source = "param N\n[| (i+1) * 3^N * [i == j] | i,j : Range 8 |]"
    reference = report_for(source, 4096)
    limited = report_for(source, 4096, M.Budget(certificate_steps_per_size=certificate_steps))
    assert any("certificate_steps_per_size" in (m["verdicts"].get("stoppedBy") or [[]])[0]
               for m in limited["frontier"])
    assert [m["realization"] for m in limited["frontier"]] == [m["realization"] for m in reference["frontier"]]
    for actual, expected in zip(limited["frontier"], reference["frontier"], strict=True):
        for field in ("alpha", "alphaCost"):
            assert Decimal(actual[field]["decimal"][0]) == Decimal(expected[field]["decimal"][0])
        assert actual["countsAre"] == expected["countsAre"]
        proof = certificate_at(actual, 0)
        expected_alpha = Decimal(8 * 3**4096)
        assert expected_alpha <= Decimal(proof["hi"]["decimal"]) <= expected_alpha * Decimal("1.000000001")
        assert Decimal(proof["ratio"]["low"]) == 1


@pytest.mark.parametrize("interaction", ["4", "8"])
def test_a_class_upper_bound_is_available_when_a_members_alpha_is_open(interaction):
    source = (ROOT / "eval/programs/hubbard_torus_majorana.mb").read_text()
    core, param = core_of(source)
    report, files, failed = compiled(core, param, [4], lower=True, consts={"t": "1", "u": interaction})
    assert files and not failed
    frontier = report["frontier"]
    open_members = [member for member in frontier if member["alpha"]["at"][0] == "unknown"]
    assert open_members
    completed = [Decimal(member["hi"]["decimal"][0]) for member in frontier if member not in open_members]
    assert all(Decimal(member["hi"]["decimal"][0]) == min(completed) for member in open_members)


@pytest.mark.parametrize("size", [5, 1025])
def test_witness_publication_strengthens_as_the_allowance_rises(size):
    source = """param N
[| 5*[i == j]-3*[i == j + 1]-3*[j == i + 1] | i,j : Range (N - 1) |]
"""
    previous = {}
    norm_below, norm_above = stencil_norm(5, 3, size)
    for steps in (0, 1, 1024, 2048, 3072, 4096, 8192, 16384):
        report = report_for(source, size, M.Budget(certificate_steps_per_size=steps))
        assert report["frontier"]
        if previous:
            assert {m["realization"] for m in report["frontier"]} == set(previous)
        for member in report["frontier"]:
            proof = certificate_at(member, 0)
            key = member["realization"]
            prior = previous.get(key)
            lo, hi = (proof[side]["decimal"] for side in ("lo", "hi"))
            assert lo == "unknown" or 0 < Decimal(lo) <= norm_below
            assert hi == "unknown" or norm_above <= Decimal(hi)
            if prior is not None:
                for field, compare in (("lo", Decimal.__le__), ("hi", Decimal.__ge__)):
                    old, new = prior[field]["decimal"], proof[field]["decimal"]
                    if old != "unknown":
                        assert new != "unknown" and compare(Decimal(old), Decimal(new)), (steps, key, field, old, new)
                for field, compare in (("low", Decimal.__le__), ("high", Decimal.__ge__)):
                    old, new = prior["ratio"][field], proof["ratio"][field]
                    if old != "unknown":
                        assert new != "unknown" and compare(Decimal(old), Decimal(new)), (steps, key, field, old, new)
                for field in ("lo", "hi"):
                    if prior[field]["at"] != "unknown":
                        assert proof[field]["at"] != "unknown"
            previous[key] = proof
        # Under a cut the entry bound's decimal, 5, stays from the allowance that completes it: the witness search's
        # bounds (the trace bound, the Rayleigh quotient 128/13) are noted as they are found, and a bound's digits are
        # made by a certificate that completes, never after a cut.
        if size == 5 and steps >= 1024:
            assert Decimal(report["frontier"][0]["lo"]["decimal"][0]) >= Decimal(5), steps
    if size == 5:  # whole, the certificate shows the search's best
        whole = report_for(source, size, M.Budget())["frontier"][0]
        assert "stoppedBy" not in whole["verdicts"]
        assert Decimal(whole["lo"]["decimal"][0]) >= Decimal(128) / 13 - Decimal("1e-9")


# Programs whose witness search a cut stops at many points: the stencil above, its 3-2 neighbour, the Dirichlet matrix
# of tests/programs/stress/E/E1.mb, whose Ritz bound at N = 3 is σ₁ = 2 + √2, and D_N ⊗ D_3, whose size group at N = 3
# has two Ritz improvements (the second replacing the first in the facts).
DIRICHLET = "[| 2 * [i == j] - [i == j + 1] - [j == i + 1] | i, j : Range {} |]"
MONOTONE_CASES = {
    "stencil 5-3": "param N\n[| 5*[i == j]-3*[i == j + 1]-3*[j == i + 1] | i,j : Range (N - 1) |]\n",
    "stencil 3-2": "param N\n[| 3*[i == j]-2*[i == j + 1]-2*[j == i + 1] | i,j : Range (N - 1) |]\n",
    "dirichlet": f"param N\n{DIRICHLET.format('N')}\n",
    "dirichlet ⊗ dirichlet": f"param N\n{DIRICHLET.format('N')} kron {DIRICHLET.format('3')}\n",
}
# α/lo for lo's decimal and the result's α as the report rounds them: within this of the ratio's upper end where both
# are of one bound (each end rounded to ten digits)
PAIR = Decimal("3e-9")
# The 3-2 stencil at N = 9 writes its last Ritz bound, 6.758770422, only past 131,072 steps: its uncut certificate takes
# about 214,000. The grid runs past that.
STENCIL_32_TOP = 229376
# D_N ⊗ D_3 at N = 3 writes its first Ritz bound and then the second, which replaces it in the facts, within these steps
# (every one of them on the grid); its uncut certificate takes about 131,000.
KRON_FROM, KRON_TO, KRON_TOP = 18600, 18720, 135168


def weakened(case, size, allowances):
    """Each display that an allowance shows weaker than a smaller one on the grid did, as (allowance, member, side,
    end, before, after): a decimal or an end of the ratio known before and unknown or weaker after, or a value ("at")
    known before and unknown after; and each lo whose decimal and ratio's upper end are not of one bound (side "lo",
    end "pair": α/lo off the ratio by more than the rounding of both)."""
    out, previous = [], {}
    for steps in allowances:
        report = report_for(MONOTONE_CASES[case], size, M.Budget(certificate_steps_per_size=steps))
        if not report["frontier"]:
            pytest.fail(f"{case} at {steps} steps has no frontier")
        for member in report["frontier"]:
            proof = certificate_at(member, 0)
            lo, high = proof["lo"]["decimal"], proof["ratio"]["high"]
            alpha = (member["alpha"]["decimal"] or ["unknown"])[0]
            if "unknown" not in (lo, high, alpha) and Decimal(lo) > 0:
                if abs(Decimal(high) * Decimal(lo) / Decimal(alpha) - 1) > PAIR:
                    out.append((steps, member["realization"], "lo", "pair", lo, high))
            prior = previous.get(member["realization"])
            if prior is not None:
                for side, end, stronger in (("lo", "decimal", Decimal.__le__), ("hi", "decimal", Decimal.__ge__),
                                            ("ratio", "low", Decimal.__le__), ("ratio", "high", Decimal.__ge__)):
                    old, new = prior[side][end], proof[side][end]
                    if old != "unknown" and (new == "unknown" or not stronger(Decimal(old), Decimal(new))):
                        out.append((steps, member["realization"], side, end, old, new))
                for side in ("lo", "hi"):
                    if prior[side]["at"] != "unknown" and proof[side]["at"] == "unknown":
                        out.append((steps, member["realization"], side, "at", prior[side]["at"], "unknown"))
            previous[member["realization"]] = proof
    return out


@pytest.mark.parametrize("case, size, allowances", [
    pytest.param("stencil 5-3", 5, range(0, 20481, 256), id="stencil 5-3 at 5"),
    pytest.param("stencil 5-3", 1025, range(0, 24577, 512), id="stencil 5-3 at 1025"),
    pytest.param("stencil 3-2", 9, [*range(0, 16384, 256), *range(16384, STENCIL_32_TOP + 1, 4096)],
                 id="stencil 3-2 at 9"),
    pytest.param("dirichlet", 3, range(0, 204801, 4096), id="dirichlet at 3"),
    pytest.param("dirichlet ⊗ dirichlet", 3,
                 [*range(0, KRON_FROM, 1024), *range(KRON_FROM, KRON_TO), *range(KRON_TO, KRON_TOP + 1, 4096)],
                 id="dirichlet kron dirichlet at 3"),
])
def test_what_an_allowance_shows_every_larger_allowance_shows(case, size, allowances):
    """The certificate's lower decimal and the ratio's upper end, and on these programs its upper decimal, the ratio's
    lower end and the values ("at"), on grids fine enough that the cut falls at many points of the witness search.
    After a cut the report has only what the size's allowance held before the refused charge, an arbitrary remainder:
    the stencil's chosen witness had its ratio unwritten at 8,192 steps and written at 4,096, and the Dirichlet
    matrix's Ritz bound at N = 3, 2 + √2, was shown or not as the remainder fell. Each lower bound the search finds is
    now noted the moment it is found (BoundValues::noteBound), and the strongest noted is offered after the
    certificate's part whether or not the facts still hold it, its digits made only on work that is left: D_N ⊗ D_3's first Ritz bound,
    replaced in the facts by the second, vanished in the steps before the second was written, and the second's decimal
    was shown beside an older bound's ratio. Every field at every step of each budget: test_certificate_allowances.py."""
    found = weakened(case, size, allowances)
    assert not found, found[:6]


DECISION_STEP_CASES = [("stencil 5-3", 5), ("stencil 3-2", 9), ("dirichlet", 8)]


@pytest.mark.parametrize("case, size", DECISION_STEP_CASES)
def test_what_an_allowance_of_decision_steps_shows_every_larger_one_shows(case, size):
    """Under decision_steps at every allowance through 120: lo is shown and never above σ₁, and nothing shown weakens
    as the allowance rises (no allowance's value is written here: the steps a search takes move with the exact layer's
    work). Each bound the search found was written inside its decision scope,
    so a written one took the work the next order needed and one not written cost nothing: the search's outcome hung on
    whether a display fit (stencil 3-2 at N = 9 showed 5.228170135 at 18 steps and 4 at 19, again and again up to 107).
    The bound is now noted with the search's scope closed, on the certificate's work (Certifier::noteFound)."""
    diagonal, neighbour = {"stencil 5-3": (5, 3), "stencil 3-2": (3, 2), "dirichlet": (2, 1)}[case]
    norm_above = stencil_norm(diagonal, neighbour, size + 1 if case == "dirichlet" else size)[1]
    previous = {}
    for steps in range(0, 121):
        report = report_for(MONOTONE_CASES[case], size, M.Budget(decision_steps=steps))
        assert report["frontier"], steps
        for member in report["frontier"]:
            proof = certificate_at(member, 0)
            lo = proof["lo"]["decimal"]
            assert lo != "unknown" and Decimal(lo) <= norm_above, (steps, member["realization"], lo)
            prior = previous.get(member["realization"])
            if prior is not None:
                for side, end, stronger in (("lo", "decimal", Decimal.__le__), ("hi", "decimal", Decimal.__ge__),
                                            ("ratio", "low", Decimal.__le__), ("ratio", "high", Decimal.__ge__)):
                    old, new = prior[side][end], proof[side][end]
                    assert old == "unknown" or (new != "unknown" and stronger(Decimal(old), Decimal(new))), (
                        steps, member["realization"], side, end, old, new)
                for side in ("lo", "hi"):
                    assert prior[side]["at"] == "unknown" or proof[side]["at"] != "unknown", (steps, side)
            previous[member["realization"]] = proof


@pytest.mark.parametrize("sign", ["", "-"])
def test_stencil_keeps_a_positive_exact_lower_bound_below_binary64(sign):
    source = f"""param N
({sign}3^(-N)) * [| 3*[i == j]-2*[i == j+1]-2*[j == i+1] | i,j : Range (N - 1) |]
"""
    size = 1025
    member = report_for(source, size)["frontier"][0]
    proof = certificate_at(member, 0)
    scale = Decimal(3) ** -size
    lower, upper = stencil_norm(3, 2, size)
    assert scale * Decimal("2.999999999") <= Decimal(proof["lo"]["decimal"]) <= lower * scale
    assert upper * scale <= Decimal(proof["hi"]["decimal"])
    assert proof["verdicts"]["tight"]["verdict"] == "yes"
    constant = Fraction(proof["verdicts"]["tight"]["constant"])
    assert Fraction(7, 3) <= constant < Fraction(7, 3) + Fraction(1, 10**9)


@pytest.mark.parametrize("extra", [0, 1, 2, 3])
def test_priced_digits_survive_validation_at_the_integration_allowance(extra):
    steps = objective_allowance("alphaCost") + extra
    report = objective_at(steps)
    reference = {m["realization"]: m for m in report_for(OBJECTIVE, 4096)["frontier"]}
    assert {m["realization"] for m in report["frontier"]} == set(reference)
    for member in report["frontier"]:
        expected = reference[member["realization"]]
        proof = certificate_at(member, 0)
        assert Decimal(member["alpha"]["decimal"][0]) == Decimal(expected["alpha"]["decimal"][0])
        assert Decimal(proof["ratio"]["low"]) == 1
        objective = member["alphaCost"]["decimal"][0]
        if member["realization"] == "diagonal⟨table⟩":
            assert objective != "unknown"
        if objective != "unknown":
            assert Decimal(objective) == Decimal(expected["alphaCost"]["decimal"][0])


def test_zero_bound_keeps_the_rule_trace():
    report = report_for("param N\n[| 0 | i,j : Range N |]", 4)
    proof = certificate_at(report["frontier"][0], 0)
    assert Decimal(proof["hi"]["decimal"]) == 0
    assert "the Rayleigh quotient of a witness vector" in proof["verdicts"]["tried"]


@pytest.mark.parametrize("imaginary_sign", [-1, 1])
def test_principal_root_after_target_substitution_keeps_the_circuit_phase(imaginary_sign):
    from qasm_sim import block

    source = f"""param N
def z = (N - 3) * ((N - 5) + ({imaginary_sign}) * im)
[| sqrt(z*z)*[i==j] | i,j : Range 2 |]
"""
    sizes = [2, 3, 4, 5, 6]
    core, param = core_of(source)
    report, files, failed = compiled(core, param, sizes, lower=True)
    assert not failed and len(files) == 2 * len(report["circuits"])
    files = dict(files)
    assert {c["target"] for c in report["circuits"]} == set(range(len(sizes)))
    for circuit in report["circuits"]:
        n = sizes[circuit["target"]]
        z = (n - 3) * complex(n - 5, imaginary_sign)
        principal = -z if z.real < 0 or (z.real == 0 and z.imag < 0) else z
        # The norm of the independently derived diagonal matrix is the modulus of its entry.
        actual = abs(principal) * block(files[circuit["unitaryFile"]])
        assert actual.shape == (2, 2)
        for r in range(2):
            for c in range(2):
                expected = principal if r == c else 0
                assert actual[r, c] == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("case, size, rows", [("stencil 5-3", 5, 4), ("dirichlet", 3, 3)])
def test_a_bound_shown_without_its_digits_is_sound_and_stays(case, size, rows):
    """After a cut ended a size's certificate before any decimal was made, the strongest bound noted is shown with its
    rule, expression, exact value and enclosure, its decimal and the ratio's end "unknown" (publishNoted without
    digits). Found at test time on a step-by-step grid: at least one allowance shows such a bound; its enclosure is
    positive and at most σ₁ (numpy); and a value shown at one allowance is shown at every larger one."""
    import numpy as np
    diagonal, neighbour = {"stencil 5-3": (5, 3), "dirichlet": (2, 1)}[case]
    sigma = float(np.linalg.norm(diagonal * np.eye(rows) - neighbour * (np.eye(rows, k=1) + np.eye(rows, k=-1)), 2))
    seen, previous = 0, {}
    for steps in range(0, 81):
        report = report_for(MONOTONE_CASES[case], size, M.Budget(certificate_steps_per_size=steps))
        for member in report["frontier"]:
            proof = certificate_at(member, 0)
            lo, ratio = proof["lo"], proof["ratio"]
            if lo["at"] != "unknown" and lo["decimal"] == "unknown":
                seen += 1
                assert lo["rule"] and lo["expression"] != "unknown", (steps, lo)
                assert ratio["high"] == "unknown", (steps, ratio)
                low, high = (float(end) for end in lo["ball"].strip("[]").split(","))
                assert 0 < low <= high <= sigma * (1 + 1e-12), (steps, lo["ball"], sigma)
            prior = previous.get(member["realization"])
            assert prior is None or prior == "unknown" or lo["at"] != "unknown", (steps, member["realization"])
            previous[member["realization"]] = lo["at"]
    assert seen, "no allowance on the grid showed a bound without its digits"


@pytest.mark.parametrize("name, targets, consts, most", [
    ("L40", {"n": ["1", "2", "3"]}, {"Omega": "1/2", "g": "1/3", "phi": "3/4"}, 190),
    ("L17", {}, {}, 270),
])
def test_a_bounds_decimal_is_shown_with_its_own_end_of_the_ratio(name, targets, consts, most):
    """At every certificate allowance, where α, an upper bound's decimal and the ratio's low end are all shown, that
    end is α/hi; likewise the high end and α/lo. A cut between a bound's decimal and its end of the ratio once left
    the decimal beside another bound's end (hi = 3 with ratio low 1 where α/hi is 4/3): programs with several results
    in a class, where another result's α is the stronger upper bound."""
    import marble_quantum as marble
    from marble_quantum.syntax import core_mlir
    core = core_mlir.program(marble.check_source((ROOT / "tests/programs/corpus" / f"{name}.mb").read_text()))
    for steps in range(most + 1):
        report = json.loads(compiler.compile(core, targets, consts, False, False, False,
                                             M.Budget(certificate_steps_per_size=steps))[0])
        for member in report["frontier"]:
            for k in range(len(member["alpha"]["at"])):
                alpha = (member["alpha"]["decimal"] or ["unknown"] * (k + 1))[k]
                proof = certificate_at(member, k)
                for bound, end in (("hi", "low"), ("lo", "high")):
                    shown, ratio = proof[bound]["decimal"], proof["ratio"][end]
                    if "unknown" in (alpha, shown, ratio) or Decimal(shown) == 0:
                        continue
                    quotient = Decimal(alpha) / Decimal(shown)
                    assert abs(Decimal(ratio) - quotient) <= Decimal("1e-7") * quotient, (
                        steps, member["realization"][:60], k, bound, alpha, shown, ratio)


@pytest.mark.parametrize("stride", [1, 2, 4])
def test_a_flat_open_band_bound_uses_only_the_certificate_allowance(stride):
    # The Laurent symbol is 36 - 16 cos(stride * t)^4. An open band is its compression.
    terms = "30 * [i == j]"
    for offset, coefficient in ((2 * stride, 4), (4 * stride, 1)):
        terms += f" - {coefficient} * [i == j + {offset}] - {coefficient} * [j == i + {offset}]"
    source = f"param n\n[| {terms} | i,j : Range n |]"
    for decision_steps in (1000, 10_000):
        report = report_for(source, 65, M.Budget(decision_steps=decision_steps))
        for point in report["frontier"]:
            assert Fraction(point["hi"]["decimal"][0]) == 36
