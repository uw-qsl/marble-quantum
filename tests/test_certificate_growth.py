"""Fixed-size expressions retain strong certificates as register sizes grow."""
import json
from decimal import Decimal
from math import log2, prod

import marble_quantum as marble
import pytest
from marble_quantum.report_certificate import certificate_at
from marble_quantum.syntax import core_mlir
from marble_quantum._native import compiler


EXPONENTS = (40, 60, 100)


def compile_report(source, sizes):
    ir = core_mlir.program(marble.check_source(source))
    result, _, diagnostics, failed = compiler.compile(
        ir, targets={name: [str(value)] for name, value in sizes.items()}, lower=False
    )
    assert not failed, diagnostics
    return json.loads(result)


def alpha_certificate(report):
    assert not [warning for warning in report["warnings"] if warning["code"] == "certificate"]
    member = next(member for member in report["frontier"] if member["headline"] in ("least α", "both"))
    return certificate_at(member, 0)


def assert_work_growth(reports):
    # For a fixed expression, the number of exact operations is independent of the
    # register width. Allow quadratic arithmetic in the bit length and a factor of
    # two for changes in the representation of exact numbers across limb boundaries.
    for field in ("steps", "expressions", "held"):
        upper_half = [report["work"][field] for report in reports[-2:]]
        width_ratio = Decimal(EXPONENTS[-1]) / EXPONENTS[-2]
        assert upper_half[-1] <= 2 * width_ratio**2 * max(1, upper_half[0]), (field, upper_half)


@pytest.mark.parametrize("entries, suffix", [
    ("i - j", ""),
    ("i - j + [i == j]", ""),
    ("i - j", " + [| [i == j] | i,j : Range N |]"),
])
def test_ritz_bound_at_large_parameter_values(entries, suffix):
    source = f"param N\n[| {entries} | i,j : Range N |]{suffix}"
    reports = [compile_report(source, {"N": 1 << exponent}) for exponent in EXPONENTS]
    for report, exponent in zip(reports, EXPONENTS, strict=True):
        proof = alpha_certificate(report)
        assert Decimal(proof["lo"]["decimal"]) >= Decimal(1 << (2 * exponent - 2))
        assert Decimal(proof["ratio"]["high"]) <= 8
    assert_work_growth(reports)


@pytest.mark.parametrize("entries", ["i", "i * j", "i << 1", "-2 * j"])
def test_polynomial_witness_work_on_qubit_registers(entries):
    reports = []
    for exponent in EXPONENTS:
        qubits = compile_report(f"param n >= 3\n[| {entries} | i,j : Qubits n |]", {"n": exponent})
        literal = compile_report(f"[| {entries} | i,j : Range {1 << exponent} |]", {})
        assert Decimal(alpha_certificate(qubits)["lo"]["decimal"]) >= Decimal(
            alpha_certificate(literal)["lo"]["decimal"]
        ) * Decimal("0.999999999")
        reports.append(qubits)
    assert_work_growth(reports)


@pytest.mark.parametrize("spelling", ["qubits", "literal", "size", "odd"])
def test_difference_retains_its_bound_in_every_register_spelling(spelling):
    reports = []
    for exponent in EXPONENTS:
        n = (1 << exponent) + (spelling == "odd")
        preamble, extent, sizes = {
            "qubits": ("param n >= 3\n", "Qubits n", {"n": exponent}),
            "size": ("param N\n", "Range N", {"N": n}),
            "literal": ("", f"Range {n}", {}),
            "odd": ("", f"Range {n}", {}),
        }[spelling]
        report = compile_report(f"{preamble}[| i - j | i,j : {extent} |]", sizes)
        proof = alpha_certificate(report)
        assert Decimal(proof["lo"]["decimal"]) >= Decimal(n**2) / 4
        assert Decimal(proof["ratio"]["high"]) <= 8
        reports.append(report)
    assert_work_growth(reports)


@pytest.mark.parametrize("n", [2, 3, 6, 11, 15])
@pytest.mark.parametrize("diagonal", [-2, 0, 3])
def test_difference_witnesses_against_its_two_dimensional_action(n, diagonal):
    # The centered index vector and the uniform vector span the image of
    # i - j. In their orthonormal basis the skew part squares to
    # -n²(n²-1)/12 times the identity.
    sigma = (Decimal(n*n*(n*n-1)) / 12 + diagonal**2).sqrt()
    report = compile_report(f"param N\n[| j-i+({diagonal})*[i==j] | i,j : Range N |]", {"N": n})
    lo = Decimal(alpha_certificate(report)["lo"]["decimal"])
    assert sigma / 2 <= lo <= sigma


def one_sided_product(axis, offsets):
    factors = " * ".join(f"({axis} + ({offset}))" for offset in offsets)
    return f"param N >= 2\n[| {factors} | i,j : Range N |]"


@pytest.mark.parametrize("axis", ["i", "j"])
@pytest.mark.parametrize("factors", [6, 7, 9, 16])
def test_one_sided_products_keep_their_mass_at_large_sizes(axis, factors):
    offsets = range(17, 17 + factors)
    source = one_sided_product(axis, offsets)
    reports = []
    for exponent in (20, *EXPONENTS):
        n = 1 << exponent
        report = compile_report(source, {"N": n})
        proof = alpha_certificate(report)
        # (i+c)/(N-1+c) >= (i+1)/N for every c >= 1. The right
        # Riemann sum of t**(2*k) bounds the mean square from below.
        # The compressed witness retains at least half of this bound.
        edge = Decimal(n)
        for offset in offsets:
            edge *= n - 1 + offset
        assert Decimal(proof["lo"]["decimal"]) >= edge / (2 * Decimal(2 * factors + 1).sqrt())
        reports.append(report)
    assert_work_growth(reports)


@pytest.mark.parametrize("axis, offsets", [
    ("i", (1, 2, 2)),
    ("j", (-9, -3, 0, 2)),
    ("i", (-4, -2, 0, 1, 1, 3, 5, 6, 8)),
])
@pytest.mark.parametrize("n", [2, 5, 11])
def test_one_sided_product_bounds_against_the_direct_norm(axis, offsets, n):
    norm = Decimal(n * sum(prod(i + offset for offset in offsets)**2 for i in range(n))).sqrt()
    proof = alpha_certificate(compile_report(one_sided_product(axis, offsets), {"N": n}))
    lo = Decimal(proof["lo"]["decimal"])
    assert norm / 2 <= lo <= norm * Decimal("1.000000001")


def test_parameter_only_factors_beside_an_order_mask_compile_in_linear_work():

    steps = []
    for count in (4, 8, 16, 32, 64):
        factors = " * ".join(f"(shift + {offset})" for offset in range(17, 17 + count))
        source = f"param N >= 2\nparam shift >= 1\n[| [i < j] * {factors} | i,j : Range N |]"
        report = compile_report(source, {"N": 2**20, "shift": 5})
        proof = alpha_certificate(report)
        scale = prod(5 + offset for offset in range(17, 17 + count))
        assert Decimal(proof["lo"]["decimal"]) >= Decimal(scale) * Decimal("0.999999999")
        steps.append(report["work"]["steps"])
    # Same linear bound with arithmetic slack as the diagonal and bracket ladders.
    assert log2(steps[-1] / steps[2]) / 2 <= 1.25, steps
