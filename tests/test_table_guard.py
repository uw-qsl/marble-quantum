"""The allowance belongs to the table that computes values, and to that offer alone."""
import json

import pytest

from selection_coverage import budget, compiler, core_mlir, marble
from test_table_work import assert_written_anchor, parametric


def projector(modulus):
    return f"param N >= {modulus}\n[| [i == j] * [i mod {modulus} < 3] | i, j : Range N |]"


@pytest.mark.parametrize("modulus", (5, 7, 127, 255, 257, 263))
def test_table_limit_keeps_the_register_interval(modulus):
    padded = 1 << (modulus - 1).bit_length()
    targets = {"N": [str(2 * modulus), str(2**100)]}
    for maximum in (padded, padded - 1):
        result = parametric(projector(modulus), targets, {"largest_table": maximum})
        [member] = [m for m in result["frontier"] if m["realization"] == f"diagonal⟨mod {modulus}⟨interval⟩⟩"]
        assert member["alpha"]["at"] == ["1", "1"]
        assert member["r"]["at"] == ["0", "0"]
        if maximum < padded:
            assert not any(m["realization"] == f"diagonal⟨mod {modulus}⟨table⟩⟩" for m in result["frontier"])


@pytest.mark.parametrize("modulus, form", ((7, "mod 7"), (16, "low bits"), (511, "mod 511"), (512, "low bits")))
def test_table_limit_keeps_the_register_bit_product(modulus, form):
    padded = 1 << (modulus - 1).bit_length()
    source = f"param N >= 512\n[| [i == j] * 2^((i mod {modulus}) + 1) | i, j : Range N |]"
    targets = {"N": ["512", "1024"]}
    rotations = []
    for maximum in (padded, padded - 1):
        result = parametric(source, targets, {"largest_table": maximum})
        [member] = [m for m in result["frontier"] if f"diagonal⟨{form}⟨bit product⟩⟩" in m["realization"]]
        assert member["alpha"]["at"] == [str(1 << padded)] * 2
        rotations.append(member["r"]["at"])
    assert rotations[0] == rotations[1]


@pytest.mark.parametrize("modulus", (127, 255, 257))
def test_more_attempt_work_keeps_completed_register_offers(modulus):
    core = core_mlir.program(marble.check_source(projector(modulus)))
    padded = 1 << (modulus - 1).bit_length()
    offers = {f"diagonal⟨mod {modulus}⟨{name}⟩⟩" for name in ("interval", "table")}
    seen = set()
    for allowance in (*range(modulus - 10, modulus + 35), 2 * padded):
        text, _, diagnostics, failed = compiler.compile(
            core, {"N": [str(2**20)]}, {}, False, False, False,
            budget({"largest_table": padded, "attempt_steps": allowance})
        )
        assert not failed, diagnostics
        frontier = json.loads(text)["frontier"]
        current = {m["realization"] for m in frontier if m["realization"] in offers}
        assert current >= seen, (allowance, seen, current)
        assert all(m["alpha"]["at"] == ["1"] for m in frontier if m["realization"] in offers)
        seen = current
    assert seen == offers


def anchored_source(extent, weight):
    minimum = extent if isinstance(extent, int) else 5
    return f"param n >= {minimum}\nuse pauli(Qubits n)\nsum x : Range {extent}. ({weight}) * gamma0(x)"


@pytest.mark.parametrize("size", (255, 256, 257, 258, 260, 513, 1025))
@pytest.mark.parametrize("fixed", (False, True))
def test_modular_weight_writes_at_the_padded_boundary(size, fixed):
    source = anchored_source(size if fixed else "n", "1 + (x mod 3)")
    targets = {"n": [str(size)]}
    period, rest = divmod(size, 3)
    expected = period * 6 + sum(range(1, rest + 1))
    member, circuit = assert_written_anchor(parametric(source, targets, lower=True))
    assert member["alpha"]["at"] == [str(expected)]
    padded = 1 << (size - 1).bit_length()
    _, enlarged = assert_written_anchor(parametric(source, targets, {"largest_table": padded}, lower=True))
    for field in ("t", "r", "gates", "qubits", "afterPasses", "unitaryT"):
        assert circuit[field] == enlarged[field]


def test_parameterized_weight_preserves_analysis_when_the_circuit_plan_is_too_large():
    source = anchored_source("n", "1 + x")
    targets = {"n": ["256", "257"]}
    limits = {"construction_plan_size": 256}
    expected = [str(n * (n + 1) // 2) for n in (256, 257)]
    analysis = parametric(source, targets, limits)
    assert any(m["realization"].startswith("anchored⟨") and m["alpha"]["at"] == expected for m in analysis["frontier"])
    report = parametric(source, targets, limits, lower=True)
    assert any(m["realization"].startswith("anchored⟨") and m["alpha"]["at"] == expected for m in report["frontier"])
    [first] = [c for c in report["circuits"] if c["target"] == 0]
    [second] = [c for c in report["circuits"] if c["target"] == 1]
    assert first["file"] and not first.get("writtenInstead")
    assert not second["file"] and "--budget construction_plan_size=512" in second["refusal"]


@pytest.mark.parametrize("size, period, shift", ((5, 2, None), (5, 3, 1), (6, 3, 1), (7, 4, 0), (9, 6, 2)))
def test_signed_weight_preparation_matches_its_matrix(size, period, shift):
    weight = "(-1)^x" if shift is None else f"((x + {shift}) mod {period}) - 1"
    source = anchored_source("n", weight)
    coefficients = [(-1)**x if shift is None else (x + shift) % period - 1 for x in range(size)]
    assert_gamma_weighted_matrix(source, coefficients, {"largest_table": 0})


def test_weight_preparation_matches_its_matrix_on_two_axes():
    source = ("param n >= 6\nuse pauli(Qubits n)\nsum x : Range 2. sum y : Range 3. "
              "(-1)^(x + y) * (1 + (y mod 2)) * gamma0(2 * y + x)")
    coefficients = [(-1)**(x + y) * (1 + y % 2) for y in range(3) for x in range(2)]
    assert_gamma_weighted_matrix(source, coefficients, {"largest_table": 0})


def assert_gamma_weighted_matrix(source, coefficients, limits):
    size = len(coefficients)
    params = {"n": [str(size)]}
    member, _ = assert_written_anchor(parametric(source, params, limits, lower=True))
    alpha = sum(map(abs, coefficients))
    assert member["alpha"]["at"] == [str(alpha)]
    core = core_mlir.program(marble.check_source(source))
    columns = [0, 1, (1 << (size - 1)) + 1, (1 << size) - 1]
    text, runs, diagnostics = compiler.simulate_columns(
        core, params, {}, columns, budget=budget(limits),
        frontier=member["realization"]
    )
    assert len(runs) == 1, (text, diagnostics)
    [run] = runs
    assert not run[3], (text, diagnostics)
    for column, entries in zip(columns, run[2], strict=True):
        expected = {column ^ (1 << x): w * (-1) ** ((column % (1 << x)).bit_count())
                    for x, w in enumerate(coefficients) if w}
        actual = {row: amplitude * alpha for row, amplitude in entries}
        for row in actual.keys() | expected.keys():
            assert actual.get(row, 0) == pytest.approx(expected.get(row, 0), abs=1e-8)


@pytest.mark.parametrize("bits", (62, 63, 64, 99))
@pytest.mark.parametrize("offset", (0, -1, 3))
def test_table_free_interval_survives_the_table_code_width(bits, offset):
    modulus = (1 << bits) + offset
    form = "low bits" if offset == 0 else f"mod {modulus}"
    source = projector(modulus)
    if offset == 3:
        source = source.replace("i mod", "(-3 * i + 2) mod")
    report = parametric(source, {"N": [str(2 * modulus)]}, {"largest_table": 0})
    [interval] = [m for m in report["frontier"]
                  if m["realization"] == f"diagonal⟨{form}⟨interval⟩⟩"]
    assert interval["alpha"]["at"] == ["1"]
    assert interval["r"]["at"] == ["0"]
    reason = "largest_table" if (modulus - 1).bit_length() <= 62 else "fixed limit: register width in bits"
    assert any(row["attempt"] == "diagonal table" and row["reason"] == reason
               for row in report["selectionNotFinished"])


@pytest.mark.parametrize("affine", (False, True))
def test_wide_register_interval_circuit_matches_the_residue_projector(affine):
    modulus = (1 << 64) + (3 if affine else 0)
    source = projector(modulus)
    form = "low bits"
    if affine:
        form = f"mod {modulus}"
        source = source.replace("i mod", "(-3 * i + 2) mod")
    size = 2 * modulus
    columns = [0, 1, 2, 3, modulus, modulus + 1, size - 1]
    if affine:
        columns.append(size)
    core = core_mlir.program(marble.check_source(source))
    text, runs, diagnostics = compiler.simulate_columns(
        core, {"N": [str(size)]}, {}, columns, budget=budget({"largest_table": 0}),
        frontier=f"diagonal⟨{form}⟨interval⟩⟩",
    )
    [run] = runs
    assert not run[3], (text, diagnostics)
    for i, entries in zip(columns, run[2], strict=True):
        residue = (-3 * i + 2 if affine else i) % modulus
        if i < size and residue < 3:
            [(row, value)] = entries
            assert row == i and value == pytest.approx(1)
        else:
            assert not entries


@pytest.mark.parametrize("size", (5, 7, 11))
def test_plan_refusal_reports_the_plan_capacity_once(size):
    required = 2 ** (3 * (size - 1).bit_length())
    report = parametric(f"[| 1 + i * j | i, j : Range {size} |]", {}, {"construction_plan_size": 1})
    command = f"--budget construction_plan_size={required}"
    [stop] = [row for row in report["selectionNotFinished"]
              if row["attempt"] == "dense" and row["reason"] == "construction_plan_size"
              and command + "." in row["advice"]]
    advice = stop["advice"]
    assert f"needs {required:,} entries, more than construction_plan_size = 1;" in advice
    assert advice.count(command) == 1


@pytest.mark.parametrize("extent,weight", (
    (257, "1 + (x mod 3)"), (257, "1 + x"), (257, "if x mod 3 == 0 then 1 else 2"),
    ("n", "1 + (x mod 3)"), ("n", "1 + x"),
))
def test_anchored_weight_writes_independently_of_the_table_budget(extent, weight):
    source = anchored_source(extent, weight)
    core = core_mlir.program(marble.check_source(source))
    targets = {"n": ["257"]}
    results = []
    for limit in (0, 256, 512):
        text, files, diagnostics, failed = compiler.compile(
            core, targets, {}, False, False, True, budget({"largest_table": limit})
        )
        assert not failed, diagnostics
        member, circuit = assert_written_anchor(json.loads(text))
        counts = {field: circuit[field] for field in ("t", "r", "gates", "qubits", "afterPasses", "unitaryT")}
        # The exact-angle references in comments depend on the other constructions that were priced.
        instructions = {filename: [line.partition("//")[0].rstrip() for line in payload.splitlines()]
                        for filename, payload in files}
        results.append((member, counts, instructions))
    assert results[0] == results[1] == results[2]
