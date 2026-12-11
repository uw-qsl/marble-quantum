"""Fixed tables use the work meter for selection, including inside a small register."""
import json

import pytest

from selection_coverage import budget, compiled, compiler, core_mlir, marble
from growth_targets import LINEAR_ORDER, order
from work_measure import work


def diagonal(size):
    return f"[| [i == j] * (i + 1) | i, j : Range {size} |]"


def table_alpha(report):
    return [member["alpha"]["at"][0] for member in report["frontier"]
            if member["realization"] == "diagonal⟨table⟩"]


@pytest.mark.parametrize("size", (255, 256, 511, 512, 1024, 2048, 4096))
def test_fixed_diagonal_table_has_the_exact_norm(size):
    assert table_alpha(compiled(diagonal(size), {"largest_table": max(256, 2 ** (size - 1).bit_length())})) == [str(size)]


def test_diagonal_table_work_grows_with_the_transform():
    ladder = []
    for width in range(7, 13):
        size = 2**width
        report = compiled(diagonal(size), {"largest_table": size})
        assert table_alpha(report) == [str(size)]
        ladder.append((size * width, work(report)))
    assert order(ladder) <= LINEAR_ORDER, ladder


@pytest.mark.parametrize("size", (257, 512, 513, 1024, 1025, 2048, 4096))
def test_raising_the_table_limit_admits_the_exact_diagonal(size):
    codes = 2 ** (size - 1).bit_length()
    report = compiled(diagonal(size))
    assert not table_alpha(report)
    assert_table_cut(report, "diagonal table", codes)
    assert table_alpha(compiled(diagonal(size), {"largest_table": codes})) == [str(size)]


def assert_table_cut(report, attempt, codes, limit=256):
    [cut] = [stop for stop in report["selectionNotFinished"]
             if (stop["attempt"], stop["reason"]) == (attempt, "largest_table")]
    assert cut["advice"] == (f"The {attempt} needs {codes:,} values, more than largest_table = {limit:,}; "
                             f"raise it with --budget largest_table={codes}.")


def mixed_bits(value, bits):
    # On every two-bit block both this linear map and its sum with the identity are invertible.
    mixed = 0
    for shift in range(0, bits, 2):
        first, second = (value >> shift) & 1, (value >> (shift + 1)) & 1
        mixed |= second << shift | (first ^ second) << (shift + 1)
    return mixed


def repeated_values(width):
    groups = 2 ** (width - 2)
    size = groups * 4
    values = [0] * size
    for group in range(groups):
        left = 2 * group
        right = 2 * (groups + mixed_bits(group, width - 2))
        value = group + 1 if group < groups - 1 else size
        values[left] = values[left + 1] = values[right] = values[right + 1] = value
    return values


def literal_diagonal(values):
    size = len(values)
    return (f"table v : Range {size} -> Value = ({','.join(map(str, values))})\n"
            f"[| [i == j] * v[i] | i, j : Range {size} |]")


def test_distinct_walsh_shapes_share_zero_frequencies():
    ladder = []
    for width in range(8, 17, 2):
        size = 2**width
        report = compiled(literal_diagonal(repeated_values(width)), {"largest_table": size})
        assert table_alpha(report) == [str(size)]
        [table] = [member for member in report["frontier"] if member["realization"] == "diagonal⟨table⟩"]
        # Adjacent inputs agree, so every odd frequency has no rotation.
        assert int(table["r"]["at"][0]) <= size // 2
        ladder.append((size * width, work(report)))
    assert order(ladder) <= LINEAR_ORDER, ladder


@pytest.mark.parametrize("width", (8, 10))
def test_an_exception_to_the_shared_zeros_keeps_its_walsh_terms(width):
    values = repeated_values(width)
    size = len(values)
    values[-1] = -size
    columns = [0, 1, size // 2 - 1, size // 2, size - 2, size - 1]
    core = core_mlir.program(marble.check_source(literal_diagonal(values)))
    text, runs, diagnostics = compiler.simulate_columns(
        core, {}, {}, columns, frontier="diagonal⟨table⟩", budget=budget({"largest_table": size})
    )
    report = json.loads(text)
    [table] = [point for point in report["frontier"] if point["realization"] == "diagonal⟨table⟩"]
    assert table["alpha"]["at"] == [str(size)]
    assert int(table["r"]["at"][0]) > size // 2
    assert runs, diagnostics
    for run in runs:
        assert not run[3], (text, diagnostics)
        for column, entries in zip(columns, run[2], strict=True):
            assert all(row == column for row, _ in entries)
            assert sum(amplitude for _, amplitude in entries) * size == pytest.approx(values[column], abs=1e-8)


def parametric(source, targets, limits=None, *, lower=False):
    core = core_mlir.program(marble.check_source(source))
    text, _, diagnostics, failed = compiler.compile(core, targets, {}, False, False, lower, budget(limits or {}))
    assert not failed, diagnostics
    return json.loads(text)


@pytest.mark.parametrize("modulus", (511, 512, 521, 1024))
def test_small_register_loads_wide_residues(modulus):
    source = f"param N >= {modulus}\n[| [i == j] * (1 + (i mod {modulus})) | i, j : Range N |]"
    sizes = [str(modulus), str(modulus + 1), str(2**100)]
    report = parametric(source, {"N": sizes}, {"largest_table": 2 ** (modulus - 1).bit_length()})
    registers = [member for member in report["frontier"] if member["realization"].startswith(("diagonal⟨mod ", "diagonal⟨low bits"))]
    assert registers, [member["realization"] for member in report["frontier"]]
    assert any(member["alpha"]["at"] == [str(modulus)] * len(sizes) for member in registers)
    assert any(member["efficient"] for member in registers)


@pytest.mark.parametrize("size", (255, 256, 257, 512, 1024))
def test_fixed_rank_one_table_is_built(size):
    source = f"[| 1 + i | i : Range {size}, j : Range 2 |]"
    report = compiled(source, {"largest_table": 2 ** (size - 1).bit_length()})
    expected = (size * (size + 1) * (2 * size + 1) / 3) ** .5
    ranks = [member for member in report["frontier"] if member["realization"].startswith("rank one")]
    assert ranks, [member["realization"] for member in report["frontier"]]
    assert float(ranks[0]["alpha"]["decimal"][0]) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("modulus", (257, 511, 512, 521, 1024))
def test_small_register_reports_its_padded_size(modulus):
    source = f"param N >= {modulus}\n[| [i == j] * (1 + (i mod {modulus})) | i, j : Range N |]"
    report = parametric(source, {"N": [str(modulus + 1)]})
    assert_table_cut(report, "diagonal table", 2 ** (modulus - 1).bit_length())


@pytest.mark.parametrize("size", (257, 512, 1024))
def test_rank_one_reports_its_padded_size(size):
    assert_table_cut(compiled(f"[| 1 + i | i : Range {size}, j : Range 2 |]"),
                     "rank-one table", 2 ** (size - 1).bit_length())


@pytest.mark.parametrize("shape", ((17,), (3, 5), (5, 9)))
def test_fixed_anchored_weight_checks_the_padded_plan_before_pricing(shape):
    if len(shape) == 1:
        size, = shape
        source = f"param n >= {size}\nuse pauli(Qubits n)\nsum x : Range {size}. (1 + x) * gamma0(x)\n"
        alpha = size * (size + 1) // 2
        codes = 2 ** (size - 1).bit_length()
    else:
        rows, cols = shape
        size = rows * cols
        source = (f"param n >= {size}\nuse pauli(Qubits n)\n"
                  f"sum x : Range {rows}. sum y : Range {cols}. (1 + x + y) * Z({rows} * y + x)\n")
        alpha = size * (rows + cols) // 2
        codes = 2 ** ((rows - 1).bit_length() + (cols - 1).bit_length())
    args = source, {"n": [str(size)]}
    limited = parametric(*args, {"construction_plan_size": codes - 1})
    assert not any(m["realization"].startswith("anchored⟨") for m in limited["frontier"])
    admitted = parametric(*args, {"construction_plan_size": codes, "largest_table": 0}, lower=True)
    assert_anchored_alpha(admitted, [alpha])
    assert_written_anchor(admitted)


@pytest.mark.parametrize("modulus", (511, 521, 1023, 1025, 2053, 4093))
def test_residue_pricing_counts_the_adders_at_each_requested_width(modulus):
    source = f"param N >= {modulus}\n[| [i == j] * (1 + (i mod {modulus})) | i, j : Range N |]"
    targets = {"N": [str(modulus + 1)]}
    limits = {"largest_table": 2 ** (modulus - 1).bit_length()}
    priced = parametric(source, targets, limits)["frontier"]
    report = parametric(source, targets, limits, lower=True)
    [headline] = [member for member in report["frontier"] if member.get("headline") in ("both", "least α·(T + R)")]
    assert headline["realization"].startswith(f"diagonal⟨mod {modulus}")
    [circuit] = [row for row in report["circuits"] if row["headline"] == headline["headline"]]
    assert not circuit.get("refusal"), circuit
    price, = (member for member in priced if member["realization"] == headline["realization"])
    assert price["countsAre"] == ["exact"]
    assert headline["countsAre"] == ["written"]
    for field in ("t", "r", "gates", "qubits"):
        assert price[field]["at"] == [str(circuit[field])]
        assert headline[field]["at"] == [str(circuit["afterPasses"][field])]


@pytest.mark.parametrize("size", (7, 9, 13, 17))
def test_fixed_weight_uses_the_same_plan_for_pricing_and_lowering(size):
    source = f"param n >= {size}\nuse pauli(Qubits n)\nsum x : Range {size}. (1 + x) * gamma0(x)\n"
    report = parametric(source, {"n": [str(size)]}, {"construction_plan_size": 1 << (size - 1).bit_length()}, lower=True)
    assert_anchored_alpha(report, [size * (size + 1) // 2])
    assert_written_anchor(report)


def assert_anchored_alpha(report, expected):
    assert any([float(value) for value in member["alpha"]["decimal"]] == expected
               for member in report["frontier"] if member["realization"].startswith("anchored⟨")), report["frontier"]


def assert_written_anchor(report):
    [circuit] = report["circuits"]
    assert circuit.get("file") and not circuit.get("refusal") and not circuit.get("writtenInstead"), circuit
    [member] = [m for m in report["frontier"]
                if m.get("headline") == circuit["headline"] and m["realization"].startswith("anchored⟨")]
    return member, circuit


@pytest.mark.parametrize("size", (7, 9, 13))
def test_parameterized_weight_lowering_uses_metered_table_work(size):
    source = "param n >= 5\nuse pauli(Qubits n)\nsum x : Range n. (1 + (x mod 3)) * gamma0(x)\n"
    report = parametric(source, {"n": [str(size)]}, {"construction_plan_size": 1 << (size - 1).bit_length()}, lower=True)
    assert_anchored_alpha(report, [sum(1 + i % 3 for i in range(size))])
    assert_written_anchor(report)


@pytest.mark.parametrize("size", (9, 17, 33))
def test_signed_weight_lowering_reports_a_compilation_meter_cut(size):
    source = ("param n >= 5\nuse pauli(Qubits n)\n"
              "sum x : Range n. ((x mod 3) - 1) * gamma0(x)")
    args = source, {"n": [str(size)]}
    analyzed = parametric(*args)
    complete = parametric(*args, lower=True)
    member, _ = assert_written_anchor(complete)
    cap = (analyzed["work"]["steps"] + complete["work"]["steps"]) // 2
    limited = parametric(*args, {"compilation_steps": cap}, lower=True)
    [cut] = limited["circuits"]
    assert not cut["file"] and f"(`anchored`) at target n = {size}" in cut["refusal"]
    assert cut["refusal"].count("--budget compilation_steps=") == 1
    assert member["alpha"]["at"] == [str(sum(abs(x % 3 - 1) for x in range(size)))]
    assert any(row["realization"] == member["realization"] for row in limited["frontier"])


@pytest.mark.parametrize("extent", (3, 5, 9))
def test_table_counts_padding_on_each_axis_even_when_the_weight_ignores_it(extent):
    source = (f"[| [i == j] * (1 + ((i.1 * i.1 + 2) mod 7)) "
              f"| i, j : Range 17 * Range {extent} |]")
    slots = 1 << (extent - 1).bit_length()
    codes = 32 * slots
    limit = min(256, codes - 1)
    assert_table_cut(compiled(source, {"largest_table": limit}), "diagonal table", codes, limit)
    core = core_mlir.program(marble.check_source(source))
    columns = [2 * slots, 2 * slots + extent - 1, 2 * slots + extent, 17 * slots]
    text, runs, diagnostics = compiler.simulate_columns(
        core, {}, {}, columns, frontier="diagonal⟨table⟩", budget=budget({"largest_table": codes})
    )
    assert table_alpha(json.loads(text)) == ["7"]
    assert runs, diagnostics
    for run in runs:
        assert not run[3], (text, diagnostics)
        for column, entries, value in zip(columns, run[2], [7, 7, 0, 0], strict=True):
            assert all(row == column for row, _ in entries)
            assert sum(amplitude for _, amplitude in entries) * 7 == pytest.approx(value, abs=1e-8)


def test_rank_one_table_work_tracks_the_batched_transforms():
    ladder = []
    for width in range(5, 11):
        size = 2**width
        report = compiled(f"[| 1 + i | i : Range {size}, j : Range 2 |]", {"largest_table": size})
        assert any(member["realization"].startswith("rank one") for member in report["frontier"])
        # There is one Walsh transform per tree level, of size 1, 2, 4, and so on.
        ladder.append((size * width, work(report)))
    assert order(ladder) <= LINEAR_ORDER, ladder


def test_modular_register_pricing_is_polylogarithmic_in_the_row_extent():
    modulus = 521
    source = f"param N >= {modulus}\n[| [i == j] * (1 + (i mod {modulus})) | i, j : Range N |]"
    ladder = []
    for width in (10, 20, 40, 60, 80, 100):
        report = parametric(source, {"N": [str(2**width)]}, {"largest_table": 1024})
        assert any(member["realization"].startswith(f"diagonal⟨mod {modulus}") and member["efficient"]
                   for member in report["frontier"])
        ladder.append((width, work(report)))
    assert order(ladder) <= LINEAR_ORDER, ladder


@pytest.mark.parametrize("width", range(8, 25))
def test_fixed_diagonal_table_cut_keeps_the_efficient_fallback(width):
    size = 2**width
    attempt_steps = 256
    # Range analysis prices the fallback while the fixed table's mandatory point work
    # is checked against its own allowance before any entries are evaluated.
    # Rule out dense allocation independently so the total work measures the table and its fallback.
    limits = {"attempt_steps": attempt_steps, "construction_plan_size": 1}
    fallback = compiled(diagonal(size), dict(limits, largest_table=0))
    report = compiled(diagonal(size), dict(limits, largest_table=size))
    assert any(member["efficient"] and member["alpha"]["at"] == [str(size)]
               for member in report["frontier"])
    assert any(stop["attempt"] == "diagonal" and stop["reason"] == "attempt_steps"
               for stop in report["selectionNotFinished"])
    assert report["work"]["steps"] < 2 * fallback["work"]["steps"]


def test_rank_one_table_cut_keeps_the_required_loader():
    size = 2**20
    source = f"[| 1 + i * j | i, j : Range {size} |]"
    default = compiled(source)
    assert_table_cut(default, "rank-one table", size)
    report = compiled(source, {"largest_table": size, "attempt_steps": size})
    for result in (default, report):
        assert any("per-value loader" in member["realization"] for member in result["frontier"])
    assert any(stop["attempt"] == "rank one" and stop["reason"] == "attempt_steps"
               for stop in report["selectionNotFinished"])
    assert report["work"]["steps"] < 2 * default["work"]["steps"]
