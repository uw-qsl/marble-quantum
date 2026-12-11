"""The circuits and exact counts produced by the registered construction headers."""

import copy
import json

import numpy as np
import pytest

import native_override  # noqa: F401
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir
from qasm_count import count as qasm_count, layout_counts
from qasm_sim import block


def compile_grid(source, points, lower=True):
    program = core_mlir.program(marble.check_source(source))
    raw, files, diagnostics, failed = compiler.compile(program, {"n": list(map(str, points))}, {},
                                                       False, False, lower)
    assert not failed, diagnostics
    return json.loads(raw), dict(files)


def identity_counts(*extents):
    """The former identity count, with one size comparator per padded component."""
    width = sum((extent - 1).bit_length() for extent in extents)
    gates = ands = flags = peak = 0
    for extent in extents:
        ones = extent.bit_count()
        if ones == 1:
            continue
        flags += 1
        zeros = (extent & -extent).bit_length() - 1
        compared = (extent - 1).bit_length() - zeros
        local_ands = compared - 1
        ands += local_ands
        peak = max(peak, local_ands)
        gates += 2 * local_ands + 2 * (compared - ones) + 1
    return {"gates": gates, "t": 4 * ands, "r": 0, "qubits": width + flags + peak}


def circuit_producer(report, circuit):
    instead = circuit.get("writtenInstead")
    if instead:
        members = [p for p in report["frontier"] if p["realization"] == instead["realization"]]
    else:
        members = [p for p in report["frontier"] if p["headline"] == circuit["headline"]]
    assert len(members) == 1, circuit
    member, = members
    if instead:
        assert instead["alpha"] == member["alpha"]["decimal"][circuit["target"]], circuit
    return member


def check_grid(source, name, points, count, matrix, alpha):
    priced, _ = compile_grid(source, points, lower=False)
    report, files = compile_grid(source, points)
    for position, n in enumerate(points):
        circuit, = (c for c in report["circuits"] if c["target"] == position)
        member = circuit_producer(report, circuit)
        assert member["realization"].endswith(name)
        price, = (p for p in priced["frontier"] if p["realization"] == member["realization"])
        assert price["countsAre"][position] == "exact"
        expected = count(n)
        measured = files[circuit["file"]]
        t, r = qasm_count(measured)
        gates, qubits, depth = layout_counts(measured)
        written = {"gates": gates, "t": t, "r": r, "qubits": qubits}
        assert circuit["afterPasses"]["depth"] == depth
        assert member["countsAre"][position] == ("written" if written != expected else "exact")
        for field, value in expected.items():
            assert int(price[field]["at"][position]) == circuit[field] == value, (n, field)
            assert int(member[field]["at"][position]) == circuit["afterPasses"][field] == written[field], (n, field)
        unitary_gates, unitary_qubits, _ = layout_counts(files[circuit["unitaryFile"]])
        assert (unitary_gates, unitary_qubits) == (expected["gates"], expected["qubits"])
        actual_alpha = float(member["alpha"]["decimal"][position])
        assert actual_alpha == pytest.approx(alpha(n), abs=1e-8)
        if matrix is not None:
            for key in ("file", "unitaryFile"):
                np.testing.assert_allclose(actual_alpha * block(files[circuit[key]]), matrix(n), atol=1e-8)


@pytest.mark.parametrize("shape,extent", [("Range n", lambda n: (n,)),
                                           ("Range n * Range 3", lambda n: (n, 3))])
@pytest.mark.parametrize("coefficient,value", [
    ("1", 1), ("4/3", 4 / 3), ("-3/2", -3 / 2),
    ("phase(1, 3)", complex(-0.5, 3 ** 0.5 / 2)), ("1 + phase(1, 4)", 1 + 1j),
])
def test_identity_construction_is_derived_and_encodes_padding(shape, extent, coefficient, value):
    source = f"param n >= 2\n[| ({coefficient}) * [i == j] | i, j : {shape} |]\n"

    def expected(n):
        sizes = extent(n)
        widths = [(size - 1).bit_length() for size in sizes]
        valid = [i for i in range(2 ** sum(widths))
                 if all((i >> sum(widths[k + 1:])) % (2 ** width) < sizes[k]
                        for k, width in enumerate(widths))]
        out = np.zeros((2 ** sum(widths),) * 2, dtype=complex)
        out[valid, valid] = value
        return out

    def counts(n):
        result = identity_counts(*extent(n))
        result["gates"] += int(value != abs(value))
        return result

    check_grid(source, "diagonal⟨identity⟩", (2, 3, 4, 5, 6, 7, 8, 9), counts, expected, lambda n: abs(value))


@pytest.mark.parametrize("entry", ["(-1)^parity(i & j)", "phase(parity(j & i), 2)", "phase(parity(j & i)/2, 1)"])
def test_walsh_construction_is_derived_and_encodes_its_matrix(entry):
    source = f"param n >= 1\n[| {entry} | i, j : Qubits n |]\n"

    def expected(n):
        return np.array([[(-1) ** (i & j).bit_count() for j in range(2 ** n)] for i in range(2 ** n)])

    check_grid(source, "Walsh–Hadamard⟨H⟩", (1, 2, 3, 4, 6, 8),
               lambda n: {"gates": n, "t": 0, "r": 0, "qubits": n}, expected, lambda n: np.sqrt(2 ** n))


@pytest.mark.parametrize("exponent", ["parity(i & j)", "parity(j & i)", "-parity(i & j)", "2 + parity(j & i)"])
@pytest.mark.parametrize("modulus", [2, -2])
def test_walsh_phase_reads_the_exponent_modulo_two(exponent, modulus):
    source = f"param n\n[| phase({exponent}, {modulus}) | i, j : Qubits n |]"
    points = (0, 1, 2, 3, 5)

    def expected(n):
        return np.array([[(-1) ** (i & j).bit_count() for j in range(2 ** n)] for i in range(2 ** n)])

    check_grid(source, "Walsh–Hadamard⟨H⟩", points,
               lambda n: {"gates": n, "t": 0, "r": 0, "qubits": n}, expected, lambda n: np.sqrt(2 ** n))


@pytest.mark.parametrize("defect", ["producer", "producer_alpha", "unitary", "measured", "written_count"])
def test_grid_detects_a_wrong_circuit_or_count(monkeypatch, defect):
    source = "param n >= 1\n[| (-1)^parity(i & j) | i, j : Qubits n |]"
    name = "Walsh–Hadamard⟨H⟩"
    report, files = compile_grid(source, (1,))
    circuit, = report["circuits"]
    if defect == "producer":
        alternative = copy.deepcopy(next(point for point in report["frontier"] if name in point["realization"]))
        alternative["realization"] = "a different single-H implementation"
        report["frontier"].append(alternative)
        circuit["writtenInstead"] = {"realization": alternative["realization"], "alpha": "1.414213562"}
    elif defect == "producer_alpha":
        member = next(point for point in report["frontier"] if name in point["realization"])
        circuit["writtenInstead"] = {"realization": member["realization"], "alpha": "100.000000000"}
    elif defect == "written_count":
        circuit["afterPasses"]["gates"] = 0
    else:
        path = circuit["unitaryFile" if defect == "unitary" else "file"]
        assert "h data[0];" in files[path]
        files[path] = files[path].replace("h data[0];", "")

    priced, _ = compile_grid(source, (1,), lower=False)
    monkeypatch.setitem(globals(), "compile_grid",
                        lambda _source, _points, lower=True: (report, files) if lower else (priced, {}))
    with pytest.raises(AssertionError):
        check_grid(source, name, (1,), lambda n: {"gates": n, "t": 0, "r": 0, "qubits": n},
                   lambda _: np.array([[1, 1], [1, -1]]), lambda _: np.sqrt(2))


@pytest.mark.parametrize("modulus", [4, -4])
def test_noncongruent_walsh_exponents_do_not_admit_walsh(modulus):
    source = f"param n >= 1\n[| phase(parity(i & j), {modulus}) | i, j : Qubits n |]"
    report, files = compile_grid(source, (1, 2))
    for circuit in report["circuits"]:
        producer = circuit_producer(report, circuit)
        position = circuit["target"]
        alpha = float(producer["alpha"]["decimal"][position])
        width = position + 1
        expected = np.array([[(1j if modulus > 0 else -1j) ** ((i & j).bit_count() % 2)
                              for j in range(2 ** width)] for i in range(2 ** width)])
        assert "Walsh–Hadamard⟨H⟩" not in producer["realization"]
        for key in ("file", "unitaryFile"):
            np.testing.assert_allclose(alpha * block(files[circuit[key]]), expected, atol=1e-8)
