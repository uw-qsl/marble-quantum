"""Circuit admission uses the gate count of the counted OpenQASM file."""

from pathlib import Path

import numpy as np
import pytest

from qasm_count import layout_counts
from qasm_sim import block
from test_scaled_declarations import compile_at

SOURCE = Path(__file__).resolve().parents[1] / "eval/programs/fem_q4_poisson_periodic_inclusion.mb"
LOCAL = np.array([[4, -1, -1, -2], [-1, 4, -2, -1], [-1, -2, 4, -1], [-2, -1, -1, 4]]) / 6


@pytest.mark.parametrize("inside,outside", [(3, 1), (5, 2), (7, 4)])
def test_controlled_dense_cores_admit_their_reduced_circuit(inside, outside):
    source = SOURCE.read_text().replace("then 3 else 1", f"then {inside} else {outside}")
    width = 2
    size = 2 ** width
    expected = np.zeros((size ** 2, size ** 2))
    for x in range(size):
        for y in range(size):
            indices = [size * ((x + dx) % size) + ((y + dy) % size)
                       for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1))]
            material = inside if x < size // 2 and y < size // 2 else outside
            expected[np.ix_(indices, indices)] += LOCAL * material

    default, _, diagnostics, failed = compile_at(source, width)
    assert not failed, diagnostics
    headline, = (c for c in default["circuits"] if c["headline"] in ("both", "least α"))
    gates = headline["afterPasses"]["gates"]
    reduced, files, diagnostics, failed = compile_at(source, width, circuit_gates=gates)
    assert not failed, diagnostics
    actual, = (c for c in reduced["circuits"] if c["headline"] in ("both", "least α"))
    assert actual["afterPasses"]["gates"] == gates
    assert not actual.get("writtenInstead")
    alpha, = (float(point["alpha"]["decimal"][0]) for point in reduced["frontier"]
              if point["headline"] == actual["headline"])
    for key in ("file", "unitaryFile"):
        np.testing.assert_allclose(alpha * block(files[actual[key]]), expected, atol=1e-8)
    below, files, diagnostics, failed = compile_at(source, width, circuit_gates=gates - 1)
    assert not failed, diagnostics
    for circuit in below["circuits"]:
        if circuit.get("file"):
            assert circuit["afterPasses"]["gates"] < gates
        else:
            assert "circuit_gates" in circuit["refusal"]


@pytest.mark.parametrize("targets", (2, 3, 4))
def test_the_counted_gate_boundary_includes_control_expansion(targets):
    width = targets + 2
    mask = (1 << width) - 4
    source = f"param n >= {width}\n[| [i == (j xor ({mask} * [j mod 4 == 3]))] | i, j : Qubits n |]"

    report, files, diagnostics, failed = compile_at(source, width)
    assert not failed, diagnostics
    [entry] = report["circuits"]
    limit, qubits, depth = layout_counts(files[entry["file"]])
    assert (limit, qubits, depth) == tuple(entry["afterPasses"][field] for field in ("gates", "qubits", "depth"))
    admitted, admitted_files, diagnostics, failed = compile_at(source, width, circuit_gates=limit)
    assert not failed, diagnostics
    assert admitted["circuits"][0]["writtenInstead"] is None and admitted_files == files
    below, below_files, diagnostics, failed = compile_at(source, width, circuit_gates=limit - 1)
    assert not failed, diagnostics
    for circuit in below["circuits"]:
        if circuit["file"]:
            assert layout_counts(below_files[circuit["file"]])[0] < limit
        reasons = [circuit["refusal"]] + [item["reason"] for item in circuit["notWritten"]]
        assert any(reason and "circuit_gates" in reason and f"at least {limit}" in reason for reason in reasons)
