"""Read both files from generated construction declarations and check their price and matrix."""

import json
import subprocess

import numpy as np
import pytest

import qasm_count
from native_override import TREE
from qasm_sim import Program, block


def expected(case):
    if case["family"] == "rectangle":
        shape = (1, 2) if case["contracting"] else (2, 1)
        return np.ones(shape) / np.sqrt(2)
    if case["family"] == "projection":
        return np.diag([1, 0])
    if case["family"] == "repeat":
        return np.diag([1, (1j) ** case["trips"]])
    if case["family"] == "shifted_inverse":
        return np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    if case["family"] == "phase_seam":
        return np.eye(2) / (np.sqrt(2) if case["trips"] % 2 else 1.0)
    if case["family"] == "shared":
        return np.diag([1, -1])
    enabled = case["depth"] == 0 or case["enabled"]
    return np.diag([1, -1 if enabled else 1])


def written_cases(test, suite="CircuitClassTest"):
    binary = TREE / "compiler" / "unittests" / "marble_compile_tests"
    result = subprocess.run(
        [str(binary), f"--gtest_filter={suite}.{test}"],
        capture_output=True, text=True, check=True,
    )
    return [json.loads(line.split(" ", 1)[1]) for line in result.stdout.splitlines() if line.startswith("qasm-case ")]


def test_generated_declarations_match_both_written_files():
    cases = written_cases("GeneratedPlansWriteBothFiles")
    for case in cases:
        counted, unitary = case["counted"], case["unitary"]
        a, b = Program(counted), Program(unitary)
        measurements = sum(" = measure " in line for line in a.body)
        assert len(a.qubits) == len(b.qubits) == case["qubits"], case
        # One logical uncompute is H, measure, and a conditional CZ and X in the counted file.
        assert len(b.body) == len(a.body) - 5 * measurements == case["gates"], case
        assert qasm_count.count(counted) == (case["t"], case["r"]), case
        assert qasm_count.count(unitary) == (case["t"] + qasm_count.AND_T * measurements, case["r"]), case
        if case["family"] == "shared":
            assert case["t"] == 12
            assert measurements == 2
        reference = expected(case)
        np.testing.assert_allclose(block(unitary), reference, atol=1e-12, err_msg=str(case))
        for outcome in (0, 1, (0, 1)):
            np.testing.assert_allclose(block(counted, outcome), reference, atol=1e-12, err_msg=str(case))
    assert len(cases) == 5 + 4 * 2 + 4 * 2 + 2 + 2 + 2


def check_phase_file(source, angle, copies):
    program = Program(source)
    multiplier = np.exp(1j * angle) ** copies
    np.testing.assert_allclose(block(source), np.diag([1, multiplier, 1, multiplier]), atol=1e-12)
    assert len(program.body) == (copies != 0 and angle != 0)


def test_repeated_real_phases_match_both_written_files():
    angles = {"radians": 1, "irrational": np.pi * np.sqrt(2), "symbolic": 2, "pi_third": np.pi / 3, "whole_turns": 0}
    cases = written_cases("RepeatedPhasePresenceAtTheAdapter")
    assert {(case["angle"], case["copies"]) for case in cases} == {
        (angle, copies) for angle in angles for copies in (0, 1, 2)
    }
    assert len(cases) == len(angles) * 3
    for case in cases:
        for mode in ("counted", "unitary"):
            check_phase_file(case[mode], angles[case["angle"]], case["copies"])
            if case["angle"] == "radians" and case["copies"] == 1:
                # Model the out-of-contract predicate deleting a nonidentity phase.
                missing_phase = "\n".join(line for line in case[mode].splitlines() if "gphase(" not in line)
                with pytest.raises(AssertionError):
                    check_phase_file(missing_phase, angles[case["angle"]], case["copies"])


def test_registered_parity_phase_at_the_file_limit():
    cases = written_cases("RegisteredParityPhaseAtTheFileLimit", "ConstructionAdmissionTest")
    assert sorted(case["extent"] for case in cases) == [2] * 4 + [4] * 4 + [8] * 4
    for case in cases:
        expected = np.diag([(-1) ** (value & 1) for value in range(case["extent"])])
        for mode in ("counted", "unitary"):
            source = case[mode]
            assert len(Program(source).body) == 1
            assert qasm_count.count(source) == (0, 0)
            np.testing.assert_allclose(block(source), expected, atol=1e-12)


def test_registered_entry_with_each_child_has_the_same_block_in_both_files():
    cases = written_cases("EntryPlansRetainBothChildCandidatesInOrder", "ConstructionAdmissionTest")
    assert sorted(case["extent"] for case in cases) == [n for n in range(1, 6) for _ in range(2)]
    for case in cases:
        n = case["extent"]
        width = (n - 1).bit_length()
        want = np.zeros((1 << width, 1 << width))
        want[:n, :n] = 1 / n
        for mode in ("counted", "unitary"):
            np.testing.assert_allclose(block(case[mode]), want, atol=1e-12)
