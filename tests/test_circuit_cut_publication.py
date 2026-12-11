"""A circuit and its counts survive a cut in the written-angle error bounds."""
from decimal import Decimal

import pytest

from test_meter_guard import M, compiled, compiler, core_of


def at_shared_work(core, param, steps):
    try:
        return compiled(core, param, [4], M.Budget(compilation_steps=steps), lower=True)
    except compiler.CompilerError as error:
        assert "compilation_steps" in str(error), error
        return None, [], False


def first_write(core, param, upper, expected_files):
    cannot_write, can_write = 0, upper
    assert not at_shared_work(core, param, cannot_write)[1]
    assert at_shared_work(core, param, can_write)[1] == expected_files
    while can_write - cannot_write > 1:
        middle = (cannot_write + can_write) // 2
        if at_shared_work(core, param, middle)[1]:
            can_write = middle
        else:
            cannot_write = middle
    return cannot_write, can_write


@pytest.mark.parametrize("entry", ["[i != j] / (i-j)", "(i+1)/(i+2)*[i==j]", "(2 + (i+j)^2)/(3+i+j)"])
def test_post_write_angle_error_cut_keeps_the_completed_file(entry):
    core, param = core_of(f"param N\n[| {entry} | i,j : Range N |]")
    reference, expected_files, failed = compiled(core, param, [4], lower=True)
    assert expected_files and not failed
    assert all(Decimal(reference["circuits"][0]["normalizedError"][part]) > 0 for part in ("printed", "doubles"))

    cannot_write, can_write = first_write(core, param, reference["work"]["steps"], expected_files)
    refused, files, _ = at_shared_work(core, param, cannot_write)
    assert not files
    assert refused and "Raise compilation_steps" in refused["circuits"][0]["refusal"]
    report, files, failed = at_shared_work(core, param, can_write)
    assert files == expected_files and not failed
    assert all(report["circuits"][0][field] == reference["circuits"][0][field]
               for field in ("t", "r", "qubits", "gates"))
    assert "unknown" in report["circuits"][0]["normalizedError"].values()
    angle_warnings = [warning["message"] for warning in report["warnings"] if "Angle error bounds" in warning["message"]]
    assert angle_warnings
    for warning in angle_warnings:
        assert "Raise compilation_steps" in warning
        assert ("during pricing (`" in warning or "during bounding the written circuit angles (`" in warning), warning


def at_steps(core, param, sizes, steps):
    try:
        return compiled(core, param, sizes, M.Budget(compilation_steps=steps), lower=True)
    except compiler.CompilerError as error:
        assert "compilation_steps" in str(error), error
        return None, [], False


@pytest.mark.parametrize("sizes", [[4, 5], [5, 4]])
def test_every_target_writes_before_optional_angle_bounds(sizes):
    """At the least work budget that writes every target's circuit (found by bisection up to what the compile spends
    without a budget), each circuit is the reference's, and the angle error bounds, which come after every write, are
    the work that budget cuts."""
    core, param = core_of("param N\n[| (i+1)/(i+2)*[i==j] | i,j : Range N |]")
    reference, expected, failed = compiled(core, param, sizes, lower=True)
    assert expected and all(expected) and not failed
    for circuit in reference["circuits"]:
        assert Decimal(circuit["normalizedError"]["printed"]) > 0
    cannot, can = 0, reference["work"]["steps"]
    assert not at_steps(core, param, sizes, cannot)[1]
    assert at_steps(core, param, sizes, can)[1] == expected
    while can - cannot > 1:
        middle = (cannot + can) // 2
        if at_steps(core, param, sizes, middle)[1] == expected:
            can = middle
        else:
            cannot = middle
    report, files, failed = at_steps(core, param, sizes, can)
    assert not failed
    assert files == expected
    assert [c["gates"] for c in report["circuits"]] == [c["gates"] for c in reference["circuits"]]
    assert any("unknown" in c["normalizedError"].values() for c in report["circuits"])


@pytest.mark.catches("layout-extent-after-cut")
def test_writing_reuses_preflight_angles():
    core, param = core_of("param N\n[| (i+1)/(i+2)*[i==j] | i,j : Range N |]")
    reference, expected, failed = compiled(core, param, [4], lower=True)
    assert expected and all(expected) and not failed
    _, can_write = first_write(core, param, reference["work"]["steps"], expected)
    for extra in (0, 1, 13):
        report, files, failed = at_shared_work(core, param, can_write + extra)
        assert not failed
        assert files == expected
        assert [c["afterPasses"] for c in report["circuits"]] == [c["afterPasses"] for c in reference["circuits"]]
