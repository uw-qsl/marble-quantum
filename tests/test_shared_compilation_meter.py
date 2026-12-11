"""Finite work is visible to the compilation alarm."""

import re
import subprocess

import pytest

from native_override import MARBLE_OPT
from test_meter_guard import M, compiled, compiler, core_of
from test_normalize import needs_opt, needs_statistics
import work_measure


def upper_growth(values, sizes):
    # Compare the two halves of the upper part of the ladder. Startup work and small
    # cases do not determine the growth at large sizes.
    lower, middle, upper = values
    assert upper > middle >= lower
    assert (upper - middle) * (sizes[1] - sizes[0]) <= 4 * (middle - lower + 1) * (sizes[2] - sizes[1])


@needs_opt
@needs_statistics
@pytest.mark.parametrize("operation", ["add", "matmul"])
def test_normalization_charges_operand_construction(operation):
    sizes = (1024, 2048, 4096)
    work = []
    matrix = '!marble.matrix<["2^100"], ["2^100"]>'
    for operands in sizes:
        arguments = ", ".join(["%0"] * operands)
        types = ", ".join([matrix] * operands)
        core = f"""marble.program "" {{
  %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : {matrix}
  %1 = marble.{operation} {arguments} : ({types}) -> {matrix}
  marble.return %1 : {matrix}
}}"""
        result = subprocess.run(
            [str(MARBLE_OPT), "--marble-normalize", "--mlir-pass-statistics", "-"],
            input=core, capture_output=True, text=True, check=True, timeout=60,
        )
        match = re.search(r"(\d+)\s+math-steps", result.stderr)
        work.append(int(match[1]) if match else 0)
    upper_growth(work, sizes)


@pytest.mark.parametrize("entry", ["[i == j] * (i + 1)", "[i == (j + 1) mod 2^n]"])
def test_lowering_charges_the_work_of_writing_gates(entry):
    core, parameter = core_of(f"param n >= 1\n[| {entry} | i, j : Qubits n |]")
    sizes = (32, 64, 100)
    work = []
    for size in sizes:
        plain, _, failed = compiled(core, parameter, [size])
        assert not failed
        lowered, files, failed = compiled(core, parameter, [size], lower=True)
        assert files and not failed
        assert lowered["circuits"][0]["gates"] > 0
        work.append(work_measure.work(lowered) - work_measure.work(plain))
    upper_growth(work, sizes)


def test_pricing_targets_share_the_compilation_alarm():
    core, parameter = core_of("param N >= 2\n[| [i == j] * (i + 1) | i, j : Range N |]")
    sizes = [2**width for width in range(10, 101, 3)]
    base = M.Budget(certificate_steps_per_size=0)
    with_room, _, _ = compiled(core, parameter, sizes, base)
    assert all(value.isdigit() for member in with_room["frontier"] for value in member["gates"]["at"])
    single, _, _ = compiled(core, parameter, sizes[:1], base)
    first_allowance = 3 * single["work"]["steps"] // 2
    batch_work = with_room["work"]["steps"]
    assert batch_work > first_allowance
    stage = "during pricing (`diagonal`) at target N ="
    # Earlier selection can spend the remaining steps before reporting any target. Find the first
    # budget in this range that reaches diagonal pricing and still cuts a target's work.
    for allowance in range(first_allowance, batch_work):
        budget = M.Budget(compilation_steps=allowance, certificate_steps_per_size=0)
        try:
            limited, _, _ = compiled(core, parameter, sizes, budget)
        except compiler.CompilerError as error:
            message = str(error)
        else:
            message = "\n".join(warning["message"] for warning in limited["warnings"])
        assert "Raise compilation_steps" in message and "charged steps" in message, message
        if stage in message:
            small, _, _ = compiled(core, parameter, sizes[:1], budget)
            assert small["frontier"] == single["frontier"]
            break
    else:
        pytest.fail(f"no allowance in [{first_allowance}, {batch_work}) stopped {stage}: {message}")


@pytest.mark.parametrize("field,limits", [
    ("pricing_steps_per_size", "compilation_steps"),
    ("reduction_terms", "compilation_steps"),
    ("circuit_steps", "compilation_steps and circuit_gates"),
])
def test_removed_budget_names_the_remaining_limits(field, limits):
    from marble_quantum.cli_compile import _budget
    from marble_quantum.diagnostics import MarbleError

    message = f"Budget {field!r} was removed and its work is now bounded by {limits}."
    assert field not in {name for name, *_ in M.budget_knobs()}
    with pytest.raises(TypeError, match=re.escape(message)):
        M.Budget(**{field: 1})
    with pytest.raises(MarbleError, match=re.escape(message)):
        _budget([f"{field}=1"])
    if MARBLE_OPT is not None:
        result = subprocess.run(
            [str(MARBLE_OPT), "--budget", f"{field}=1", "-"],
            input="", capture_output=True, text=True, timeout=30,
        )
        assert result.returncode != 0 and message in result.stderr, result.stderr


@pytest.mark.parametrize("field", ["compilation_memory", "attempt_memory", "decision_memory"])
def test_a_removed_memory_budget_says_no_memory_limit_changes_a_result(field):
    """No memory budget shapes a result; the memory net ends a compilation with a fault instead. Each
    removed name says so, in Python, the front end's --budget and marble-opt's."""
    from marble_quantum.cli_compile import _budget
    from marble_quantum.diagnostics import MarbleError

    message = (f"Budget {field!r} was removed: no memory limit changes a result, and a compilation that reaches 90% "
               "of the memory the process may use ends with a fault that says so.")
    assert field not in {name for name, *_ in M.budget_knobs()}
    with pytest.raises(TypeError, match=re.escape(message)):
        M.Budget(**{field: 1})
    with pytest.raises(MarbleError, match=re.escape(message)):
        _budget([f"{field}=1"])
    if MARBLE_OPT is not None:
        result = subprocess.run([str(MARBLE_OPT), "--budget", f"{field}=1", "-"], input="", capture_output=True,
                                text=True, timeout=30)
        assert result.returncode != 0 and message in result.stderr, result.stderr


@needs_opt
def test_opt_alarm_names_the_budget_flag():
    core, _ = core_of("param n >= 1\n[| [i == j] | i, j : Qubits n |]")
    result = subprocess.run(
        [str(MARBLE_OPT), "--budget", "compilation_steps=0", "--marble-normalize", "-"],
        input=core, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode != 0
    assert "Use --budget compilation_steps=" in result.stderr, result.stderr
