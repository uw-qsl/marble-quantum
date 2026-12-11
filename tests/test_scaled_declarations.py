"""Scalar extraction and tight pricing budgets for declared circuits."""
import functools
import itertools
import json

import numpy as np
import pytest

import growth_targets
import native_override  # noqa: F401
import marble_quantum as marble
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir
from qasm_sim import block
from test_construction_declarations import circuit_producer


@pytest.mark.parametrize("coefficient,value", [
    ("-1", -1),
    ("(1 + 2*phase(1,4))", 1 + 2j),
    ("(1 - 2*phase(1,4))", 1 - 2j),
    ("(3/2)", 1.5),
])
@pytest.mark.parametrize("family", ["identity", "walsh"])
def test_recovered_scalar_is_explicit_and_preserves_denotation(coefficient, value, family):
    if family == "identity":
        shape, entry, name = "Range n * Range 3", "[i == j]", "diagonal⟨identity⟩"
    else:
        shape, entry, name = "Qubits n", "phase(parity(j & i)/2, 1)", "Walsh–Hadamard⟨H⟩"
    source = f"param n >= 2\n[| {coefficient} * {entry} | i,j : {shape} |]\n"
    program = core_mlir.program(marble.check_source(source))
    raw, files, diagnostics, failed = compiler.compile(program, {"n": ["2", "3"]}, {}, False, False, True)
    assert not failed, diagnostics
    report = json.loads(raw)
    files = dict(files)
    for position, n in enumerate((2, 3)):
        selected, = [c for c in report["circuits"] if c["target"] == position]
        assert selected.get("refusal") is None
        if family == "identity":
            width = (n - 1).bit_length()
            valid = [4 * i + j for i in range(n) for j in range(3)]
            expected = np.zeros((4 << width, 4 << width), complex)
            expected[valid, valid] = value
            alpha = abs(value)
        else:
            expected = value * np.array([[(-1) ** ((i & j).bit_count()) for j in range(2 ** n)]
                                         for i in range(2 ** n)])
            alpha = abs(value) * np.sqrt(2 ** n)

        chosen = circuit_producer(report, selected)
        assert chosen["realization"].endswith(" · " + name)
        actual_alpha = float(chosen["alpha"]["decimal"][position])
        assert actual_alpha == pytest.approx(alpha)
        for key in ("file", "unitaryFile"):
            np.testing.assert_allclose(actual_alpha * block(files[selected[key]]), expected, atol=1e-8)


def compile_at(source, n, **limits):
    program = core_mlir.program(marble.check_source(source))
    raw, files, diagnostics, failed = compiler.compile(
        program, {"n": [str(n)]}, {}, False, False, True,
        budget=math.Budget(**limits) if limits else None)
    return json.loads(raw), dict(files), diagnostics, failed


# The steps of work a unit scalar may add to the least budget of the Walsh matrix at n = 3: one factor read, one scale
# over the body's class and one global phase. Stated as the requirement: budgets pinned at 99 for the circuit and 106
# for α stood 14 and 16 steps over the unscaled program's own least budgets. Since the declaration matcher charges its
# reads, the scalar adds 16 (728 more operations, under one step, are the matcher's reads of the scalar's factor and of
# the scaled class beside the body's). Since the bit product is a header (its circuit read to price it), it decomposes
# the scaled entry too: its selection takes 20 steps on the scaled entry against 10 on the body, so the scalar adds 22.
# What a compilation keeps is charged on top of its work (a word at the price of building it): the memo entries and
# terms of the scalar's factor and of the scaled class add 8, and the realization of the scale over the body's class,
# kept by its class's frontier and the root's with its values and its places in their indexes, adds 16 (the body keeps
# its circuit and α from 124 steps, the scaled entry from 169, in words stated for each kind kept): 46. The fault it guards: a scalar that has the body
# priced again. The body's own selection takes 63 steps (its refusals move from selection to the end between 60 and
# 123), so a second pricing of it passes 46.
WALSH_SCALAR_STEPS = 46
# What the ladder below allows beside what a scalar adds to the identity of the same shape and size, which already
# holds the scale's realization kept: the scale over the body's own class, its factor read again with the body's
# terms. 22 is what the Walsh body needs at every size (13 to 16 of the unit, rational and irrational scalars; the band
# under sqrt(2) 22).
SCALAR_STEPS = 22
WALSH_QUBITS = 3


def finished(report):
    """Whether the compile did all of its own work: no selection attempt cut, exploration finished."""
    return not report.get("selectionNotFinished") and not report.get("explorationNotFinished")


def walsh_member(entry, scalar, steps):
    """`entry`, which writes `scalar` · the Walsh matrix, at n = 3 under `steps` steps of work (None: no budget): the
    frontier member that wrote its circuit, the circuit checked against the matrix; None where the budget refused
    the compile, left the size without a circuit or cut any of the compile's own work (`finished`)."""
    source = f"param n\n[| {entry} | i, j : Qubits n |]\n"
    try:
        report, files, diagnostics, failed = compile_at(
            source, WALSH_QUBITS, **({} if steps is None else {"compilation_steps": steps}))
    except compiler.CompilerError:
        return None
    assert not failed, diagnostics
    circuit, = report["circuits"]
    if circuit["refusal"] is not None or not finished(report):
        return None
    n = 2 ** WALSH_QUBITS
    expected = np.array([[scalar / abs(scalar) * (-1) ** ((i & j).bit_count()) / np.sqrt(n)
                          for j in range(n)] for i in range(n)])
    # one H a qubit, and the scalar's global phase
    assert circuit["gates"] == circuit["afterPasses"]["gates"] == WALSH_QUBITS + (scalar != 1)
    for key in ("file", "unitaryFile"):
        np.testing.assert_allclose(block(files[circuit[key]]), expected, atol=1e-12)
    selected = circuit_producer(report, circuit)
    assert selected["realization"].endswith("Walsh–Hadamard⟨H⟩")
    assert int(selected["gates"]["at"][0]) == circuit["gates"]
    alpha = selected["alpha"]["decimal"][0]
    if alpha != "unknown":
        assert float(alpha) == pytest.approx(abs(scalar) * np.sqrt(n))
    return selected


@pytest.mark.parametrize("entry", ["im * (-1)^parity(i & j)", "(-1)^parity(j & i) * im"])
@pytest.mark.parametrize("keeps", ["circuit", "alpha"])
def test_scaled_walsh_keeps_circuit_and_alpha_under_the_base_work_budget(entry, keeps):
    """The unit scalar costs the Walsh matrix no more than a scalar's own steps: under the least budget at which the
    unscaled program keeps its circuit (its circuit and α) with all of its own work done, found here, plus those
    steps, the scaled program keeps its own, its work done too. A budget that cuts one of the program's own selection
    candidates can still leave its lowering room in what remains of its last step: the unscaled program can keep its
    circuit at a budget that cuts its product over bits, though its circuit is written after that candidate's work.
    Measured from such a budget, the scaled program would be charged for the candidate the body was spared."""
    def kept(program, scalar, steps):
        member = walsh_member(program, scalar, steps)
        return member is not None and (keeps == "circuit" or member["alpha"]["decimal"][0] != "unknown")

    body = entry.replace("im * ", "").replace(" * im", "")
    assert kept(body, 1, None) and kept(entry, 1j, None)
    base = next(steps for steps in itertools.count(1) if kept(body, 1, steps))
    assert kept(entry, 1j, base + WALSH_SCALAR_STEPS), (
        f"the unscaled program keeps its {keeps}, its work done, from {base} steps; the scaled one does not at "
        f"{base + WALSH_SCALAR_STEPS}")


# The class: a ladder of bodies over Qubits n, each with the number of terms it is written with, each scaled by a unit
# scalar, a rational and a parameter-free irrational, at doubling sizes.
LADDER_BODIES = {"identity": ("[i == j]", 1), "walsh": ("(-1)^parity(i & j)", 1), "shift": ("[i == j + 1]", 1),
                 "band": ("[i == j] + [i == j + 1] + [j == i + 1]", 3)}
LADDER_SCALARS = {"unit": "im", "rational": "(3/2)", "irrational": "sqrt(2)"}
LADDER_SIZES = (2, 4, 8, 16)
# A scalar's added steps grow with the size where their order over the upper half of the sizes passes this: a
# doubling of the size adds at most 15 percent (2^0.2). Added steps within SCALAR_STEPS are read as SCALAR_STEPS, so
# that a few steps more on a small count do not read as growth.
FLAT_ORDER = 0.2


def producer(report):
    """The realization of the frontier member whose circuit the report wrote; None where it names none."""
    circuit, = report["circuits"]
    if circuit.get("writtenInstead"):
        return circuit["writtenInstead"]["realization"]
    members = [p["realization"] for p in report["frontier"] if p["headline"] == circuit["headline"]]
    return members[0] if len(members) == 1 else None


@functools.cache
def least_whole_budget(entry, n):
    """The least compilation_steps at which `entry` keeps, at n, the circuit it writes with no budget, with all of
    its own work done (`finished`): found by doubling and bisection, then the ten budgets below scanned for a less."""
    source = f"param n\n[| {entry} | i, j : Qubits n |]\n"
    unbudgeted = producer(compile_at(source, n)[0])

    @functools.cache
    def whole(steps):
        try:
            report, _, diagnostics, failed = compile_at(source, n, compilation_steps=steps)
        except compiler.CompilerError:
            return False
        assert not failed, diagnostics
        return report["circuits"][0]["refusal"] is None and finished(report) and producer(report) == unbudgeted

    low, high = 0, 16
    while not whole(high):
        low, high = high, 2 * high
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if whole(middle) else (middle, high)
    return next(steps for steps in range(max(1, high - 10), high + 1) if whole(steps))


SHIFT_SCALAR_WORK = ("the scaled shift's own work adds about 240 steps: exploration's offsets read the scaled entry "
                     "for 77 steps (12 for the shift alone) and make classes that exploration's rules read again, "
                     "and selection prices the map construction again on the scaled classes (Saturate, Select)")


@pytest.mark.parametrize("scalar", LADDER_SCALARS)
@pytest.mark.parametrize("body", [pytest.param(name, marks=pytest.mark.xfail(
    strict=True, raises=AssertionError, reason=SHIFT_SCALAR_WORK)) if name == "shift" else name
    for name in LADDER_BODIES])
def test_a_scalar_adds_its_own_steps_whatever_the_body(body, scalar):
    """Each scalar adds to the least budget at which a body keeps its circuit, its work done, at most what it adds to
    the identity of the same shape and size (its factor read, its scale over one class, its phase or modulus), once
    for each term the body is written with, plus SCALAR_STEPS for the scale over the body's own class; and what it
    adds does not grow with the size (the order over the upper half of the sizes at most FLAT_ORDER)."""
    written, terms = LADDER_BODIES[body]
    identity = LADDER_BODIES["identity"][0]
    factor = LADDER_SCALARS[scalar]

    def added(entry, n):
        return least_whole_budget(f"{factor} * ({entry})", n) - least_whole_budget(entry, n)

    ladder = [(n, added(written, n)) for n in LADDER_SIZES]
    for (n, steps) in ladder:
        allowed = terms * added(identity, n) + SCALAR_STEPS
        assert steps <= allowed, f"{scalar} · {body} at n = {n}: {steps} steps added, {allowed} allowed ({ladder})"
    order = growth_targets.order([(n, max(steps, SCALAR_STEPS)) for n, steps in ladder])
    assert order is not None and order <= FLAT_ORDER, f"{scalar} · {body}: the added steps grow ({ladder})"


@pytest.mark.parametrize("predicate", ["parity(x) == 0", "parity(x) == 1"])
def test_zero_width_subset_needs_no_gates(predicate):
    source = f"param n\n[| [i == j] | i, j : {{x : Qubits n | {predicate}}} |]\n"
    if predicate.endswith("1"):
        source = source.replace("param n", "param n >= 1")
        # At width one the odd subset has a single element as well, but its embedding requires gates.
        report, _, diagnostics, failed = compile_at(source, 1)
        assert not failed, diagnostics
        assert report["circuits"][0]["afterPasses"]["gates"] > 0
        return
    for limits in ({}, {"circuit_gates": 0}):
        report, files, diagnostics, failed = compile_at(source, 0, **limits)
        assert not failed, diagnostics
        assert "n=0.qasm" in files, report["circuits"]
        assert report["circuits"][0]["afterPasses"]["gates"] == 0
        np.testing.assert_allclose(block(files["n=0.qasm"]), [[1]], atol=1e-12)
