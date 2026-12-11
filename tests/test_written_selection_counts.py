"""Publication uses the written circuit's resources under every cost model."""
import json

import native_override  # noqa: F401
import marble_quantum as marble
import pytest
import qasm_count
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir


MODELS = ("t+r", "t@1/16", "clifford+t@1/16")
COUNTS = ("t", "r", "gates", "qubits")
MATRICES = """def X = [| [i == j xor 1] | i, j : Qubits 1 |]
def I = [| [i == j] | i, j : Qubits 1 |]
def Z = [| [i == j] * (1 - 2 * [i == 1]) | i, j : Qubits 1 |]
def A = [| [i == j] * (2 - [i == 1]) | i, j : Qubits 1 |]
"""


def compile_with_files(program, model, limit=None):
    budget = None if limit is None else math.Budget(circuit_gates=limit)
    raw, files, diagnostics, failed = compiler.compile(program, {}, cost=model, budget=budget)
    assert not failed, diagnostics
    return json.loads(raw), dict(files)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("controls", range(4))
@pytest.mark.parametrize("expression", ("Z", "X @ Z", "Z @ X", "X kron Z", "Z kron X", "I + X", "X + I", "(A + Z) + X"))
def test_the_published_counts_follow_the_counted_file(expression, controls, model):
    if controls:
        expression = f"dsum k : Qubits {controls}. ({expression})"
    program = core_mlir.program(marble.check_source(MATRICES + expression))
    report, files = compile_with_files(program, model)
    assert files
    for circuit in report["circuits"]:
        assert circuit["file"] and circuit["writtenInstead"] is None
        head = next(member for member in report["frontier"] if member["headline"] == circuit["headline"])
        written = circuit["afterPasses"]
        assert tuple(int(head[field]["at"][0]) for field in COUNTS) == tuple(written[field] for field in COUNTS)
        counted = files[circuit["file"]]
        t, r, cliffords = qasm_count.counts(counted)
        gates, qubits, depth = qasm_count.layout_counts(counted)
        assert (written["t"], written["r"], written["gates"], written["qubits"], written["depth"]) == (
            t, r, gates, qubits, depth)
        if model.startswith("clifford+"):
            assert int(head["model"]["cliffords"]["at"][0]) == cliffords
            assert circuit["model"]["afterPasses"]["cliffords"] == cliffords


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("expression", ("Z", "I + X", "X + I", "(A + Z) + X"))
def test_gate_limit_at_the_file_boundary(expression, model):
    program = core_mlir.program(marble.check_source(MATRICES + expression))
    report, files = compile_with_files(program, model)
    assert files
    for headline in report["circuits"]:
        limit, _, _ = qasm_count.layout_counts(files[headline["file"]])
        assert limit > 1

        def at(gate_limit):
            bounded, written = compile_with_files(program, model, gate_limit)
            entry = next(c for c in bounded["circuits"] if c["headline"] == headline["headline"])
            return entry, written

        admitted, written = at(limit)
        assert written[admitted["file"]] == files[headline["file"]]
        assert admitted["writtenInstead"] is None
        below, written = at(limit - 1)
        if below["file"]:
            assert below["writtenInstead"]
            assert qasm_count.layout_counts(written[below["file"]])[0] < limit
        reasons = [below["refusal"], *(x["reason"] for x in below["notWritten"])]
        assert any(reason and "circuit_gates" in reason and f"at least {limit}" in reason for reason in reasons)


@pytest.mark.parametrize("targets", (2, 3, 4))
def test_gate_limit_uses_written_gates(targets):
    size = 1 << (targets + 2)
    mask = size - 4
    source = f"[| [i == (j xor ({mask} * [j mod 4 == 3]))] | i, j : Range {size} |]"
    program = core_mlir.program(marble.check_source(source))
    free, files = compile_with_files(program, "t+r")
    [entry] = free["circuits"]
    limit, _, _ = qasm_count.layout_counts(files[entry["file"]])
    at, admitted = compile_with_files(program, "t+r", limit)
    assert at["circuits"][0]["writtenInstead"] is None and admitted == files
    below, _ = compile_with_files(program, "t+r", limit - 1)
    for circuit in below["circuits"]:
        if circuit["file"]:
            assert circuit["afterPasses"]["gates"] < limit and circuit["writtenInstead"]
        reasons = [circuit["refusal"]] + [item["reason"] for item in circuit["notWritten"]]
        assert any(reason and "circuit_gates" in reason and f"at least {limit}" in reason for reason in reasons)

@pytest.mark.parametrize("model", MODELS)
def test_shared_control_frontier_member_and_its_gate_limit(model):
    program = core_mlir.program(marble.check_source(MATRICES + "(A + Z) + X"))

    def lower_members(limit=None):
        budget = None if limit is None else math.Budget(circuit_gates=limit)
        raw, _, _ = compiler.simulate_columns(program, columns=[], frontier="⟩", cost=model, budget=budget)
        return json.loads(raw)

    report = lower_members()
    [shared] = [circuit for circuit in report["circuits"] if circuit["headline"].startswith("frontier ")]
    position = int(shared["headline"].split()[-1])
    member = report["frontier"][position]
    limit = shared["afterPasses"]["gates"]
    assert shared["afterPasses"]["t"] < shared["t"]
    at = next(entry for entry in lower_members(limit)["circuits"] if entry["headline"] == shared["headline"])
    assert not at["refusal"]
    below = next(entry for entry in lower_members(limit - 1)["circuits"] if entry["headline"] == shared["headline"])
    assert below["refusal"] and "circuit_gates" in below["refusal"] and f"at least {limit}" in below["refusal"]
    assert member["countsAre"] == ["exact"]
    assert int(member["gates"]["at"][0]) == shared["gates"] < limit


@pytest.mark.parametrize("a,b,conservative", ((2, 3, False), (4, 4, True), (5, 4, False), (2, 8, True)))
def test_gate_admission_uses_the_counted_file_for_an_axis_transfer(a, b, conservative):
    source = """param a, b
[| [i.1 == j.2] * [i.2 == j.1] | i : Range a * Range b, j : Range b * Range a |]
"""
    program = core_mlir.program(marble.check_source(source))
    targets = {"a": [str(a)], "b": [str(b)]}
    priced, *_ = compiler.compile(program, targets, lower=False)
    raw, files, _, _ = compiler.compile(program, targets)
    [entry] = json.loads(raw)["circuits"]
    limit, _, _ = qasm_count.layout_counts(dict(files)[entry["file"]])
    quoted = int(json.loads(priced)["frontier"][0]["gates"]["at"][0])
    assert quoted != limit and (quoted > limit) == conservative
    raw, admitted, _, _ = compiler.compile(program, targets, budget=math.Budget(circuit_gates=limit))
    assert admitted == files and files
    assert json.loads(raw)["circuits"][0]["writtenInstead"] is None
    raw, smaller, _, _ = compiler.compile(program, targets, budget=math.Budget(circuit_gates=limit - 1))
    assert all(qasm_count.layout_counts(body)[0] < limit for name, body in smaller if not name.endswith(".unitary.qasm"))


@pytest.mark.parametrize("corrupt", ("built", "written"))
def test_frontier_soundness_checks_both_count_claims(monkeypatch, corrupt):
    from frontier_soundness import COUNTS_DIFFER, check_at

    program = marble.check_source("""param a, b
[| [i.1 == j.2] * [i.2 == j.1] | i : Range a * Range b, j : Range b * Range a |]
""")
    size = {"a": 2, "b": 8}
    original = compiler.simulate_columns
    core = core_mlir.program(program)
    published, _, _, _ = compiler.compile(core, {p: [str(v)] for p, v in size.items()})

    def from_written_report(*args, **kwargs):
        _, runs, diagnostic = original(*args, **kwargs)
        return published, runs, diagnostic

    monkeypatch.setattr(compiler, "simulate_columns", from_written_report)
    assert not [f for f in check_at(program, size, {}, check_counts=True).findings if f.kind == COUNTS_DIFFER]

    def plant_incorrect_count(*args, **kwargs):
        raw, runs, diagnostic = from_written_report(*args, **kwargs)
        report = json.loads(raw)
        [entry] = report["circuits"]
        [member] = report["frontier"]
        assert member["countsAre"] == ["written"]
        if corrupt == "built":
            entry["gates"] += 2
        else:
            entry["afterPasses"]["gates"] += 1
        return json.dumps(report), runs, diagnostic

    monkeypatch.setattr(compiler, "simulate_columns", plant_incorrect_count)
    found = check_at(program, size, {}, check_counts=True).findings
    assert any(f.kind == COUNTS_DIFFER and corrupt in f.detail for f in found), found


def test_frontier_soundness_counts_the_written_numbers_from_the_file(monkeypatch):
    """The published count and the written count raised alike still disagree with the emitted file."""
    from frontier_soundness import COUNTS_DIFFER, check_at

    program = marble.check_source("""param a, b
[| [i.1 == j.2] * [i.2 == j.1] | i : Range a * Range b, j : Range b * Range a |]
""")
    size = {"a": 2, "b": 8}
    core = core_mlir.program(program)
    published, files, _, _ = compiler.compile(core, {p: [str(v)] for p, v in size.items()})
    [entry] = json.loads(published)["circuits"]
    in_file, _, _ = qasm_count.layout_counts(dict(files)[entry["file"]])
    original = compiler.simulate_columns

    def both_raise_the_same_gate(*args, **kwargs):
        _, runs, diagnostic = original(*args, **kwargs)
        report = json.loads(published)
        [circuit] = report["circuits"]
        [member] = report["frontier"]
        assert member["countsAre"] == ["written"] and circuit["afterPasses"]["gates"] == in_file
        circuit["afterPasses"]["gates"] += 1
        member["gates"]["at"] = [str(in_file + 1)]
        return json.dumps(report), runs, diagnostic

    monkeypatch.setattr(compiler, "simulate_columns", both_raise_the_same_gate)
    found = [f for f in check_at(program, size, {}, check_counts=True).findings if f.kind == COUNTS_DIFFER]
    assert found and all(f"{in_file + 1} written, {in_file} in the file" in f.detail and
                         f"{in_file + 1} reported, {in_file} in the file" in f.detail for f in found), found
