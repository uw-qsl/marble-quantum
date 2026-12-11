"""Keep every recorded frontier point on the by-value quick set."""
import json
from decimal import Decimal
from pathlib import Path

import marble_quantum as marble
import pytest
from compare_builds_record import checked, compile_size
from compare_builds_sets import ROOT, load, resolve
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

BASE = json.loads(Path(__file__).with_name("review_e_d8397445_quick_frontiers.json").read_text())
JOBS = {job["name"]: job for job in resolve(load("quick"))}


def price(row):
    def number(field):
        value = row[field]["at"][0]
        return None if value == "unknown" else int(value)

    t, r, qubits = (number(field) for field in ("t", "r", "qubits"))
    return row["alpha"]["decimal"][0], None if t is None or r is None else t + r, qubits, row["efficient"]


def covers(new, old):
    na, nc, nq, ne = new
    oa, oc, oq, oe = old
    if oe and not ne:
        return False
    if "unknown" in (na, oa) or None in (nc, nq, oc, oq):
        return (na, nc, nq) == (oa, oc, oq)
    na, oa = Decimal(na), Decimal(oa)
    return na <= oa and na * nc <= oa * oc and nq <= oq


@pytest.mark.parametrize("name,size,consts,expected", BASE, ids=[f"{name}@{size}" for name, size, _, _ in BASE])
def test_every_quick_frontier_point_is_matched_or_beaten(name, size, consts, expected):
    job = dict(JOBS[name])
    assert size in job["sizes"] and consts == job["consts"]
    if job["file"] is not None:
        job["file"] = str(ROOT / job["file"])
    program = checked(marble, job)
    source = core_mlir.program(program)
    result = compile_size(marble, program, source, size, job)
    assert result["outcome"] == "compiled", result
    frontier = result["report"]["frontier"]
    if any("written" in row["countsAre"] for row in frontier):
        at = {**program.given_values(), **size}
        targets = {key: [str(value)] for key, value in at.items()}
        priced, _, _ = compiler.simulate_columns(source, targets, job["consts"], columns=[])
        priced_frontier = json.loads(priced)["frontier"]
        assert [row["realization"] for row in frontier] == [row["realization"] for row in priced_frontier]
        frontier = priced_frontier
    actual = [price(row) for row in frontier]
    lost = [point for point in expected if not any(covers(candidate, point) for candidate in actual)]
    assert not lost, (lost, actual)
