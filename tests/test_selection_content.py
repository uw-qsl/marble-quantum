"""Structural content decides ties between published circuit realizations."""

import json
from pathlib import Path

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir


SSH = Path(__file__).resolve().parents[1] / "eval/programs/ssh_chain_periodic.mb"


@pytest.mark.parametrize("sizes", [("1",), ("2",), ("3",), ("1", "2", "3"), ("3", "2", "1")])
def test_equal_price_lcu_uses_structural_operand_order(sizes):
    source = core_mlir.program(marble.check_file(SSH))
    text, _, _, failed = compiler.compile(source, {"n": list(sizes)}, {"v": "1", "w": "1/2"}, lower=False)
    assert not failed
    [headline] = [row for row in json.loads(text)["frontier"] if row["headline"] == "both"]
    assert headline["alpha"]["at"] == ["3/2"] * len(sizes)
    # The first operands are both scales. Their own factors differ before any child is compared.
    realization = headline["realization"]
    assert realization.index("@v ·") < realization.index("@w ·")
