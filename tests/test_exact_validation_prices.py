"""A rounded preview cannot establish the order of frontier costs."""

import json
from fractions import Fraction

import native_override  # noqa: F401
import marble_quantum as marble
import pytest
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

from compare_builds_judge import beats
from compare_builds_reports import normal_member
from sweep_checks import alpha


@pytest.mark.parametrize("radical", (False, True))
@pytest.mark.parametrize("places", (30, 100))
def test_both_validators_reject_strict_alpha_increases(radical, places):
    delta = Fraction(1, 10**places)
    old = "1"
    new = str(1 + delta)
    if radical:
        new = f"sqrt({new})"

    def reported(coefficient):
        source = f"[| ({coefficient}) * [i == j] | i,j : Qubits 1 |]"
        raw, _, diagnostic, failed = compiler.compile(core_mlir.program(marble.check_source(source)), {}, lower=False)
        assert not failed, diagnostic
        [member] = json.loads(raw)["frontier"]
        return normal_member(member, 0)

    before, after = reported(old), reported(new)
    correct, larger = before["alpha"], after["alpha"]
    assert correct["decimal"] == larger["decimal"]
    assert [beats(before, after), beats(after, before)] == [True, False]
    program = {"closed": old, "consts": {}}

    def sweep(value):
        head = {"alpha": value["at"], "alphaDecimal": value["decimal"], "members": []}
        return alpha({"size": {}, "headline": head}, program)

    assert sweep(correct).startswith("ok:")
    assert sweep(larger).startswith("differs:") and "above" in sweep(larger)
    assert sweep({"at": "unavailable(1)", "decimal": correct["decimal"]}).startswith("undecided:")
