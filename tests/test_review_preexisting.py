"""Two classes of fault, each with its smallest witness.

1. An exact angle that is 0 is not proved 0, so the headline's circuit is not written: in
   phase(1, 3)·[i = (j + 4) mod N] + im·[(i + 1) mod 3 = j] at N = 5 the least alpha·(T + R) headline (an entry loader)
   refuses with "an angle whose sign is not decided: (-5/192)·pi + 1/8·arctan((1 + sqrt(3)/2) / (1/2 + sqrt(1 + 4·(1 +
   sqrt(3)/2)^2)/2))", and that angle is exactly 0 (arctan of tan(5 pi / 24)). Property: every headline at the size
   writes its own circuit (frontier_soundness: no 'headline circuit not written'). Expected to fail.
2. The front end accepts [i = (if c then a else b) mod N] with index branches and the compiler's verifier refuses it
   ("'marble.comp' op the body: the right operand of `==` must be a scalar Index, but it is a Value"): the conditional
   inside mod is typed a Value. Property: a program the front end accepts compiles, or is refused by a refusal that
   is no verifier error. Expected to fail (963 of 13,665 sizes of a conditional family, 661 of a mixed one)."""
import native_override  # noqa: F401  first: MARBLE_NATIVE
import json

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir
from frontier_soundness import check_at

ANGLE = ('param N >= 3\n[| phase(1, 3) * [i == (j + 4) mod N] + im * [(i + 1) mod 3 == j] | i, j : Range N |]\n',
         {'N': 5})


def test_an_angle_that_is_zero_does_not_stop_a_headline():
    src, point = ANGLE
    seen = check_at(marble.check_source(src), point, {})
    assert not [f for f in seen.findings if f.kind == 'headline circuit not written'], seen.findings


CONDITIONAL_UNDER_MOD = [
    'param N >= 1\n[| [i == (if i < N then j + 1 else j + 2) mod N] | i, j : Range N |]\n',
    'param n >= 1\n[| [i == (if i < 2^n then j + 1 else j + 2) mod 2^n] | i, j : Range (2^n) |]\n',
    'param N >= 1\n[| 2 * [i == (if j < 2 then j + 1 else j) mod N] | i, j : Range N |]\n',
]


@pytest.mark.parametrize('src', CONDITIONAL_UNDER_MOD)
def test_an_index_conditional_under_mod_compiles(src):
    prog = marble.check_source(src)
    point = {'N': ['3']} if 'param N' in src else {'n': ['2']}
    try:
        compiler.compile(core_mlir.program(prog), point, lower=False)
    except compiler.CompilerError as err:
        assert "op the body" not in str(err), str(err)[:300]
