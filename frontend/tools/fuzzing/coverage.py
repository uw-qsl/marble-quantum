"""Coverage counts of a program: whether it mixes fixed and parametric axes, and how many dsums it holds."""
from __future__ import annotations

from marble_quantum.syntax import core as C


def of_program(prog, report) -> None:
    from marble_quantum.types.axes import fixed_axes
    ty = prog.result_type
    report.count('mixed axes', int(len(set(fixed_axes(ty.out) + fixed_axes(ty.inp))) == 2))
    report.count('dsum', sum(isinstance(x, C.DSum) for x in C.walk(prog.result)))
