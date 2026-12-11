"""The order the published frontier is judged in, as one definition for the tools and the tests that compare frontiers.

A point covers another when it is efficient wherever the other is and no larger in α, in α times the cost model's cost
(α·(T + R) by default) and in qubits: the judged coordinates (compiler/lib/Select/SelectionOrder.h). T, R, gates and
the claim the counts make are reported, not judged: a point that differs only by trading T against R at a larger
α·cost is covered, and two points equal in every judged coordinate match each other (which of them is published, and
its counts, are compared as that member's own fields).

`covers` reads plain points (`Point`); each caller says how its values compare (`compare(a, b)` returns -1, 0, 1, or
None where exact arithmetic cannot decide). A coordinate a point does not know (None) is matched by anything when it
is the covered point's, and covers nothing known when it is the covering point's."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Point:
    efficient: bool
    alpha: object | None
    alpha_cost: object | None
    qubits: object | None


Compare = Callable[[object, object], 'int | None']


def natural(left, right) -> int:
    """The order of two numbers that compare exactly in Python (integers, Fractions, Decimals)."""
    return (left > right) - (left < right)


def covers(q: Point, p: Point, compare: Compare = natural) -> bool | None:
    """Whether q matches or beats p in the published frontier's order; None where an exact comparison is undecided
    and no other coordinate decides."""
    if p.efficient and not q.efficient:
        return False
    undecided = False
    for mine, theirs, order in ((q.alpha, p.alpha, compare), (q.alpha_cost, p.alpha_cost, compare),
                                (q.qubits, p.qubits, natural)):
        if theirs is None:
            continue
        if mine is None:
            return False
        found = order(mine, theirs)
        if found is None:
            undecided = True
        elif found > 0:
            return False
    return None if undecided else True
