"""The domain of a program and its parameters' inferred minima.

Range m needs m >= 1, c^m needs m >= 0, and `param p >= k` adds p >= k. For each parameter whose constraints reduce to
p >= k over the natural numbers, that k is its inferred minimum; a constraint e >= 1 or more on a positive literal
times parameters, each to a positive power, gives each of them the minimum 1, since parameters are naturals (Range
(m * n): m, n >= 1). Other constraints are reported as written, except those that
hold for every parameter value at or above the minima.
A World owns the marble_math contexts for size arithmetic (marble.types.size_world).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from marble_quantum._native import math as native
from marble_quantum.types import only_item
from marble_quantum.diagnostics import MarbleError, Span, number_in_message, shorten_long_numbers
from marble_quantum.types.decide import Decider
from marble_quantum.types.size import Size
from marble_quantum.types import size_world
from marble_quantum.types.size_world import raised
from marble_quantum.types.sizes import size_text


@dataclass(frozen=True)
class Constraint:
    """expr >= bound, needed by the type or declaration `source`, written at `span`."""
    expression: Size
    bound: int
    source: str
    span: Span | None = field(default=None, compare=False)
    origin: tuple = field(default=(), compare=False)       # the chain of definition uses that brought it in
    node: object = field(default=None, compare=False, repr=False)  # its type, until the checker finds the chain

    def text(self) -> str:
        return f'{size_text(self.expression)} >= {self.bound}'

    def text_in_message(self) -> str:
        """The constraint as a message writes it: `text`, each number too long to write in full shortened."""
        return shorten_long_numbers(self.text())

    def holds(self, params: dict) -> bool:
        return self.expression.at_least(params, self.bound)


@dataclass(frozen=True)
class Domain:
    parameters: tuple[str, ...]
    constraints: tuple[Constraint, ...]
    minima: dict                 # param -> least value, when its constraints reduce to p >= k; else absent
    irregular: tuple             # constraints reported as written
    empty: bool = False
    world: object = field(default=None, compare=False, repr=False)  # the sizes' World: its meter serves the deciders

    def positive_minima(self) -> dict:
        return {p: k for p, k in self.minima.items() if k > 0}

    def describe(self) -> str:
        if self.empty:
            return 'empty: no parameter values satisfy ' + ', '.join(c.text_in_message() for c in self.irregular)
        parts = [f'{p} >= {number_in_message(self.minima[p])}' for p in self.parameters if self.minima.get(p, 0) > 0]
        parts += [c.text_in_message() for c in self.irregular]
        return ', '.join(parts) if parts else 'no constraint'

    def empty_error(self) -> MarbleError:
        """error[domain] at `check` for a program whose domain is empty: the constraints that leave no
        parameter value, the first where it is written and the definition chain that brought it in."""
        named = ', '.join(f'{c.source} needs {c.text_in_message()}' for c in self.irregular)
        where = next((c for c in self.irregular if c.span is not None), None)
        return MarbleError('domain', f"the program's domain is empty: no parameter value satisfies every constraint, "
                                     f"{named}", where.span if where else None, (), where.origin if where else ())

    def check(self, values: dict) -> None:
        """error[domain] unless the parameter values lie in the domain. A constraint the decider proves for every value
        at or above the minima holds at such values without being evaluated: `Qubits (2 * L * L)` needs 2^(2L²) >= 1,
        which at L = 2^100 is a number of 2^201 bits that no substitution can compute."""
        for parameter in self.parameters:
            v = values[parameter]
            if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                raise MarbleError('domain', f'parameter `{parameter}` = {v!r}: parameters are natural numbers')
        constraint = self.failing(values)
        if constraint is not None:
            named = [parameter for parameter in self.parameters if parameter in constraint.expression.free_parameters()]
            at = ', '.join(f'{parameter} = {number_in_message(values[parameter])}' for parameter in named)
            verb = 'is' if len(named) == 1 else 'are'
            raise MarbleError('domain', f'{at} {verb} outside the program\'s domain: {constraint.source} needs '
                                        f'{constraint.text_in_message()}', constraint.span, (), constraint.origin)

    def failing(self, values: dict) -> Constraint | None:
        """The first constraint that fails at the values, among those whose parameters all have one (the sizes a program
        gives are checked alone, marble.expand.given)."""
        decider = Decider.with_minima(self.minima, self.world)
        for constraint in self.constraints:
            named = constraint.expression.free_parameters()
            if not named <= values.keys():
                continue
            if all(values[p] >= self.minima.get(p, 0) for p in named) and decider.nonnegative(constraint.expression - constraint.bound) is True:
                continue  # proved for the whole domain above the minima, the value never formed
            if not constraint.holds(values):
                return constraint
        return None


def _runs(constraint: Constraint) -> list | None:
    """The runs of naturals where c's expression is below its bound, [(first, last or None for no end)], or None where
    marble_math does not decide them (marble_math's negative_runs: a polynomial in one parameter, exact; with powers,
    by the decider). It is asked of the check's own Context, which has no minimum (so it solves for all the naturals),
    under the check's meter, once for each constraint."""
    world = constraint.expression.world
    key = (constraint.expression.text(), constraint.bound)
    if key not in world.runs:
        runs = raised(native.negative_runs(world.polynomial(key[0]) - constraint.bound))
        world.runs[key] = None if runs is None else [(first, last) for first, last in runs]
    return world.runs[key]


def _factors_nonzero(c: Constraint) -> tuple[str, ...]:
    """The parameters of c where c is e >= k, k >= 1, for e a positive literal times parameters each to a positive
    power: e >= 1 makes each of them nonzero, so at least 1; else none."""
    if c.bound < 1:
        return ()
    terms = c.expression.terms()
    if len(terms) != 1 or terms[0][0] <= 0:
        return ()
    names = []
    for factor, _ in terms[0][1]:
        info = factor.symbol
        if info[0] != 'param' or size_world.bits_argument(info[1]) is not None:
            return ()
        names.append(info[1])
    return tuple(names)


def _fails(runs: list) -> list:
    """The runs merged where they meet or overlap, in order."""
    out: list = []
    for first, last in sorted(runs, key=lambda r: r[0]):
        if out and (out[-1][1] is None or first <= out[-1][1] + 1):
            end = None if out[-1][1] is None or last is None else max(out[-1][1], last)
            out[-1] = (out[-1][0], end)
        else:
            out.append((first, last))
    return out


def compute_domain(params: tuple[str, ...], constraints: tuple[Constraint, ...]) -> Domain:
    failing: dict[str, list] = {parameter: [] for parameter in params}  # where each parameter's constraints do not hold
    irregular: list[Constraint] = []
    empty = False
    solved: dict = {}
    for constraint in constraints:
        for parameter in _factors_nonzero(constraint):
            failing[parameter].append((0, 0))
        names = constraint.expression.free_parameters()
        if not names:
            if not constraint.holds({}):
                empty = True
                irregular.append(constraint)
            continue
        if len(names) > 1:
            irregular.append(constraint)
            continue
        name = only_item(names, 'parameter')
        key = (constraint.expression, constraint.bound)
        if key not in solved:
            solved[key] = _runs(constraint)
        if solved[key] is None:
            irregular.append(constraint)
        else:
            failing[name].extend(solved[key])
    minima: dict[str, int] = {}
    for parameter in params:
        fails = _fails(failing[parameter])
        minimum = _least(fails)
        if minimum is None:
            if fails == [(0, None)]:
                empty = True
            else:  # its least value still: below the first gap every value fails, the constraints kept as irregular
                minima[parameter] = fails[0][1] + 1 if fails[0][0] == 0 else 0
            irregular.extend(constraint for constraint in constraints if constraint.expression.free_parameters() == {parameter} and constraint not in irregular)
        else:
            minima[parameter] = minimum
    world = next((constraint.expression.world for constraint in constraints), None)
    if not empty and irregular:
        # a constraint that holds for every parameter value at or above the minima says nothing more
        decider = Decider.with_minima(minima, world)
        irregular = [constraint for constraint in irregular if not _implied(constraint, minima, decider, solved)]
    return Domain(params, constraints, minima, tuple(irregular), empty, world)


def _implied(constraint: Constraint, minima: dict, decider: Decider, solved: dict) -> bool:
    """c holds for every parameter value at or above the minima. A constraint on one parameter that was solved is
    decided on its runs (none reaches the minimum), without the decider, which would read its polynomial again."""
    names = constraint.expression.free_parameters()
    runs = solved.get((constraint.expression, constraint.bound))
    if len(names) == 1 and runs is not None:
        name = only_item(names, 'parameter')
        return all(last is not None and last < minima.get(name, 0) for _, last in runs)
    return decider.nonnegative(constraint.expression - constraint.bound) is True


def _least(fails: list) -> int | None:
    """k when the runs where a parameter's constraints do not hold are {0, ..., k - 1}, else None."""
    if not fails:
        return 0
    first, last = fails[0]
    return last + 1 if len(fails) == 1 and first == 0 and last is not None else None


def learned_minimum(c: Constraint) -> tuple[str, int] | None:
    """(p, k) when c alone makes the program's domain p >= k (its runs where it fails are {0, ..., k - 1}), else None:
    what a check may assume about p from here on, since the domain is inside c's."""
    names = c.expression.free_parameters()
    if len(names) != 1:
        return None
    runs = _runs(c)
    k = None if runs is None else _least(_fails(runs))
    return (next(iter(names)), k) if k else None
