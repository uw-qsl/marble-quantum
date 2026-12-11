"""Warnings: where a program may reach one of the totality conventions.

A warning never changes a program's meaning. It is given only when range analysis knows the relevant range, and that
range contains the problem: provably, or at a concrete parameter value inside the domain. An unknown range gives no
warning. A warning inside an expanded definition is reported at the use, with the chain of definitions; a definition
used twice is one term, so its warning is reported once: at the first use the walk reaches it through, and a zero
warning, for the first factor of its denominator that some use leaves unguarded, at the first use that does
(warning_flow; warning_checks has the checks).

| code            | when                                                                                         |
|-----------------|----------------------------------------------------------------------------------------------|
| shift           | the amount of << or >> may be negative                                                        |
| position        | the k of bit(e, k), or of a mask 1 << k that is an operand of xor or & with e, may be negative |
|                 | or may reach the width of e's range                                                           |
| never           | a bracket [e1 == e2] whose sides have disjoint ranges, or a lookup whose index range is       |
|                 | disjoint from the table's type, for every parameter value                                     |
| zero            | s / d or log(d), where d or a factor of d is a converted Index expression whose range         |
|                 | contains 0, and the division or log is not guarded; and a number power s ^ e whose exponent   |
|                 | may be negative, s then a denominator (0^(-1) is 1/0). A power e^k, k a positive integer      |
|                 | literal, is read through its base e, since it is 0 exactly when e is                          |
| modulus         | e mod m, e div m or phase(e, m), where m's range contains 0                                   |

Guards are syntactic. A condition c guards d when d is e and c is e != 0, e < 0 or e > 0; when d is x - y or y - x and
c is x != y, x < y or x > y; or when d is e ^ k, k a positive integer literal, and c guards e. A division or log is
guarded by a bracket [c] or its complement 1 - [c] multiplied into an enclosing product, by being in the then-branch of `if c`, or in the
else-branch of `if x == y` (or `if e == 0`). A conjunction guards what any of its parts guards.
"""
from __future__ import annotations

from marble_quantum.analysis.warning_checks import Checks, MarbleWarning
from marble_quantum.analysis.warning_flow import Zeros, State
from marble_quantum.cycle_collection import without_cycle_collection
from marble_quantum.diagnostics import Uses
from marble_quantum.syntax import core
from marble_quantum.syntax.traversal import Stack, call, iterative
from marble_quantum.types import rtypes as register_types
from marble_quantum.types.decide import Decider


class _Finder(Checks, Zeros):
    def __init__(self, prog, codes: frozenset | None = None):
        Zeros.__init__(self)
        self.codes = codes         # the warnings asked for (None: all): a check no one reads is not run
        self.domain = prog.domain()
        self.decider = Decider(self.domain)
        self.tables = {t.name: t for t in prog.tables}
        self.found: list[MarbleWarning] = []
        self.seen: set = set()
        self.states: dict = {}     # by node id and the types of the variables it reads
        self.order: list = []      # the states, in post-order
        self.roots: list = []
        self.negations: dict = {}  # each `if`, by id: its condition negated, one node
        self.zero_ranges: dict = {}  # zero_range's, by node id and the types of the variables it reads
        self.path: Uses | tuple = ()      # the frames of the uses the walk came through, to the node it visits
        self.current = None        # that node

    # ------------------------------------------------------------ reporting

    def add(self, warning: MarbleWarning) -> None:
        """w, placed on the uses the walk came through: a definition's body is one node however many uses reach it,
        and the use whose guards leave it unguarded is the one to name."""
        warning.origin = tuple(Uses.join(self.path, warning.node.frames) if warning.node is not self.current else self.path)
        loc = warning.located()
        key = (warning.code, warning.message, (loc.file, loc.start, loc.end) if loc is not None else None)
        if key not in self.seen:
            self.seen.add(key)
            self.found.append(warning)

    # ------------------------------------------------------------ the walk: each node once

    @iterative
    def walk(self, node: core.Core, env: dict, path: Uses | tuple) -> State:
        """n's state, walked once for each node and the types of the variables it reads, at the first path that reaches
        it (a subterm used twice is one node). Every check but zero runs there; the edges to its parts, with the guards
        each adds, and its divisions and logs are recorded for the zero flow (zeros())."""
        key = (id(node), tuple(sorted((v, env[v]) for v in core.free_vars(node) & env.keys())))
        state = self.states.get(key)
        if state is not None:
            return state
        state = self.states[key] = State(node, env, Uses.join(path, node.frames), len(self.states))
        outer, current = self.path, self.current
        self.path, self.current = state.path, node  # the uses the walk came through
        try:
            yield call(self.visit, state)
        finally:
            self.path, self.current = outer, current
        self.order.append(state)
        return state

    @iterative
    def edge(self, state: State, child: core.Core, env: dict, guards: tuple, frames: Uses | tuple = ()) -> None:
        state.edges.append(((yield call(self.walk, child, env, Uses.join(state.path, frames))), guards, frames))

    @iterative
    def visit(self, state: State) -> None:
        node, env = state.node, state.variable_types
        if isinstance(node, core.VBin) and node.op in ('*', '/'):
            return (yield call(self.product, state))
        if isinstance(node, core.If):
            yield call(self.edge, state, node.cond, env, ())
            yield call(self.edge, state, node.then, env, (node.cond,))
            yield call(self.edge, state, node.else_, env, (self.negation(node),))
            return
        if isinstance(node, core.Log):
            state.sites.append((node.operand, node, (), ()))
        if isinstance(node, core.VPow) and self.negative_exponent(node, env):  # s^-k is 1 / s^k: its base is a denominator
            state.sites.append((node.base, node, (), ()))
        self.check(node, env)
        inner = dict(env)
        for v, t in core.bound_vars(node):
            inner[v] = register_types.base(t)
        skip = self.bit_shift(node)
        for c in core.children(node):
            for part in (core.children(c) if c is skip else (c,)):
                yield call(self.edge, state, part, inner, ())

    @iterative
    def product(self, state: State) -> None:
        """A product of Values: its bracket factors guard every division or log in it. Each distinct factor once: a
        product of a shared product (def sq(e) = e * e, nested) has 2^k factors as a tree."""
        product, env = state.node, state.variable_types
        factors_ = []  # (factor, a denominator?, its division, the frames from n's down to the factor's parent)
        seen: set[int] = set()

        pending = Stack([(product, False, (), None)])
        while pending:
            factor, den, frames, division = pending.pop()
            if division is not None:
                factors_.append((factor, den, division, frames))
                continue
            if id(factor) in seen:
                continue
            seen.add(id(factor))
            inner = frames if factor is product else Uses.join(frames, factor.frames)
            if isinstance(factor, core.VBin) and factor.op == '*' and not den:
                pending.extend(((factor.right, False, inner, None), (factor.left, False, inner, None)))
            elif isinstance(factor, core.VBin) and factor.op == '/' and not den:
                pending.extend(((factor.right, True, inner, factor), (factor.left, False, inner, None)))
            else:
                factors_.append((factor, den, None, frames))
        brackets = tuple(guard for f, den, _, _ in factors_ if not den
                         if (guard := core.guard_condition(f)) is not None)
        for f, den, div, frames in factors_:
            if den:
                state.sites.append((f, div, brackets, frames))
            yield call(self.edge, state, f, env, brackets, frames)

    def negation(self, n: core.If) -> core.Core:
        """not n.cond, one node for each `if`: a guard's id is part of the walk's key."""
        hit = self.negations.get(id(n))
        if hit is None:
            hit = self.negations[id(n)] = (n, core.Not(n.cond))
        return hit[1]

    def bit_shift(self, n):
        """The `>>` of bit(e, k), written (e >> k) & 1: its amount is checked as a position, not as a shift."""
        if isinstance(n, core.IBin) and n.op == '&' and isinstance(n.right, core.IntLit) and n.right.value == 1 and \
                isinstance(n.left, core.IBin) and n.left.op == '>>':
            return n.left
        return None


def warning_location_key(w):
    loc = w.located()
    return (loc.file, loc.start, w.code) if loc is not None else ('', 0, w.code)


@without_cycle_collection
def find_warnings(prog, codes: frozenset | None = None) -> list[MarbleWarning]:
    """The warnings of a checked program, `codes` only where given, in the order of the program's text. The front
    end's commands read `never` alone, since the obligations pass reports the conventions; the other checks' witness
    search is exponential in the number of parameters, so it runs only where asked for."""
    f = _Finder(prog, codes)
    f.roots = [f.walk(e, {}, ()) for e in [*(e for t in prog.tables for e in t.entries), prog.result]]
    if f.wants('zero'):
        f.zeros()

    return sorted(f.found, key=warning_location_key)
