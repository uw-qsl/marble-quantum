""">>> from marble_quantum import check_source
>>> from marble_quantum.analysis.warnings import find_warnings
>>> program = check_source('[| [i != 0] / i | i, j : Range 2 |]')
>>> find_warnings(program)
[]

Track which denominator factors each path can still reach without a guard.
Each factor has one bit. Passing a guard clears the bits it protects, so a
shared expression can be checked without walking every path to it.
"""
from __future__ import annotations

import heapq

from marble_quantum.analysis.guards import factors, guarded_keys, index_keys, through_powers
from marble_quantum.diagnostics import Uses
from marble_quantum.syntax import core


class State:
    """A node reached with the types of the variables it reads, walked once (_Finder.walk): the first path that reaches
    it, its rank in the walk (the order states are first reached in), its parts with the guards each edge adds and the
    frames down to the part, and its divisions' and logs' sites."""
    __slots__ = ('node', 'variable_types', 'path', 'rank', 'edges', 'sites')

    def __init__(self, node: core.Core, env: dict, path: Uses | tuple, rank: int):
        self.node, self.variable_types, self.path, self.rank = node, env, path, rank
        self.edges: list = []  # (state, guards, frames)
        self.sites: list = []  # (denominator, its division or log, the product's brackets, the frames down to it)


class _Reach:
    """The denominator factors reached unguarded at a state, as a set of their bits (Zeros.bit), with the arrivals
    that brought them: each the bits it brought first and the path it came by, which places their warnings."""
    __slots__ = ('bits', 'arrivals')

    def __init__(self):
        self.bits = 0
        self.arrivals: list = []

    def arrive(self, bits: int, path: Uses | tuple) -> None:
        new = bits & ~self.bits
        if new:
            self.bits |= new
            self.arrivals.append((new, path))

    def path_of(self, bit: int):
        return next((path for bits, path in self.arrivals if bits & bit), None)


def written(node: core.Core) -> int:
    """A division or a log as written: its span's id, which every copy of it shares (each use of a definition copies
    its body's root, so a division at the root is one node per use), else its own id."""
    return id(node.span) if node.span is not None else id(node)


class Zeros:
    def __init__(self):
        self.bits: dict = {}    # each denominator's converted operand, by id: it and its bit
        self.denominators: dict = {}    # each denominator, by id: it and its converted operands with their bits
        self.warned: set = set()  # the divisions and logs warned at, as written (written())
        self.by_key: dict = {}  # those bits by the operands' index_keys
        self.guards: dict = {}  # each guard, by id: it and the bits of the operands it guards
        self.may_be_zero: dict = {}  # each denominator's factors that may be 0, by its id and the types it reads

    def zeros(self) -> None:
        """Each division's and log's denominators reached by some path that no guard on it guards: the denominators
        below each state (bits) flow down the walked graph in topological order, less those its edges' guards guard.
        Guards stay out of the walk's key, which would make 2^k keys for k nested `if`s, and are matched by bit masks,
        not by testing each guard against each denominator below it, which is quadratic in a chain of guarded
        divisions."""
        below: dict[int, int] = {}
        for state in self.order:  # post-order: a state's parts first
            bits = 0
            for den, _, _, _ in state.sites:
                for _, bit in self.converted(den):
                    bits |= bit
            for child, _, _ in state.edges:
                bits |= below[id(child)]
            below[id(state)] = bits
        reach: dict[int, _Reach] = {}
        for root in self.roots:
            reach.setdefault(id(root), _Reach()).arrive(below[id(root)], root.path)
        for state in self.topological():
            here = reach.get(id(state))
            if here is None:
                continue
            for site in state.sites:
                self.zero_site(state, site, here)
            for child, guards, frames in state.edges:
                mask = below[id(child)] & ~self.guarded(guards)
                if mask:
                    there = reach.setdefault(id(child), _Reach())
                    for bits, path in here.arrivals:
                        there.arrive(bits & mask, Uses.join(Uses.join(path, frames), child.node.frames))

    def topological(self):
        """The states, each after every state with an edge to it, and of those ready the one the walk reached first, so
        that a denominator reached by several uses arrives first by the use the walk took first (in reverse
        post-order the last use walked would arrive first, and the warning's notes would name it)."""
        waiting: dict[int, int] = {id(s): 0 for s in self.order}
        for state in self.order:
            for child, _, _ in state.edges:
                waiting[id(child)] += 1
        ready = [(s.rank, s) for s in self.order if waiting[id(s)] == 0]
        heapq.heapify(ready)
        while ready:
            _, state = heapq.heappop(ready)
            yield state
            for child, _, _ in state.edges:
                waiting[id(child)] -= 1
                if waiting[id(child)] == 0:
                    heapq.heappush(ready, (child.rank, child))

    def zero_site(self, state: State, site: tuple, here: _Reach) -> None:
        """The zero warning at a division or a log, at most one per division as written: for the first of its
        denominator's factors that some path reaches unguarded, at any of its sites, so the count does not depend on
        whether its guards are brackets or `if`s. Once that factor is guarded, the next one warns."""
        den, node, guards, frames = site
        if written(node) in self.warned:
            return
        candidates = here.bits & self.zero_bits(den, state.variable_types) & ~self.guarded(guards)
        if not candidates:  # a site with none costs a few operations on bits (each factor's range is memoized)
            return
        outer, current = self.path, self.current
        try:
            operand, bit = next((o, b) for o, b in self.converted(den) if b & candidates)
            self.path, self.current = Uses.join(here.path_of(bit), frames), node
            self.zero(operand, node, state.variable_types)
            self.warned.add(written(node))
        finally:
            self.path, self.current = outer, current

    def converted(self, den: core.Core) -> tuple:
        """The converted Index factors of a denominator, each with its bit, memoized per denominator, since m
        divisions sharing one denominator read them 2m times."""
        hit = self.denominators.get(id(den))
        if hit is None:
            found = tuple((f.operand, self.bit(f.operand)) for f in factors(den) if isinstance(f, core.Conv))
            hit = self.denominators[id(den)] = (den, found)
        return hit[1]

    def zero_bits(self, den: core.Core, env: dict) -> int:
        """The bits of den's converted factors whose range contains 0 (zero_range), found once for den and the types of
        the variables it reads."""
        key = (id(den), tuple(sorted((v, env[v]) for v in core.free_vars(den) & env.keys())))
        hit = self.may_be_zero.get(key)
        if hit is None:
            bits = 0
            for operand, bit in self.converted(den):
                if self.zero_range(through_powers(operand), env)[1]:
                    bits |= bit
            hit = self.may_be_zero[key] = (den, bits)
        return hit[1]

    def bit(self, operand: core.Core) -> int:
        """The operand's bit, made when first asked, and found by each of its index_keys."""
        hit = self.bits.get(id(operand))
        if hit is None:
            hit = self.bits[id(operand)] = (operand, 1 << len(self.bits))
            for key in index_keys(operand):
                self.by_key[key] = self.by_key.get(key, 0) | hit[1]
        return hit[1]

    def guarded(self, guards: tuple) -> int:
        """The bits of the operands one of `guards` guards, found by its guarded_keys."""
        out = 0
        for g in guards:
            hit = self.guards.get(id(g))
            if hit is None:
                bits = 0
                for key in guarded_keys(g):
                    bits |= self.by_key.get(key, 0)
                hit = self.guards[id(g)] = (g, bits)
            out |= hit[1]
        return out
