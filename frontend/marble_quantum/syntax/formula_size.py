"""A formula of the core term as marble_math's formula text, under the text budget: a text has no sharing, so a
formula's text is its tree, which its graph of n nodes can make 2^n. Its size is counted on the graph before the text
is built, and a text past the budget is error[too-large] at the formula."""
from __future__ import annotations

import json
import re
from fractions import Fraction

from marble_quantum._native import math
from marble_quantum.diagnostics import MarbleError, refusal
from marble_quantum.limits import MAX_REPORTED_TEXT_NODES, NAME_BYTES_PER_TEXT_NODE, NUMBER_BITS_PER_TEXT_NODE
from marble_quantum.syntax import core as C
from marble_quantum.syntax import formula_shapes, formula_text
from marble_quantum.syntax.traversal import Stack
from marble_quantum.types.sizes import size_text

_RUNS = ('+', '*')


def _leaves(size) -> int:
    """The leaves of a size's text (its names and numbers): each prints a node of the formula's text at least."""
    return len(re.findall(r'[A-Za-z_][A-Za-z0-9_]*|\d+', size_text(size)))


def _axes(e: C.Core, types: dict) -> tuple[dict, set]:
    """Each variable's axes, the fewest a type gives its name: from `types`, and every binder in e's graph; and the
    names those binders bind."""
    out = {name: len(formula_shapes.extents(t)) for name, t in types.items()}
    bound: set[str] = set()
    seen: set[int] = set()
    stack = [e]
    while stack:
        n = stack.pop()
        node_id = id(n)
        if node_id in seen:
            continue
        seen.add(node_id)
        if isinstance(n, C.BINDERS):
            k = len(formula_shapes.extents(n.rtype))
            out[n.var] = min(out.get(n.var, k), k)
            bound.add(n.var)
        stack.extend(C.children(n))
    return out, bound


def _name(name: str) -> int:
    """The nodes a name counts in marble_math's text sizes (TextSize.cpp): one, and one for each whole 8 bytes."""
    return 1 + len(name.encode()) // NAME_BYTES_PER_TEXT_NODE


def _number(value) -> int:
    """The nodes past its own a number counts: the whole 64-bit words of its numerator's and its denominator's bits."""
    value = Fraction(value)
    return (abs(value.numerator).bit_length() // NUMBER_BITS_PER_TEXT_NODE
            + value.denominator.bit_length() // NUMBER_BITS_PER_TEXT_NODE)


def _signed_leaf(n: C.Core, memo: dict) -> tuple[C.Core, int]:
    """The first visible operand under negations, with their combined sign."""
    pending = Stack()
    while id(n) not in memo:
        match n:
            case C.Conv(operand):
                child, sign = operand, 1
            case _ if isinstance(n, C.BINDERS) and not formula_shapes.extents(n.rtype):
                child, sign = n.body, 1
            case C.INeg(operand) | C.VNeg(operand):
                child, sign = operand, -1
            case _:
                memo[id(n)] = n, 1
                break
        pending.append((n, sign))
        n = child
    leaf, sign = memo[id(n)]
    while pending:
        node, factor = pending.pop()
        sign *= factor
        memo[id(node)] = leaf, sign
    return leaf, sign


def _parts(n: C.Core, run, axes: dict, bound: set, signed: dict) -> tuple[int, list]:
    """n's own nodes in its text as marble_math's reader makes them, and its parts with the run each continues: a
    conversion makes none (it is invisible), nor a bracket (its condition is the node), nor a + or * in a run of its
    operation, nor a tuple in a tuple or a lookup (the reader makes one node for each run and each list); a projection
    is the component it selects, one node where that is a variable's axis; a variable over k axes is written by them, a
    tuple of k; a binder writes its extents' leaves at each use. A name or a literal counts a node more for each
    whole word, as marble_math's count does (a long name is printed at each use), except a variable a binder of the
    formula binds, which is printed by its binder's depth; every variable of a name some binder binds counts so, a
    lower bound where a name is bound inside and free outside. Every other operation costs one node plus its children."""
    def name(x: str) -> int:
        return 1 if x in bound else _name(x)
    match n:
        case C.Proj(operand, index):
            part, left = formula_shapes.select(operand, index)
            if left:
                return (name(part.name) if isinstance(part, C.Var) else 1), []
            return 0, [(part, run)]
        case C.Conv(operand):
            return 0, [(operand, run)]
        case C.Bracket(cond):
            return 0, [(cond, None)]
        case C.IBin(op) | C.VBin(op) if op in _RUNS:
            return int(run != op), [(n.left, op), (n.right, op)]
        case C.Tuple(items):
            return int(run != 'tuple'), [(c, 'tuple') for c in items]
        case C.ILookup(table, index) | C.VLookup(table, index):
            return _name(table), [(index, 'tuple')]
        case C.Var(variable):
            count = axes.get(variable, 1)
            if count > 1:
                return count * name(variable) + int(run != 'tuple'), []
            return name(variable), []
        case C.Param(symbol) | C.Const(symbol):
            return _name(symbol), []
        case C.IntLit(value) | C.DecLit(value):
            return 1 + (value < 0) + _number(value), []
        case C.INeg() | C.VNeg():
            x, sign = _signed_leaf(n, signed)
            if isinstance(x, (C.IntLit, C.DecLit)):
                return 1 + (sign * x.value < 0) + _number(x.value), []
        case _ if isinstance(n, C.BINDERS):
            sizes = formula_shapes.extents(n.rtype)
            return (1 + sum(_leaves(s) for s in sizes), [(n.body, None)]) if sizes else (0, [(n.body, run)])
        case _:
            pass
    return 1, [(c, None) for c in C.children(n)]


def _size(e: C.Core, types: dict) -> tuple[int, int]:
    """A lower bound on the nodes of e's text as marble_math counts them (TextSize.cpp): the nodes its reader makes
    (FormulaParse.cpp), and a name's and a literal's words, counted on e's graph, each node once for each run it may
    continue, bounded by the largest reportable usage; and e's distinct nodes. marble_math refuses a text past the text
    budget, so a lower bound refuses only what marble_math would, and bounds the text built: each node prints a few
    characters, a word's 8 or 20 more (counting leaves alone would pass unary chains of millions of nodes, and would
    count what a projection discards)."""
    axes, bound = _axes(e, types)
    memo: dict = {}
    signed: dict = {}
    nodes: set[int] = set()
    stack = [(e, None, None)]
    while stack:
        n, run, measured = stack.pop()
        node_id = id(n)
        key = node_id, run
        if key in memo:
            continue
        if measured is None:
            own, parts = _parts(n, run, axes, bound, signed)
            if parts:
                stack.append((n, run, (own, parts)))
                for child, child_run in parts:
                    stack.append((child, child_run, None))
                continue
        else:
            own, parts = measured
        nodes.add(node_id)
        for child, child_run in parts:
            own += memo[id(child), child_run]
        memo[key] = min(MAX_REPORTED_TEXT_NODES, own)
    return memo[(id(e), None)], len(nodes)


def _too_large(e: C.Core, tree: int, dag: int, limit: int) -> MarbleError:
    return refusal('fe.text', 'text_size', tree, limit, f'the text of this formula would be a tree of at least {tree} nodes '
                   f'on {dag} distinct ones, past the text_size limit ({limit})', e)


def read_formula(arena, e: C.Core, types: dict | None = None, budget=None) -> math.Formula:
    """Read e into a marble_math arena. Formula text has no sharing: one past the text
    budget is error[too-large] at e, decided on e's graph before the text is built (_size), and by the
    reader, which also limits each value it builds."""
    budget = budget if budget is not None else math.Budget()
    limit = budget.text_size
    tree, dag = _size(e, types or {})
    if tree > limit:
        raise _too_large(e, tree, dag, limit)
    text = formula_text.text(e, types)
    read = math.parse_formula(arena, text, budget)
    if isinstance(read, math.Error) and read.code == math.ErrorCode.budget_exceeded:
        raise refusal('fe.text-read', read.resource or 'text_size', read.used, read.allowed if read.allowed is not None else limit,
                      f'marble_math refuses to read the text of this formula: {read.message}', e, from_math=True)
    if not isinstance(read, math.Formula):
        raise RuntimeError(f'marble_math does not read the formula {text!r}: {read}')
    return read


def formula(arena, e: C.Core, types: dict | None = None, budget=None) -> str:
    """The quoted formula text as marble_math prints it."""
    return json.dumps(str(read_formula(arena, e, types, budget)), ensure_ascii=False)
