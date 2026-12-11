"""Where a Python value enters MARBLE, and what it measures. A value given to `compile` or `matrix` (an input's default
too), a module's number or exact value that a body reads, and an entry of a module's list read as a table all become
their MARBLE expression here: an exact value's node (its held leaves spelled), an exact number's literal. A value
shares the nodes it reuses (`v = v + v` reads one node twice). Count its written size on its graph, so the size and
the advice agree with the reader even when writing the shared expression would repeat its nodes."""
from __future__ import annotations

from marble_quantum.diagnostics import MarbleError, refusal
from marble_quantum.limits import MAX_REPORTED_TEXT_NODES, NAME_BYTES_PER_TEXT_NODE, NUMBER_BITS_PER_TEXT_NODE
from marble_quantum.python import exact as X
from marble_quantum.python.exact_expressions import literal, value_literal
from marble_quantum.python.values import exact_rational
from marble_quantum.syntax import ast as A


def entered(value, where: str, budget, span=None, *, index: bool = False) -> A.Expr:
    """An exact value (an Exact, or an exact number: an int, a Fraction or a finite Decimal; the caller has refused
    anything else) as the MARBLE expression written for it: an exact number an Index literal where `index` (an integer
    the caller has checked), else a Value literal. A smaller value_size limit is checked before writing."""
    if isinstance(value, X.Exact):
        node = value.node
        if node is None:
            raise MarbleError('usage', f'the value {where} has no MARBLE spelling to write in the program', span)
    else:
        q = exact_rational(value, budget, span)
        node = literal(q) if index else value_literal(q, span=span)
    if budget.value_size < budget.text_size:
        size = written_size(node)
        require_value_size(size, budget, span, where)
    return node


def require_value_size(size: int, budget, at, where: str = '') -> None:
    limit = budget.value_size
    if size <= limit:
        return
    from marble_quantum._native.math import budget_advice
    advice = budget_advice('value_size', limit, str(size))
    value = f'the value {where}' if where else 'this exact value'
    raise refusal('py.value-size', 'value_size', size, limit, f'reading {value} needs at least {size} nodes. {advice}', at)


def written_size(node, *, payload: bool = False) -> int:
    """The nodes of `node`'s text (a tree: a shared node is written at each use), counted on its graph and capped at
    the largest reportable count. A text budget also counts large literals and names."""
    tree: dict = {}
    for n in A.postorder(node, tree):
        own = 1
        # The printer leaves the left operand of a run bare. The formula reader makes one node for the run.
        if isinstance(n, A.BinOp) and n.op in ('+', '*') and isinstance(n.left, A.BinOp) and n.left.op == n.op:
            own = 0
        if isinstance(n, (A.Num, A.Dec)) and n.value < 0:
            own += 1
        if payload:
            if isinstance(n, (A.Num, A.Dec)):
                own += (n.value.numerator.bit_length() // NUMBER_BITS_PER_TEXT_NODE
                        + n.value.denominator.bit_length() // NUMBER_BITS_PER_TEXT_NODE)
            elif isinstance(n, A.Name):
                own += len(n.name.encode()) // NAME_BYTES_PER_TEXT_NODE
        tree[id(n)] = min(MAX_REPORTED_TEXT_NODES, own + sum(tree[id(c)] for c in A.children(n)))
    return tree[id(node)]
