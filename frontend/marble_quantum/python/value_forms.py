"""Read the form of a Python input's expression once per shared node. An integer power requires a natural exponent,
proved from the form or from its exact value at the given sizes. The checker decides table powers on the program's
domain through its own core reading."""
from __future__ import annotations

from dataclasses import dataclass

from marble_quantum.syntax import ast as A


@dataclass(frozen=True)
class Form:
    value: bool          # certainly MARBLE's type Value
    integer: bool        # integer arithmetic of names and literals that Python keeps an int
    nonnegative: bool    # such an integer, certainly at least 0 (a power by it is an int)
    closed: bool         # no name in it


class Forms:
    """Each node's form, read once a node across every value (values share the nodes of the inputs they read), each
    after its operands. A Size is a nonnegative integer, a Number a Value, and any other name an integer. `decide(exponent, form)` says whether an integer exponent whose
    form does not show it is at least 0 is so exactly."""

    def __init__(self, numbers: frozenset, sizes: frozenset, decide):
        self.numbers, self.sizes, self.decide = numbers, sizes, decide
        self.known: dict = {}       # id(node) -> (node, its Form)

    def at_least_zero(self, exponent) -> bool:
        """Whether an integer exponent is at least 0: by its form, else as `decide` decides it exactly."""
        form = self.of(exponent)
        return form.nonnegative or self.decide(exponent, form)

    def of(self, node) -> Form:
        for n in A.postorder(node, self.known):
            self.known[id(n)] = (n, self._form(n, [self.known[id(c)][1] for c in A.children(n)]))
        return self.known[id(node)][1]

    def _form(self, n, kids) -> Form:
        if isinstance(n, (A.Dec, A.ImLit, A.PiLit)):
            return Form(True, False, False, True)
        if isinstance(n, A.Name):
            number = n.name in self.numbers
            return Form(number, not number, n.name in self.sizes, False)
        if isinstance(n, A.Num):
            return Form(False, True, True, True)
        closed = all(k.closed for k in kids)
        if isinstance(n, A.Builtin) or (isinstance(n, A.BinOp) and n.op == '/'):
            return Form(True, False, False, closed)
        value, integer = any(k.value for k in kids), all(k.integer for k in kids)
        if isinstance(n, A.Neg):
            return Form(value, integer, False, closed)
        if isinstance(n, A.BinOp) and n.op == '^':
            base = kids[0]
            integer = integer and self.at_least_zero(n.right)
            return Form(value, integer, integer and base.nonnegative, closed)
        if isinstance(n, A.BinOp) and n.op in ('+', '*', '-'):
            return Form(value, integer, integer and n.op != '-' and all(k.nonnegative for k in kids), closed)
        if isinstance(n, A.BinOp) and n.op in ('div', 'mod', 'xor', '&', '>>', '<<'):
            return Form(value, integer, False, closed)
        return Form(False, False, False, closed)


def exactly_at_least_zero(closed, budget=None) -> bool:
    """Whether a closed number expression's exact value is a rational at least 0. A decision past the budget is
    refused, located at the expression and naming the budget."""
    from marble_quantum._native.math import EvaluationError
    from marble_quantum.python.exact_expressions import native_of, new_arena
    from marble_quantum.semantics.exact_evaluation import raise_evaluation_error
    try:
        value = native_of(closed, new_arena(budget)).rational()
    except EvaluationError as error:
        raise_evaluation_error(error, closed)
    return value is not None and value >= 0
