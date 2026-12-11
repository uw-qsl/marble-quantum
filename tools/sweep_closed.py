"""Read a sweep's closed form with its parameters and constants substituted."""

from dataclasses import dataclass

from marble_quantum._native import math

from exact_prices import NotClosed, Undecided, compare, read


@dataclass(frozen=True)
class ClosedForm:
    arena: math.ExactExpressions
    value: math.ExactExpression

    def order(self, exact_text: str) -> int | None:
        try:
            return compare(read(self.arena, exact_text), self.value)
        except (ValueError, ZeroDivisionError, math.EvaluationError):
            return None


def closed_form(text: str, sizes: dict, consts: dict) -> ClosedForm | None:
    arena = math.ExactExpressions()
    try:
        return ClosedForm(arena, read(arena, text, consts | sizes))
    except (NotClosed, ZeroDivisionError):
        return None
