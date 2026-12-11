"""Sizes with ceilings can share argument polynomials."""

import pytest

from helpers import LINEAR, steps
from marble_quantum.types.size import Size


def shared_ceilings(depth):
    n = Size.parameter("n")
    left, right = Size.bits_atom(n), Size.bits_atom(n + 1)
    for _ in range(depth):
        shared = left + right
        left, right = Size.bits_atom(shared + 2), Size.bits_atom(shared + 3)
    return left + right


@pytest.mark.parametrize("question", ["free parameters", "evaluate"])
def test_walks_visit_shared_ceiling_arguments_once(question):
    value = 2 ** 100

    def answer(depth):
        left, right = (value - 1).bit_length(), value.bit_length()
        for _ in range(depth):
            shared = left + right
            left, right = (shared + 1).bit_length(), (shared + 2).bit_length()
        return left + right

    def measured(depth):
        size = shared_ceilings(depth)
        if question == "free parameters":
            run, expected = size.free_parameters, frozenset({"n"})
        else:
            run, expected = lambda: size.value_at({"n": value}), answer(depth)

        def checked():
            assert run() == expected

        return steps(checked)

    assert measured(12) <= LINEAR * measured(6)
