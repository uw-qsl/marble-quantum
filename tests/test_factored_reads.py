"""Which axes a sum of products, or a product of common-modulus phases, reads: the answer of the canonical form,
found in work linear in the number of factors Parameters join the degree argument as further
unknowns; a tie of leading degrees is decided by the tied summands' leading coefficients; only where those cancel
exactly does the exact expansion decide."""
import random
import re

import pytest

from growth_targets import order
from marble_quantum._native import math
from test_math_formula import Program


FACTOR_COUNTS = (8, 16, 32, 64, 128, 256)
LINEAR_ORDER = 1.1


def product(count, parameter="", sign="+"):
    return " * ".join(f"($x {sign} {offset}{parameter})" for offset in range(1, count + 1))


def shifted(count):
    """(x + 2)...(x + count + 1): the same leading degree as product(count), the same leading coefficient."""
    return " * ".join(f"($x + {offset + 1})" for offset in range(1, count + 1))


@pytest.mark.parametrize("expression", [
    lambda count: product(count),
    lambda count: product(count, " + N"),
    lambda count: f"phase($y + {product(count, ' + M')}, N)",
    lambda count: f"{product(count)} + {product(count, sign='-')} + $y",
    lambda count: f"{product(count)} - 2 * {product(count, sign='-')} + $y",
    lambda count: f"{product(count, ' + N')} + {product(count, ' + N', '-')} + $y",
    lambda count: f"$y + {product(count)} + {shifted(count)}",
    lambda count: f"phase($y + {product(count, ' + N')}, N)",
    lambda count: f"$y + " + " * ".join(f"($x + $y + {offset})" for offset in range(1, count + 1)),
], ids=["plain", "parameter", "phase-parameter", "sum-tie", "difference-tie", "parameter-tie", "shifted-tie",
        "phase-modulus-parameter", "two-variable-factors"])
def test_reading_factored_axes_takes_linear_work(expression):
    work = []
    for count in FACTOR_COUNTS:
        program = Program("M >= 1, N >= 1")
        formula = program.read(expression(count))
        before = program.ctx.work_spent
        assert {name for name, _ in math.reads(program.ctx, formula, program.scope)} == (
            {"x", "y"} if "$y" in expression(count) else {"x"}
        )
        work.append((count, program.ctx.work_spent - before))
        if len(work) >= 4:
            # Detect a regression before giving the expanding implementation longer inputs.
            assert order(work) <= LINEAR_ORDER, work


@pytest.mark.parametrize(("expression", "expected"), [
    ("($x + N) * ($x - N) - ($x * $x)", set()),
    ("($x + 1) * ($x + 2) - ($x + 2) * $x", {"x"}),
    ("phase(($x + N) * N, N) * phase(-$x, N)", {"x"}),
    ("phase(N * $x, N)", {"x"}),
    ("phase(N * $x, N) * phase(-N * $x, N)", set()),
    ("($x + (N div 2)) * ($x + 1) + ($x - (N div 2)) * ($x - 1)", {"x"}),
    ("($x + [$x < $y]) * ($x + 1)", {"x", "y"}),
    ("($x + M) * (1 - [M == 2]) * [M == 2]", set()),
    ("($x * $y + $x + 1) * ($x + 1) - ($x * $y + $x + $x + 2) * ($x + 2)", {"x", "y"}),
])
def test_cancellation_and_nonpolynomial_neighbors(expression, expected):
    program = Program("M >= 1, N >= 1")
    assert {name for name, _ in math.reads(program.ctx, program.read(expression), program.scope)} == expected


@pytest.mark.parametrize("form", ["polynomial", "phase", "phase product", "phase cancellation"])
def test_factored_axes_match_the_canonical_form(form):
    rng = random.Random(0)
    factors = [
        "$x", "$y", "$x + 1", "$x - 1", "$y + 2", "$x - $y", "$x + $y", "2 * $y - 5",
        "$y - $y", "2", "-2", "[$x == $y]", "$x + N", "$y + (N div 2)", "N",
    ]
    for trial in range(300):
        a, b = (" * ".join(f"({factor})" for factor in rng.choices(factors, k=rng.randint(2, 6)))
                for _ in range(2))
        c = rng.choice(factors)
        expression = {
            "polynomial": f"({a}) - ({b}) + ({c})",
            "phase": f"phase(({a}) - ({b}) + ({c}), N)",
            "phase product": f"phase({a}, N) * phase(-({b}), N) * phase({c}, N)",
            "phase cancellation": f"phase({a}, N) * phase(-({a}) + ({c}), N)",
        }[form]
        program = Program("M >= 1, N >= 1")
        formula = program.read(expression)
        actual = {name for name, _ in math.reads(program.ctx, formula, program.scope)}
        canonical = program.canonical(formula)
        expected = set(re.findall(r"\$(x|y)\b", canonical))
        assert actual == expected, (trial, expression, canonical)


@pytest.mark.parametrize(("inverse", "modulus", "equal"), [("-", "N", True), ("", "N", False),
                                                          ("-", "N + 1", False)])
def test_phase_units_need_opposite_exponents_at_the_same_modulus(inverse, modulus, equal):
    program = Program("M >= 1, N >= 1")
    written = " * ".join(f"($x + M + {offset})" for offset in range(1, 9))
    unit = program.read(f"phase({written}, N) * phase({inverse}({written}), {modulus})")
    assert program.equal(unit, program.read("1")) == equal


def test_a_tie_that_cancels_exactly_keeps_the_exact_answer():
    # (x+1)...(x+k) - (x+2)...(x+k+1): the leading coefficients cancel, so the degree argument cannot decide; the
    # exact expansion does (polynomial identity testing, no deterministic polynomial algorithm known).
    # The next degree survives (-k x^(k-1)), so x is read; the work is the expansion's own, at most quadratic in k.
    work = []
    for count in FACTOR_COUNTS[:5]:
        program = Program("M >= 1, N >= 1")
        formula = program.read(f"$y + {product(count)} - {shifted(count)}")
        before = program.ctx.work_spent
        assert {name for name, _ in math.reads(program.ctx, formula, program.scope)} == {"x", "y"}
        work.append((count, program.ctx.work_spent - before))
    assert order(work) <= 2.2, work


def _linear(rng):
    terms = []
    for variable in rng.sample(["$x", "$y", "$z"], rng.randint(1, 2)):
        coefficient = rng.choice([1, 1, 2, -1, 3])
        terms.append(variable if coefficient == 1 else f"{coefficient} * {variable}")
    constant = rng.choice([0, 1, 2, -1, "N", "M"])
    if constant:
        terms.append(str(constant))
    return "(" + " + ".join(terms) + ")"


def _polynomial(rng):
    summands = [" * ".join(_linear(rng) for _ in range(rng.randint(1, 4))) for _ in range(rng.randint(1, 3))]
    if rng.random() < 0.3:  # an exact cancellation of the first summand
        summands.append("-(" + summands[0] + ")")
    if rng.random() < 0.3:
        summands.append(rng.choice(["1", "N", "2 * N"]))
    return " + ".join(summands)


def test_products_of_linear_sums_read_what_the_canonical_form_reads():
    # A differential: 1,200 random products of sums, phases and products of common-modulus phases.
    rng = random.Random(1)
    for trial in range(1200):
        kind = rng.random()
        if kind < 0.5:
            text = _polynomial(rng)
        elif kind < 0.8:
            text = f"phase({_polynomial(rng)}, N)"
        else:
            text = " * ".join(f"phase({_polynomial(rng)}, N)" for _ in range(rng.randint(2, 3)))
        program = Program("M >= 1, N >= 1")
        program.scope["z"] = program.scope["x"]
        formula = program.read(text)
        actual = {name for name, _ in math.reads(program.ctx, formula, program.scope)}
        expected = set(re.findall(r"\$(x|y|z)\b", program.canonical(formula)))
        assert actual == expected, (trial, text)
