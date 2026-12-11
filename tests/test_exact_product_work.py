"""A product's cancellation of a value times its reciprocal (math/lib/ExactExpr.cpp, nary: s·(1/s) is 1) finds each
quotient's denominator in one index of the product's factors, read once per product and charged to the meter. A product
of k closed factors and k quotients whose denominators are not among them, built one factor at a time, then costs the
product's own copying: k factors read at each of k steps, k². A scan of the product for each quotient's denominator,
repeated after every cancellation and not charged, would take 2.8 s at k = 1600 against 0.1 s, cubic in the measure
build's count (tests/work_measure.py), while the meter's steps stayed linear."""
import growth
from marble_quantum._native import math as M
from marble_quantum._native import measure

QUADRATIC = 2.1  # k², within LINEAR_WORK_ORDER's slack (tests/test_bracket_signs_work.py)


def work(k):
    """The work of building the product, as tests/work_measure.py reads it: the compiler's count in the measure build,
    else the meter's steps."""
    x = M.ExactExpressions()
    start = measure.count()
    pi = x.pi()
    p = x.number(1)
    for j in range(k):
        p = p * (pi + x.number(j + 1))
        p = p * (x.number(1) / (pi + x.number(j + 1 + 10 * k)))
    return measure.count() - start if measure.counts() else x.work_spent


def test_a_product_with_quotients_costs_its_own_copying():
    """Its order is at most k²'s (a scan per quotient makes it about k³ in the measure build's count), and its work
    is counted: it rises with k."""
    ladder = [100, 200, 400, 800]
    works = [work(k) for k in ladder]
    assert all(a < b for a, b in zip(works, works[1:])), works
    assert growth.order(list(zip(ladder, works))) <= QUADRATIC, works
