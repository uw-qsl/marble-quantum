"""Exploration saturates on a pin that closes a factor. The witness [i.2 = 0]·(i.1 + i.2)·[i.1 < 1] on i : Range N *
Range 2, j : Range 1 (the zero matrix) takes 32,987 steps and saturates at 4,261 exploration nodes; where exploration
does not saturate it grows without end (past 15 GB at 22,447 steps, stopped by the memory net). Its sibling spelled (i.1
+ i.2 + 3) is of the same class (it passes 2.6 GB, or finishes at 195,029 steps and 12,611 nodes). Leaving out any one
of the exploration rules bracket complement, bracket signs, scale split or merging makes every case of the family
saturate below 2,300 nodes. The cause: a class came to hold a flat sum S and S + Z, Z a group of summands whose value is
0 and that nothing had proved 0, and like terms, common scale and merging then published S + 2Z, S + 3Z, ... without
end.

The class: a product with pins on tuple components and a factor that closes at them to 0, 1, 2 or 3, beside a bracket
on the other component; tuple ranges of two and three values; the column a vector or a tuple; every exploration rule
on, and each of the four rules above left out.

The property, in the meter's steps: under exploration_nodes = 6,000 and compilation_steps = 400,000 (stated
requirements: the exploration of a two-row zero matrix or one-entry matrix must close well inside them; the budget
also keeps a failing run's memory bounded) the compile finishes, its exploration saturates (fewer nodes than the budget:
no early stop) and it publishes a frontier. The fault is caught by the nodes: an exploration that does not saturate
stops at the node budget, whatever the steps. The steps count what the compile keeps on top of its work, selection's
kept realizations among it (about five steps for each pair a sum's or product's join keeps): the family's largest case
(two pins on Range N * Range 2, closed to 1, every rule on) takes 294,769 steps, 116,274 of them selection's kept
realizations, against 178,495 when they were not counted, so the 200,000 the work alone was held to is 400,000 now. At
16 operations a word kept, 400,000 steps pay for at most 25.6 million words (205 MB) of what a failing run keeps.
Measured with `python test_pin_closing_work.py`, which prints each case's steps and nodes.
"""
import json
import sys

import pytest


NODES = 6000
STEPS = 400_000
RULES_OFF = [None, 'bracket complement', 'bracket signs', 'scale split', 'merging']
CLOSED = {'to 0': '(i.1 + i.2)', 'to 1': '(i.1 + i.2 + 1)', 'to 3': '(i.1 + i.2 + 3)', 'to 2': '(2 + i.1 * i.2)'}
SHAPES = {
    'vector, Range N * Range 2': ('[i.2 == 0] * {f} * [i.1 < 1]', 'i : Range N * Range 2, j : Range 1', 'N >= 1', 1),
    'vector, Range N * Range 3': ('[i.2 == 0] * {f} * [i.1 < 1]', 'i : Range N * Range 3, j : Range 1', 'N >= 1', 1),
    'square, Range N * Range 2': ('[i.2 == 0] * {f} * [i.1 < 1]', 'i, j : Range N * Range 2', 'N >= 3', 3),
    'two pins, Range N * Range 2': ('[i.1 == j.1] * [i.2 == 0] * {f} * [i.1 < 2]', 'i, j : Range N * Range 2',
                                    'N >= 3', 3),
    'two pins, Range N * Range 3': ('[i.1 == j.1] * [i.2 == 0] * {f} * [i.1 < 1]', 'i, j : Range N * Range 3',
                                    'N >= 1', 1),
}


def budget(**knobs):
    """A Budget with the knobs given, the rest at their defaults."""
    from marble_quantum._native import math
    b = math.Budget()
    for name, value in knobs.items():
        setattr(b, name, value)
    return b


def compile_work(shape, closed, rule_off):
    import marble_quantum as marble
    from marble_quantum._native import compiler
    from marble_quantum.syntax import core_mlir
    body, binders, domain, least = SHAPES[shape]
    src = f'param {domain}\n[| {body.format(f=CLOSED[closed])} | {binders} |]\n'
    core = core_mlir.program(marble.check_source(src))
    text, _, diagnostics, failed = compiler.compile(core, {'N': [str(least)]}, {}, False, False, False,
                                                    budget=budget(exploration_nodes=NODES, compilation_steps=STEPS),
                                                    without_rules=[rule_off] if rule_off else [])
    report = json.loads(text)
    return report, failed, diagnostics


CASES = [(s, c, r) for s in SHAPES for c in CLOSED for r in RULES_OFF]


@pytest.mark.parametrize('shape, closed, rule_off', CASES,
                         ids=[f'{s} | closes {c} | {"all rules" if r is None else r + " off"}' for s, c, r in CASES])
def test_exploration_saturates_on_a_pin_that_closes_a_factor(shape, closed, rule_off):
    report, failed, diagnostics = compile_work(shape, closed, rule_off)
    assert not failed, diagnostics
    work = report['work']
    assert work['nodes'] < NODES, (shape, closed, rule_off, work)
    assert work['steps'] <= STEPS and report['frontier'], (shape, closed, rule_off, work)


# The same class with no factor that closes (found by the tuple family of test_review_pin_reading.py, 2 of 1,500
# programs past 2.5 GB within 5 s): pins on tuple components beside an order
# bracket across the components, under the same budgets (the largest, [i == (j.1, 0)] * [i.1 <= j.2] on
# Range N * Range 3, takes 57,505 steps).
ACROSS_PINS = ['[i == (j.1, 0)]', '[i.2 == 0] * [i.1 == (j.1 - 1) mod N]', '[i.1 == j.1] * [i.2 == 0]', '[i.1 == j.1]']
ACROSS_ORDERS = ['[i.1 < j.2]', '[j.1 < i.2]', '[i.1 <= j.2]']
ACROSS = [(p, o, b) for p in ACROSS_PINS for o in ACROSS_ORDERS for b in (2, 3)]


def compile_across(pins, order, b, rule_off=None):
    import marble_quantum as marble
    from marble_quantum._native import compiler
    from marble_quantum.syntax import core_mlir
    src = f'param N >= 2\n[| (0 - 1) * {pins} * {order} | i, j : Range N * Range {b} |]\n'
    core = core_mlir.program(marble.check_source(src))
    text, _, diagnostics, failed = compiler.compile(core, {'N': ['2', '3']}, {}, False, False, False,
                                                    budget=budget(exploration_nodes=NODES, compilation_steps=STEPS),
                                                    without_rules=[rule_off] if rule_off else [])
    return json.loads(text), failed, diagnostics


@pytest.mark.parametrize('pins, order, b', ACROSS, ids=[f'{p} * {o} on Range N * Range {b}' for p, o, b in ACROSS])
def test_exploration_saturates_on_tuple_pins_beside_an_order_across_components(pins, order, b):
    report, failed, diagnostics = compile_across(pins, order, b)
    assert not failed, diagnostics
    assert report['work']['nodes'] < NODES and report['work']['steps'] <= STEPS and report['frontier'], report['work']


if __name__ == '__main__':  # measure: each member's steps and nodes, or its refusal
    for shape, closed, rule_off in CASES:
        try:
            report, failed, diagnostics = compile_work(shape, closed, rule_off)
            w = report['work']
            print(f'{shape} | {closed} | {rule_off}: steps {w["steps"]} nodes {w["nodes"]} failed {failed}', flush=True)
        except Exception as err:
            print(f'{shape} | {closed} | {rule_off}: refused {str(err)[:120]}', flush=True)
    for pins, order, b in ACROSS:
        try:
            report, failed, diagnostics = compile_across(pins, order, b)
            w = report['work']
            print(f'{pins} * {order} | Range {b}: steps {w["steps"]} nodes {w["nodes"]} failed {failed}', flush=True)
        except Exception as err:
            print(f'{pins} * {order} | Range {b}: refused {str(err)[:120]}', flush=True)
