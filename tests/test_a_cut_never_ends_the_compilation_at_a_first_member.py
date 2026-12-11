"""A cut never becomes a whole refusal where a frontier keeps its first member.

Programs whose exact values are long (blocks of powers such as 2^(40·i·j), 5^(60·i·j) and test_compile_entry's
3^(100·i·j), a row's powers, powers on a diagonal): pricing a member's values, its decimal display among them, can use
the whole compilation_steps budget and is cut gracefully there (the display unfinished, a warning naming the
allowance). Keeping that member then costs its storage. The first member of a frontier is the one that keeps selection
total, so where the budget cannot pay for it after the cut, it is kept all the same and the compilation goes on: the
result the cut left (α exact, its decimal unfinished) is still given, and the cut is reported where it fell.

Held over a geometric ladder of compilation_steps (every other limit at its default), from the first budget that gives
a result to one past the full result's own steps:
- no budget is refused by a payment for keeping a member: no refusal names a site where a frontier keeps a member
  (filtering or indexing a frontier, keeping what a join hands on), whatever words lead the message (a storage charge
  refused while pricing a value is that value's refusal, "cannot price any result", and allowed);
- a budget that is refused because no result could be priced says so ("cannot price any result"), as it did before:
  the refusal is reported where it happened, not by the frontier filter that read it later.
Work, not time: the ladder is a fixed list of budgets."""
import json

import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE's extension, before marble loads one)
import marble_quantum as marble
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir

KEEPING = ('during filtering the frontier', 'during indexing the frontier', 'during keeping what a join hands on')
LADDER = [int(1000 * 1.25 ** k) for k in range(0, 34)]


def block(size, entry):
    return core_mlir.program(marble.check_source(f'[| {entry} | i, j : Range {size} |]\n'))


PROGRAMS = {
    'powers of 2, 16 x 16': block(16, '2 ^ (40 * i * j)'),
    'powers of 5, 8 x 8': block(8, '5 ^ (60 * i * j)'),
    'powers of 3, 16 x 16': block(16, '3 ^ (100 * i * j)'),
    'powers of a row, 8 x 8': block(8, '(i + 2) ^ (50 * j)'),
    'powers of 7 on a diagonal, 16': block(16, '7 ^ (30 * (i + j)) * [i == j]'),
}


def outcome(core, steps):
    budget = math.Budget()
    budget.compilation_steps = steps
    try:
        report, *_ = compiler.compile(core, {}, {}, False, False, False, budget)
        return json.loads(report), None
    except compiler.CompilerError as e:
        return None, str(e).splitlines()[0]


@pytest.mark.parametrize('name', PROGRAMS)
def test_a_cut_never_ends_the_compilation_where_a_frontier_keeps_its_first_member(name):
    core = PROGRAMS[name]
    full, _ = outcome(core, math.Budget().compilation_steps)
    assert full is not None
    first = None
    for steps in LADDER:
        report, refusal = outcome(core, steps)
        if report is not None:
            first = first or steps
            continue
        if first is None:
            continue
        assert not any(stage in refusal for stage in KEEPING), (name, steps, first, refusal)
        assert 'cannot price any result' in refusal or 'cannot normalize' in refusal, (name, steps, first, refusal)
