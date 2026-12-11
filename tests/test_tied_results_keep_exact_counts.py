"""Of results equal in α, T, R and qubits, the one whose counts are exact is kept: in every class's frontier, in a size's
own view of a frontier, and in the headlines (the ladder: α, α·cost, qubits, exact counts, T, Cliffords,
gates, content; one tie order everywhere).

The tie is decided where it first meets: inside the class of the factor or the summand that the table and the per-value
loader both read, long before the root's frontier or a headline sees the whole. A general rung: it reads only what each
result's counts claim (countsAre), never which construction made it. The class: a diagonal table beside
an interval (queue_erlang3's shape, where the per-value loader tied the table under the sum's control and took its
place), in sums and products, over tables with repeated values, zeros and distinct values, at several sizes alone and
requested together."""
import json

import pytest

import integration  # noqa: F401  (first: the tools' path, MARBLE_NATIVE)
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir
from frontier_soundness import ROOT

TABLES = ['(3, 3, 3)', '(1, 2, 3)', '(2, 0, 5)', '(1/4, 1/4, 1)']
BODIES = [
    '[i == j] * (lam * [j.1 < 2^b - 1] + [j.1 > 0] * rate[j.2])',
    '[i == j] * (3 * [j.1 < 2^b - 1] + [j.1 > 0] * rate[j.2])',
    '[i == j] * [j.1 > 0] * rate[j.2]',
    '[i.1 == j.1 + 1] * [i.2 == j.2] * rate[j.2]',
]
SIZES = [['1'], ['2'], ['4'], ['1', '2', '4']]
LAM = {'lam': '4/5'}


def report(source, sizes, consts=None):
    core = core_mlir.program(marble.check_source(source))
    text, _files, diagnostics, failed = compiler.compile(core, sizes, consts or {}, False, False, False)
    assert not failed and text, diagnostics
    return json.loads(text)


def program(body, table):
    return f'param b >= 1\nconst lam\ntable rate : Range 3 -> Value = {table}\n[| {body} | i, j : Qubits b * Range 3 |]\n'


@pytest.mark.parametrize('sizes', SIZES, ids=lambda s: 'b=' + ','.join(s))
@pytest.mark.parametrize('table', TABLES)
@pytest.mark.parametrize('body', BODIES)
def test_a_table_tied_with_the_loader_is_the_member_and_the_headline_at_every_size(body, table, sizes):
    """Each headline claims exact counts at every size it is reported at: the table construction (exact) reaches it
    wherever the per-value loader (counts bounded) ties it, so a headline never reads the loader where the table ties."""
    out = report(program(body, table), {'b': sizes}, LAM)
    heads = [m for m in out['frontier'] if m['headline']]
    assert heads
    for head in heads:
        claims = head['countsAre']
        assert claims == ['exact'] * len(claims), (head['realization'], claims)


# queue_erlang3 (evaluation row 71): its exact-count frontier points (α, T, R, qubits). The tie of the
# table and the loader under the sum's control turned them into upper bounds; each stays exact.
ERLANG_EXACT = {
    '1': [('10.60000000', 252, 22, 27), ('10.60000000', 260, 22, 25), ('10.60000000', 270, 28, 24)],
    '2': [('10.60000000', 392, 22, 32), ('10.60000000', 400, 22, 30), ('10.60000000', 410, 28, 29)],
    '4': [('10.60000000', 672, 22, 42), ('10.60000000', 680, 22, 40), ('10.60000000', 690, 28, 39)],
}


@pytest.mark.parametrize('b', sorted(ERLANG_EXACT))
def test_queue_erlang3_keeps_its_exact_count_points(b):
    core = core_mlir.program(marble.check_file(ROOT / 'eval/programs/queue_erlang3.mb'))
    text, _files, diagnostics, failed = compiler.compile(core, {'b': [b]}, LAM, False, False, False)
    assert not failed and text, diagnostics
    frontier = json.loads(text)['frontier']
    exact = {(m['alpha']['decimal'][0], int(m['t']['at'][0]), int(m['r']['at'][0]), int(m['qubits']['at'][0]))
             for m in frontier if m['countsAre'][0] == 'exact'}
    for point in ERLANG_EXACT[b]:
        assert point in exact, (point, sorted(exact))
    cost_head = next(m for m in frontier if m['headline'] in ('least α·(T + R)', 'both'))
    tied = [m for m in frontier if m['alpha']['decimal'] == cost_head['alpha']['decimal'] and
            int(m['t']['at'][0]) + int(m['r']['at'][0]) == int(cost_head['t']['at'][0]) + int(cost_head['r']['at'][0])
            and m['qubits']['at'] == cost_head['qubits']['at']]
    if any(m['countsAre'][0] == 'exact' for m in tied):
        assert cost_head['countsAre'][0] == 'exact', cost_head['realization']
