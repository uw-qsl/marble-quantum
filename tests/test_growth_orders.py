"""Work counted in steps does not grow with a value where it is flat, grows no worse where it grows, and stops
where and why it stops. For each valued family of tools/growth_families.py (a literal exponent k, the value M of
an extent, or a parameter m in an exponent: a source of O(log x) symbols in its value x), each member is compiled
(lowering off) and its outcome kept: its steps where it compiled to a frontier, else why it stopped (refused, with the
refusal; failed or no frontier; past tools/growth.py's ceiling of steps). Steps are counted work, never time.

tests/ledger/growth_orders.tsv records each family flat (its growth order, the slope of log(steps) on log(x) over the
members' upper half, tools/growth_targets.order, at most FLAT: polylog over the members), growing, or stopping (its
first member stops, for the reason the row's `stop` names), with the fault it shows (tests/ledger/faults.tsv), and:

  a flat family that grows fails (a regression), and so does a growing one that has become flat (an improvement: its
  row is updated, with the order measured);
  a family whose steps grow worse than the baseline's (tools/growth/baseline-main.json) at the same members fails, by
  tools/growth.py's own rule (growth.worse_order: an order more than ORDER_SLACK above the baseline's, with the top
  count more than TOP_SLACK times the baseline's): linear growth turned quadratic shows, not only flat turned growing;
  a member that compiled in the baseline and now stops fails, and so does a stopping family whose first member now
  compiles, or stops for another reason.

The default run measures SLICE, a few families of each kind at a few members each (a few seconds). MARBLE_LONG=1
measures every family of the ledger at every member the baseline compiled, and its first member that stopped there in
the compile (the endpoint: agree with the baseline's refusal, or compile if the ledger records new reach; ignore an
endpoint the baseline stopped in lowering or by the hang guard, since this measures compilation without a clock), each
family a test (about eight CPU-minutes; split it with tools/pytest_shard.py):

    MARBLE_LONG=1 PYTHONPATH=tools .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_growth_orders.py

tools/growth.py check runs the same families with lowering too and compares every stage with the baseline."""
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

import expected_failures as E
import growth
import growth_families
import growth_targets
import work_measure

ROOT = Path(__file__).resolve().parent.parent

LEDGER = E.LEDGERS / 'growth_orders.tsv'
FAULTS = E.LEDGERS / 'faults.tsv'
BASELINE = ROOT / 'tools' / 'growth' / 'baseline-main.json'
LONG = os.environ.get('MARBLE_LONG') == '1'
FLAT = 0.25  # the growth targets' bound for polylog in the value (tools/growth/targets.json: "order at most 0.25")
PAST_THE_CEILING = 'past the ceiling'
# The default run's families and members: flat on an efficient route (a phase folded, a constant base), by a fallback
# (a negative exponent), with a symbolic exponent and with a literal coefficient's number in an exponent; growing from
# a literal power written out, from a sum of powers and from a symbolic exponent read at its value.
SLICE = {
    'power_of_phase_folded': (64, 1024, 16384),
    'power_of_constant_phase': (64, 1024, 16384),
    'negative_power': (64, 1024, 16384),
    'power_of_index_plus_one_symbolic': (64, 1024, 16384),
    'power_of_index_plus_one': (4096, 8192, 16384),
    'sum_of_powers_on_diagonal': (16384, 65536, 262144),  # past the exponents written out, where it grows
    'power_of_three_to_the_index_folded': (16384, 131072, 1048576),
    'sum_of_powers_on_diagonal_symbolic': (1024, 4096, 16384),
    # the fused sum on a literal extent, real and complex: its components' values enumerated
    'fused_sum_on_literal_extent': (512, 2048, 8192),
    'fused_sum_of_complex_vectors_on_literal_extent': (512, 2048, 8192),
}


@dataclass(frozen=True)
class Measured:
    """A member's compile: its steps (also past the ceiling), and why it stopped ('' where it compiled); its work
    (tests/work_measure.py: the compiler's count in the measure build) is what the ledger's order reads, its steps what
    the ceiling and the baseline's counts read."""
    steps: int | None
    stop: str = ''
    work: int | None = None


def stop_reason(text: str) -> str:
    """A stop as the ledger and the baseline are compared by: `past the ceiling`, or `refused: ` and the first
    diagnostic's words, without its place, what follows ` (`, and the numbers of the case (N)."""
    if text.startswith(PAST_THE_CEILING):
        return PAST_THE_CEILING
    words = text.split(': error: ', 1)[-1].splitlines()[0].split(' (')[0] if text else ''
    return 'refused: ' + re.sub(r'\d+', 'N', words).strip()[:120]


def baseline_stop(text: str) -> str | None:
    """A baseline member's stop as stop_reason reads it, where the compile stopped it (not lowering, not the hang
    guard); else None."""
    if text.startswith(('lowering', 'HANG')) or 'lowering steps' in text:
        return None
    return stop_reason(text.removeprefix('error: '))


def measure(family: dict, x: int) -> Measured:
    source = dict(family['members'])[x]
    point = growth_families.point_of(family, x)
    try:
        text, _, diagnostics, failed = compiler.compile(core_mlir.program(marble.check_source(source)),
                                                        {p: [str(v)] for p, v in point.items()}, {}, False, False,
                                                        False)
    except compiler.CompilerError as err:  # read as the sweep's child records it (tools/growth.py): its first 200
        return Measured(None, stop_reason(str(err)[:200]))
    except marble.diagnostics.MarbleError as err:  # the front end's refusal of the source (a text past value_size)
        return Measured(None, stop_reason(f'{type(err).__name__}: {str(err)[:200]}'))
    report = json.loads(text)
    counted = report['work']['steps']
    if failed or not report['frontier']:
        return Measured(counted, stop_reason((diagnostics or 'no frontier')[:200]), work_measure.work(report))
    return Measured(counted, PAST_THE_CEILING if counted > growth.CEILING else '', work_measure.work(report))


def ledger() -> dict[str, dict]:
    return {row['family']: row for row in E.read_rows(LEDGER)}


def baseline(name: str) -> dict:
    return json.loads(BASELINE.read_text())['families'][name]


def members(name: str, through: str) -> tuple[list[int], tuple[int, str] | None]:
    """The default slice, or the baseline ladder with any recorded gain at its first refused member."""
    if not LONG:
        return list(SLICE[name]), None
    family = baseline(name)
    compiled = [m['x'] for m in family['members'] if 'stop' not in m]
    stopped = next((m for m in family['members'] if 'stop' in m), None)
    reason = baseline_stop(stopped['stop']) if stopped else None
    if reason and (through == 'all' or (through.isdecimal() and stopped['x'] <= int(through))):
        compiled.append(stopped['x'])
        return compiled, None
    return compiled, (stopped['x'], reason) if reason else None


NAMES = sorted(ledger()) if LONG else sorted(SLICE)


@pytest.mark.parametrize('name', NAMES)
def test_a_familys_work_grows_with_its_value_only_where_and_as_the_ledger_says(name):
    family, row = growth_families.families()[name], ledger()[name]
    axis = family['axis']
    if row['growth'] == 'stops':
        first = family['members'][0][0]
        now = measure(family, first)
        assert now.stop, f'{name} compiles its first member {axis}={first} now ({now.steps} steps); record its growth'
        assert now.stop == row['stop'], f'{name} stops at {axis}={first} for another reason: {now.stop}, not ' \
                                        f'{row["stop"]}'
        return
    compiled, endpoint = members(name, row['compiled to'])
    if LONG and len(compiled) < 2:
        # The baseline's ladder ends after one member (the sweep stops a family where lowering passes its ceiling): one
        # member has no order, so the compile is measured here on the family's own first members, which need no
        # lowering, and the row is held to that order like any other.
        compiled, endpoint = [x for x, _ in family['members'][:3]], None
    measured = [(x, measure(family, x)) for x in compiled]
    shown = f"steps {', '.join(f'{m.steps} at {axis}={x}' + (f' ({m.stop})' if m.stop else '') for x, m in measured)}"
    stopped = [(x, m.stop) for x, m in measured if m.stop]
    assert not stopped, f'{name} stops at a member the baseline compiled: {stopped}; {shown}'
    counts = [(x, m.work) for x, m in measured]
    order = growth_targets.order(counts)
    shown += f': order {order}'
    if row['growth'] == 'flat':
        assert order <= FLAT, f'{name} grows with {axis} where it was flat: {shown}'
    else:
        assert order > FLAT, (f'{name} no longer grows with {axis} ({row["fault"]}): {shown}; record it flat in '
                              f'{LEDGER.name}')
    base = {m['x']: m['compile'] for m in baseline(name)['members'] if 'stop' not in m}
    comparable = [(x, m.steps) for x, m in measured if x in base]
    worse = growth.worse_order([(x, base[x]) for x, _ in comparable], comparable, 'compile')
    assert not worse, f'{name}: compile steps {worse.replace("k^", axis + "^")}; {shown}'
    if endpoint is not None:
        x, reason = endpoint
        now = measure(family, x)
        assert now.stop, (f'{name} compiles {axis}={x}, where the baseline stopped ({reason}): {now.steps} steps; '
                          f'its reach grew: update the baseline')
        assert now.stop == reason, f'{name} stops at {axis}={x} for another reason: {now.stop}, not {reason}'


def test_the_ledger_records_every_valued_family_and_no_other():
    table = growth_families.families()
    assert sorted(ledger()) == sorted(name for name, family in table.items() if family['valued'])
    assert set(SLICE) <= set(ledger())


def test_the_slice_measures_members_the_baseline_compiled():
    for name, xs in SLICE.items():
        compiled = {m['x'] for m in baseline(name)['members'] if 'stop' not in m}
        assert set(xs) <= compiled, (name, sorted(set(xs) - compiled))


def test_each_row_is_flat_or_names_a_known_fault_and_a_stopping_row_its_stop():
    faults = {row['fault'] for row in E.read_rows(FAULTS)}
    for name, row in ledger().items():
        assert row['growth'] in ('flat', 'grows', 'stops'), row
        assert (row['fault'] == '-') == (row['growth'] == 'flat'), row
        assert row['fault'] == '-' or row['fault'] in faults, row
        assert (row['stop'] != '-') == (row['growth'] == 'stops'), row
        if row['growth'] == 'stops':
            first = baseline(name)['members'][0]
            assert 'stop' in first and baseline_stop(first['stop']) == row['stop'], (row, first.get('stop'))


def test_a_stop_is_read_without_its_place_and_numbers():
    assert stop_reason('past the ceiling: 5298016 compile steps') == PAST_THE_CEILING
    text = '<program>:3:1: error: cannot normalize: a polynomial has 100001 terms, more than 100000 nodes (the budget)'
    assert stop_reason(text) == 'refused: cannot normalize: a polynomial has N terms, more than N nodes'
    assert stop_reason(text + '\n<program>:1:1: error: no construction builds the piece') == stop_reason(text)
    assert baseline_stop('error: CompilerError: ' + text) == stop_reason(text)
    assert baseline_stop('past the ceiling: 4762098 lowering steps') is None
    assert baseline_stop('HANG: killed after 600 s') is None and baseline_stop('lowering: refused: x') is None


def test_a_worse_order_at_the_same_members_is_caught_and_a_flat_slope_is_not():
    base = [(x, 1000 * x) for x in (64, 128, 256, 512)]
    assert 'grows as k^2.0' in growth.worse_order(base, [(x, 1000 * x * x // 64) for x, _ in base], 'compile')
    assert growth.worse_order(base, [(x, 1100 * x) for x, _ in base], 'compile') == ''  # the same order, a bit more
    assert growth.worse_order(base, [(x, 3000) for x, _ in base], 'compile') == ''      # better
