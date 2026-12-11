"""Counts are numbers or carry refusals that name their limiting budget.

The closed-form multiplier needs little work to tally its adders. Check the whole
compilation at fractions of its work and at consecutive budgets around the first
that reports all counts. The Fourier tally still walks an orbit, so its sweep
must reach a stop below the least work that counts its gates. Every stop names
the budget to raise and the stage it fell in; which stage that is moves with
the program's work. Every budget is derived from the build under test.
"""
import json
import re
from decimal import Decimal

import pytest

from selection_coverage import stage_step_limits
import native_override  # noqa: F401  (MARBLE_NATIVE first)
import marble_quantum as marble
from marble_quantum._native import compiler, math as M
from marble_quantum.compiler_errors import is_compiler_fault
from marble_quantum.syntax import core_mlir

REMEDY = re.compile(r'Raise \w+ to at least \d+|beyond the maximum setting')
# a stop's place: "during STAGE", a stage of the compilation and not the whole of it (test_a_stop_names_its_stage)
STAGE = re.compile(r' during (?!compilation\b)\w')
NO_STAGE = ' during compilation'
METER_STOP = ' would pass '  # a warning that reports the work meter's stop, which has a place
MULTIPLIER = native_override._ROOT / 'tests' / 'int64_limits' / 'multiplier-wide-unit.mb'
MULTIPLIER_HEAD = 'map⟨· k mod M⟩'
WIDTHS = [2 ** 13, 2 ** 14, 2 ** 15]
SHARES = 16
# Z_N's transform at N = K·2^n, K a prime whose order of 2 (5·10^8 + 3) passes n: the tally walks n classes
ODD_PART = 1000000007
TRANSFORM = (f'param n\n[| phase(i * j, {ODD_PART} * 2^n) / sqrt({ODD_PART} * 2^n) '
             f'| i, j : Range ({ODD_PART} * 2^n) |]')
TRANSFORM_HEAD = 'fourier⟨Z_N⟩'
PRICING_REMEDY = 'Raise compilation_steps'
ATTEMPT_REMEDY = 'Raise attempt_steps'
TRANSFORM_WIDTH = 100000
BELOW = 64  # the budgets scanned under the least work that prices a program


def outcome(core: str, sizes: dict, budget: M.Budget):
    """('priced', the report), or ('refused', the message) of a refusal that names the budget to raise; a compiler
    fault, a refusal with no remedy, or a head with unknown counts and no budget named fails."""
    where = (sizes, budget.compilation_steps)
    try:
        text, _, _, failed = compiler.compile(core, sizes, {}, False, False, False, budget)
    except compiler.CompilerError as e:
        message = str(e)
        assert not is_compiler_fault(message), (where, message.splitlines()[0])
        assert REMEDY.search(message), (where, message.splitlines()[0])
        return 'refused', message
    assert not failed
    report = json.loads(text)
    head = report['frontier'][0]
    counts = [head[count]['at'][0] for count in ('t', 'r', 'qubits', 'gates')]
    if 'unknown' in counts:  # past a budget: the report names the one to raise
        assert any(REMEDY.search(w['message']) for w in report['warnings']), (where, report['warnings'])
    else:
        assert all(c.isdigit() for c in counts), (where, counts)
        assert head['alpha']['at'][0] != 'unknown'
        decimal = head['alpha']['decimal'][0]
        if decimal == 'unknown':
            assert head['alphaCost']['at'][0] != 'unknown'
            assert any(w['code'] == 'pricing' and PRICING_REMEDY in w['message'] for w in report['warnings']), (
                where, report['warnings'])
        else:
            assert Decimal(decimal) == 1, (where, decimal)
    return 'priced', report


def priced_with_room(core: str, sizes: dict, head: str) -> int:
    """The work the compilation spends with room, its head `head` (the premise)."""
    kind, report = outcome(core, sizes, M.Budget())
    assert kind == 'priced' and report['frontier'][0]['realization'] == head, report['frontier'][0]['realization']
    return report['work']['steps']


@pytest.mark.parametrize('width', WIDTHS)
def test_the_multiplier_at_every_nearby_allowance_is_priced_or_refused(width):
    core = core_mlir.program(marble.check_file(MULTIPLIER))
    sizes = {'n': [str(width)]}
    spent = priced_with_room(core, sizes, MULTIPLIER_HEAD)
    for share in range(1, SHARES + 1):
        outcome(core, sizes, M.Budget(**stage_step_limits(max(1, spent * share // SHARES))))
    cuts = compilation_cuts_next_to_the_least_that_counts(core, sizes, MULTIPLIER_HEAD)
    assert cuts, f'n = {width}: no nearby budget stopped the compilation before the counts were available'


def names_its_stage(message: str) -> bool:
    return bool(STAGE.search(message)) and NO_STAGE not in message


def compilation_cuts_next_to_the_least_that_counts(core: str, sizes: dict, head: str) -> list[str]:
    """Find the reasons a compilation lacked gate counts just below its first successful allowance: each a refusal
    or a warning that names the budget to raise and the stage it stopped in."""
    def at(work):
        return outcome(core, sizes, M.Budget(**stage_step_limits(work)))

    def counted(kind, detail):
        return kind == 'priced' and detail['frontier'][0]['gates']['at'][0] != 'unknown'

    refused, priced = 0, priced_with_room(core, sizes, head)
    assert counted(*at(priced))
    while priced - refused > 1:
        middle = (refused + priced) // 2
        if counted(*at(middle)):
            priced = middle
        else:
            refused = middle
    stopped = []
    for work in range(max(1, priced - BELOW), priced + 1):
        kind, detail = at(work)
        stops = [detail] if kind == 'refused' else [
            warning['message'] for warning in detail['warnings'] if METER_STOP in warning['message']]
        assert all(names_its_stage(stop) for stop in stops), (work, stops)
        if kind == 'refused' and PRICING_REMEDY in detail:
            stopped.append(detail)
        if kind == 'priced' and not counted(kind, detail):
            if detail['frontier'][0]['realization'] != head:
                # The head's own search stopped (stage_step_limits gives a search half the work) and a fallback stands
                # in, valid under a reported cut: the head is absent and the report names the setting.
                assert all(member['realization'] != head for member in detail['frontier']), (work, detail['frontier'])
                assert any(ATTEMPT_REMEDY in warning['message'] for warning in detail['warnings']), (
                    work, detail['warnings'])
                continue
            messages = [warning['message'] for warning in detail['warnings'] if PRICING_REMEDY in warning['message']]
            if messages:
                # α is still given, and is 1 where its decimal is: its value, not its text (at this size the exact
                # layer writes it as x·(1/x), x = √K·√(2^n))
                alpha = detail['frontier'][0]['alpha']
                assert alpha['at'][0] != 'unknown', (work, alpha)
                assert alpha['decimal'][0] == 'unknown' or Decimal(alpha['decimal'][0]) == 1, (work, alpha)
                stopped.extend(messages)
    return stopped


def test_the_transform_next_to_the_least_work_that_prices_it_is_priced_or_refused():
    core = core_mlir.program(marble.check_source(TRANSFORM))
    cuts = compilation_cuts_next_to_the_least_that_counts(core, {'n': [str(TRANSFORM_WIDTH)]}, TRANSFORM_HEAD)
    assert cuts, 'no nearby budget stopped the compilation before the counts were available'
