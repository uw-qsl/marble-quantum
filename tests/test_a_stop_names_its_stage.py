"""A budget's stop says which stage of the compilation it fell in.

A stop's text ends "... during STAGE (`a rule or a construction`) at target ...": the narrowest work site in force
(math::MeterSite) at the charge that passed the budget. The whole compilation's own site reads "during compilation",
which tells a user nothing about where the work went. Were exploration, selection and lowering to have sites only
inside a rule's attempt, a construction's match and a size's pricing, their work between those (a class keyed
again, two frontiers joined, a headline chosen) would read "during compilation": over 24 shares of each quick program's
work, 3,274 of 5,999 stops did. Each stage of the pipeline has a site of its own (Pipeline.cpp).

Each program of the corpus, and of the quick comparison set's own list, is compiled with room at its first size, and
then at each of SHARES shares of the work that took: every refusal and every warning that names a place names a
stage. The budgets are derived from the build under test; nothing here is a count measured on one build.

The shares are 7 budgets of a program's work. A charge that returns its refusal without reporting it (as
Queries::answered does) shows only at a budget that ends on that charge, and there as a compiler fault "during
compilation": a stage that failed and wrote no error. Found 10 Dec 2026 in the reading of a phase by its value, at 6
of the 528 budgets of `rule:side cut`, one of them a share on one build and none on another. So each program whose
whole work is at most EVERY_STEP steps is also cut at every step, and so is every spelling of a phase the phase tests
compile (with the fault, 14 of those 193 programs showed it).
"""
import json

import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import compare_builds_sets as sets
import marble_quantum as marble
from marble_quantum._native import compiler, math as M
from marble_quantum.syntax import core_mlir
from selection_coverage import stage_step_limits
import test_a_phase_is_read_by_its_value as phases
import test_an_exponential_with_a_real_part_and_a_turn as exponentials

SHARES = 8
# A size of this test, stated and not measured: it bounds the test's time. Which programs fall under it is the build's.
EVERY_STEP = 600
QUICK = sets.load('quick')
# the corpus, and the quick set's own programs but the ones written to be refused before any work is charged
JOBS = {job['name']: job
        for job in sets.resolve({'programs': [p for p in QUICK['programs'] if not p['name'].startswith('refusal:')],
                                 'parts': ['corpus']})}
NO_STAGE = ' during compilation'
# Each turn of the phase tests in each of its spellings, and each exponential with a real part and a turn: the programs
# that reach the reading of a phase by its value. Not lowered, which bounds the test's time.
SPELLINGS = ['phase({e}, {m})', *phases.SPELLINGS.values()]
PHASES = {turn: [(phases.program(turn, spelling), sizes) for spelling in SPELLINGS]
          for turn, (_, _, _, sizes) in phases.TURNS.items()}
PHASES |= {case: [(phases.QUBITS.format(entry), {'n': 6}) for entry in spellings]
           for case, (_, spellings) in exponentials.CASES.items()}


def messages_at(core, job, budget):
    """Every text the compile gives a user: its refusal, or its report's warnings; and the report's work."""
    size = {name: [value] for name, value in job['sizes'][0].items()}
    try:
        text, _, _, _ = compiler.compile(core, size, job['consts'], False, False, job['lower'], budget)
    except compiler.CompilerError as refusal:
        return [str(refusal)], None
    report = json.loads(text)
    return [warning['message'] for warning in report.get('warnings', [])], report['work']['steps']


@pytest.mark.parametrize('name', JOBS)
def test_every_stop_within_a_share_of_the_work_names_its_stage(name):
    job = JOBS[name]
    core = core_mlir.program(sets.program(job['file'], job['source']))
    with_room, spent = messages_at(core, job, M.Budget())
    assert not any(NO_STAGE in message for message in with_room), with_room
    if spent is None:  # refused with room, by a limit of its own: no share of its work to cut it at
        return
    for share in range(1, SHARES):
        work = max(1, spent * share // SHARES)
        messages, _ = messages_at(core, job, M.Budget(**stage_step_limits(work)))
        unplaced = [message for message in messages if NO_STAGE in message]
        assert not unplaced, (work, unplaced[0])


def unplaced_at_every_step(core, job):
    """The stops that name no stage, each with the budgets it showed at, over every budget up to the program's work."""
    _, spent = messages_at(core, job, M.Budget())
    unplaced = {}
    for work in range(1, (spent or 0) + 1):
        messages, _ = messages_at(core, job, M.Budget(**stage_step_limits(work)))
        for message in messages:
            if NO_STAGE in message:
                unplaced.setdefault(message.split('\n')[0], []).append(work)
    return [(works, message) for message, works in unplaced.items()]


@pytest.mark.parametrize('name', JOBS)
def test_a_small_program_cut_at_every_step_names_its_stage(name):
    job = JOBS[name]
    core = core_mlir.program(sets.program(job['file'], job['source']))
    _, spent = messages_at(core, job, M.Budget())
    if spent is None or spent > EVERY_STEP:  # refused with room, or too much work to cut at every step
        return
    assert not unplaced_at_every_step(core, job)


@pytest.mark.parametrize('turn', PHASES)
def test_every_spelling_of_a_phase_cut_at_every_step_names_its_stage(turn):
    unplaced = {}
    for source, sizes in PHASES[turn]:
        job = {'sizes': [{name: str(value) for name, value in sizes.items()}], 'consts': {}, 'lower': False}
        if found := unplaced_at_every_step(core_mlir.program(marble.check_source(source)), job):
            unplaced[source] = found
    assert not unplaced
