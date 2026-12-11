"""A circuit written for a frontier member names that member.

Lowering marks each frontier circuit `frontier k` before the report exists, k the member's place in the report's
frontier (the headlines first). The report then decides which members it lists (one excluded at every size is left
out; of two shown alike, one), so it gives each circuit the place of the member listed for it. A mark that names no
member, or another member, pairs a circuit with the wrong α in every check that reads the two together.

The anchored complications are the cases: at L = 2 twelve of them hold the same unpriced member twice. Each is one
compile and no simulation of more than one column, so the whole file is a few seconds."""
import json

import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import test_anchored_complications as A
import test_meter_guard as G
from frontier_soundness import count_differences
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

HEADLINES = ('least α', 'least cost', 'both')


@pytest.mark.parametrize('case', A.CASES, ids=[A.case_name(*c) for c in A.CASES])
def test_each_frontier_circuit_names_its_member(case):
    prog = A.F.marble.check_source(A.program(*case))
    text, _, _ = compiler.simulate_columns(core_mlir.program(prog), {'L': ['2']}, {}, [0], frontier='⟨')
    report = json.loads(text)
    frontier = report['frontier']
    for circuit in report.get('circuits') or []:
        mark = circuit['headline']
        if mark.startswith('frontier '):
            place = int(mark.split()[1])
            assert 0 <= place < len(frontier), (mark, len(frontier))
        else:
            assert mark in HEADLINES, mark
            places = [k for k, member in enumerate(frontier) if member['headline'] == mark]
            assert len(places) == 1, (mark, places)
            place = places[0]
        member, k = frontier[place], circuit['target']
        if circuit['refusal'] is not None or circuit['file'] is None:
            continue  # no circuit written: nothing of it to hold against the member
        claim = member['countsAre'][k]
        assert claim != 'unknown', (mark, member['realization'])
        differences = count_differences(member, k, circuit, claim)
        assert not differences, (mark, member['realization'], differences)


@pytest.mark.parametrize('case', A.CASES, ids=[A.case_name(*c) for c in A.CASES])
def test_no_member_is_listed_beside_a_twin_that_covers_its_prices(case):
    """At the default budget twelve of these cases hold one unpriced realization twice (a route not decided at the
    size): the copy that says nothing more is not listed, and each headline is on one member
    (tests/test_meter_guard.py's rule, which its ladders try under cuts)."""
    prog = A.F.marble.check_source(A.program(*case))
    report = json.loads(compiler.compile(core_mlir.program(prog), {'L': ['2']}, {}, False, False, False, None)[0])
    G.assert_listed_once_with_its_headlines(report)
