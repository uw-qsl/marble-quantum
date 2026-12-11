"""A target's facts do not depend on the order of the targets: every corpus program compiled at its target sizes in
order and with each parameter's sizes reversed, the frontier the same set of results and each result's values at each
point the same (α, the counts, lo, hi, the ratio). Pricing and certification work size by size (Pricing.cpp: "pricing
more sizes changes nothing here"), and a size where a route does not apply keeps none of its values, whatever its
index: the Fermi-Hubbard torus's diagonalization needs L a power of 2, so at L = 3 its results have no α, lo or hi,
first or last. A certificate that took the first target's placeholder (α 0 where the route does not apply) would bound
σ₁ by 0 there; no test had a route inapplicable at the first target."""
import json
import re
from pathlib import Path

import pytest

import corpus_compile as C
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ('alpha', 't', 'r', 'qubits', 'gates', 'alphaCost')


def by_point(prog, sizes: dict, values: dict, explore: bool = False, *, program: str) -> dict:
    """The compilation at the product of `sizes` (each parameter's, in the order given): each result's values by
    point."""
    text, _, _, _ = compiler.compile(core_mlir.program(prog), {p: [str(v) for v in s] for p, s in sizes.items()},
                                     values, False, explore, False)
    report = json.loads(text)
    out = {}
    for member in report['frontier']:
        for k, target in enumerate(report['targets']):
            point = tuple(sorted(target.items()))
            reason = member['excludedAtSize'][k] if 'excludedAtSize' in member else None
            if reason:
                assert all(member[f]['at'][k] == 'unknown' for f in ('alpha', 't', 'r', 'qubits', 'lo'))
                if program == 'L16':
                    # Each 1D element touches the left end, the right end, both, or neither.
                    n = int(target['N'])
                    classes = {(i == 0, i + 1 == n) for i in range(n)}
                    match = re.search(r'classes⟨(\d+) classes', member['realization'])
                    assert match and int(match[1]) != len(classes), (target, member['realization'], reason)
                else:
                    # The two Hubbard networks use a binary side register, and stars needs four sites per axis.
                    assert program == 'L18' and {'stars', 'diagonalization'} & set(member['parts']), (target, member, reason)
                    side = int(target['L'])
                    assert side & (side - 1) or ('stars' in member['parts'] and side < 4)

            out[member['realization'], point] = (
                tuple(member[f]['decimal' if f == 'alpha' else 'at'][k] for f in FIELDS)
                + (reason, member['lo']['ball'][k], member['hi']['ball'][k], member['ratio']['low'][k],
                   member['ratio']['high'][k]))
    return out


def target_sizes(name: str) -> dict[str, list]:
    """Each parameter's sizes over the program's target points, each once, in the order of the points."""
    points = C.target_points(name)
    return {p: list(dict.fromkeys(point[p] for point in points)) for p in sorted(points[0])}


# The programs with an order of targets to change: a program of fixed sizes alone, or whose sizes are one point, has
# one target (test_one_target_is_a_program_of_one_point holds the others to it).
ORDERED = [name for name in C.names() if any(len(s) > 1 for s in target_sizes(name).values())]


def test_one_target_is_a_program_of_one_point():
    for name in sorted(set(C.names()) - set(ORDERED)):
        assert len(C.target_points(name)) == 1, name


@pytest.mark.corpus
@pytest.mark.parametrize('name', ORDERED)
def test_a_corpus_programs_facts_do_not_depend_on_the_targets_order(name):
    sizes = target_sizes(name)
    prog, values, explore = C.checked(name), C.consts(name), C.exploratory(name)
    forward = by_point(prog, sizes, values, explore, program=name)
    backward = by_point(prog, {p: list(reversed(s)) for p, s in sizes.items()}, values, explore, program=name)
    assert forward == backward


def test_a_route_inapplicable_at_the_first_target_keeps_no_values_there():
    """The Fermi-Hubbard torus at L = 3 and 4, in both orders: its diagonalization results (the diagonalization needs L
    a power of 2) have no α, lo or hi at L = 3, and the anchored one has its α, 40, at L = 4."""
    ledger = json.loads((ROOT / 'eval' / 'expected.json').read_text())
    entry = next(p for r in ledger['runs'] for p in r['programs'] if p['file'].endswith('hubbard_torus_majorana.mb'))
    prog = marble.check_file(ROOT / 'eval' / entry['file'])
    for order in ([3, 4], [4, 3]):
        values = by_point(prog, {'L': order}, entry.get('consts') or {}, program='L18')
        diagonalizations = {(r, p): v for (r, p), v in values.items() if r.startswith('(diagonalization')}
        assert diagonalizations, order
        for (realization, point), v in diagonalizations.items():
            alpha, reason, lo, hi = v[0], *v[len(FIELDS):len(FIELDS) + 3]
            if point == (('L', '3'),):
                assert reason and 'power of two' in reason
                assert (alpha, lo, hi) == ('unknown', 'unknown', 'unknown'), (order, realization, v)
        anchored = next(v for (r, p), v in diagonalizations.items() if 'anchored' in r and p == (('L', '4'),))
        assert anchored[0] == '40.00000000', (order, anchored)
