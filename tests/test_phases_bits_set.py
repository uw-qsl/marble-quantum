"""The generated set of the phases-bits constructions (tools/compare_builds/phases_bits.json): every program is a
well-formed source of the language, and each family of the six is exercised at small sizes (circuits written) and at
parametric sizes (priced only). The identity of the written circuits and of the records with the base is compared by
`tools/compare_builds.py run tools/compare_builds/phases_bits.json` on the base and on this tree, then `diff` (circuits
byte for byte, records equal by value): the set is the family sets' form of CONS-C."""
import json
from pathlib import Path

import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

SET = json.loads((Path(__file__).resolve().parents[1] / 'tools/compare_builds/phases_bits.json').read_text())
FAMILIES = ('affine', 'phase-polynomial', 'bit-exponential', 'bit-product', 'diagonal-bit-product', 'walsh-sum')
# The realization each family's construction reports (its family and name).
REALIZATION = {'affine': 'diagonal⟨phase⟩', 'phase-polynomial': 'diagonal⟨phase polynomial⟩',
               'bit-exponential': 'diagonal⟨bit product⟩', 'bit-product': 'product over bits⟨',
               'diagonal-bit-product': 'diagonal⟨bit product⟩', 'walsh-sum': 'diagonal⟨Walsh sum⟩'}


def is_generated(program) -> bool:
    return program['name'].rsplit(':', 1)[-1].startswith('g')


def test_every_family_is_in_the_set_written_and_priced():
    names = [p['name'] for p in SET['programs']]
    assert len(names) == len(set(names))
    for family in FAMILIES:
        # The numbered programs come written and priced; the g programs (generated shapes) are written only.
        written = [p for p in SET['programs']
                   if p['name'].startswith(f'phases-bits:{family}:') and p['lower'] and not is_generated(p)]
        priced = [p for p in SET['programs'] if p['name'].startswith(f'phases-bits:{family}:') and not p['lower']]
        assert len(written) >= 4 and len(written) == len(priced), family
        assert all(p['lower'] for p in SET['programs'] if is_generated(p))


@pytest.mark.parametrize('program', SET['programs'], ids=lambda p: p['name'])
def test_each_program_is_a_source_of_the_language(program):
    marble.check_source(program['source'])


def realizations(program, size: int) -> list[str]:
    """The realizations on the frontier of the program at the size (its one parameter), its consts at their values."""
    core = core_mlir.program(marble.check_source(program['source']))
    parameter = next(iter(program['sizes'][0]))
    text, *_ = compiler.compile(core, {parameter: [str(size)]}, dict(program['consts']), False, False, False)
    return [member['realization'] for member in json.loads(text)['frontier']]


@pytest.mark.parametrize('family', FAMILIES)
def test_each_family_reaches_its_construction(family):
    """A family set whose programs never reach the family's construction checks nothing of it (e.g. the four
    first walsh-sum programs reached Walsh-Hadamard, a product over bits and a diagonal bit product, never the Walsh
    sum): at least four of the family's written programs have the construction on their frontier at n = 3."""
    written = [p for p in SET['programs'] if p['name'].startswith(f'phases-bits:{family}:') and p['lower']]
    reaching = [p['name'] for p in written
                if any(REALIZATION[family] in r for r in realizations(p, 3))]
    assert len(reaching) >= 4, (family, reaching)


def test_padded_registers_are_in_the_set():
    """The headers pad on their input (written on the output, a padded register's projection reads zeros and a tuple's
    phases come out wrong; a set with only Qubits n would miss it): the families that read a padded register have a
    written program on a Range N, and the phase polynomial one on a tuple of components."""
    for family in ('affine', 'phase-polynomial', 'bit-exponential'):
        assert any(p['lower'] and p['name'].startswith(f'phases-bits:{family}:') and ': Range N' in p['source']
                   for p in SET['programs']), family
    assert any(p['lower'] and 'Range N * Range N' in p['source'] for p in SET['programs'])


def test_registers_of_several_components_have_components_of_different_extents():
    """A phase polynomial that puts its phases on the components in the register's order, the last component first, gets
    wrong signs; a tuple Range N * Range N hides it, since the order cannot show in equal widths: the set has written
    phase polynomials on two and three components whose extents differ."""
    shapes = [p['source'].split(' : ')[-1].split(' |]')[0] for p in SET['programs']
               if p['lower'] and p['name'].startswith('phases-bits:phase-polynomial:g')]
    assert len([s for s in shapes if len(set(s.split(' * '))) == len(s.split(' * ')) and s.count('*') >= 1]) >= 4, shapes
