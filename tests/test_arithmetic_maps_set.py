"""The generated program set of the arithmetic constructions (tools/generate_arithmetic_maps_set.py): the file is what
the generator makes, every program in it is a program, and every family has programs in it. The set is the identity
gate of the rewrite of gather, tight gather, exclusive shifts, map with fibres and map into the circuit vocabulary:
`tools/compare_builds.py diff arithmetic_maps` against the base's build changes no circuit and no count."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))

import generate_arithmetic_maps_set as G  # noqa: E402


def test_the_file_is_what_the_generator_makes():
    assert G.OUT.is_file(), 'run tools/generate_arithmetic_maps_set.py'
    assert json.loads(G.OUT.read_text()) == json.loads(json.dumps(G.build(), ensure_ascii=False))


def test_every_family_has_programs_of_the_repository_and_generated_ones():
    names = [p['name'] for p in json.loads(G.OUT.read_text())['programs']]
    for family in G.FAMILIES:
        assert any(n.startswith(f'route:{family}/') for n in names), family
        assert any(n.startswith(f'generated:{family}/') for n in names), family
    assert any(n.startswith('lookup_map:') for n in names)
    assert len(names) == len(set(names))


def test_the_sizes_and_consts_of_a_program_are_read_from_it():
    points, consts = G.headers('# @sizes n=1; n=2 m=3\n# @consts v=-1/2 w=3/4\nparam n >= 1\n')
    assert points == [{'n': 1}, {'n': 2, 'm': 3}]
    assert consts == {'v': '-1/2', 'w': '3/4'}
    assert G.smallest_sizes('param n >= 3\nparam m\n') == [{'n': 3, 'm': 1}, {'n': 4, 'm': 2}, {'n': 5, 'm': 3}]
    assert G.constants('const v\nconst a, b\n') == ['a', 'b', 'v']


def test_every_generated_program_is_a_program():
    marble = pytest.importorskip('marble_quantum')
    for entry in json.loads(G.OUT.read_text())['programs']:
        if 'source' in entry:
            marble.check_source(entry['source'])  # raises where it does not parse or check


def test_no_program_of_the_set_is_a_compiler_fault(tmp_path):
    """The class of fault found on the first run of exclusive shifts (a form read a sliced register through the
    reader that knows only whole registers): every program of the set, at its smallest size, compiles or is refused,
    never a compiler fault."""
    pytest.importorskip('marble_quantum')
    import compare_builds as CB  # noqa: E402
    spec = json.loads(G.OUT.read_text())
    for program in spec['programs']:
        program['sizes'] = program['sizes'][:1]
    result = CB.run(spec, tmp_path / 'set.json', None, ROOT, 4, '')
    faults = [(r['program'], r['message'][:200]) for r in result['records'] if r['outcome'] == 'fault']
    assert not faults, faults


def test_the_forms_of_the_arithmetic_constructions_read_operands_through_the_builder():
    """The builder's wires() and value() cut slices, join lists, read fresh registers and a repeat's binder; the
    operand reader under it reads only whole registers and numbers."""
    forms = (ROOT / 'compiler/lib/Construct/StepFormsArithmeticMaps.cpp').read_text()
    assert 'reader().wires(' not in forms and 'reader().value(' not in forms


def test_a_selected_header_keeps_its_facts_and_its_record_text(tmp_path):
    """The class of the lost certificates: an exclusive shift (offered by selection) is certified as the leaf it was
    (sigma_1, an isometry and a co-isometry: tight at ratio 1) and its record reads `exclusive shifts⟨N pieces⟩`."""
    pytest.importorskip('marble_quantum')
    import compare_builds as CB  # noqa: E402
    spec = json.loads(G.OUT.read_text())
    spec['programs'] = [p for p in spec['programs'] if p['name'] == 'route:exclusive_shifts/size_product']
    for program in spec['programs']:
        program['sizes'] = program['sizes'][:1]
    assert spec['programs']
    result = CB.run(spec, tmp_path / 'set.json', None, ROOT, 1, '')
    head = result['records'][0]['report']['frontier'][0]
    assert head['realization'] == 'exclusive shifts⟨2 pieces⟩'
    assert head['verdicts']['tight']['verdict'] == ['yes'], head['verdicts']
