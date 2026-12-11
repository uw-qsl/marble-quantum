"""The transforms-bases constructions written through the vocabulary's verbs give the circuits and counts the base's
writers gave: for each generated program (transforms_bases_cases.py) every circuit's realization, α, counts and both
files' digests equal the base's, recorded in programs/transforms-bases/base.json by capture_transforms_bases.py on the
base tree. A program the base could not compile must still fail to compile, the same way."""
import json
import pathlib

import pytest

import transforms_bases_cases as cases

BASE = pathlib.Path(__file__).parent / 'programs' / 'transforms-bases' / 'base.json'
FAMILIES = ('characters', 'fourier', 'symbol', 'dense', 'fused', 'orthogonal', 'compression')


def base():
    if not BASE.is_file():
        pytest.skip(f'{BASE.name} is captured on the base tree (tests/capture_transforms_bases.py): not captured yet')
    return json.loads(BASE.read_text())


@pytest.mark.parametrize('family', FAMILIES)
def test_the_family_writes_the_base_circuits(family):
    recorded = base()
    wanted = [(f'{f} / {name}', text, params) for f, name, text, params in cases.cases() if f == family]
    assert wanted, family
    for key, text, params in wanted:
        assert key in recorded, f'{key} is not in the base snapshot: capture it again'
        assert cases.snapshot_of(text, params) == recorded[key], key


def test_every_family_has_programs():
    assert {family for family, *_ in cases.cases()} == set(FAMILIES)


# the realization of a frontier member that IS the family's header (not a program the header sits inside)
HEADERS = {'symbol': lambda r: r.startswith('symbol⟨'),
           'fused core': lambda r: r.startswith('fused sum⟨') and 'orthogonal' not in r,
           'orthogonal sum': lambda r: r.startswith('fused sum⟨orthogonal'),
           'compression': lambda r: r.startswith('compression⟨')}


@pytest.mark.parametrize('header', HEADERS)
def test_at_least_four_programs_realize_the_header(header):
    reached = [key for key, snapshot in base().items()
               if any(HEADERS[header](member['realization']) for member in snapshot.get('frontier', []))]
    assert len(reached) >= 4, (header, reached)


def test_a_circulant_symbol_on_2_to_the_n_codes_counts_its_register_as_n_qubits():
    """The class of the width fault: the register of 2^n codes is n qubits however many steps the circuit has (a Fourier
    transform's statement of it holds for the steps after it), never `w(2^n)`, in every symbol program."""
    import json

    from marble_quantum._native import compiler
    seen = 0
    for family, name, text, params in cases.cases():
        if family != 'symbol' or not params or 'n' not in params[0]:
            continue
        core = cases.core_mlir.program(cases.marble.check_source(text))
        raw, _, _, failed = compiler.compile(core, {'n': [str(p['n']) for p in params]}, {}, frontier='⟨')
        assert not failed, name
        for member in json.loads(raw)['frontier']:
            if member['realization'].startswith('symbol⟨'):
                seen += 1
                assert member['qubits']['expression'] == '1 + n', (name, member['qubits']['expression'])
    assert seen >= 4


def test_every_producer_of_a_selected_header_passes_the_matrix_type():
    """The class of the null-type fault: the step list reads a selected header's choices from the matrix's type, so a
    producer that hands selectedLeaf a typeless `normalize::Term{}` crashes as soon as that header is written in the
    verbs (FusedCore and Compression did). Every selectedLeaf call in the compiler passes a term carrying a type, or
    the entry it was read from."""
    import re
    root = pathlib.Path(__file__).parent.parent / 'compiler' / 'lib'
    calls = 0
    for path in sorted(root.rglob('*.cpp')):
        text = path.read_text()
        for call in re.finditer(r'selectedLeaf<[^>]*>\(\s*[A-Za-z_.]+,\s*([^,]*(?:\{[^}]*\})?[^,]*),', text):
            calls += 1
            term = call.group(1).strip()
            assert 'Term{}' not in term, f'{path.name}: selectedLeaf given a typeless term ({term})'
    assert calls >= 6, calls
