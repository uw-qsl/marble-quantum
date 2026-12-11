"""A phase is read by its value, however it is written: exp(2πi·t) with t a quotient of index formulas and rational
numbers is the integer phase phase(e, m), e / m = t, whether the program writes phase(e, m), exp(2·π·im·e / m) with
its factors in any order, π in both arguments of a phase, the turn as a fraction of one or of 2·π, im and π that
cancel, a fraction not in lowest terms, or a modulus that is no index formula. Each spelling of a turn is compiled and
compared with its phase(e, m) spelling: the same α, T, R, qubits and gates for each circuit, and no fallback warning.
The turns: a diagonal's, the quantum Fourier transform's (the characters), a half and a quarter turn, a parameter
modulus, a negative turn, an odd modulus, twice the index (a fraction not in lowest terms), a sum of turns, a phase
beside a real exponential, a cosine written as two phases, a product of shifted indices (whose factors a phase
polynomial reads as written), a modulus that is no index formula (2^(n - 1)), the characters over half the size, and
a sum of quotients."""
import json
from pathlib import Path

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

# Each spelling of phase(e, m), e and m parenthesized, so that they read as one operand wherever they stand.
SPELLINGS = {
    'exp': 'exp(2 * pi * im * {e} / {m})',
    'exp, its factors in another order': 'exp({e} * im * 2 * pi / {m})',
    'exp of the turn as a fraction': 'exp(2 * im * pi * ({e} / {m}))',
    'pi in both arguments': 'phase(pi * {e}, pi * {m})',
    'the turn over a modulus of 2 pi': 'phase(2 * pi * {e} / {m}, 2 * pi)',
    'the turn as a fraction of one': 'phase({e} / {m}, 1)',
    'im and pi that cancel': 'phase((2 * pi * im * {e} / {m}) / (pi * im), 2)',
    'a half turn of twice the turn': 'exp(im * pi * (2 * {e} / {m}))',
    'a fraction not in lowest terms': 'phase(2 * {e}, 2 * {m})',
    'halves of both arguments': 'phase({e} / 2, {m} / 2)',
}

QUBITS = 'param n\n[| {} | i, j : Qubits n |]'
RANGE = 'param N >= 2\n[| {} | i, j : Range N |]'

# Each turn: the program around its phases, each phase a pair (e, m), and the sizes it is compiled at.
TURNS = {
    'a diagonal turn': (QUBITS, '[i == j] * {0}', [('i', '2^n')], {'n': 6}),
    'the quantum Fourier transform': (QUBITS, '{0} / sqrt(2^n)', [('i * j', '2^n')], {'n': 6}),
    'a half turn': (QUBITS, '[i == j] * {0}', [('i', '2')], {'n': 6}),
    'a quarter turn': (QUBITS, '[i == j] * {0}', [('i', '4')], {'n': 6}),
    'a parameter modulus': (RANGE, '[i == j] * {0}', [('i', 'N')], {'N': 6}),
    'a negative turn': (QUBITS, '[i == j] * {0}', [('-i', '2^n')], {'n': 6}),
    'an odd modulus': (QUBITS, '[i == j] * {0}', [('i', '3')], {'n': 6}),
    'twice the index': (QUBITS, '[i == j] * {0}', [('2 * i', '2^n')], {'n': 6}),
    'the characters of twice the product': (QUBITS, '{0} / sqrt(2^n)', [('2 * i * j', '2^n')], {'n': 6}),
    'a sum of turns': (QUBITS, '{0} / sqrt(2^n)', [('i * j + i', '2^n')], {'n': 6}),
    'a phase beside a real exponential': (QUBITS, '[i == j] * exp(-i / 2^n) * {0}', [('i', '2^n')], {'n': 6}),
    'a cosine': (QUBITS, '[i == j] * ({0} + {1}) / 2', [('i', '2^n'), ('-i', '2^n')], {'n': 6}),
    'a product of shifted indices': (QUBITS, '[i == j] * {0}', [('(i + 1) * (i + 2)', '2^n')], {'n': 6}),
    'a modulus that is no index formula': (QUBITS, '[i == j] * {0}', [('i', '2^(n - 1)')], {'n': 6}),
    'the characters over half the size': (QUBITS, '{0} / sqrt(2^n)', [('i * j', '2^(n - 1)')], {'n': 6}),
    'a sum of quotients': (QUBITS, '[i == j] * {0}', [('i / 2^n + i / 2^(n + 1)', '1')], {'n': 6}),
    'the Fourier transform over a parameter size': (RANGE, '{0} / sqrt(N)', [('i * j', 'N')], {'N': 6}),
}


def compiled(source, sizes):
    """Each circuit's α, T, R, qubits and gates, and the fallback warnings of the compilation."""
    core = core_mlir.program(marble.check_source(source))
    text, _, diagnostics, failed = compiler.compile(core, {k: [str(v)] for k, v in sizes.items()}, {}, False, False,
                                                    True)
    assert not failed, (source, diagnostics)
    report = json.loads(text)
    circuits = []
    for circuit in report['circuits']:
        row = next(r for r in report['frontier'] if r['headline'] == circuit['headline'])
        after = circuit['afterPasses']
        circuits.append((circuit['headline'], row['alpha']['decimal'][circuit['target']], after['t'], after['r'],
                         after['qubits'], after['gates']))
    fallbacks = [line for line in diagnostics.splitlines() if 'fallback:' in line]
    return circuits, fallbacks


def program(turn, spelling):
    frame, body, phases, _ = TURNS[turn]
    written = [spelling.format(e=f'({e})', m=f'({m})') for e, m in phases]
    return frame.format(body.format(*written))


@pytest.mark.parametrize('turn', TURNS)
def test_every_spelling_of_a_turn_compiles_as_its_phase(turn):
    sizes = TURNS[turn][3]
    reference, fallbacks = compiled(program(turn, 'phase({e}, {m})'), sizes)
    assert reference and not fallbacks, (turn, fallbacks)
    differ = {}
    for name, spelling in SPELLINGS.items():
        circuits, fallbacks = compiled(program(turn, spelling), sizes)
        if circuits != reference or fallbacks:
            differ[name] = (circuits, fallbacks)
    assert not differ, (turn, reference, differ)


def test_the_stress_corpus_fourier_transform_compiles_as_its_phase():
    """tests/programs/stress/C/C2.mb, the Fourier transform on Range N written with exp, compiles as its phase spelling
    at a power of 2 and at a size that is none."""
    source = (Path(__file__).resolve().parent / 'programs' / 'stress' / 'C' / 'C2.mb').read_text()
    as_phase = source.replace('exp(2 * pi * im * i * j / N)', 'phase(i * j, N)')
    assert as_phase != source
    for size in (8, 6):
        circuits, fallbacks = compiled(source, {'N': size})
        assert (circuits, fallbacks) == compiled(as_phase, {'N': size}) and not fallbacks, (size, circuits)
