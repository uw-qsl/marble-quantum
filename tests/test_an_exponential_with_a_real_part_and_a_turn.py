"""One exponential whose exponent holds both a real part and a turn compiles as its phase beside the exponential of the
real part, by the exploration rule phase extraction, exp(π·i·t + z) → phase(t, 2)·exp(z): the exponent's terms that
carry π·i leave as one phase and the others stay. Each spelling of one exponential is compiled and compared with the
two-factor spelling exp(z)·phase(e, m): the same α, T, R, qubits and gates for each circuit, and no fallback warning.
The exponent written as a product, as a sum in either order, with the real part first or last, and with a half turn."""
import pytest

from test_a_phase_is_read_by_its_value import QUBITS, compiled

# Each case: the two-factor reference and the spellings of the same entry as one exponential.
CASES = {
    'a turn of the diagonal beside a real exponential': (
        '[i == j] * exp(-i / 2^n) * phase(i, 2^n)',
        ['[i == j] * exp((-1 + 2 * pi * im) * i / 2^n)',
         '[i == j] * exp(-i / 2^n + 2 * pi * im * i / 2^n)',
         '[i == j] * exp(2 * pi * im * i / 2^n - i / 2^n)',
         '[i == j] * exp(i * (2 * pi * im - 1) / 2^n)']),
    'a half turn beside a real exponential': (
        '[i == j] * exp(-i / 2^n) * phase(i, 2)',
        ['[i == j] * exp(pi * im * i - i / 2^n)',
         '[i == j] * exp(-i / 2^n + im * pi * i)']),
}


@pytest.mark.parametrize('case', CASES)
def test_one_exponential_compiles_as_its_phase_beside_its_real_part(case):
    reference_entry, spellings = CASES[case]
    sizes = {'n': 6}
    reference, fallbacks = compiled(QUBITS.format(reference_entry), sizes)
    assert reference and not fallbacks, (case, fallbacks)
    differ = {}
    for entry in spellings:
        circuits, fallbacks = compiled(QUBITS.format(entry), sizes)
        if circuits != reference or fallbacks:
            differ[entry] = (circuits, fallbacks)
    assert not differ, (case, reference, differ)


def test_without_the_rule_one_exponential_is_not_split():
    """`without_rules=['phase extraction']` leaves the one exponential to the generic constructions: the rule is what
    reads it (the reading of a phase alone does not, as its value is no phase)."""
    import json

    import marble_quantum as marble
    from marble_quantum._native import compiler
    from marble_quantum.syntax import core_mlir

    core = core_mlir.program(marble.check_source(QUBITS.format('[i == j] * exp((-1 + 2 * pi * im) * i / 2^n)')))
    _, _, diagnostics, failed = compiler.compile(core, {'n': ['6']}, {}, False, False, True,
                                                 without_rules=['phase extraction'])
    assert not failed
    assert 'fallback:' in diagnostics
    text, _, diagnostics, _ = compiler.compile(core, {'n': ['6']}, {}, False, False, True)
    assert 'fallback:' not in diagnostics
    assert json.loads(text)['trace']['explorationRules'].get('phase extraction', 0) >= 1
