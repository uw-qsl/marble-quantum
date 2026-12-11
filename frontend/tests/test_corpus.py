"""The corpus acceptance tests: types, minima, the denotation against the oracle, rejections, domain errors."""
import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError
from marble_quantum.types.rtypes import types_equal
from helpers import ACCEPTED, REJECTED_IDS, corpus_path
from corpus_matrices import CASES, DOMAIN_ERRORS, MINIMA, REJECTED, matrix

# The result types, as (row type, column type).
TYPES = {
    'L01': ('Qubits n', 'Qubits n'), 'L02': ('Range N', 'Range N'), 'L03': ('Qubits n', 'Qubits n'),
    'L04': ('Range N', 'Range N'), 'L05': ('Range N', 'Range N'), 'L06': ('Qubits n', 'Qubits n'),
    'L07': ('Range N', 'Range N'), 'L08': ('Qubits n', 'Qubits n'), 'L09': ('Range N', 'Range N'),
    'L10': ('Qubits n', 'Qubits n'), 'L11': ('Range 3 * Qubits n', 'Range 3 * Qubits n'),
    'L12': ('Qubits n', 'Qubits n'), 'L13': ('Range N', 'Range N'), 'L14': ('Qubits (n - 1)', 'Qubits n'),
    'L15': ('Qubits 1 * Qubits n * Range 3', 'Qubits 1 * Qubits n * Range 3'),
    'L16': ('Range (N + 1)', 'Range (N + 1)'),
    'L17': ('Range 3 * Range 3 * Range 3', 'Range 3 * Range 3 * Range 3'),
    'L18': ('Qubits (2 * L * L)', 'Qubits (2 * L * L)'), 'L19': ('Qubits n', 'Qubits n'),
    'L20': ('Qubits n', 'Qubits n'), 'L21': ('Qubits n', 'Qubits n'), 'L22': ('Range 2', 'Range 2'),
    'L23': ('Range (N - 1)', 'Range (N - 1)'), 'L24': ('Range N', 'Range N'), 'L25': ('Qubits n', 'Qubits n'),
    'L26': ('Range N', 'Range N'), 'L27': ('Range (n - 1)', 'Range (n - 1)'),
    'L28': ('Range a * Range b', 'Range b * Range a'), 'L29': ('Qubits n', 'Qubits n'),
    'L30': ('Range (3^n)', 'Range (3^n)'), 'L31': ('Range 6', 'Unit'), 'L32': ('Qubits n', 'Qubits n'),
    'L33': ('Qubits n', 'Qubits n'), 'L34': ('Range N', 'Range N'),
    'L35': ('Qubits 1 * Qubits n', 'Qubits 1 * Qubits n'), 'L36': ('Qubits n', 'Qubits n'),
    'L37': ('Qubits n', 'Qubits n'), 'L38': ('Range (d^L)', 'Range (d^L)'), 'L39': ('Qubits n', 'Qubits n'),
    'L40': ('Qubits n * Qubits n', 'Qubits n * Qubits n'), 'L41': ('Range (2 * N)', 'Range N'),
    'W01': ('Range n', 'Range n'), 'W02': ('Range 4', 'Range 4'), 'W03': ('Qubits n', 'Qubits n'),
    'W04': ('Qubits n', 'Qubits n'), 'W05': ('Range N', 'Range N'), 'W06': ('Range N', 'Range N'),
    'W07': ('Range N', 'Range N'), 'W08': ('Range N', 'Range N'), 'W09': ('Range N', 'Range N'),
    'W10': ('Range N', 'Range N'), 'W11': ('Range N', 'Range N'),
}


@pytest.fixture(scope='module')
def checked():
    cache = {}

    def get(pid):
        if pid not in cache:
            cache[pid] = marble.check_file(corpus_path(pid))
        return cache[pid]
    return get


def test_every_program_is_listed():
    assert sorted(TYPES) == ACCEPTED == sorted(MINIMA)
    assert sorted(REJECTED) == REJECTED_IDS


@pytest.mark.parametrize('pid', ACCEPTED)
def test_parses_and_expands(pid):
    marble.expand_file(corpus_path(pid))


@pytest.mark.parametrize('pid', ACCEPTED)
def test_type(pid, checked):
    prog = checked(pid)
    out, inp = TYPES[pid]
    rtype_out, rtype_in = prog.result_type.out, prog.result_type.inp
    assert types_equal(rtype_out, marble.type_from_text(out)), (marble.show_type(rtype_out), out)
    assert types_equal(rtype_in, marble.type_from_text(inp)), (marble.show_type(rtype_in), inp)


@pytest.mark.parametrize('pid', ACCEPTED)
def test_minima(pid, checked):
    assert checked(pid).domain().positive_minima() == MINIMA[pid]


@pytest.mark.parametrize('pid,params,consts', CASES, ids=[f'{c[0]}-{c[1]}' for c in CASES])
def test_denotation_matches_oracle(pid, params, consts, checked):
    got = marble.evaluate_with_doubles(checked(pid), params, consts).matrix
    want = matrix(pid, params, consts)
    assert got.shape == want.shape
    assert np.max(np.abs(got - want), initial=0.0) <= 1e-12


@pytest.mark.parametrize('pid,params', DOMAIN_ERRORS)
def test_domain_errors(pid, params, checked):
    with pytest.raises(MarbleError) as e:
        marble.evaluate_with_doubles(checked(pid), params, {})
    assert e.value.code == 'domain'


@pytest.mark.parametrize('pid', REJECTED_IDS)
def test_rejected(pid):
    with pytest.raises(MarbleError) as e:
        marble.check_file(corpus_path(pid))
    assert e.value.header == REJECTED[pid], str(e.value)
