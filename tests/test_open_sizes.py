"""A size's representation never changes an answer. Past the bits budget a power is kept open, and every
value selection reads at a size (α, the counts, the branch angles' classes, the register functions w and popcount,
mod) is read by its exponent, as the number would be, at a cost flat in the size's value. The D3Q27 Carleman
matrix's α must not depend on the size, and the counts w(2^n) and popcount(2^n) must fold at any size. Each program
here at n = 100, 2^20 and 2^100: the same α,
the same selection warnings, no headline whose order is unproved, and the work at 2^100 within twice the work at 2^20.
A certificate that loses its lower bound to the bits budget at the largest size must identify the cut."""
import json

import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir
import work_measure

ROOT = native_override._ROOT
SIZES = [100, 2 ** 20, 2 ** 100]


def compiled(name: str, consts: dict, n: int) -> dict:
    core = core_mlir.program(marble.check_file(str(ROOT / 'eval' / 'programs' / f'{name}.mb')))
    return json.loads(compiler.compile(core, {'n': [str(n)]}, consts, False, False, False)[0])


@pytest.mark.parametrize('name, consts, alpha', [
    ('lbm_d1q3_carleman', {'tau': '3/5'}, '23.32661357'),
    ('lbm_d3q27_carleman', {'tau': '3/5'}, '162.2023994'),
])
def test_alpha_and_work_do_not_depend_on_the_sizes_value(name, consts, alpha):
    reports = [compiled(name, consts, n) for n in SIZES]
    for n, r in zip(SIZES, reports):
        assert r['frontier'][0]['alpha']['decimal'] == [alpha], n
        assert 'order' not in {w['code'] for w in r.get('warnings', [])}, n
        certificate = [w['message'] for w in r['warnings'] if w['code'] == 'certificate']
        head = r['frontier'][0]
        if certificate or head['lo']['decimal'] == ['unknown']:
            assert n == SIZES[-1] and head['verdicts'].get('stoppedBy') == [['number_bits']]
            assert len(certificate) == 1 and f'n = {n}' in certificate[0]
            assert 'number_bits' in certificate[0] and ('Raise number_bits' in certificate[0]
                                                   or 'beyond the maximum setting' in certificate[0])
    codes = [sorted(w['code'] for w in r['warnings'] if w['code'] != 'certificate') for r in reports]
    assert codes[0] == codes[1] == codes[2], codes
    middle, top = work_measure.work(reports[1]), work_measure.work(reports[2])
    assert top <= 2 * middle, (middle, top)


def test_the_work_does_not_jump_where_a_count_first_passes_the_bits_a_power_is_written_to():
    """D3Q27's counts first pass 1,024 bits between n = 100 and n = 128 (a candidate's count of about 2^(9n)). The
    work at 128 is within twice the work at 100, the same headline α: it would be thirteen times if every candidate
    holding such a part were priced through its whole cost expression."""
    at_100, at_128 = (compiled('lbm_d3q27_carleman', {'tau': '3/5'}, n) for n in (100, 128))
    assert at_100['frontier'][0]['alpha']['decimal'] == at_128['frontier'][0]['alpha']['decimal'] == ['162.2023994']
    assert work_measure.work(at_128) <= 2 * work_measure.work(at_100), (
        work_measure.work(at_100), work_measure.work(at_128))
