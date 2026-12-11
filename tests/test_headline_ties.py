"""The headlines' tie rule: a tie in the
least α at the first size both results have values is broken at the next such size, before T + R. The pairing
interaction compiled at m = 1, 2, 3 at once: the order split's m(m+1)/2 and the product of two sums' m² tie at m = 1
(α 1); at m = 2 the split's 3 is below 4, so it is the headline at every size, as it is compiled at each size alone."""
import json
from pathlib import Path

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

ROOT = Path(__file__).resolve().parent.parent
PAIRING = core_mlir.program(marble.check_file(ROOT / 'eval' / 'programs' / 'pairing_levels.mb'))


def least_alpha(sizes: list[int]) -> dict:
    text, *_ = compiler.compile(PAIRING, {'m': [str(m) for m in sizes]}, {}, False, False, False)
    return next(r for r in json.loads(text)['frontier'] if r['headline'] in ('least α', 'both'))


def test_a_tie_at_the_first_size_goes_to_the_next():
    head = least_alpha([1, 2, 3])
    assert head['alpha']['decimal'] == ['1.000000000', '3.000000000', '6.000000000'], head['realization']


def test_each_size_alone_agrees():
    for m, alpha in ((2, '3.000000000'), (3, '6.000000000')):
        assert least_alpha([m])['alpha']['decimal'] == [alpha]
