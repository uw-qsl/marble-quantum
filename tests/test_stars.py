"""The stars (the diagonalization's third route) at L = 8 on columns past 64 bits: the block of the Hubbard model's
eval program, α times the circuit's amplitude, against eval/oracles.py's hubbard_column on columns of the 128 modes
(0, the last, a fixed 128-bit one), u = 4: the group trees, their frozen-chain toggles and the root network, which L = 4
has none of (compiler/unittests/AnchoredStarsTest.cpp checks L = 4 by columns)."""
import json
import sys
from pathlib import Path

import corpus_compile as C
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'eval'))
import oracles  # noqa: E402

COLUMNS = (0, (1 << 128) - 1, 0x9E3779B97F4A7C15F39CC0605CEDC834)  # the empty torus, the full one, a fixed pattern


def test_the_stars_block_at_l8_is_the_oracles():
    prog = marble.check_file(ROOT / 'eval' / 'programs' / 'hubbard_torus_majorana.mb')
    report, runs, _ = compiler.simulate_columns(core_mlir.program(prog), {'L': ['8']}, {'t': '1', 'u': '4'},
                                                list(COLUMNS))
    head = json.loads(report)['frontier'][0]
    assert head['realization'].startswith('stars⟨'), head['realization'][:80]
    alpha = float(head['alpha']['decimal'][0])
    _, _, nonzeros, error, _ = runs[0]
    assert not error, error
    for c, column in zip(COLUMNS, nonzeros):
        got = {row: alpha * amplitude for row, amplitude in column}
        want = oracles.hubbard_column(8, 1.0, 4.0, c)
        for row in set(got) | set(want):
            assert abs(got.get(row, 0) - want.get(row, 0)) <= C.TOLERANCE * alpha, (c, row)
