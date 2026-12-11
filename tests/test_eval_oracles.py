"""The eval's hand-written oracles (eval/check_eval.py's RUNS, eval/oracles.py) are the matrices of their programs at
the consts they are given: tools/eval_one.py compares each simulated circuit with the oracle at the ledger's consts, so an
oracle that ignores a const agrees only at the values it hard-codes (a TFIM oracle with h = 3/4 written in would
record "differs by 0.25" against a right circuit at h = 1). Each is compared at its first simulated size, or where the
denotation (a dense test oracle of at most MAX_DIM rows and columns) cannot hold the matrix there, at the program's
least size: the consts are what is compared, at any size (the eval compares the larger sizes by columns)."""
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import corpus_compile as C
import marble_quantum as marble
from marble_quantum.limits import MAX_DIM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'eval'))
import check_eval  # noqa: E402

LEDGER = json.loads((ROOT / 'eval' / 'expected.json').read_text())['runs']
WITH_CONSTS = sorted(name for name, (consts, _, _) in check_eval.RUNS.items() if consts)


def entries():
    """Each ledger entry whose oracle takes consts: its run, its program's name, its first simulated size and its
    consts."""
    for run in LEDGER:
        for entry in run['programs']:
            name = Path(entry['file']).stem
            if name in WITH_CONSTS:
                sizes = entry.get('simulate') or check_eval.RUNS[name][1]
                yield pytest.param(name, sizes[0], entry.get('consts', {}), id=f"{run['id']}:{name}")


@pytest.mark.parametrize('name', WITH_CONSTS)
def test_every_oracle_reads_each_of_its_consts(name):
    consts, sizes, oracle = check_eval.RUNS[name]
    for const in consts:
        moved = dict(consts, **{const: consts[const] * Fraction(3, 2) + Fraction(1, 7)})
        assert any(not np.array_equal(np.asarray(oracle(p, consts)), np.asarray(oracle(p, moved))) for p in sizes), \
            f'{name}: the oracle ignores {const}'


def held(prog, size: dict) -> bool:
    """Whether the denotation holds the program's matrix at `size`: at most MAX_DIM rows and as many columns."""
    return all(math.prod(C.extents(t, size)) <= MAX_DIM for t in (prog.result_type.out, prog.result_type.inp))


@pytest.mark.parametrize('name, size, consts', list(entries()))
def test_every_oracle_is_its_programs_matrix_at_the_ledgers_consts(name, size, consts):
    _, _, oracle = check_eval.RUNS[name]
    values = {k: Fraction(v) for k, v in consts.items()}
    prog = marble.check_file(ROOT / 'eval' / 'programs' / f'{name}.mb')
    size = next((s for s in (size, *C.points(prog)[:1]) if held(prog, s)), None)
    assert size is not None, f'{name}: its least size is past the denotation\'s {MAX_DIM} rows or columns'
    got = np.asarray(marble.evaluate_with_doubles(prog, size, values).matrix, dtype=complex)
    want = np.asarray(oracle(size, values), dtype=complex)
    assert got.shape == want.shape and np.allclose(got, want, atol=1e-9, rtol=0), \
        f'{name} at {size}, {consts}: max |difference| {np.abs(got - want).max() if got.shape == want.shape else "shape"}'
