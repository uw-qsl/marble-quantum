"""`tools/compile_seeds.py`: writes fuzz/compile-seeds, the seed inputs of the compiler's fuzz target
(fuzz/fuzz_compile.cpp), so that the fuzzer starts from real programs. Each accepted corpus program is written as its
core program at its least target size, with its consts at the values the corpus test gives them, and so is each of the
evaluation's own programs (EVAL_PROGRAMS), in the target's input format: a line of targets, a line of consts, the
program. Rerun when the corpus or the core text changes."""
from __future__ import annotations

import contextlib
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tests'))
import corpus_compile as C  # noqa: E402
import marble_quantum as marble  # noqa: E402
from marble_quantum.syntax import core_mlir  # noqa: E402

# the evaluation's programs, each (source, target)
EVAL_PROGRAMS = {
    'S4-poisson': ('param m >= 2\ntable k : (Range 2 * Range 2) * (Range 2 * Range 2) -> Value = (2/3, -1/6, -1/6, -1/3, '
                   '-1/6, 2/3, -1/3, -1/6, -1/6, -1/3, 2/3, -1/6, -1/3, -1/6, -1/6, 2/3)\n'
                   'def G = [| [i.1 == (j.1 + j.3) mod m] * [i.2 == (j.2 + j.4) mod m] | i : Range m * Range m, '
                   'j : Range m * Range m * Range 2 * Range 2 |]\n'
                   'def Q = [| [i.1 == j.1] * [i.2 == j.2] * k[(i.3, i.4), (j.3, j.4)] | i, j : Range m * Range m * '
                   'Range 2 * Range 2 |]\nG @ Q @ G\'', 'm=4'),
    'S4-advection-diffusion': ('param m >= 3\n[| 2 * [i == j] + [i == (j + 1) mod m] - 3 * [(i + 1) mod m == j] '
                               '| i, j : Range m |]', 'm=8'),
    'S4-derivative': ('param m >= 5\n[| (1/12) * [(i + 2) mod m == j] - (2/3) * [(i + 1) mod m == j] + (2/3) * '
                      '[i == (j + 1) mod m] - (1/12) * [i == (j + 2) mod m] | i, j : Range m |]', 'm=8'),
    'S2-offset-difference': ('param N >= 2\n[| [(i - j) mod N == 1] | i, j : Range N |]', 'N=4'),
    'S5-G30': ('param n >= 1\ntype V = Range 3\ntable vel : V -> Index = (1, -1, 0)\n'
               'table w : V -> Value = (1/4, 1/4, 1)\n[| [i == j] | i, j : Qubits n |] kron [| w[a.1] * w[a.2] * '
               'w[a.3] * (1 + 3 * (vel[a.1] * vel[b.1] + vel[a.2] * vel[b.2] + vel[a.3] * vel[b.3])) - [a == b] '
               '| a, b : V * V * V |]', 'n=1'),
}


def main() -> None:
    out = ROOT / 'fuzz' / 'compile-seeds'
    out.mkdir(exist_ok=True)
    for old in out.glob('*.txt'):
        old.unlink()
    # Each program is read by a path relative to the directory it is in, so its locations name it the same way on
    # every machine (`tests/programs/corpus/L01.mb`, `S4-poisson.mb`), never by an absolute path.
    with contextlib.chdir(ROOT):
        for name in C.names():
            point = C.target_points(name)[0]
            targets = ','.join(f'{p}={v}' for p, v in sorted(point.items()))
            consts = ','.join(f'{c}={v}' for c, v in sorted(C.consts(name).items()))
            checked = marble.check_file(C.CORPUS.relative_to(ROOT) / f'{name}.mb')
            (out / f'{name}.txt').write_text(f'{targets}\n{consts}\n{core_mlir.program(checked)}')
    with tempfile.TemporaryDirectory() as scratch, contextlib.chdir(scratch):
        for name, (source, targets) in EVAL_PROGRAMS.items():
            path = Path(f'{name}.mb')
            path.write_text(source + '\n')
            (out / f'{name}.txt').write_text(f'{targets}\n\n{core_mlir.program(marble.check_file(path))}')
    print(len(C.names()) + len(EVAL_PROGRAMS), 'seeds in', out)


if __name__ == '__main__':
    main()
