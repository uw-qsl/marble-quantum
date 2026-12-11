"""The expansion measurement: how the front end's walks grow with the nesting of definitions, for the
patterns that could be exponential in it. Not a test: run it, and read the table.

    python -I devrun.py ROOT frontend/tools/measure_expansion.py [--depths 10,20,40] [--seconds 60]

Each cell is the seconds a walk takes and the calls it makes (a profiler's count, the same on any machine) at a depth, or
`>Ns` where it was cut off at N seconds. A walk whose calls roughly double when the depth doubles is linear; one that is
cut off, or whose calls square or more, is exponential in the nesting. The walks: the type checker (`check`, which
expands first, and the sizes), the warnings (the walk, whose successor is the obligations' walk), the printer of the
typed core term as the marble dialect (`core`), which refuses a text past the text budget, and the evaluator at N = 2."""
from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT / 'frontend')]

import marble_quantum as marble  # noqa: E402
from marble_quantum.analysis.warnings import find_warnings  # noqa: E402
from marble_quantum.diagnostics import MarbleError  # noqa: E402
from marble_quantum.syntax import core_mlir  # noqa: E402


def square(k: int) -> str:
    """def sq(e) = e * e, k deep, in a Value formula (57 s to check at 20 on 12 October)."""
    return ('param N\ndef sq(e) = e * e\ndef f = ' + 'sq(' * k + '1' + ')' * k + '\n[| f * [i == j] | i, j : Range N |]\n')


def index_square(k: int) -> str:
    """The same in an Index formula, under a bracket and a modulus."""
    return ('param N >= 1\ndef sq(e) = (e * e) mod N\n[| [' + 'sq(' * k + 'i + 1' + ')' * k + ' == j] | i, j : Range N |]\n')


def matrix_square(k: int) -> str:
    """A matrix used twice by the next, k deep: def A_i = A_(i-1) @ A_(i-1)."""
    lines = ['param N >= 1', 'def A0 = [| [i == (j + 1) mod N] | i, j : Range N |]']
    lines += [f'def A{i} = A{i - 1} @ A{i - 1}' for i in range(1, k + 1)]
    return '\n'.join(lines + [f'A{k}', ''])


def matrix_triple(k: int) -> str:
    """A definition used three times by the next."""
    lines = ['param N >= 1', 'def A0 = [| [i == j] | i, j : Range N |]']
    lines += [f'def A{i} = A{i - 1} @ A{i - 1} + A{i - 1}' for i in range(1, k + 1)]
    return '\n'.join(lines + [f'A{k}', ''])


def two_arguments(k: int) -> str:
    """def f(x, y) = x * y + y * x with both arguments the previous one, k deep: 4^k as a tree."""
    lines = ['param N', 'def f(x, y) = x * y + y * x', 'def g0 = 2']
    lines += [f'def g{i} = f(g{i - 1}, g{i - 1})' for i in range(1, k + 1)]
    return '\n'.join(lines + [f'[| g{k} * [i == j] | i, j : Range N |]', ''])


def guarded(k: int) -> str:
    """A guard inside a definition applied to its own result, k deep: def h(s, i, j) = if i != j then s * s else 0."""
    return ('param N >= 1\ndef h(s, i, j) = if i != j then s * s else 0\n[| ' + 'h(' * k + '2' + ', i, j)' * k
            + ' | i, j : Range N |]\n')


def type_alias(k: int) -> str:
    """type T_i = T_(i-1) * T_(i-1): a register with 2^k axes, exponential as a type however it is walked."""
    lines = ['param N >= 1', 'type T0 = Range 2']
    lines += [f'type T{i} = T{i - 1} * T{i - 1}' for i in range(1, k + 1)]
    return '\n'.join(lines + [f'[| [i == j] | i, j : T{k} |]', ''])


def kron_square(k: int) -> str:
    """def K_i = K_(i-1) kron K_(i-1): a matrix of 2^(2^k) rows, exponential in what it denotes (not evaluated)."""
    lines = ['param N >= 1', 'def K0 = [| [i == j] | i, j : Range 2 |]']
    lines += [f'def K{i} = K{i - 1} kron K{i - 1}' for i in range(1, k + 1)]
    return '\n'.join(lines + [f'K{k}', ''])


def sized(k: int) -> str:
    """def d(e) = e + e on a size, k deep: Range (2^k N)."""
    return 'param N >= 1\ndef d(e) = e + e\n[| [i == j] | i, j : Range (' + 'd(' * k + 'N' + ')' * k + ') |]\n'


PATTERNS = {'sq (Value formula)': square, 'sq mod N (Index formula)': index_square, 'matrix A@A': matrix_square,
            'matrix A@A + A': matrix_triple, 'f(g, g), two arguments': two_arguments, 'guarded h': guarded,
            'size d(e) = e + e': sized, 'type alias T*T': type_alias, 'matrix K kron K': kron_square}


def walks(source: str, name: str):
    """The walks, each a function of nothing, in the order they are needed."""
    state = {}

    def check():
        state['prog'] = marble.check_source(source, name)

    def warnings():
        find_warnings(state['prog'])

    def core():
        try:
            core_mlir.program(state['prog'])
        except MarbleError as err:
            if err.code != 'too-large':
                raise

    def evaluate():
        prog = state['prog']
        try:
            marble.evaluate_with_doubles(prog, {p: max(prog.domain().minima.get(p, 0), 2) for p in prog.parameters}, {})
        except MarbleError as err:
            if err.code != 'too-large':
                raise

    return {'check': check, 'warnings': warnings, 'core': core, 'evaluate': evaluate}


class Cut(Exception):
    pass


def measured(run, seconds: int):
    calls = 0

    def profile(frame, event, arg):
        nonlocal calls
        calls += event in ('call', 'c_call')

    def stop(*_):
        raise Cut
    signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    sys.setprofile(profile)
    start = time.time()
    try:
        run()
    except Cut:
        return f'>{seconds}s'
    except MarbleError as err:
        return f'{err.code}'
    finally:
        sys.setprofile(None)
        signal.alarm(0)
    return f'{time.time() - start:.2f}s {calls}'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--depths', default='10,20,40')
    parser.add_argument('--seconds', type=int, default=60)
    parser.add_argument('--only', default='', help='the patterns whose name contains this')
    args = parser.parse_args()
    depths = [int(d) for d in args.depths.split(',')]
    for label, make in PATTERNS.items():
        if args.only not in label:
            continue
        print(f'\n{label}')
        print(f'  {"depth":>5}  ' + '  '.join(f'{w:>16}' for w in ('check', 'warnings', 'core', 'evaluate')))
        for k in depths:
            cells = []
            cut = False
            run = walks(make(k), f'<{label} {k}>')
            for walk in ('check', 'warnings', 'core', 'evaluate'):
                if cut:
                    cells.append('-')
                    continue
                cell = measured(run[walk], args.seconds)
                cut = walk == 'check' and not cell[0].isdigit()  # cut off, or no program to walk
                cells.append(cell)
            print(f'  {k:>5}  ' + '  '.join(f'{c:>16}' for c in cells), flush=True)


if __name__ == '__main__':
    main()
