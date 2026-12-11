#!/usr/bin/env python3
"""What an installed wheel of marble-quantum must do, with nothing else on the machine: run this with the Python of an
environment that holds the wheel alone (tools/build_wheel.sh does; the release workflow does on every platform).

It imports the package, runs both commands, and compiles three programs to the counts every platform gives: a program
written in a .mb file, one that uses the built-in library `pauli` (a file the wheel must carry), and one written in
Python with a helper. It interrupts a long compilation as Ctrl-C does, which must end it within seconds and leave the
process alive. A wrong count, a missing file, a library the system cannot load or an extension built for one Python
version fails it."""
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import marble_quantum as marble
from marble_quantum import _native

SHIFT = 'param n\n[| [j == (i + 1) mod 2^n] | i, j : Qubits n |]\n'
ISING = ('param n >= 3\nconst J, h\nuse pauli(Qubits n)\n'
         'sum k : Range n. -J * Z(k) @ Z((k + 1) mod n) - h * X(k)\n')
# what each command prints: a line a circuit, with its counts
SHIFT_PRINTS = ['n = 4: α = 1, T = 8, R = 0, qubits = 6, gates = 27 -> shift/n=4.qasm']
ISING_PRINTS = ['n = 4, least α: α = 2 * sqrt(5) ≈ 4.472135955, T = 124, R = 4, qubits = 13, gates = 222 '
                '-> ising/n=4.qasm',
                'n = 4, least α·(T + R): α = 6, T = 24, R = 2, qubits = 13, gates = 66 -> ising/n=4.cost.qasm']
BAND = ('3', 144, 2, 25, 251)   # alpha, T, R, qubits, gates of the Python program at n = 3


# A compilation of minutes (the phase's table at 2^26), interrupted one second in; then a small one in the same process.
INTERRUPTED = r'''
import signal
signal.signal(signal.SIGINT, signal.default_int_handler)   # Ctrl-C as a terminal gives it, whoever started this
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir
long = core_mlir.program(marble.check_source(
    'param N >= 2\n[| phase(x^20 + 3 * x, 12) * [x == y] | x, y : Range N |]'))
small = core_mlir.program(marble.check_source('param N >= 2\n[| [i == j] | i, j : Range N |]'))
print('compiling', flush=True)
try:
    compiler.compile(long, {'N': [str(2 ** 26)]}, lower=False)
    print('finished', flush=True)
except KeyboardInterrupt:
    print('interrupted', flush=True)
compiler.compile(small, {'N': ['4']}, lower=False)
print('lives on', flush=True)
'''
ENDS_WITHIN = 30   # seconds after the interrupt; the compilation looks for one every 20 ms


def near(i, j, width=1):
    return abs(i - j) <= width


@marble.program
def band(n: marble.Size):
    N = 2 ** n
    return [[1 if near(i, j) else 0 for j in range(N)] for i in range(N)]


def printed(name: str, *arguments: str, cwd: Path) -> list:
    """The lines the command `name`, installed beside this Python, prints."""
    found = Path(sys.executable).parent / name
    if not found.exists():
        sys.exit(f'wheel_check: the command `{name}` is not installed beside {sys.executable}')
    return subprocess.run([str(found), *arguments], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.splitlines()


def interrupted() -> list:
    """What a process prints when its long compilation is interrupted: ['interrupted', 'lives on']."""
    child = subprocess.Popen([sys.executable, '-c', INTERRUPTED], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True)
    if child.stdout.readline().strip() != 'compiling':
        return ['did not start: ' + child.stderr.read()[-500:]]
    time.sleep(1)
    child.send_signal(signal.SIGINT)
    try:
        out, err = child.communicate(timeout=ENDS_WITHIN)
    except subprocess.TimeoutExpired:
        child.kill()
        return [f'the compilation did not end within {ENDS_WITHIN} s of the interrupt']
    return out.splitlines() or [err[-500:]]


def main() -> None:
    print('marble_quantum', Path(marble.__file__).parent)
    print('extension', Path(_native.__file__).name, '|', _native.math.version(), '|', _native.compiler.version())
    wrong = []
    if '.abi3.' not in Path(_native.__file__).name:   # a wheel is one file for every Python from 3.12 on
        wrong.append(f'the extension {Path(_native.__file__).name} is built for one Python version, not for the '
                     f'stable interface (abi3)')
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        (work / 'shift.mb').write_text(SHIFT)
        (work / 'ising.mb').write_text(ISING)
        shift = printed('marble', 'compile', 'shift.mb', '-p', 'n=4', '-o', 'shift', cwd=work)
        ising = printed('marble-quantum', 'compile', 'ising.mb', '-p', 'n=4', '-c', 'J=1', '-c', 'h=1/2', '-o',
                        'ising', cwd=work)
        subprocess.run([sys.executable, '-m', 'marble_quantum', 'check', 'shift.mb'], cwd=work, check=True,
                       stdout=subprocess.DEVNULL)
    compiled = band.compile(n=3)
    python = (str(compiled.alpha), compiled.t_count, compiled.rotation_count, compiled.qubits, compiled.gate_count)
    for name, found, expected in (('shift.mb', shift, SHIFT_PRINTS), ('ising.mb (use pauli)', ising, ISING_PRINTS),
                                  ('band (Python)', python, BAND),
                                  ('Ctrl-C in a long compilation', interrupted(), ['interrupted', 'lives on'])):
        print(f'{name}: {found}')
        if found != expected:
            wrong.append(f'{name}: found {found}, expected {expected}')
    if wrong:
        sys.exit('wheel_check: ' + '; '.join(wrong))
    print('wheel_check: ok')


if __name__ == '__main__':
    main()
