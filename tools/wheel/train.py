"""The training run of a wheel's profile (tools/build_wheel.sh): the comparison's quick set, the programs every pull
request is compared on, each compiled once at each of its sizes. It is run by the Python that has the instrumented
wheel installed, and that build writes what it executed when the process ends:

    python tools/wheel/train.py

A program the front end refuses, and a compilation the compiler refuses, are part of the set: the refusal is the
compiler's work too."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
import compare_builds_sets as sets  # noqa: E402
import marble_quantum as marble  # noqa: E402
from marble_quantum._native import compiler, math  # noqa: E402
from marble_quantum.syntax import core_mlir  # noqa: E402

compiled = refused = 0
for job in sets.resolve(sets.load('quick')):
    try:
        core = core_mlir.program(sets.program(job['file'], job['source']))
    except marble.MarbleError:
        refused += 1
        continue
    for size in job['sizes']:
        try:
            compiler.compile(core, {name: [value] for name, value in sets.text_sizes(size).items()}, job['consts'],
                             False, False, job['lower'], math.Budget())
            compiled += 1
        except compiler.CompilerError:
            refused += 1
print(f'train: {compiled} compilations, {refused} refusals, by {compiler.version()} at {Path(marble.__file__).parent}')
