"""Each entry point of the compiler runs its work on a thread it makes for it (Support/DeepNesting.cpp: a stack as deep
as the program nests). The number libraries keep caches per thread (FLINT's pool of integers and tables of primes,
Arb's and MPFR's constants) that only the thread that made them can free, and that thread frees them when its work
ends (math/ThreadCaches.h). So the same work repeated in one process leaves the native heap in use where it was:
otherwise every compile leaves its thread's caches behind (1,879,984 bytes in 24,395 blocks for one small program at
N = 4), and a long session or a server grew without end. Programs with big-number work and without, through every
entry point that runs on such a thread.

What a leak is, stated from the requirement and not from any allocator's numbers: the same work leaving more in use
every time it runs, by the amount it leaks, so the heap never stops growing. An allocator may hold a little more for
its own bookkeeping over the first few runs (glibc grew by 1,888, 1,872, 896, 896 and then 0 bytes for the identity's
normalization); that settles, though it may swing by one chunk from run to run (-16, +16, -16, ... bytes). So the work
is repeated until two runs in a row each leave the heap no larger than it was two runs before: a leak grows it at
every run, so no run settles it."""
import gc

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir
from native_heap import in_use

PROGRAMS = {
    'a product of affine factors': ('param N >= 2\n[| (i * i + 1) * (j + 1) * (i + j) | i, j : Range N |]\n',
                                    {'N': 4}),
    'a product of affine factors at 2^100': (
        'param N >= 2\n[| (i * i + 1) * (j + 1) * (i + j) | i, j : Range N |]\n', {'N': 2 ** 100}),
    'the identity': ('param N >= 2\n[| [i == j] | i, j : Range N |]\n', {'N': 4}),
    'four bit comparisons': ('param n >= 4\n[| [bit(i, 0) == bit(j, 0)] * [bit(i, 1) == bit(j, 1)] * '
                             '[bit(i, 2) == 1] * [bit(j, 3) == 0] | i, j : Qubits n |]\n', {'n': 8}),
}

ENTRY_POINTS = {
    'compile': lambda core, sizes: compiler.compile(core, sizes, lower=False),
    'compile and lower': lambda core, sizes: compiler.compile(core, sizes, lower=True),
    'normalize': lambda core, sizes: compiler.normalize(core, {}),
    'apply a rule': lambda core, sizes: compiler.apply_rule(core, 'entry sum'),
}
# Runs before the heap is read, so that what a first run makes once for the process (the dialects, interned names) is
# made. Then up to MOST_REPEATS runs, until two in a row leave the heap no larger than it was two runs before: a leak
# grows the heap at every run, so no count of runs passes it; the count only bounds the time an allocator may take to
# settle. Two runs before, not one: an allocator may hold one long-lived block in a chunk 16 bytes larger at every
# other run (glibc: the readings went -16, +16, -16, ... for one program), which is no growth.
WARM_UP = 2
MOST_REPEATS = 12


@pytest.mark.parametrize('entry', ENTRY_POINTS)
@pytest.mark.parametrize('name', PROGRAMS)
def test_repeated_work_leaves_the_native_heap_where_it_was(name, entry):
    source, sizes = PROGRAMS[name]
    core = core_mlir.program(marble.check_source(source))
    targets = {param: [str(size)] for param, size in sizes.items()}
    run = ENTRY_POINTS[entry]
    for _ in range(WARM_UP):
        run(core, targets)
    gc.collect()
    heap = [in_use()]

    def settled():
        return len(heap) >= 4 and heap[-1] <= heap[-3] and heap[-2] <= heap[-4]

    while len(heap) <= MOST_REPEATS and not settled():
        out = run(core, targets)
        del out
        gc.collect()
        heap.append(in_use())
    assert settled(), [after - before for before, after in zip(heap, heap[1:])]
