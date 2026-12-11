"""The child process of tests/test_memory_net.py, run with the watch test library inserted (argv: the library, the case,
then the case's arguments). It prints `ok` and a digest of the probe's result when every assertion held.

The library (compiler/unittests/WatchMemoryTestLibrary.cpp) fixes what the process may use (the address-space limit
the compiler reads) and places an allocation on the next compilation's thread before the compilation starts: one block
or many of a given size, touched (the request's own memory) or not (memory reserved and never written). Where a case
puts the process at a share of what it may use with the request, the library fixes the allowance where the request is
placed, from what the process holds there (the net's own reading), so that no case guesses what the process, the
import or the entry point allocate before the request is in place."""
import ctypes
import hashlib
import os
import re
import sys

import native_override  # noqa: F401  (MARBLE_NATIVE's extension, before marble loads one)
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

MiB = 1 << 20
controls = ctypes.CDLL(sys.argv[1])
controls.marble_watch_allow_memory.argtypes = [ctypes.c_uint64]
controls.marble_watch_allocate_on_worker.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64]
controls.marble_watch_allowance.restype = ctypes.c_uint64
system = ctypes.CDLL(None, use_errno=True)
system.malloc.argtypes = [ctypes.c_size_t]
system.malloc.restype = ctypes.c_void_p
system.free.argtypes = [ctypes.c_void_p]
system.free.restype = None
page = os.sysconf('SC_PAGE_SIZE')


def held():
    """What the process holds as the system counts it: macOS's physical footprint, Linux's resident pages."""
    if sys.platform == 'darwin':
        fields = (ctypes.c_uint64 * 12)()  # rusage_info_v0: the uuid's two words, then ri_phys_footprint is the tenth
        assert system.proc_pid_rusage(os.getpid(), 0, fields) == 0, ctypes.get_errno()
        return fields[9]
    with open('/proc/self/statm') as statm:
        return int(statm.read().split()[1]) * page


def program(source):
    return core_mlir.program(marble.check_source(source))


# The walk of the sets of phase(x^20 + 3 x, 12): on 20 bits a compilation of a few tenths of a second (which answers a
# stop only after a loop charged before it starts), on 26 bits one of minutes that charges its meter at every set and
# holds only its path (it ends only when stopped).
PROBE = program('param N >= 2\n[| phase(x^20 + 3 * x, 12) * [x == y] | x, y : Range N |]')
SHORT, ENDLESS = {'N': [str(2 ** 20)]}, {'N': [str(2 ** 26)]}


def wide(operations):
    """The probe with `operations` more operations, which every entry point reads, verifies and rewrites."""
    return PROBE.replace('    marble.return', ''.join(
        f'    %dead{i} = marble.comp "x", "y" (#marble.scalar<"[$x == $y] * {i}">) : !m\n'
        for i in range(1, operations + 1)) + '    marble.return')


def outcome(call):
    """What a call gives: its result, or its fault's first line."""
    try:
        return call()
    except compiler.CompilerError as fault:
        return 'fault: ' + str(fault).splitlines()[0]


def digest(result):
    return hashlib.sha256(repr(result).encode()).hexdigest()


def entries():
    """Each watched entry point on a program it reads, verifies and rewrites in a tenth of a second or so."""
    many = wide(20_000)
    small = program('[| [i == j] | i, j : Range 3 |]')
    return {
        'compile': lambda: compiler.compile(PROBE, SHORT, lower=False),
        'simulate': lambda: compiler.simulate(small),
        'verify': lambda: compiler.verify(many),
        'unfold': lambda: compiler.unfold(many),
        'normalize': lambda: compiler.normalize(many, {'N': '4'}),
        'check_normal': lambda: compiler.check_normal(many),
        'obligations': lambda: compiler.obligations(many),
        'apply_rule': lambda: compiler.apply_rule(many, compiler.rules()[0]),
    }


def long_entry(entry):
    """An entry point on work that runs past many of the watcher's intervals: until it is stopped, or for a second or so
    (the normalization of a sum of 4,000 shifted diagonals, in little memory)."""
    if entry == 'normalize':
        shifts = program('param n >= 1\n[| ' + ' + '.join(f'[i == (j + {t}) mod 2^n] * {t + 1}' for t in range(4000)) +
                         ' | i, j : Qubits n |]')
        return lambda: compiler.normalize(shifts, {'n': '40'})
    return {'compile': lambda: compiler.compile(PROBE, ENDLESS, lower=False),
            'simulate': lambda: compiler.simulate(PROBE, ENDLESS)}[entry]


def stopped_by_the_net(fault, allowance):
    """The net's located fault, with what decided: the memory in use at the net or past it."""
    assert isinstance(fault, str) and 'the compilation was stopped by the memory net' in fault, fault
    assert ' during ' in fault and 'steps of compilation_steps' in fault, fault
    assert f'it may use {allowance} bytes' in fault, fault
    now = int(re.search(r'(\d+) bytes now', fault)[1])
    in_use = re.search(r'bytes now, (\d+) of them in use', fault)
    assert in_use or 'bytes now, all of them in use' in fault, fault
    assert (int(in_use[1]) if in_use else now) >= allowance * 9 // 10, fault
    return now


# The share of what the process may use that it holds once a request is placed: past the net (90%), below the whole.
PLACED_AT_PERCENT = 95


def placed(request, block=0):
    """A request of `request` bytes, every page touched, in blocks of `block` (0: one block), for the next compilation's
    thread. Where it is placed, as the thread is created, the library reads what the process holds (the net's reading)
    and fixes what it may use so that it holds PLACED_AT_PERCENT of it (placed_allowance): whatever the host, the import
    and the entry point allocated before."""
    controls.marble_watch_allocate_on_worker(request, request, block, PLACED_AT_PERCENT)


def placed_allowance():
    """What the process may use, as the library fixed it where the last request was placed."""
    return controls.marble_watch_allowance()


def host_data(mib):
    """A notebook's arrays: live data the host keeps, every page written."""
    if mib:
        block = system.malloc(mib * MiB)
        assert block is not None
        ctypes.memset(block, 1, mib * MiB)


def touched(entry, host_mib, request_mib, block):
    """The host holds `host_mib` of data; the request touches `request_mib` more, in blocks of `block` bytes (0: one
    block), placed so that the process holds 95% of what it may use (placed). After the import alone the allocator
    keeps a few MB free, far below the 5% of the allowance between that and the net, so the memory in use is past the
    net and below the whole as the compilation starts. The net's contract: it asks the stop at its next reading, the
    compilation stops at its next check with its located fault, and the process lives on, whatever the compilation
    itself holds meanwhile (which the net counts as in use, and which may reach the whole before the fault is written:
    the net does not promise the memory held then, only the stop and the process). The next compilation gives what a fresh process gives: the
    stopped request's memory is freed blocks the allocator keeps where the system says so (one large block on macOS),
    or pages the allocator gives back (small blocks on macOS, and glibc's after the stop)."""
    call = long_entry(entry)
    host_data(host_mib)
    placed(request_mib * MiB, block)
    fault = outcome(call)
    allowance = placed_allowance()
    stopped_by_the_net(fault, allowance)
    return compiler.compile(PROBE, SHORT, lower=False)


def untouched(percent):
    """The host's data puts what the process holds at `percent` of what it may use, below the net, and each entry
    point's compilation thread reserves, untouched, as much again as the process may use: memory never written is not
    held, so no entry point is stopped and each gives what it gives in a fresh process."""
    calls = entries()
    expected = {name: outcome(call) for name, call in calls.items()}
    host_data(128)
    allowance = held() * 100 // percent
    controls.marble_watch_allow_memory(allowance)
    for name, call in calls.items():
        controls.marble_watch_allocate_on_worker(allowance, 0, 0, 0)
        given = outcome(call)
        assert given == expected[name], (name, given)
    return expected['compile']


def every_entry(percent):
    """The host's data puts what the process holds at `percent` of what it may use, past the net: each watched entry
    point on work that outlasts several of the watcher's intervals (the probe with 10,000 more operations, a tenth of a
    second or so each) is stopped by the net with its located fault, and the process lives on to the next. (MLIR's
    parser reads the program with no point where it could stop, about 1 KB of memory an operation: the whole allowance
    lies some 25 MB above, so that its growth stays below.)"""
    many = wide(10_000)
    calls = {'verify': lambda: compiler.verify(many), 'unfold': lambda: compiler.unfold(many),
             'normalize': lambda: compiler.normalize(many, {'N': '4'}),
             'check_normal': lambda: compiler.check_normal(many), 'obligations': lambda: compiler.obligations(many),
             'apply_rule': lambda: compiler.apply_rule(many, compiler.rules()[0])}
    host_data(256)
    allowance = held() * 100 // percent
    controls.marble_watch_allow_memory(allowance)
    for name, call in calls.items():
        fault = outcome(call)
        assert isinstance(fault, str) and 'the compilation was stopped by the memory net during ' in fault, (name, fault)
    controls.marble_watch_allow_memory(2 ** 63)
    return compiler.compile(PROBE, SHORT, lower=False)


def fragmented_free(total):
    """`total` bytes of 512-byte blocks, every page written, then freed but for one block a page: free memory the
    allocator keeps on pages that also hold a live block (most of `total`, on 4 KiB pages as on 16 KiB ones). The
    survivors, which the caller frees."""
    block = 512
    pointers = [system.malloc(block) for _ in range(total // block)]
    for pointer in pointers:
        assert pointer is not None
        ctypes.memset(pointer, 1, block)
    every = page // block
    for offset, pointer in enumerate(pointers):
        if offset % every:
            system.free(pointer)
    return pointers[::every]


def kept(percent):
    """Free memory the allocator keeps on pages that hold live blocks puts what the process holds at `percent` of what
    it may use (past the net, or past the whole); the allocator cannot say which of those pages are free, so it all
    counts as in use. A request then touches as much as would put the memory in use at 95% were that free memory not
    counted. The compilation (the short probe, which answers a stop only after a loop charged before it starts) is
    stopped by the net with its located fault and the process lives on: it is never ended for memory it held when the
    stop was asked."""
    expected = compiler.compile(PROBE, SHORT, lower=False)
    survivors = fragmented_free(128 * MiB)
    free = 128 * MiB - len(survivors) * 512
    allowance = held() * 100 // percent
    request = max(allowance * 95 // 100 - (held() - free), 0)
    controls.marble_watch_allow_memory(allowance)
    controls.marble_watch_allocate_on_worker(request, request, 0, 0)
    stopped_by_the_net(outcome(lambda: compiler.compile(PROBE, SHORT, lower=False)), allowance)
    for pointer in survivors:
        system.free(pointer)
    return expected


def reserved(mib):
    """The host holds a live block of `mib` it never wrote (np.zeros, calloc, reserve): no page of it is held. A request
    that touches 256 MiB, placed past the net (placed), is stopped; the next compilation gives the fresh result (the
    host's block makes the stopped request's freed memory count for nothing)."""
    block = system.malloc(mib * MiB)
    assert block is not None
    placed(256 * MiB)
    stopped_by_the_net(outcome(lambda: compiler.compile(PROBE, ENDLESS, lower=False)), placed_allowance())
    return compiler.compile(PROBE, SHORT, lower=False)


class MallInfo2(ctypes.Structure):
    _fields_ = [(name, ctypes.c_size_t) for name in
                ('arena', 'ordblks', 'smblks', 'hblks', 'hblkhd', 'usmblks', 'fsmblks', 'uordblks', 'fordblks',
                 'keepcost')]


def trimmed():
    """glibc: free chunks whose pages malloc_trim gave back (as the watcher's release after a stop does), which glibc's
    counts keep as free, and live host data outside the arenas. They are not held, so a request that puts what the
    process holds at 95% of what it may use is stopped by the net with its located fault; the next compilation gives
    the fresh result."""
    system.mallinfo2.restype = MallInfo2
    system.malloc_trim.argtypes = [ctypes.c_size_t]
    host = system.malloc(160 * MiB)  # above the threshold for a block mapped on its own: outside the arenas
    assert host is not None
    ctypes.memset(host, 1, 160 * MiB)
    chunk, guards, chunks = 64 << 10, [], []
    for _ in range(160 * MiB // chunk):  # arena chunks kept apart by small live guards, so they stay free chunks
        chunks.append(system.malloc(chunk))
        guards.append(system.malloc(64))
    for pointer in chunks:
        ctypes.memset(pointer, 1, chunk)
    written = held()
    for pointer in chunks:
        system.free(pointer)
    system.malloc_trim(0)
    # the trimmed state: most of the 160 MiB of free chunks no longer held (free or the trim gave their pages back),
    # while glibc's counts may still take them as free
    assert written - held() >= 120 * MiB, (written, held(), system.mallinfo2().fordblks)
    placed(128 * MiB)
    stopped_by_the_net(outcome(lambda: compiler.compile(PROBE, ENDLESS, lower=False)), placed_allowance())
    return compiler.compile(PROBE, SHORT, lower=False)


case, arguments = sys.argv[2], [int(argument) for argument in sys.argv[4:]]
cases = {
    'touched': lambda: touched(sys.argv[3], *arguments),
    'untouched': lambda: untouched(int(sys.argv[3])),
    'kept': lambda: kept(int(sys.argv[3])),
    'every_entry': lambda: every_entry(int(sys.argv[3])),
    'reserved': lambda: reserved(int(sys.argv[3])),
    'trimmed': trimmed,
    'fresh': lambda: compiler.compile(PROBE, SHORT, lower=False),
}
print('ok', digest(cases[case]()))
