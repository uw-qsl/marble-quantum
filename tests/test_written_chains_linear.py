"""A program written k levels deep holds memory at most linear in k (at most linear in the program's own size), whatever
the compile's step count sees. A chain of k scales by 2 held 6.5 GB at 20,000 levels while its steps stayed near
5,000,000, until the memory budget refused it; with no memory budget it ran to the memory net. Without sharing, the σ₁
certificate would write each bound's rule as the text of its part's rule and more (k texts of up to 11k characters), and
walk each member's window forms down to the leaf again (k walks of up to k parts). A bound's derivation shares its
part's (certify::Derivation), the window forms are kept per realization, and a merged e-class keeps one user of each key
(EGraph::rebuild).

Each memory case compiles one written shape (test_deep_native_compile's) at doubling depths in a child process with
the extension under test, and reads the most bytes the compile held in live blocks at once, above those live as it
began (compiler/unittests/CountBytesInUseTestLibrary.cpp, inserted into the child, counts every allocation and free):
what the compile asked for and had not freed, whatever the allocator keeps of freed blocks. A peak resident size
depends on that: on glibc the faults build's arrays 8,000 deep peaked low against 4,000 and 16,000 (a large block on
the heap or mapped by a threshold glibc moves as blocks are freed), and the upper half read 1.38 where the bytes the
compile held grow linearly. Those bytes grow at most linearly over the upper half of the depths (memory_order at most
LINEAR: linear, with slack for a container's growth, a vector or a table doubling its capacity), read as they are: a
compile's memory is phases, each a fixed part and a part linear in the depth, and its peak the largest phase's, at most
twice as much at twice the depth whichever phase holds it. A shallower compile's peak subtracted is not part of a
deeper one's where another phase holds that: written modules peaked in the compile's working set up to about 5,000
levels and in MLIR's parser past it (its state for each open level of nesting), never both at once, and that switch
read as growth (1.25 on the PC). Memory, not time: no clock is read.

A chain of k scales by 1/2 (or by 2) is the k-th scale of its leaf: its σ₁ certificate read every witness's form down
the chain, multiplying 2^−k into it, and its Ritz bound's determinants and the decider's questions about them carried
those k-bit coefficients (some printed and read again as text for each question): its steps grew as k^1.5 to k^2, and
past 1,000 levels one decision passed its limit and the certificate was cut. Now the witnesses' forms are read below a
class's scales and each bound is multiplied back by their modulus (Certifier::belowScales). Past 1,074 levels by 1/2,
every α at the size lay below the smallest normal double, so their double enclosures all overlapped and selection
compared each new α with every earlier one to find an equal one (expressions quadratic in k); a value whose enclosure
ends in the subnormals is now kept as it is, as one past the largest double is (Selector::interned).

A chain of k scales by −1 falls into two classes of k/2 nodes of one key each (all kept, each read through its own
written operands); its certificate pushed a witness through each class once per node, and a push read again while it was
being made failed and was made again by every node of the class above: time quadratic in k, which no step counted. Now a
push reads a class's nodes one per key (EGraph::nodesOnePerKey), a failure that read no push still being made is kept
(SharedAnswers::Making), and every node read, tuple tried and key written costs a step, so the steps see it. Its held
nodes (work.held, the same on every platform) and its peak memory grow linearly.

The work of the chains by 2 and by −1 at N = 2 through 16,000 levels grows at most linearly over the upper half of
its depths (growth_targets.order at most LINEAR_WORK; tests/work_measure.py's work: the meter's steps, the compiler's
count in the measure build), with no warning that a certificate was cut; over a circulant the chain by 1/2 costs at
most twice the chain over [i]. The chains by N and by 1/N through 4,000 levels, at one size and at two, are within
linear too: a level's alpha is the level below's times the factor as an open product (ExactExprs::mul_open), N^j one
power and not its digits. Keeping literal powers factored also bounds the work and retained limbs for 1/2 through
32,000 levels and for 1/3, including the work for 1/2 at two sizes. Over a circulant leaf the chain by 1/2 is within
linear too: a periodic stencil's reading of a factor is kept once for every term of its scope, not again at every
level (Scope::scopedReading), and a class's symbol keeps a coefficient scaled level after level as one power
(ClassSymbols: written out, level k wrote a number of k bits, 13,924 steps 8,000 deep where it is 3,654). A chain under a sum, the chain plus its leaf, is within linear by 2 and grows faster
than linearly by 1/2: the sum is read in place, its coefficients carrying f^k + 1 (SUMMED_POWERS). The remaining strict
expected failure applies only to the growth assertion. A compile that fails, a frontier
missing, or a certificate cut in the work tests fails outright.

The chains by 2 and by 1/2, at N = 2 and 5, stay proved tight at N = 5 with one constant at every depth: past about 440
levels by 1/2 the threshold search of α/lo's limit (Tight.cpp's tightByLimit) carried the 2^−k both share into every
coefficient it asked a sign of, and declined; each sign is now asked of the polynomial over its content. From 1,074
levels by 1/2 every bound's value lies below the least normal double, a subnormal or 0: the witnesses are ranked by
their values below the scales, and two values below the least normal double by the enclosure of their ratio
(Facts.cpp's strongerAt), so the Ritz bound is reported, not an entry's, and the ratio's upper end is one at every
depth."""
import functools
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

import growth_targets
from native_override import FRONT_END_ENV, TREE

import work_measure  # after native_override: MARBLE_NATIVE's extension

ROOT = Path(__file__).resolve().parent.parent

LINEAR = 1.2  # peak bytes in use: linear, with slack for a container doubling its capacity
LINEAR_WORK = growth_targets.LINEAR_ORDER
BASE_DEPTH = 100
DEPTHS = (2000, 4000, 8000, 16000)
# Nestings that hold little memory a level (MLIR's own: written modules, arrays and types), deep enough that what they
# hold is most of the peak, beside the compile's fixed working set: each compile takes under a second.
NESTING_DEPTHS = (8000, 16000, 32000, 64000)
# The leaf of every chain, [i] (i, j : Range N), or a circulant one, the cyclic shift by one.
CIRCULANT = '[$j == ($i + 1) mod N]'

# The library that counts the bytes in live blocks (CountBytesInUseTestLibrary.cpp), in the build tree under test; and
# the variable that inserts a library into a process before it starts. A sanitizer's runtime replaces the allocator
# (tools/pytest_asan.sh inserts it), and no bytes are counted beside it.
COUNTER = next((TREE / 'compiler' / 'unittests').glob('libmarble_count_bytes_test.*'), None)
INSERT = 'DYLD_INSERT_LIBRARIES' if sys.platform == 'darwin' else 'LD_PRELOAD'
SANITIZED = 'asan' in os.environ.get(INSERT, '')

# One compile of a written chain in a process of its own: the most bytes it held in live blocks at once above those
# live as it began (where the counter is inserted, else None), the report's work, held nodes, warnings and
# certificates.
CHILD = r'''
import ctypes, json, sys
import native_override  # noqa: F401  (MARBLE_NATIVE's extension, before marble loads one)
from marble_quantum._native import compiler, math
import work_measure
counter = None if sys.argv[1] == "-" else ctypes.CDLL(sys.argv[1])
budget = None if sys.argv[2] == "-" else math.Budget(certificate_steps_per_size=int(sys.argv[2]))
text = sys.stdin.read()
if counter is not None:
    counter.marble_peak_bytes_in_use.restype = ctypes.c_int64
    counter.marble_reset_peak_bytes_in_use()
    began = counter.marble_peak_bytes_in_use()
report = json.loads(compiler.compile(text, {"N": sys.argv[3:]}, {}, False, False, False, budget)[0])
peak = None if counter is None else counter.marble_peak_bytes_in_use() - began
print(json.dumps({'peak': peak, 'frontier': len(report['frontier']), 'work': work_measure.work(report),
                  'held': report['work']['held'], 'expressions': report['work']['expressions'],
                  'warnings': [w['code'] for w in report['warnings']],
                  'tight': [m['verdicts']['tight'] for m in report['frontier']],
                  'ratio_high': [m['ratio']['high'] for m in report['frontier']]}))
'''


def emitted(shape, depth, leaf=None, summed=False):
    """The compiler's input: test_deep_native_compile's shape at `depth`; `scales:F` is its chain of scales by F, over
    `leaf` in place of [i] where one is given; `summed`: the chain plus its leaf."""
    written, _, factor = shape.partition(':')
    text = subprocess.run([sys.executable, str(ROOT / 'tests' / 'test_deep_native_compile.py'), 'emit', written,
                           str(depth)], capture_output=True, text=True, env=FRONT_END_ENV, check=True).stdout
    text = text.replace('#marble.scalar<"2">', f'#marble.scalar<"{factor}">') if factor else text
    text = text.replace('(#marble.scalar<"$i">)', f'(#marble.scalar<"{leaf}">)') if leaf else text
    if summed:
        last = f'    marble.return %{depth} : !m\n'
        assert last in text, (shape, depth)
        text = text.replace(last, f'    %{depth + 1} = marble.add %{depth}, %0 : (!m, !m) -> !m\n'
                                  f'    marble.return %{depth + 1} : !m\n')
    return text


@functools.cache
def compiled(shape, depth, sizes=('2',), leaf=None, summed=False, certificate_steps=None):
    """One compile in a child process, read once for every test that asks for it. A compile that fails, or reports no
    frontier, fails the test outright (pytest.fail): a strict expected failure stands for the growth it names only."""
    limit = "-" if certificate_steps is None else str(certificate_steps)
    counting = COUNTER is not None and not SANITIZED
    # the child runs directly, under a timeout: a system binary between (perl's alarm) drops the variable that inserts
    # the counter on macOS
    env = {**FRONT_END_ENV, INSERT: str(COUNTER)} if counting else FRONT_END_ENV
    try:
        done = subprocess.run([sys.executable, '-c', CHILD, str(COUNTER) if counting else '-', limit, *sizes],
                              input=emitted(shape, depth, leaf, summed), capture_output=True, text=True, env=env,
                              timeout=120)
    except subprocess.TimeoutExpired:
        pytest.fail(f'{shape} {depth} levels deep did not compile within 120 s')
    if done.returncode != 0:
        pytest.fail(f'{shape} {depth} levels deep did not compile (exit {done.returncode}): {done.stderr[-1000:]}')
    measured = json.loads(done.stdout.strip().splitlines()[-1])
    if measured['frontier'] == 0:
        pytest.fail(f'{shape} {depth} levels deep reported no frontier')
    return measured


def growth_order(grown):
    """The order of growth over the upper half of `grown`'s depths; a ladder it cannot read fails the test outright."""
    order = growth_targets.order(grown)
    if order is None:
        pytest.fail(f'no order of growth over {grown}')
    return order


def memory_order(peaks):
    """The order of growth of a compile's peak bytes in use, (depth, bytes) on a doubling ladder: of the peaks as they
    are, above the bytes in use as each compile began, with no shallower compile's peak subtracted. Memory made of
    phases that each hold a fixed part and a part linear in the depth peaks at most twice as high at twice the depth,
    whatever the fixed parts and whichever phase holds each peak, so it reads at most 1 (and a container that doubles
    its capacity is as full at every rung of a doubling ladder)."""
    return growth_order(peaks)


def uncut(measured, shape, depth):
    """A compile whose certificate was not cut fails the test outright where it was: its work is not the whole work."""
    if 'certificate' in measured['warnings']:
        pytest.fail(f'the certificate of {shape} {depth} levels deep was cut: {measured["warnings"]}')
    return measured


def on_the_meters_steps(mark):
    """`mark` for a test of work (tests/work_measure.py), on the builds whose work is the meter's steps. On the
    compiler's own count (the measure build) the same ladders stay within linear over these depths, the written powers'
    quadratic part below the count's linear part, so there the test is a plain requirement."""
    return () if work_measure.COMPILER_COUNTS else (mark,)


MEMORY_LADDERS = (
    ('scales', DEPTHS),
    ('modules', NESTING_DEPTHS),
    ('arrays', NESTING_DEPTHS),
    ('types', NESTING_DEPTHS),
    # Three upper-half rungs span the depths where alpha stops fitting in a normal double.
    ('scales:1/2', (250, 500, 1000, 2000, 4000)),
    ('scales:-1', DEPTHS),
)


MEMORY_CASES = [pytest.param(shape, depths, id='scales by -1' if shape == 'scales:-1' else shape)
                for shape, depths in MEMORY_LADDERS]


@pytest.mark.parametrize('shape, depths', MEMORY_CASES)
def test_a_written_chains_memory_is_at_most_linear_in_its_depth(shape, depths):
    if SANITIZED:
        pytest.skip("a sanitizer's allocator is in the process: the bytes in live blocks are not counted beside it")
    if COUNTER is None:
        pytest.fail(f'the counter of bytes in live blocks is not built in {TREE} (marble_count_bytes_test)')
    peaks = [(depth, max(compiled(shape, depth)['peak'], 1)) for depth in depths]
    order = memory_order(peaks)
    assert order <= LINEAR, (shape, peaks, order)


def test_memory_made_of_linear_phases_reads_as_linear_and_a_quadratic_half_does_not():
    """memory_order on every ladder of the memory cases, of peaks made of one to four phases, each a fixed part (to
    4 MB), a part linear in the depth (to 1 KB a level) and a container that doubles its capacity, whichever phase holds
    each peak: at most LINEAR, so a switch between phases cannot read as growth (a shallow compile peaking in its
    working set, a deep one while parsing). And memory with a part growing as the depth squared that holds three quarters of the
    deepest peak, beside a fixed part a tenth of it (the memory cases' fixed working set is less), reads above LINEAR on
    each ladder."""
    chosen = random.Random(1206)
    for _ in range(2000):
        phases = [(chosen.uniform(0, 4e6), chosen.uniform(0, 1024), chosen.choice((0, 8, 16, 48)))
                  for _ in range(chosen.randint(1, 4))]
        for _, depths in MEMORY_LADDERS:
            peaks = [(depth, max(fixed + slope * depth + entry * 2 ** (depth - 1).bit_length()
                                 for fixed, slope, entry in phases)) for depth in depths]
            assert memory_order(peaks) <= LINEAR, (phases, peaks)
    for _, depths in MEMORY_LADDERS:
        top = depths[-1]  # the deepest peak 1: fixed 0.1, linear 0.15, squared 0.75
        peaks = [(depth, 0.1 + 0.15 * depth / top + 0.75 * (depth / top) ** 2) for depth in depths]
        assert memory_order([(depth, peak * 1e7) for depth, peak in peaks]) > LINEAR, peaks


@pytest.mark.parametrize('shape, depths', [
    pytest.param('scales:-1', DEPTHS, id='by -1'),
    pytest.param('scales', DEPTHS, id='by 2'),
    pytest.param('scales:1/2', DEPTHS, id='by 1/2'),
    pytest.param('scales:1/2', (4000, 8000, 16000, 32000), id='by 1/2 to 32000'),
    pytest.param('scales:1/3', DEPTHS, id='by 1/3'),
])
def test_a_chain_of_scales_holds_nodes_linear_in_its_depth(shape, depths):
    """The nodes the compile holds (work.held: the same on every platform), each limb of a number one. By −1 the levels
    fall into two classes of k/2 nodes of one key, and its powers are ±1. By 2, 1/2 or 1/3 each level holds the base
    and exponent, with a bounded exact number at small depths."""
    base = compiled(shape, BASE_DEPTH)['held']
    grown = [(depth, max(compiled(shape, depth)['held'] - base, 1)) for depth in depths]
    order = growth_order(grown)
    assert order <= LINEAR, (shape, grown, order)


WORK_CASES = [
    pytest.param('scales', ('2',), DEPTHS, None, id='by 2'),
    # By 1/2, N and 1/N the part that grows more than doubles at each doubling of the depth (by 1/2 the steps added
    # from one depth to the next are 19,000, 61,000 and 202,000): the written powers. It read as order 1.04 while the
    # leaf's witness search cost 22,000 steps more at every depth, and reads 1.12 since its polynomial products are
    # made by base (Product.cpp).
    pytest.param('scales:1/2', ('2',), DEPTHS, None, id='by 1/2'),
    pytest.param('scales:-1', ('2',), DEPTHS, None, id='by -1'),
    # tightByLimit's α/lo carried N^k in both P and Q (degree k in every sign it asked): order 1.31 to 4,000 levels and
    # the certificate cut there; P and Q are now taken over the power of N they share (Tight.cpp). And selection's α
    # at the size was N^j written out at every level: an open product now (ExactExprs::mul_open), within linear.
    pytest.param('scales:N', ('2',), (500, 1000, 2000, 4000), None, id='by N'),
    pytest.param('scales:1/N', ('2',), (500, 1000, 2000, 4000), None, id='by 1/N'),
    pytest.param('scales:1/2', ('2',), (4000, 8000, 16000, 32000), None, id='by 1/2 to 32000'),
    pytest.param('scales:1/2', ('2', '5'), DEPTHS, None, id='by 1/2 at two sizes'),
    pytest.param('scales:1/3', ('2',), DEPTHS, None, id='by 1/3'),
    # at N = 5 its levels wrote 5^(−j) out, and selection compared the αs by expanding them: open powers now, compared
    # by their exponents (ExactExprs::power_products_equal)
    pytest.param('scales:1/N', ('2', '5'), (500, 1000, 2000, 4000), None, id='by 1/N at two sizes'),
    pytest.param('scales:1/2', ('2',), (1000, 2000, 4000, 8000), CIRCULANT, id='by 1/2 of a circulant'),
]


@pytest.mark.parametrize('shape, sizes, depths, leaf', WORK_CASES)
def test_a_chain_of_scales_certifies_in_work_at_most_linear_in_its_depth(shape, sizes, depths, leaf):
    grown = [(depth, uncut(compiled(shape, depth, sizes, leaf), shape, depth)['work']) for depth in depths]
    order = growth_order(grown)
    assert order <= LINEAR_WORK, (shape, sizes, leaf, grown, order)


def test_repeated_rational_scales_take_linear_work_when_certification_is_capped():
    grown = []
    for depth in DEPTHS:
        result = compiled("scales:1/2", depth, certificate_steps=1)
        assert "certificate" in result["warnings"], result
        grown.append((depth, result["work"]))
    assert growth_order(grown) <= LINEAR_WORK, grown


# The sum's class holds an addition, not only scales, so its witnesses are read in it, not below scales
# (Certifier::belowScales): their forms, the Ritz bounds' determinants and the decider's questions about them carry the
# chain's factor beside the leaf's, f^k + 1, of k·log2|f| bits, in their coefficients, and the certificate's work on
# them grows faster than linearly in those bits. It is a function of the bits, not of the levels: 3.7M steps at 250
# levels by 1/16 as at 1,000 by 1/2, 1.2M at 125 by 1/16 as at 500 by 1/2.
SUMMED_POWERS = pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "a sum's class is read in place, not below scales: its witnesses' forms, Ritz determinants and decided questions "
    "carry f^k + 1, k·log2|f| bits, on which the certificate's work grows faster than linearly"))


# By 2 the ladder is within linear since a product of polynomials is made over one denominator and by base (1,537,786
# steps at 1,000 levels before, 184,390 after); by 1/2 it is 3,700,266 before and 517,754 after, order 1.19.
@pytest.mark.parametrize('shape', [pytest.param('scales', id='by 2'),
                                   pytest.param('scales:1/2', id='by 1/2', marks=on_the_meters_steps(SUMMED_POWERS))])
def test_a_chain_under_a_sum_certifies_in_work_at_most_linear_in_its_depth(shape):
    depths = (125, 250, 500, 1000)
    grown = [(depth, uncut(compiled(shape, depth, summed=True), shape, depth)['work']) for depth in depths]
    order = growth_order(grown)
    assert order <= LINEAR_WORK, (shape, grown, order)


@pytest.mark.parametrize('shape', ['scales', 'scales:1/2'])
def test_a_chain_of_scales_stays_proved_tight(shape):
    """One constant, and one upper end of the ratio, at every depth: past 1,074 levels by 1/2 every bound's value rounds
    to 0 as a double, and two rounded zeros ranked alike let the entry bound stand for the Ritz bound (ratio 2.0 and
    5.0 at N = 2 and 5 at 2,000 levels, √2 and 1.633 at 100); they are now ranked by the enclosure of their ratio
    (Facts.cpp's strongerAt)."""
    constants, highs = set(), set()
    for depth in (BASE_DEPTH, 500, 2000):
        measured = compiled(shape, depth, ('2', '5'))
        for tight in measured['tight']:
            assert tight['verdict'][-1] == 'yes', (shape, depth, tight)
            constants.add(tight['constant'][-1])
        highs.add(tuple(tuple(high) for high in measured['ratio_high']))
    assert len(constants) == 1, (shape, constants)
    assert len(highs) == 1, (shape, highs)


def test_a_chain_of_scales_by_one_half_reports_its_ritz_bound_where_its_values_are_subnormal():
    """From 1,074 levels by 1/2 every bound's value lies below the least normal double. At 1,074 the entry bound and the
    Ritz bound, 2^−1074 and 2^−1074·√2 at N = 2, rounded to one subnormal double and were ranked alike, so the entry
    bound's ratio, 2, was reported; values below the least normal double are now ranked by the enclosure of their ratio
    (Facts.cpp's strongerAt), and the ratio's upper end is the one at 100 levels."""
    expected = compiled('scales:1/2', BASE_DEPTH)['ratio_high']
    for depth in (1073, 1074, 1075):
        got = compiled('scales:1/2', depth)['ratio_high']
        assert got == expected, (depth, got, expected)


@pytest.mark.parametrize('shape, sizes, depth', [
    pytest.param('scales:1/N', ('2', '5'), 4000, id='by 1/N at two sizes'),
])
def test_a_chain_of_scales_is_certified_whole(shape, sizes, depth):
    """At two sizes, tightByLimit's α/lo for 1/N carried N^k in both P and Q and the certificate was cut
    at 4,000 levels; P and Q are now taken over the power of N they share."""
    measured = compiled(shape, depth, sizes)
    assert 'certificate' not in measured['warnings'], measured


def test_a_chain_of_scales_over_a_circulant_certifies_in_work_near_the_chain_over_its_index():
    """Over a circulant every level took the square root of its ever longer row sums for the uniform vector, which the
    scale's rule already carries: 5.19M steps at 8,000 levels by 1/2, the chain over [i] 204K. A scale's member now
    takes no uniform-vector bound (Certifier::memberStep): at most twice the chain over [i] (74K and 194K)."""
    plain = uncut(compiled('scales:1/2', 8000), 'scales:1/2', 8000)['work']
    circulant = uncut(compiled('scales:1/2', 8000, leaf=CIRCULANT), 'scales:1/2 over a circulant', 8000)['work']
    assert circulant <= 2 * plain, (circulant, plain)


def test_a_chain_whose_alphas_lie_below_the_doubles_builds_expressions_linear_in_its_depth():
    """Past 1,074 levels by 1/2 every α at the size lies below the smallest normal double: their double enclosures
    overlap, and selection's interning compared each new α exactly with every earlier one (22K expressions at 1,060
    levels, 469K at 2,000). An α whose enclosure ends in the subnormals is now kept as it is (Selector::interned)."""
    base = compiled('scales:1/2', BASE_DEPTH)['expressions']
    grown = [(depth, max(compiled('scales:1/2', depth)['expressions'] - base, 1)) for depth in (1500, 2000, 3000, 4000)]
    order = growth_order(grown)
    assert order <= LINEAR, grown
