#!/usr/bin/env python3
"""The floating-point and fixed-width audit: every use of floating point or 64-bit integers in the C++, with the
reason it is safe (its disposition), recomputed from the code each time so that the listing cannot go stale.

    python tools/audit_fixed_width.py           # print the listing: each hit by kind and disposition
    python tools/audit_fixed_width.py --check   # exit 1, naming them, where hits have no disposition (tests/test_audit.py)
    python tools/audit_fixed_width.py --floating-uses   # every floating-point use in code, as the ledger lists them

The searches: floating point (double, float, F64Attr, FloatAttr, APFloat, std::acos, std::sqrt, std::fmod, M_PI, an
epsilon, std::numbers) in the C++ of compiler/, math/ and bindings/; and the 64-bit integers (int64_t, uint64_t,
size_t, long, an IntegerAttr, an i64 array) in compiler/ and bindings/ (marble_math's own are exact by its design: its
integers are FLINT's). Tests are not searched. A hit is given the first disposition whose rule matches (RULES: a path,
and optionally a pattern of its line); a hit no rule matches is REVIEW, which the check refuses."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FLOAT = re.compile(r'\bdouble\b|\bfloat\b|F64Attr|FloatAttr|APFloat|std::acos|std::sqrt|std::fmod|M_PI|epsilon|'
                   r'std::numbers::')
WIDE = re.compile(r'int64_t|uint64_t|\bsize_t\b|\blong\b|IntegerAttr|getI64|DenseI64ArrayAttr|\bi64\b')

# The memory net's files (their rule below; tests/test_audit.py reads it).
MEMORY_NET_FILES = (r'compiler/(lib/Support/(ProcessMemory|MemoryHeld|MemoryNet|CompilationWatch)\.(cpp|h)|'
                    r'include/marble/Support/CompilationWatch\.h)$')

# Dispositions, each a reason a hit cannot carry a value or an angle in doubles, or overflow at N = 2^100.
COMMENT = 'a comment or a message: text, not code'
ENCLOSURE = ('a certified enclosure: a ball\'s ends rounded outward, used where they are disjoint (dominance, '
             'interning) or as an upper bound; every decision that is not settled so is exact')
PRINTING = ("printing and reading: a file's literal, a block or matrix error bound, a report's decimal; the "
            "correctly rounded conversions")
SIMULATION = 'simulation: the test oracle in doubles (Simulate.h), never a compilation\'s decision'
FAULT = 'a fault point (angle-by-tolerance), compiled in only by the faults build'
STRUCTURE = ("the program's own structure: ids, indices and counts of terms, nodes, classes, rules and candidates, "
             "bounded by the budgets (nodes, held, work), which no target size changes")
FIXED_SHAPES = ('a parameter-free shape: extents, entries and indices of a fixed block, within Budget::construction_plan_size '
                '(dense, the fused sum, compression, the symmetry split, class matrices, the Schur test)')
EPSILON = ("a cost model's synthesis accuracy ε (Select/CostModel.h): an exact rational read exactly, its text in the "
           "report, not a floating-point epsilon")
THINNING = ("thinning's grid past Budget::candidates_per_class: the counts' doubles place a candidate in a cell and "
            "pick its representative (the cost breaking a tie), a choice of which candidate stands for the cell, never "
            "an order of two candidates or a value reported")
CIRCUIT = ('a written circuit at one target size: its gates (within Budget::circuit_gates), qubits and registers, and the '
           'bit positions, widths and shifts below them; at N = 2^100 a width is 100')
CHECKED = ('an exact integer narrowed where it is checked to fit what is done with it next (as_int64_safe_to_add, '
           'as_natural_at_most; a refusal or an internal error otherwise)')
MARSHAL = 'the Python boundary: sizes of the lists it hands over, and Python integers through Integer'
STACK = ("the program's text and the stack it is read on: offsets into the text and its nesting depth (at most its "
         "length), and the stack's bytes, which saturate at the largest value and are checked against the addresses a "
         "process has before they are narrowed; no target size reaches them")
MEMORY = ("the process's memory in bytes as the system reports it (the watcher's readings of the machine's memory, the "
          "container's limit, RLIMIT_AS, the footprint or the resident and swapped pages, the held pages of the "
          "allocator's regions of freed blocks, and the sizes of its blocks), the count of the watcher's readings, and the test's limits: "
          "compared with the memory net only, never a compilation's result")
COUNTS = ("a cost's value at a target size: math::Integer (exact) in Values and the report; a uint64_t only in a "
          "written circuit's Counts")
RANKING = ('a ranking of exact reindexings by an estimate of sigma_1 in doubles (power iteration): each candidate is exact and '
           'the one chosen is built exactly, its alpha the dense core\'s sigma_1; a poor estimate costs optimality, never '
           'soundness')

SIZING = ("the size of a certified enclosure's work: how many Euler-Maclaurin terms the Z_N estimator computes "
          "(math/lib/ExactFourier.cpp), its remainder then bounded exactly in arb, the ball's radius; a poor estimate costs "
          "width or work, never soundness")

MIDPOINT = ("a ball's midpoint as a double (RealBall::mid, ExactExprs::approx): an output, a value to show or a test's "
            "numeric check against a computation in doubles; no compilation reads it")

PRICED_DECIMAL = ("rounding priced factors from a certified binary64 interval: the integer conversion and products "
                  "are widened outward with nextafter; the printed value is used only if both widened endpoints round "
                  "alike. Missing precision, nonfinite endpoints and disagreement take the exact or Arb path")

KEPT = ("the words a compilation keeps, stated for each kind of thing kept (Support/KeptWords.h) and charged to its "
        "work: a count of what is kept, bounded by the budgets that bound the work, never a value at a target size")

RULES: list[tuple[str, str | None, str]] = [
    # (path regex, line regex or None, disposition)
    (r'.*', r'^\s*//', COMMENT),
    (r'compiler/lib/Support/KeptWords\.h$', r'Words\b', KEPT),
    (r'compiler/lib/Select/CostModel\.|compiler/include/marble/compiler/(Entry|Report)\.h|compiler/lib/(Entry|Compile)/|'
     r'bindings/Module\.cpp', r'\bepsilon(_\b|\b|OutsideDomain\b)(?!.*\b(double|float)\b)', EPSILON),
    (r'compiler/lib/Select/SelectionThin\.cpp', r'const double weight[RC] = |double alpha, t, r, qubits, cliffords, cost;', THINNING),
    (r'.*', r'//.*\b(double|float)\b.*$', None),  # a trailing comment: judged by the code before it (below)
    (r'math/lib/(Zero[A-Za-z]*|RationalSolve)\.|math/include/marble/math/ZeroSummand\.h', None, FIXED_SHAPES),
    (r'math/lib/ExactDecide\.cpp', r'kQuarterTolerance|approx\(angle\)', FAULT),
    (r'math/(include/marble/math/ExactValueQueries\.h|lib/ExactDecide\.cpp)$',
     r'\bscaled_decimal_from_bounds\(', PRICED_DECIMAL),
    (r'math/lib/ExactDecide\.cpp$',
     r'digits > std::numeric_limits<double>::digits10|scale\.bits\(\) [<>]=? .*numeric_limits<double>::|'
     r'constexpr double infinity = std::numeric_limits<double>::infinity|const double factor(Lo|Hi)? = |'
     r'const double (low|high) = std::nextafter|'
     r'all_of\(products, .*double value|const auto scientific = .*double endpoint', PRICED_DECIMAL),
    (r'math/lib/ExactDecide\.cpp|math/include/marble/math/ExactExpr\.h', r'approx', MIDPOINT),
    # ExactExprs::nearest: the written angle's double (a file's literal), correctly rounded from the exact value
    (r'math/lib/ExactDecide\.cpp|math/include/marble/math/ExactExpr\.h', r'nearest|arf_get_d', PRINTING),
    (r'math/lib/(Rational|Integer)\.cpp|math/include/marble/math/(Rational|Integer)\.h', None, PRINTING),
    # Dyadic::to_double: the report's enclosure printed from the exact ends rounded outward (Compile/Frontier.cpp), an
    # internal error's text; no decision reads it
    (r'math/include/marble/math/Dyadic\.h', r'to_double', PRINTING),
    (r'math/lib/ExactExpr\.cpp', r"double's range", COMMENT),
    (r'compiler/lib/Select/(Pricing|Selection)\.(cpp|h)|compiler/lib/Select/Realization\.h', r'double', ENCLOSURE),
    (r'math/lib/ExactFourier\.cpp', r'double|lgamma|log2', SIZING),
    (r'compiler/lib/Select/SelectionBlocks(Weights)?\.cpp', r'double|frexp|kMantissaBits', ENCLOSURE),
    (r'compiler/lib/Circuit/(Qasm|QasmAngle)\.|compiler/include/marble/Circuit/Qasm\.h|compiler/lib/Compile/Emit\.cpp',
     r'double|numbers::|to_chars', PRINTING),
    (r'compiler/lib/Circuit/Simulate', r'double|complex|numbers::', SIMULATION),
    (r'compiler/include/marble/Circuit/Simulate\.h|compiler/include/marble/compiler/Entry\.h|compiler/lib/Entry/',
     r'double|complex', SIMULATION),
    (r'bindings/', r'double|complex', SIMULATION),
    # the report's text of a bound's enclosure: its exact ends rounded outward to doubles, then to 17 digits
    (r'compiler/lib/Certify/Facts\.(cpp|h)$', r'double', PRINTING),
    # the report's text of α's enclosure, printed as a bound's is
    (r'compiler/lib/Compile/Frontier\.cpp$', r'printedEnds|const double (lo|hi) = enclosure\.', PRINTING),
    (r'compiler/lib/Construct/AnchoredSymmetry\.', r'double|complex|approx|std::norm|std::sqrt|std::conj', RANKING),
    (r'math/include/marble/math/RealBall\.h|math/lib/RealBall\.cpp', r'double mid\(|double RealBall::mid\(', MIDPOINT),
    # fixed width
    (r'bindings/', None, MARSHAL),
    (r'compiler/lib/.*', r'as_(int64_safe_to_add|natural_at_most)\(.*\)\.value\(\)', 'REVIEW'),  # .value() aborts
    (r'compiler/lib/.*', r'as_(int64_safe_to_add|natural_at_most)\(', CHECKED),
    # Support/DeepNesting: only the text's offsets and nesting depth (TextNesting, nestingOf's counter and index) and
    # the stack's bytes (its two constants, the saturating sum, the page-rounded size and the functions that pass
    # them); any other line of these files is reviewed like any other.
    (r'compiler/(lib/Support/DeepNesting\.cpp|include/marble/Support/DeepNesting\.h)$',
     r'\b(kStackAtNoNesting|kStackPerNestingLevel|kLargest|stackForNesting|runOnThreadWithStack|stackRefusal)\b|'
     r'\bstd::uint64_t (open|depth|bytes|page)\b|\bstd::size_t deepestOffset\b|'
     r'\bstd::size_t i = 0; i < text\.size\(\)|numeric_limits<std::size_t>::max\(\) - page\b|'
     r'static_cast<std::size_t>\(\(bytes \+ page\b', STACK),
    (r'compiler/(lib/Support/DeepNesting\.cpp|include/marble/Support/DeepNesting\.h)$', None, 'REVIEW'),
    # The memory net: what the system says of the process's memory (Support/MemoryHeld, Support/ProcessMemory), the
    # net's decision (Support/MemoryNet) and the watcher (Support/CompilationWatch): the memory figures by their names;
    # any other line of these files is reviewed like any other.
    (MEMORY_NET_FILES,
     r'\b(mayUse_?|margin_|limit_|holds|holdsMark_|readingsAtLimit_|nextTimedReading_|inUse_?|step|leadingNumber|'
     r'procText|got|memory_held_by_the_process|'
     r'containerLimit|countedBytes|residentPages|memory_the_process_holds|freed_memory_still_held|'
     r'mayUsePercentOfStart|malloc_size|resident|rlim_cur)\b|\b(pages|pageSize) = sysconf\b|'
     r'\bstd::uint64_t (value|bytes|number) = 0;|static_cast<std::uint64_t>\(pages\)|'
     r'numeric_limits<std::uint64_t>::max\(\)', MEMORY),
    (MEMORY_NET_FILES, None, 'REVIEW'),
    (r'compiler/lib/(Circuit|Lower)/|compiler/include/marble/Circuit/|compiler/lib/Dialect/Circuit/|'
     r'compiler/include/marble/Dialect/Circuit/|compiler/lib/Construct/(Registers|Loader|Uniform|MapWriter|MapLower|'
     r'MapLowerNumbers|MapLowerRegister|DiagonalBitsLeaf|DiagonalComparator|DiagonalPhase|DiagonalTable|DiagonalInterval|'
     r'DiagonalConstant|StepFormsArithmeticMaps|Gather|GatherLeaf|Characters|Walsh|WalshSumLower|WalshSumSelect|WalshSumWriter|'
     r'FourierCircuit|FourierOdd|FourierSuccess|FourierLemma|ProductBits|RankOne|RankOneLower|CompressionLower|SharedLower|'
     r'SparseDiagonal|Construction)\.|'
     r'compiler/lib/Construct/Arithmetic\.', None, CIRCUIT),
    (r'compiler/lib/Construct/(Symmetry|Compression|CompressionFrame|CompressionPlan|Dense|DenseCore|DenseReduce|'
     r'FusedCore|FusedSides|FusedSum|FusedSupport|FusedEdges)\.|compiler/lib/Select/(ClassMatrix|Schur|SchurSupport|'
     r'SharedBlocks|SelectionBlocks|SelectionBlocksRead|SelectionBlocksWeights|SelectionCompressed|SelectionShared|'
     r'SelectionAssembled|SelectionFused|Assembly|AssemblyNodes|Scalars)\.', None, FIXED_SHAPES),
    (r'compiler/lib/Select/(Pricing|Inventory|Combinators|Realization)\.|compiler/lib/Compile/(Frontier|Pipeline|'
     r'Emit)\.|compiler/include/marble/compiler/(Report|Compile)\.h|compiler/lib/Entry/', None, COUNTS),
    (r'compiler/lib/(Normalize|Saturate|Transforms|Dialect|Select|Compile|Construct|Certify)/|compiler/include/|'
     r'compiler/tools/', None, STRUCTURE),
]


def sources() -> list[str]:
    out = subprocess.run(['git', '-C', str(ROOT), 'ls-files', 'compiler', 'math', 'bindings'], capture_output=True,
                         text=True, check=True).stdout.split()
    return sorted(p for p in out if p.endswith(('.cpp', '.h')) and '/unittests/' not in p and '/tests/' not in p
                  and '/test/' not in p and (ROOT / p).is_file())


def disposition(path: str, line: str) -> str:
    code = line.split('//', 1)[0] if not line.lstrip().startswith('//') else line
    code = re.sub(r'"(?:\\.|[^"\\])*"', '""', code)  # a string literal's words are text, not code
    if not FLOAT.search(code) and not WIDE.search(code):
        return COMMENT  # the hit is in a comment or a message only
    for where, pattern, why in RULES:
        if why is None or not re.match(where, path):
            continue
        if pattern is None or re.search(pattern, code if why != COMMENT else line):
            return why
    return 'REVIEW'


def hits() -> list[tuple[str, str, int, str, str]]:
    out = []
    for path in sources():
        text = (ROOT / path).read_text(encoding='utf-8').splitlines()
        wide = path.startswith(('compiler/', 'bindings/'))
        for n, line in enumerate(text, 1):
            for kind, pattern in (('floating point', FLOAT), ('64-bit integer', WIDE)):
                if kind == '64-bit integer' and not wide:
                    continue
                if pattern.search(line):
                    out.append((kind, path, n, line.strip(), disposition(path, line)))
    return out


def floating_uses() -> list[tuple[str, str]]:
    """Every use of floating point in code (comments and messages apart), as (path, the line's code): what
    tests/ledger/floating_point_uses.tsv lists, so that a new use is seen and shown to be an output before it lands."""
    return sorted((path, code) for kind, path, _, code, why in hits() if kind == 'floating point' and why != COMMENT)


def listing() -> str:
    found = hits()
    lines = ['# The floating-point and fixed-width audit', '', 'Every hit of the searches, by kind and disposition.', '']
    for kind in ('floating point', '64-bit integer'):
        mine = [h for h in found if h[0] == kind]
        lines += [f'## {kind}: {len(mine)} hits', '']
        for why in dict.fromkeys(h[4] for h in mine):
            group = [h for h in mine if h[4] == why]
            lines += [f'### {why} ({len(group)})', '']
            lines += [f'- `{p}:{n}`: `{code[:110]}`' for _, p, n, code, _ in group]
            lines.append('')
    return '\n'.join(lines)


def main(argv: list[str]) -> int:
    if '--check' in argv:
        review = [f'{path}:{n}: {code}' for _, path, n, code, why in hits() if why == 'REVIEW']
        for line in review:
            print(line)
        if review:
            print(f'{len(review)} hits with no disposition: add a rule to RULES, or fix the code')
        return 1 if review else 0
    if '--floating-uses' in argv:  # the ledger's rows, to copy a new one from
        for path, code in floating_uses():
            print(f'{path}\t{code}')
        return 0
    print(listing())
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
