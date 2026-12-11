#!/usr/bin/env python3
"""The names check: fails when a retired name, a paper, a venue or a person, a name of the repository's authors, or a
path of the machine a file was made on appears in code, tests, messages or the repository's documents, so that one
vocabulary is used throughout and no file says who made it or where. A retired concept is checked in every form it
took, and nothing else: `kind` stays the word for a tag (SignKind, TokenKind); only the const and var kinds of axes are
retired.

    python tools/check_names.py [ROOT]     # the files under ROOT that git tracks or does not ignore (every file
                                           # when ROOT is no repository)

Exit 0 when clean; 1 with a line per finding: path:line: what was found, and its name now.

Skipped: the files of ALLOWED, each with its reason. Anywhere else, a line that keeps a retired name says why, in a
comment holding `check_names: allow` and the reason.
"""
from __future__ import annotations

import io
import re
import subprocess
import sys
import tokenize
from pathlib import Path

# Anywhere in a file or a path: code, comments, strings and prose.
WORDS = [
    (re.compile(r'\bD1(?:Result)?\b'), 'the denotation'),
    (re.compile(r'(?<![A-Za-z0-9])d1(?:_[a-z]+)?\b'), 'the denotation (`denotation::div`, `denotation.py`)'),
    (re.compile(r'\bT1\b'), 'normalization is sound'),
    (re.compile(r'\bR0\b|R₀'), 'the normalization rules'),
    (re.compile(r'\bterm (?:de)?composition\b'), 'exploration and selection'),
    (re.compile(r'\bmarble nf\b|\bcmd_nf\b'), '`marble core` and `marble reduce`'),
    (re.compile(r'\ball_const\b|\btypes[./]kinds\b|\bkind-as-written\b|\bkind mixes\b|\bconst kind|\bvar kind'),
     'fixed and parametric axes (`types/axes.py`, `all_fixed`)'),
    (re.compile(r'\blink normal form\b'), 'the old normal form, retired with its vocabulary'),
    (re.compile(r'\bmarble normalize\b|\bcmd_normalize\b'), '`marble reduce` (the paper\'s reduction)'),
    (re.compile(r'--exploratory\b'), '`--lenient` (the paper\'s exploration is another stage)'),
]
# The front end keeps MARBLE_FAULT; marble_math reads MARBLE_MATH_FAULT, the compiler MARBLE_COMPILER_FAULT.
FAULT = (re.compile(r'\bMARBLE_FAULT\b'), 'MARBLE_MATH_FAULT (MARBLE_FAULT is the front end\'s)')
# As identifiers in code only: the words occur in the programs' physics comments.
IDENTIFIERS = (re.compile(r'(?:link|chain|kernel|atom|kinds)s?'), 'retired with the old normal form, or `fixed_axes`')

ALLOWED = {
    'tools/check_names.py': 'it names the retired names',
    'tests/test_check_names.py': 'it plants retired names',
    'tests/ledger/decider.tsv': "the corpus's program paths, whose test cases keep their names (stress/D/D1.mb)",
}
ALLOWED_PREFIXES = {
    'eval/': 'the evaluation corpus as it was handed over: its programs, oracles and checker kept as they came',
}
# No paper, venue or person: standard names of results and objects stay (Jordan–Wigner, the Schur test, Gray code,
# Newton's lemma); a comment says what an operator or construction is, not who published it. The list holds the people
# and works the repository describes by content instead (the cost models' rotation synthesis and normal form, among
# others), and the forms a citation takes.
PEOPLE = (re.compile(r'(?<![A-Za-z])(?:Penuel|Kuklinski|Symons|Babbush|Gidney|M[öo]tt[öo]nen|Shende|Cuccaro|Draper|Alkadri|'
                     r'Unitaria|Qrisp|Monagan|Pearce|K[öo]ppe|Verdoolaege|Shukla|Vedula|Bergstra|Hirshfeld|Gonshor|'
                     r'Huet|Gily[ée]n|Kothari|Somma|S[üu]nderhauf|Dalzell|Montanaro|Bachmair|Plaisted|Lankford|'
                     r'Willsey|Kerenidis|Selinger|Kliuchnikov|Matsumoto|Amano|Bocharov|Roetteler|Paetznick|Svore|'
                     r'top88)(?![a-z])|\bet al\b|\barXiv\b|\bPhys\. ?Rev\b|\bPRX\b'),
          'a paper, a venue or a person: say what the operator or construction is')
# Who made a file, and where: no file names the repository's authors (each word of their names and their e-mail
# addresses, read from `git log`, so the check names nobody itself) or a path of the machine it was made on (a home
# directory, the system's temporary directories). A comment says what was decided and why, not who; a path is relative
# to the repository. Without a repository (an unpacked archive) only the paths are checked.
MACHINE = (re.compile(r'/(?:Users|home)/[\w.-]+|/private/(?:tmp|var)/|/var/folders/|\b[A-Za-z]:\\Users\\'),
           'a path of the machine it was made on: name it relative to the repository')
AUTHOR = "an author's name or address: say what was decided and why, not who"
IDENTITY_EXEMPT = {'tools/check_names.py', 'tests/test_check_names.py'}  # the check and its test, which plant them
PEOPLE_EXEMPT = {'tools/check_names.py', 'tests/test_check_names.py'}
# The places a paper is named: the source block that opens each eval program, which cites where its matrix and its
# reference alpha are printed (equation and page), so that each can be checked against the paper. The block is the
# program's first lines while they open with these words (a continuation line with `#   `); below it the rule holds.
# And the checks that do that (eval/sources/*.py): each writes a reference matrix from a paper's printed equations and
# compares a program with it, so it names the paper, the equation and the page it read.
SOURCE_PROGRAM = re.compile(r'eval/programs/[\w-]+\.mb')
# And the repository's own citation, which names the paper's authors and where it appeared: CITATION.cff (what GitHub's
# "Cite this repository" reads), and in a Markdown document a fenced block of BibTeX (from a line ```bibtex to the
# closing ```). A line elsewhere that links the paper says so with the marker.
CITATION_FILE = 'CITATION.cff'
BIBTEX_OPEN = re.compile(r'\s*```bibtex\s*$')
SOURCE_BLOCK = ('# Eval table row', '# Source:', '# Reference alpha:', '#   ')
SOURCE_CHECKS = re.compile(r'eval/sources/[\w-]+\.py')


def source_block(path: str, lines: list[str]) -> int:
    """How many of `lines` open the eval program `path` as its source block (0 for any other file)."""
    if SOURCE_PROGRAM.fullmatch(path) is None or not lines or not lines[0].startswith(SOURCE_BLOCK[0]):
        return 0
    n = 1
    while n < len(lines) and lines[n].startswith(SOURCE_BLOCK[1:]):
        n += 1
    return n
# Files kept as they were made: the fuzzer's findings, with the oracle names they were recorded under.
RECORDS = re.compile(r'tests/programs/fuzz-regressions/[0-9a-f]+/finding\.json')
CODE_SUFFIXES = {'.py', '.cpp', '.h', '.def', '.td', '.mb', '.sh', '.cmake', '.lark'}
# The standard libraries' sorts and heaps, replaced in the C++ by marble/math/Sorting.h's: libc++ and libstdc++ sort
# and sift by different algorithms, so a memoizing comparator would do different work, and the meter count differently,
# on macOS and on Linux. Checked in code only, outside comments and strings.
SORTS = [
    (re.compile(r'\b(?:std|llvm)\s*::\s*(?:ranges\s*::\s*)?(?:sort|stable_sort|partial_sort|partial_sort_copy|nth_element|'
                r'make_heap|push_heap|pop_heap|sort_heap|priority_queue|array_pod_sort|qsort)\b|(?<![\w:])qsort\s*\('),
     'marble::sort, marble::push_heap, marble::pop_heap or marble::PriorityQueue (marble/math/Sorting.h: one algorithm on '
     'every standard library)'),
    (re.compile(r'\bnamespace\s+\w+\s*=\s*(?:::\s*)?std\b'), 'no alias of std or std::ranges: it hides the sorts above'),
]
SORTS_CHECKED = ('math/', 'compiler/', 'bindings/', 'fuzz/')
# A platform's sizes: the bytes and the alignment of a type, a container's room. They differ between standard libraries
# (a string, a map or a function takes more bytes under one than under another), so a count read from them would
# charge different steps for the same compilation on different platforms, and a step count pinned on one would fail on
# another. What a compilation keeps is counted in words stated for each kind (compiler/lib/Support/KeptWords.h's
# kKeptWords). Checked in code only, in the C++ of SORTS_CHECKED, outside a static_assert (a check of a layout at build
# time counts nothing) and the files of PLATFORM_SIZES_ALLOWED.
PLATFORM_SIZES = (re.compile(r'\b(?:sizeof|alignof)\s*\(|\.\s*(?:capacity|bucket_count|max_bucket_count|max_size)\s*\('),
                  "words stated for each kind (Support/KeptWords.h's kKeptWords): a platform's sizes differ between "
                  "standard libraries, and a count read from them differs between platforms")
PLATFORM_SIZES_ALLOWED = {
    'math/include/marble/math/TraversalStorage.h': "the traversals' frame storage: it lays memory out by bytes, and "
                                                   "nothing it counts reaches the meter",
    'math/include/marble/math/TraversalFrame.h': "a traversal frame's allocation, by its promise's alignment",
    'math/lib/Measure.cpp': "the measure build's instrumentation counters, read by their bytes",
    'math/tests/TraversalFrameTest.cpp': "the frame storage's alignment, tested",
    'math/tests/TraversalAllocationTest.cpp': "the frame storage's alignment, tested",
}
# Comparisons whose number the platform's library decides. A standard ordered container decides for itself how many
# comparisons a lookup or an insertion makes, and of which keys (libc++ asks a node both ways round where libstdc++
# asks it once); so do the standard searches, merges and set operations (the standard bounds their comparisons, it does
# not fix them). A comparison of the caller's given to one of them, where it charges the meter or fills a memo (an exact
# comparison), would charge different steps for the same compilation on different platforms. So an ordered container
# takes its keys' standard order (std::less, std::greater) or none, and those algorithms take the standard comparisons
# and member projections alone; an order of the C++'s own keeps its values in a marble::OrderedTree, and searches with
# marble::lower_bound (marble/math/Searching.h), whose comparisons are the code's own. Checked in code only, in the C++
# of SORTS_CHECKED; a comparison that charges nothing (of plain numbers or names) may be marked.
ORDERED_CONTAINER = re.compile(r'\bstd\s*::\s*(set|map|multiset|multimap|flat_set|flat_map|flat_multiset|flat_multimap)'
                               r'\s*<')
# The arguments each algorithm's plainest form takes, as std:: names it (over iterators) and as std::ranges:: and llvm::
# do (over ranges); a caller's comparison or projection comes after them (partition_point's predicate always does).
LIBRARY_SEARCHES = {
    'lower_bound': (3, 2), 'upper_bound': (3, 2), 'equal_range': (3, 2), 'binary_search': (3, 2),
    'partition_point': (2, 1), 'includes': (4, 2), 'merge': (5, 3), 'inplace_merge': (3, 2), 'set_union': (5, 3),
    'set_intersection': (5, 3), 'set_difference': (5, 3), 'set_symmetric_difference': (5, 3), 'minmax': (2, 1),
    'minmax_element': (2, 1), 'is_permutation': (4, 2), 'next_permutation': (2, 1), 'prev_permutation': (2, 1),
}
LIBRARY_SEARCH = re.compile(r'\b(std\s*::\s*ranges|llvm|std)\s*::\s*(' + '|'.join(LIBRARY_SEARCHES) + r')\s*\(')
STANDARD_ORDER = re.compile(r'(?:::\s*)?std\s*::\s*(?:ranges\s*::\s*)?(?:less|greater)\s*(?:<[^<>]*>)?'
                            r'\s*(?:\(\s*\)|\{\s*\})?')
STANDARD_COMPARISON = re.compile(r'\{\s*\}|' + STANDARD_ORDER.pattern + r'|&\s*[\w:]+')
LIBRARY_ORDERS_NOW = ('marble::OrderedTree or marble::lower_bound (marble/math/Searching.h): their comparisons are the '
                      "code's own, where a standard library decides how many it makes, so a comparison that charges "
                      'would count differently on different platforms')
MARKER = 'check_names: allow'


def allowed(path: str) -> bool:
    return path in ALLOWED or any(path.startswith(p) for p in ALLOWED_PREFIXES) or RECORDS.fullmatch(path) is not None


CHAR_LITERAL = re.compile(r"'(?:\\.|[^'\\])'")


def code_lines(text: str, hash_comments: bool, preserve_columns: bool = False) -> list[tuple[int, str]]:
    """(line, its code): comments and string literals blanked, `//` and `/* */` (and `#` where hash_comments) read in
    order along the line, so a `/*` inside a string or a `//` comment opens nothing."""
    out = []
    in_block = False
    for n, line in enumerate(text.splitlines(), 1):
        code = []
        i = 0
        while i < len(line):
            if in_block:
                start = i
                end = line.find('*/', i)
                if end < 0:
                    break
                in_block, i = False, end + 2
                code.append(' ' * (i - start if preserve_columns else 1))
            elif line.startswith('/*', i):
                if preserve_columns:
                    code.append('  ')
                in_block, i = True, i + 2
            elif line.startswith('//', i) or (hash_comments and line[i] == '#'):
                break
            elif line[i] == '"':
                j = i + 1
                while j < len(line) and line[j] != '"':
                    j += 2 if line[j] == '\\' else 1
                code.append(' ' * (j + 1 - i if preserve_columns else 1))
                i = j + 1
            elif (char := CHAR_LITERAL.match(line, i)) is not None:  # 'x', '\n'; not an adjoint (QFT') or 1'000
                code.append(' ' * (char.end() - i if preserve_columns else 1))
                i = char.end()
            else:
                code.append(line[i])
                i += 1
        out.append((n, ''.join(code)))
    return out


def identifiers(path: str, text: str) -> list[tuple[int, str]]:
    """(line, name) of every identifier outside comments and strings."""
    if path.endswith('.py'):
        try:
            return [(t.start[0], t.string) for t in tokenize.generate_tokens(io.StringIO(text).readline)
                    if t.type == tokenize.NAME]
        except (tokenize.TokenError, SyntaxError, IndentationError):
            pass
    word = r'[A-Za-z_][\w-]*' if path.endswith(('.sh', '.cmake')) else r'[A-Za-z_]\w*'  # flags: -fsanitize=fuzzer-no-link
    return [(n, m.group(0)) for n, code in code_lines(text, hash_comments=True) for m in re.finditer(word, code)]


def check_file(path: str, text: str) -> list[str]:
    found = []
    lines = text.splitlines()
    for pattern, now in [(p, w) for p, w in WORDS] + ([FAULT] if not path.startswith('frontend/') else []):
        if not path.startswith('tests/programs/'):     # names of test cases (D1Q3, D1), which stay
            for m in pattern.finditer(path):
                found.append(f'{path}: the path has `{m.group(0)}`: {now}')
        for n, line in enumerate(lines, 1):
            if MARKER in line:
                continue
            for m in pattern.finditer(line):
                found.append(f'{path}:{n}: `{m.group(0)}`: {now}')
    if Path(path).suffix in CODE_SUFFIXES:
        pattern, now = IDENTIFIERS
        for n, name in identifiers(path, text):
            if pattern.fullmatch(name) and MARKER not in lines[n - 1]:
                found.append(f'{path}:{n}: the identifier `{name}`: {now}')
    return found


def check_sorts(path: str, text: str) -> list[str]:
    if not (path.startswith(SORTS_CHECKED) and path.endswith(('.cpp', '.h'))):
        return []
    lines = text.splitlines()
    found = []
    for n, code in code_lines(text, hash_comments=False):
        if MARKER in lines[n - 1]:
            continue
        for pattern, now in SORTS:
            for m in pattern.finditer(code):
                spelled = re.sub(r'\s+', '', m.group(0)).rstrip('(')
                found.append(f'{path}:{n}: `{spelled}`: {now}')
    return found


def bracketed(code: str, start: int, opening: str, closing: str) -> tuple[list[str], int] | None:
    """The top-level arguments between code[start] (`opening`) and its closing bracket, and the closing's place; none
    where it does not close."""
    begin, out = start + 1, []
    pairs = {'(': ')', '[': ']', '{': '}', opening: closing}
    stack = []
    for i in range(start, len(code)):
        c = code[i]
        if c in pairs and not (c == '<' and opening != '<'):
            stack.append(pairs[c])
        elif stack and c == stack[-1]:
            stack.pop()
            if not stack:
                out.append(code[begin:i])
                return [a for a in out if a.strip()], i
        elif c == ',' and len(stack) == 1:
            out.append(code[begin:i])
            begin = i + 1
    return None


def check_library_orders(path: str, text: str) -> list[str]:
    if not (path.startswith(SORTS_CHECKED) and path.endswith(('.cpp', '.h'))):
        return []
    lines = text.splitlines()
    numbered = code_lines(text, hash_comments=False, preserve_columns=True)
    code = '\n'.join(c for _, c in numbered)
    found = []

    def report(at: int, spelled: str) -> None:
        n = code.count('\n', 0, at) + 1
        if MARKER not in lines[n - 1]:
            found.append(f'{path}:{n}: `{spelled}`: {LIBRARY_ORDERS_NOW}')

    for m in ORDERED_CONTAINER.finditer(code):
        parsed = bracketed(code, m.end() - 1, '<', '>')
        order = 2 if 'map' in m.group(1) else 1
        if parsed is not None and len(parsed[0]) > order and STANDARD_ORDER.fullmatch(parsed[0][order].strip()) is None:
            report(m.start(), f'std::{m.group(1)}<…, {parsed[0][order].strip()}>')
    for m in LIBRARY_SEARCH.finditer(code):
        parsed = bracketed(code, m.end() - 1, '(', ')')
        if parsed is None:
            continue
        args = [a.strip() for a in parsed[0]]
        iterators, ranges = LIBRARY_SEARCHES[m.group(2)]
        over_ranges = m.group(1) != 'std' and not any(re.search(r'\b(?:begin|end)\b', a) for a in args)
        plain = ranges if over_ranges else iterators  # llvm's take ranges, as std::ranges' do
        if any(STANDARD_COMPARISON.fullmatch(a) is None for a in args[plain:]):
            report(m.start(), re.sub(r'\s+', '', m.group(0)).rstrip('('))
    return found


def check_platform_sizes(path: str, text: str) -> list[str]:
    if not (path.startswith(SORTS_CHECKED) and path.endswith(('.cpp', '.h'))) or path in PLATFORM_SIZES_ALLOWED:
        return []
    lines = text.splitlines()
    pattern, now = PLATFORM_SIZES
    found = []
    for n, code in code_lines(text, hash_comments=False):
        if MARKER in lines[n - 1] or code.lstrip().startswith('static_assert'):
            continue
        for m in pattern.finditer(code):
            spelled = re.sub(r'[\s.(]+', '', m.group(0))
            found.append(f'{path}:{n}: `{spelled}`: {now}')
    return found


# Each exit is reviewed in its function, with an adjacent proof that the compiler owns the invariant.
# Patterns start at the definition and end at the brace that opens its body. The enclosing blocks identify
# the reviewed branch and keep an exit inside a nested function from inheriting the exception.
REVIEWED_EXITS = {
    'compiler/lib/Construct/Construction.h': [
        (r'class MissingPrice\s*\{',
         r'static std::optional<MissingPrice> forPremise\(math::Truth holds, std::string why, std::string hint = \{\}\)\s*\{',
         'llvm_unreachable("unknown premise");', ()),
    ],
    'compiler/lib/Construct/DenseScaled.cpp': [
        (None, r'Rational over\(const Rational &p, const Rational &q\)\s*\{',
         'llvm_unreachable("a scaled reduction uses a nonzero divisor");', ('if (!out.has_value())',)),
    ],
    'compiler/lib/Entry/Compilation.h': [
        (r'class Compilation\s*\{',
         r'explicit Compilation\(const math::Budget &budget, std::string_view cost = \{\}\)\s*'
         r': cost_\(cost\), handler_\(sources_, &context_, stream_\), observe_\(&context_,[\s\S]*?'
         r'\}\)\s*\{',  # to the end of the diagnostics handler's lambda, whatever blocks its body holds
         'llvm_unreachable("a fresh dialect holds no Context, so it takes a budget");',
         ('if (mlir::failed(context_.getOrLoadDialect<MarbleDialect>()->setBudget(budget)))',)),
    ],
    'compiler/lib/Normalize/BodyViews.cpp': [
        (None, r'mlir::FailureOr<std::vector<math::ExprId>> operandsOf\(Queries &queries, math::ExprId e, View view\)\s*\{',
         'llvm_unreachable("a view of each kind");', ()),
    ],
    'compiler/lib/Select/SearchOutcome.h': [
        (None, r'inline std::string_view reasonText\(UnfinishedReason reason\)\s*\{',
         'llvm_unreachable("unknown unfinished-attempt reason");', ()),
        (r'struct NotFinished\s*\{', r'\[\[nodiscard\]\] std::string adviceForReport\(\) const\s*\{',
         'llvm_unreachable("unknown unfinished-attempt reason");', ()),
    ],
    'math/lib/ExactForms.cpp': [
        (None, r'std::uint32_t ExactExprs::registered\(Registered entry\)\s*\{', 'std::abort();',
         ('for (std::size_t k = 0; k < functions_.size(); ++k)', 'if (functions_[k].name == entry.name)',
          'if (static_cast<bool>(functions_[k].enclose) != static_cast<bool>(entry.enclose))')),
    ],
}
PROCESS_EXIT = re.compile(r'\b(?:report_fatal_error|llvm_unreachable|abort|__builtin_trap)\b|\bassert\s*\(\s*false\b')
EXIT_SUFFIXES = {'.cc', '.cpp', '.cxx', '.h', '.hh', '.hpp', '.hxx', '.inc', '.ipp', '.tpp', '.def', '.td'}


def definition_body(code: str, definition: str) -> tuple[int, int] | None:
    """Offsets of the inside of a uniquely identified definition's outer braces."""
    matches = list(re.finditer(r'^\s*' + definition, code, re.MULTILINE))
    if len(matches) != 1:
        return None
    start = matches[0].end()
    depth = 1
    for brace in re.finditer(r'[{}]', code[start:]):
        depth += 1 if brace.group() == '{' else -1
        if depth == 0:
            return start, start + brace.start()
    return None


def reviewed_exit_ranges(path: str, code: str) -> list[tuple[int, int, str, tuple[str, ...]]]:
    ranges = []
    for owner, function, call, blocks in REVIEWED_EXITS.get(path, ()):
        body = definition_body(code, owner) if owner else (0, len(code))
        if body is not None:
            start, end = body
            function_body = definition_body(code[start:end], function)
            if function_body is not None:
                first, last = function_body
                ranges.append((start + first, start + last, call, blocks))
    return ranges


def enclosing_blocks(code: str, start: int, end: int) -> tuple[str, ...]:
    openings = []
    for brace in re.finditer(r'[{}]', code[start:end]):
        if brace.group() == '{':
            openings.append(start + brace.start())
        else:
            openings.pop()
    return tuple(code[code.rfind('\n', 0, at) + 1:at].strip() for at in openings)


def check_process_exits(path: str, text: str) -> list[str]:
    if not path.startswith(('compiler/', 'math/', 'bindings/')) or Path(path).suffix not in EXIT_SUFFIXES:
        return []
    code = '\n'.join(line for _, line in code_lines(text, hash_comments=False))
    remaining = reviewed_exit_ranges(path, code)
    lines = text.splitlines()
    found = []
    for match in PROCESS_EXIT.finditer(code):
        n = code.count('\n', 0, match.start()) + 1
        call = lines[n - 1].strip().split(' //', 1)[0].rstrip()
        reviewed = next((site for site in remaining
                         if site[0] <= match.start() < site[1] and site[2] == call
                         and enclosing_blocks(code, site[0], match.start()) == site[3]), None)
        if reviewed is not None:
            remaining.remove(reviewed)
        else:
            found.append(f'{path}:{n}: `{match.group(0)}`: return a located compiler fault or prove it unreachable')
    return found


def check_fault_diagnostics(path: str, text: str) -> list[str]:
    if not (path.startswith('compiler/') and path.endswith(('.cpp', '.h'))):
        return []
    # Locate emission in code so comments and string literals cannot start a match. Inspect the
    # diagnostic's original statement for fault codes and fault wording, including split streams.
    clean = '\n'.join(code for _, code in code_lines(text, hash_comments=False, preserve_columns=True))
    calls = re.finditer(r'\b(?:emitError|emitOpError|emitWarning|emitOpWarning)\s*\(', clean)
    typed_errors = set(re.findall(r'\bmath\s*::\s*Error\b(?:\s+const\b)?\s*[&*]?\s*([A-Za-z_]\w*)', clean))
    original_lines = text.splitlines()
    found = []
    for call in calls:
        line = clean.count('\n', 0, call.start())
        end = clean.find(';', call.end())
        if end < 0:
            continue
        last = clean.count('\n', 0, end)
        first_column = call.start() - clean.rfind('\n', 0, call.start()) - 1
        last_column = end - clean.rfind('\n', 0, end) - 1
        if line == last:
            statement = original_lines[line][first_column:last_column]
        else:
            statement = '\n'.join([original_lines[line][first_column:], *original_lines[line + 1:last],
                                   original_lines[last][:last_column]])
        emitted_messages = re.findall(r'\b(\w+)\s*(?:\.|->)\s*message\b', clean[call.start():end])
        if typed_errors.intersection(emitted_messages) or re.search(
                r'\binternal_error\s*\(|ErrorCode::internal\b|error\.internal\b|internal error|compiler fault',
                statement, flags=re.I):
            found.append(f'{path}:{line + 1}: use reportInternalError for compiler faults')
    return found


def tracked(root: Path) -> list[str]:
    res = subprocess.run(['git', '-C', str(root), 'ls-files', '-z', '--cached', '--others', '--exclude-standard'],
                         capture_output=True, text=True)
    if res.returncode == 0:
        return [p for p in res.stdout.split('\0') if p]
    return sorted(str(p.relative_to(root)) for p in root.rglob('*') if p.is_file())


def citation_lines(path: str, lines: list[str]) -> set[int]:
    """The numbers (from 1) of the lines of a Markdown document inside a fenced block of BibTeX, its fences included."""
    if not path.endswith('.md'):
        return set()
    out, inside = set(), False
    for n, line in enumerate(lines, 1):
        if inside or BIBTEX_OPEN.fullmatch(line):
            out.add(n)
            inside = not (inside and line.strip() == '```')
    return out


def check_people(path: str, text: str) -> list[str]:
    if path in PEOPLE_EXEMPT or SOURCE_CHECKS.fullmatch(path) or path == CITATION_FILE:
        return []
    pattern, now = PEOPLE
    found = [f'{path}: the path has `{m.group(0)}`: {now}' for m in pattern.finditer(path)]
    lines = text.splitlines()
    cited = source_block(path, lines)
    citation = citation_lines(path, lines)
    for n, line in enumerate(lines, 1):
        if n > cited and n not in citation and MARKER not in line:
            found += [f'{path}:{n}: `{m.group(0)}`: {now}' for m in pattern.finditer(line)]
    return found


def authors(root: Path) -> re.Pattern | None:
    """The repository's authors as one pattern, in any case and as whole words: each word of three letters or more of
    a name, each e-mail address and its part before the @. None without a repository or without commits."""
    res = subprocess.run(['git', '-C', str(root), 'log', '--format=%an%x00%ae'], capture_output=True, text=True)
    if res.returncode != 0:
        return None
    words = set()
    for line in res.stdout.splitlines():
        name, _, mail = line.partition('\0')
        words |= set(re.findall(r'[^\W\d_]{3,}', name))
        if mail:
            words |= {mail, mail.split('@')[0]}
    if not words:
        return None
    either = '|'.join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    return re.compile(rf'(?<![A-Za-z0-9])(?:{either})(?![A-Za-z0-9])', re.IGNORECASE)


def check_identity(path: str, text: str, author: re.Pattern | None) -> list[str]:
    if path in IDENTITY_EXEMPT:
        return []
    checks = [MACHINE] + ([(author, AUTHOR)] if author is not None else [])
    found = [f'{path}: the path has `{m.group(0)}`: {now}' for pattern, now in checks for m in pattern.finditer(path)]
    lines = text.splitlines()
    citation = set(range(1, len(lines) + 1)) if path == CITATION_FILE else citation_lines(path, lines)
    for n, line in enumerate(lines, 1):
        if MARKER not in line:  # a citation names its authors; a path of the machine is reported there too
            line_checks = checks[:1] if n in citation else checks
            found += [f'{path}:{n}: `{m.group(0)}`: {now}' for pattern, now in line_checks for m in pattern.finditer(line)]
    return found


def main(argv: list[str]) -> int:
    root = Path(argv[1] if len(argv) > 1 else Path(__file__).resolve().parent.parent)
    found = []
    author = authors(root)
    for path in tracked(root):
        try:
            text = (root / path).read_text(encoding='utf-8')
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue
        found += check_people(path, text)
        found += check_identity(path, text, author)
        found += check_sorts(path, text)
        found += check_platform_sizes(path, text)
        found += check_library_orders(path, text)
        found += check_process_exits(path, text)
        found += check_fault_diagnostics(path, text)
        if not allowed(path):
            found += check_file(path, text)
    for line in found:
        print(line)
    if found:
        print(f'check_names: {len(found)} findings')
    return 1 if found else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
