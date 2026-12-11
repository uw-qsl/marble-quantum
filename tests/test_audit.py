"""The floating-point and fixed-width audit (tools/audit_fixed_width.py): every hit of its searches in the code has a
disposition, none left to review."""
import collections
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_every_hit_has_a_disposition():
    res = subprocess.run([sys.executable, str(ROOT / 'tools' / 'audit_fixed_width.py'), '--check'],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr


def test_the_listing_names_every_hit():
    res = subprocess.run([sys.executable, str(ROOT / 'tools' / 'audit_fixed_width.py')], capture_output=True, text=True)
    assert res.returncode == 0 and '## floating point: ' in res.stdout and '## 64-bit integer: ' in res.stdout, res.stderr


def floating_ledger():
    with (ROOT / 'tests' / 'ledger' / 'floating_point_uses.tsv').open(encoding='utf-8') as ledger:
        rows = [line.rstrip('\n').split('\t', 1) for line in ledger if not line.startswith('#')]
    assert rows[0] == ['path', 'code']
    return collections.Counter(tuple(row) for row in rows[1:])


def test_every_floating_point_use_in_the_code_is_listed():
    """MARBLE computes exactly, and a double is only an output or a choice no result depends on. Every use of floating
    point in the code (comments and messages apart) is a row of tests/ledger/floating_point_uses.tsv, by file and the
    line's code and not by a rule that takes a whole file: a use that is not listed fails here, to be shown an output
    (and given its rule in the audit) before its row is added; a row whose use is gone is taken out."""
    sys.path.insert(0, str(ROOT / 'tools'))
    import audit_fixed_width as audit
    found, listed = collections.Counter(audit.floating_uses()), floating_ledger()
    unlisted = sorted((found - listed).elements())
    gone = sorted((listed - found).elements())
    assert not unlisted, ('floating-point uses that are not listed (show each is an output, then add its row): '
                          + '; '.join(f'{path}: {code}' for path, code in unlisted[:8]))
    assert not gone, 'rows whose use is gone (take them out): ' + '; '.join(f'{p}: {c}' for p, c in gone[:8])


def test_a_new_floating_point_use_is_seen_where_its_files_rule_would_pass_it():
    """A double added to a file whose rule in the audit names any double there (selection's pricing) has a disposition,
    so the audit's own check passes it; the ledger does not hold it, and a second copy of a listed line is one use more
    than the ledger lists."""
    sys.path.insert(0, str(ROOT / 'tools'))
    import audit_fixed_width as audit
    planted = ('compiler/lib/Select/Pricing.cpp', 'const double guess = values.alpha.to_double();')
    assert audit.disposition(*planted) != 'REVIEW'
    found, listed = collections.Counter(audit.floating_uses()), floating_ledger()
    assert list((found + collections.Counter([planted]) - listed).elements()) == [planted]
    copied = next(iter(listed))
    assert list((found + collections.Counter([copied]) - listed).elements()) == [copied]


DEEP_NESTING = ('compiler/lib/Support/DeepNesting.cpp', 'compiler/include/marble/Support/DeepNesting.h')


def test_the_stack_rule_covers_the_text_and_the_stack_of_deep_nesting_and_nothing_else():
    """The 64-bit integers of Support/DeepNesting are the program text's offsets and nesting depth and the stack's
    bytes: each such hit, in the source and in its header, has the stack's disposition. A line of the same files about
    anything else is not exempted by the file it is in: it is left to review (the rule must not exempt the whole
    file)."""
    sys.path.insert(0, str(ROOT / 'tools'))
    import audit_fixed_width as audit
    hits = [h for h in audit.hits() if h[1] in DEEP_NESTING and h[0] == '64-bit integer']
    assert {h[1] for h in hits} == set(DEEP_NESTING), hits
    assert all(h[4] == audit.STACK for h in hits), [h for h in hits if h[4] != audit.STACK]
    for path in DEEP_NESTING:
        for line in ('std::uint64_t unrelated = 0;', 'const std::size_t count = terms.size();',
                     'std::int64_t offsetOfSomethingElse = 0;'):
            assert audit.disposition(path, line) == 'REVIEW', (path, line)


MEMORY_NET = ('compiler/lib/Support/ProcessMemory.cpp', 'compiler/lib/Support/ProcessMemory.h',
              'compiler/lib/Support/MemoryNet.cpp', 'compiler/lib/Support/MemoryNet.h',
              'compiler/lib/Support/CompilationWatch.cpp')


def test_the_memory_rule_covers_the_memory_nets_figures_and_nothing_else():
    """The 64-bit integers of the memory net's files are the process's memory as the system reports it, the count of
    the watcher's readings and the test's limits: each such hit has the memory disposition, and a line of the same files
    about anything else is left to review, not exempted by the file it is in."""
    sys.path.insert(0, str(ROOT / 'tools'))
    import audit_fixed_width as audit
    hits = [h for h in audit.hits() if h[1] in MEMORY_NET and h[0] == '64-bit integer' and h[4] != audit.COMMENT]
    assert {h[1] for h in hits} == set(MEMORY_NET), hits
    assert all(h[4] == audit.MEMORY for h in hits), [h for h in hits if h[4] != audit.MEMORY]
    for path in MEMORY_NET:
        for line in ('std::uint64_t unrelated = 0;', 'const std::size_t count = terms.size();',
                     'std::int64_t offsetOfSomethingElse = 0;'):
            assert audit.disposition(path, line) == 'REVIEW', (path, line)


KEPT_WORDS = 'compiler/lib/Support/KeptWords.h'


def test_the_kept_words_rule_covers_the_stated_words_and_nothing_else():
    """The 64-bit integers of Support/KeptWords.h are the words a compilation keeps, stated for each kind: each such hit
    has the kept words' disposition, and a line of the same file about anything else is left to review, not exempted by
    the file it is in."""
    sys.path.insert(0, str(ROOT / 'tools'))
    import audit_fixed_width as audit
    hits = [h for h in audit.hits() if h[1] == KEPT_WORDS and h[0] == '64-bit integer' and h[4] != audit.COMMENT]
    assert hits and all(h[4] == audit.KEPT for h in hits), [h for h in hits if h[4] != audit.KEPT]
    for line in ('std::uint64_t unrelated = 0;', 'const std::size_t count = terms.size();',
                 'std::int64_t offsetOfSomethingElse = 0;'):
        assert audit.disposition(KEPT_WORDS, line) == 'REVIEW', line
