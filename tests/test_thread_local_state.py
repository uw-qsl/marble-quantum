"""Every thread_local variable of the compiled code (the compiler, the math library, the bindings) is listed in
tests/ledger/thread_local_state.tsv with why it cannot carry anything from one compilation or write into the next.

A thread-local outlives the compilation and the write that set it. What a write keeps from one of its steps to a
later one belongs to that write (WriteContext::kept), which ends with it, so that a write that stops early leaves
nothing for the next: the torus network kept between its forward and backward pass in a thread-local list was that
fault. A thread_local the ledger does not list fails here, naming it and the place to keep such state instead; so
does a listed one that is gone."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / 'tests' / 'ledger' / 'thread_local_state.tsv'
FOLDERS = ('compiler/lib', 'compiler/include', 'math/lib', 'math/include', 'bindings')
# `thread_local`, then the declaration's type, then the variable's name before its initializer or its end
DECLARATION = re.compile(r'\bthread_local\b[^;=(){}]*?\b([A-Za-z_]\w*)\s*(?:=|;|\{)')


def declared_in(text):
    """The names of the thread_local variables declared in a source text, outside comments."""
    names = []
    for line in text.splitlines():
        match = DECLARATION.search(line.split('//')[0])
        if match:
            names.append(match.group(1))
    return names


def found():
    out = set()
    for folder in FOLDERS:
        for path in sorted((ROOT / folder).rglob('*')):
            if path.suffix in ('.cpp', '.h'):
                out.update((path.relative_to(ROOT).as_posix(), name)
                           for name in declared_in(path.read_text(encoding='utf-8')))
    return out


def listed():
    rows = [line.split('\t') for line in LEDGER.read_text(encoding='utf-8').splitlines()[1:] if line.strip()]
    malformed = [row for row in rows if len(row) != 3 or not row[2].strip()]
    assert not malformed, f'{LEDGER.name}: each row is a path, a name and why: {malformed}'
    return {(row[0], row[1]) for row in rows}


def test_every_thread_local_is_listed_with_why_it_cannot_leak():
    present, known = found(), listed()
    new = sorted(present - known)
    assert not new, (
        f'thread_local state not in {LEDGER.relative_to(ROOT)}: {new}. Keep what a write needs between its steps in the '
        'write (WriteContext::kept), what a compilation needs in the compilation; list a thread_local only with why it '
        'cannot carry anything from one compilation or write into the next')
    gone = sorted(known - present)
    assert not gone, f'listed in {LEDGER.relative_to(ROOT)} but no longer declared: {gone}'


def test_the_reader_finds_each_form_of_declaration():
    text = '\n'.join([
        'thread_local std::vector<std::pair<circuit::Qubit, std::shared_ptr<Network>>> open;',
        'static inline thread_local Match *active = nullptr;',
        'inline thread_local llvm::SmallVector<Ref> *choices = nullptr;',
        '    thread_local Scope *scope = nullptr;',
        'thread_local std::uint64_t made{0};',
        '// thread_local int commented = 0;',
        'int notThreadLocal = 0;',
    ])
    assert declared_in(text) == ['open', 'active', 'choices', 'scope', 'made']
