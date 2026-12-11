#!/usr/bin/env python3
"""A coroutine of ours that takes a view or a reference that can bind a temporary.

The traversal coroutines (marble/math/TraversalFrame.h: `Traversal<...>`, `TraversalFrame<...>` and the names a file
gives them with `using`) start suspended: their body runs after the call's full expression has ended. A parameter
that views its argument (llvm::ArrayRef, llvm::StringRef, std::span, std::string_view, std::initializer_list,
llvm::function_ref) or a const or rvalue reference can then refer to a temporary that is gone when the body reads it:
`write(lx, {alpha})` reads a dead array. Such a parameter is taken by value (a std::vector, a std::string, the value
itself), or its argument must outlive the frame (a register of the caller's frame); the cases that pass
arguments which do outlive the frame are listed in tests/ledger/coroutine_view_parameters.tsv, to be worked off, and
any other is refused here.

  check_coroutine_parameters.py [ROOT]             check the compiler, math and bindings sources against the ledger
  check_coroutine_parameters.py --list [ROOT]      print every case, in the ledger's format
  check_coroutine_parameters.py --files FILE...    check these files alone, with no ledger (a planted case)
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER = Path('tests/ledger/coroutine_view_parameters.tsv')
SOURCES = ('compiler', 'math', 'bindings')
CORO_TYPES = ('Traversal', 'TraversalFrame')
ALIAS = re.compile(r'\busing\s+(\w+)\s*=\s*(?:[\w:]*::)?(?:' + '|'.join(CORO_TYPES) + r')\s*<')
LOCAL_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]+"([^"\n]+)"', re.MULTILINE)
VIEW = re.compile(r'\b(?:ArrayRef|StringRef|span|string_view|initializer_list|function_ref)\s*<|\bStringRef\b|'
                  r'\bstring_view\b')
CONST_REF = re.compile(r'\bconst\b[^&]*&(?!&)|&&')
ADVICE = ('takes a view or a reference that can bind a temporary, and the coroutine starts suspended, so it would '
          'read the argument after the call has ended: take the parameter by value (a std::vector, a std::string, '
          'the value), or pass an argument that lives in the caller\'s frame and list the case in ' + str(LEDGER))


LITERAL_OR_COMMENT = re.compile(r'R"(\w*)\(.*?\)\1"|//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'',
                                re.DOTALL)


def strip(text):
    """The text with comments and string and character literals blanked, lines kept."""
    return LITERAL_OR_COMMENT.sub(lambda m: re.sub(r'[^\n]', ' ', m.group(0)), text)


def closings(text):
    """Each opening parenthesis's position mapped to its closing one's, in one pass."""
    out, open_at = {}, []
    for m in re.finditer(r'[()]', text):
        if m.group(0) == '(':
            open_at.append(m.start())
        elif open_at:
            out[open_at.pop()] = m.start()
    return out


def parameters(text):
    """The parameter list split at its top-level commas."""
    out, depth, start = [], 0, 0
    for k, c in enumerate(text):
        if c in '(<[{':
            depth += 1
        elif c in ')>]}':
            depth -= 1
        elif c == ',' and depth == 0:
            out.append(text[start:k])
            start = k + 1
    if text[start:].strip():
        out.append(text[start:])
    return [' '.join(p.split()) for p in out]


ALIASES = {}


def brace_closings(text):
    """Each opening brace's position mapped to its closing one's."""
    out, open_at = {}, []
    for m in re.finditer(r'[{}]', text):
        if m.group(0) == '{':
            open_at.append(m.start())
        elif open_at:
            out[open_at.pop()] = m.start()
    return out


def alias_scopes(text):
    """Each name the text gives a coroutine type with `using`, and where it is visible: (name, kind, span). Given at
    namespace scope (kind 'global', span None) it is visible wherever the file is included; given in a class body
    (kind 'class') it is visible in class bodies (that class's and those deriving from it) and in member definitions
    (`Owner::Step Owner::walk(...)`), never as a namespace's name; given in any other block (kind 'block', a function's
    body) only in that block (its span)."""
    close_of = brace_closings(text)
    opened = []  # (kind, start) of each enclosing brace
    out = []
    events = sorted([(m.start(), 'alias', m.group(1)) for m in ALIAS.finditer(text)] +
                    [(m.start(), m.group(0), None) for m in re.finditer(r'[{}]', text)])
    for at, event, name in events:
        if event == '{':
            opened.append((brace_kind(text, at), at))
        elif event == '}':
            if opened:
                opened.pop()
        else:
            inner = next((scope for scope in reversed(opened) if scope[0] != 'namespace'), None)
            if inner is None:
                out.append((name, 'global', None))
            else:
                out.append((name, inner[0], (inner[1], close_of.get(inner[1], len(text)))))
    return out


def brace_kind(text, at):
    """What the brace at `at` opens: a namespace (or extern block), a class body, or any other block."""
    head = text[max(text.rfind(';', 0, at), text.rfind('{', 0, at), text.rfind('}', 0, at)) + 1:at]
    if re.search(r'\b(?:namespace|extern)\b', head):
        return 'namespace'
    if re.search(r'\b(?:class|struct|union)\b', head) and '(' not in head:
        return 'class'
    return 'block'


def class_bodies(text):
    """The span of every class body in the text."""
    close_of = brace_closings(text)
    return [(at, close_of.get(at, len(text))) for at in close_of if brace_kind(text, at) == 'class']


def aliases(path, seen=None):
    """The names the file and its local includes give the coroutine types: (global, in a class body). A name given in
    a class body is not a global name (a class-scoped `using Step = Traversal<...>` in an included
    header would make every `steps::Step stepOf(const X &)` a coroutine)."""
    if path in ALIASES:
        return ALIASES[path]
    seen = set() if seen is None else seen
    if path in seen or not path.is_file():
        return set(), set()
    seen.add(path)
    raw = path.read_text(encoding='utf-8', errors='replace')
    scoped = alias_scopes(strip(raw))
    names = {name for name, kind, _ in scoped if kind == 'global'}
    members = {name for name, kind, _ in scoped if kind == 'class'}
    for target in LOCAL_INCLUDE.findall(raw):
        for base in (path.parent, ROOT / 'compiler/lib', ROOT / 'compiler/include', ROOT / 'math/include',
                     ROOT / 'compiler'):
            if (base / target).is_file():
                more, more_members = aliases((base / target).resolve(), seen)
                names |= more
                members |= more_members
                break
    ALIASES[path] = (names, members)
    return names, members


def coroutine_parameters(text, names, rel, inside=None, members_only=False):
    """(file, function, parameter, line) of each coroutine of a type spelled by `names` whose parameter can bind a
    temporary; where `inside` is given, only those that start in one of its spans or, with `members_only`, that define
    a member out of its class (a qualified function name)."""
    if not names:
        return []
    names = sorted(names, key=len, reverse=True)
    coro = r'(?:[\w:]*::)?(?:' + '|'.join(map(re.escape, names)) + r')\b(?:\s*<[^;{}()]*?>)?'
    kept = (lambda at: True) if inside is None else (lambda at: any(a <= at < b for a, b in inside))
    found = []
    close_of = closings(text)
    # a lambda: [captures](parameters) [mutable] -> CoroType
    for m in re.finditer(r'\[[^\[\]]*\]\s*\(', text):
        close = close_of.get(m.end() - 1, -1)
        if close < 0 or not kept(m.start()):
            continue
        tail = re.match(r'\s*(?:mutable\s*)?->\s*' + coro, text[close + 1:])
        if not tail:
            continue
        named = re.search(r'(\w+)\s*=\s*$', text[max(0, m.start() - 80):m.start()])
        function = named.group(1) if named else 'a lambda'
        found += [(rel, function, p, text.count('\n', 0, m.start()) + 1)
                  for p in parameters(text[m.end():close]) if VIEW.search(p) or CONST_REF.search(p)]
    # a function: CoroType name(parameters) [const] { or ;
    for m in re.finditer(r'(?<![\w:<,])' + coro + r'\s+([\w:~]+)\s*\(', text):
        close = close_of.get(m.end() - 1, -1)
        member = members_only and '::' in m.group(1)
        if close < 0 or not (kept(m.start()) or member) or \
                not re.match(r'\s*(?:const\s*)?(?:noexcept\s*)?[{;]', text[close + 1:]):
            continue
        function = m.group(1)
        found += [(rel, function, p, text.count('\n', 0, m.start()) + 1)
                  for p in parameters(text[m.end():close]) if VIEW.search(p) or CONST_REF.search(p)]
    return found


def cases(path, root):
    """(file, function, parameter, line) of each coroutine parameter that can bind a temporary: a coroutine type
    spelled by its own name or a global alias anywhere; by a class-scoped alias (this file's or an include's) in a class
    body or a member definition; by a block-scoped alias of this file in its block."""
    text = strip(path.read_text(encoding='utf-8', errors='replace'))
    rel = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
    names, members = aliases(path.resolve())
    found = coroutine_parameters(text, set(CORO_TYPES) | names, rel)
    more = coroutine_parameters(text, members - names, rel, class_bodies(text), members_only=True)
    for name, kind, span in alias_scopes(text):
        if kind == 'block':
            more += coroutine_parameters(text, {name}, rel, [span])
    found += [case for case in more if case not in found]
    return found


def mentions(path, seen):
    """Whether the file or a local include names a coroutine type (the files worth reading)."""
    if path in seen:
        return seen[path]
    seen[path] = False
    text = path.read_text(encoding='utf-8', errors='replace')
    found = any(name in text for name in CORO_TYPES)
    for target in [] if found else LOCAL_INCLUDE.findall(text):
        for base in (path.parent, ROOT / 'compiler/lib', ROOT / 'compiler/include', ROOT / 'math/include',
                     ROOT / 'compiler'):
            if (base / target).is_file():
                found = mentions((base / target).resolve(), seen)
                break
        if found:
            break
    seen[path] = found
    return found


def scan(root):
    out = []
    seen = {}
    for folder in SOURCES:
        for path in sorted((root / folder).rglob('*')):
            if (path.suffix in ('.h', '.cpp') and 'build' not in path.relative_to(root).parts[:2] and
                    mentions(path.resolve(), seen)):
                out += cases(path, root)
    return out


def key(case):
    return '\t'.join(case[:3])


def main(argv):
    if argv[:1] == ['--files']:
        found = [c for f in argv[1:] for c in cases(Path(f), Path.cwd())]
        for file, function, parameter, line in found:
            print(f'{file}:{line}: {function}: the parameter `{parameter}` {ADVICE}')
        return 1 if found else 0
    listing = argv[:1] == ['--list']
    root = Path(argv[1 if listing else 0]).resolve() if argv[1 if listing else 0:] else ROOT
    found = scan(root)
    if listing:
        for case in sorted(set(map(key, found))):
            print(case)
        return 0
    ledger_path = root / LEDGER
    ledger = {line for line in ledger_path.read_text(encoding='utf-8').splitlines()
              if line and not line.startswith('#')} if ledger_path.is_file() else set()
    status = 0
    for file, function, parameter, line in found:
        if key((file, function, parameter)) not in ledger:
            print(f'{file}:{line}: {function}: the parameter `{parameter}` {ADVICE}')
            status = 1
    for stale in sorted(ledger - set(map(key, found))):
        print(f'{LEDGER}: `{stale}` is no longer a case: remove its row')
        status = 1
    return status


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
