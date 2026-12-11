"""No two definitions of one class: two classes of one name (an ODR violation that no compiler or linker reports)
could free a pointer the program never allocated. Every class, struct, union or enum defined at namespace level in the C++ trees
linked together (math/, compiler/, bindings/, fuzz/; headers and sources, outside anonymous namespaces) has a fully
qualified name that no other file defines, an explicit specialization's template arguments part of its name.

The scan reads the code, not its layout: comments, string and character literals and preprocessor lines are taken out,
and the namespaces are followed by their braces, not by their closing comments. Inline functions are not scanned: an
overload set shares a name lawfully, and a function defined twice under one signature is the linker's to report
where it is not inline."""
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TREES = ('math', 'compiler', 'bindings', 'fuzz')

# comments, raw strings, strings and character literals (a ' after a digit or letter is a digit separator, unless the
# letters are a literal's prefix: u8, u, U, L), in one pass
NOISE = re.compile(r'//[^\n]*|/\*.*?\*/|R"([^(\s]*)\(.*?\)\1"|"(?:\\.|[^"\\\n])*"'
                   r"|\b(?:u8|[uUL])'(?:\\.|[^'\\\n])+'|(?<![\w])'(?:\\.|[^'\\\n])+'", re.S)
PREPROCESSOR = re.compile(r'^[ \t]*#(?:[^\n]*\\\n)*[^\n]*', re.M)
ATTRIBUTE = r'(?:\[\[[^\]]*\]\]\s*)?'
TEMPLATE_ARGS = r'(?:\s*<[^;{}]*?>)?'
TOKEN = re.compile(
    # a named namespace: a::b, a::inline b, an inline one, attributes before or after the name
    r'\b(?:inline\s+)?namespace\s+' + ATTRIBUTE + r'(?P<ns>\w+(?:\s*::\s*(?:inline\s+)?\w+)*)\s*' + ATTRIBUTE + r'\{'
    r'|\bnamespace\s*\{'  # an anonymous one
    r'|\bextern\s*\{'  # a linkage block (its string taken out): transparent
    # a class's head: its key, attributes and alignas, its name (Foo<T>::Bar, hash<A>), final, a base clause
    r'|\b(?:class|struct|union|enum(?:\s+class|\s+struct)?)\s+' + ATTRIBUTE + r'(?:alignas\s*\([^)]*\)\s*)?'
    r'(?P<name>\w+' + TEMPLATE_ARGS + r'(?:::\w+' + TEMPLATE_ARGS + r')*)\s*(?:final\s*)?(?::(?!:)[^;{}]*)?(?=[{;])'
    r'|[{}]')


def code(text: str) -> str:
    """The text with its comments, literals and preprocessor lines blanked (their newlines kept, for line numbers)."""
    blank = lambda m: re.sub(r'[^\n]', ' ', m.group(0))
    return PREPROCESSOR.sub(blank, NOISE.sub(blank, text))


def definitions(path: Path):
    """(qualified name, line) of each class defined at namespace level outside anonymous namespaces (the global one
    included)."""
    text = code(path.read_text(errors='replace'))
    frames: list[tuple[str, str]] = []  # ('ns', name) ('' anonymous), ('linkage', ''), ('block', '')
    pending: tuple[str, str] | None = None  # what the next { opens
    for m in TOKEN.finditer(text):
        token = m.group(0)
        if token == '}':
            assert frames, f'{path}: a }} closes nothing (the scan misread the code)'
            frames.pop()
            continue
        if token == '{':
            frames.append(pending or ('block', ''))
            pending = None
            continue
        if m.group('ns') is not None or re.match(r'namespace\s*\{', token):
            frames.append(('ns', re.sub(r'\s+', '', re.sub(r'\binline\s+', '', m.group('ns') or ''))))
            continue
        if token.startswith('extern'):
            frames.append(('linkage', ''))
            continue
        # a class's head: a definition where a { follows it, at namespace level, outside an anonymous namespace
        if text[m.end()] == '{':
            pending = ('block', '')
            spaces = [name for kind, name in frames if kind == 'ns']
            if all(kind != 'block' for kind, _ in frames) and '' not in spaces:
                name = re.sub(r'\s+', '', m.group('name')).replace('<::', '<')
                yield '::'.join([*spaces, name]), text.count('\n', 0, m.start()) + 1
    assert not frames, f'{path}: braces left open (the scan misread the code)'


def files():
    for top in TREES:
        for path in (ROOT / top).rglob('*'):
            if path.suffix in ('.h', '.cpp') and 'build' not in path.parts:
                yield path


def test_no_class_is_defined_twice():
    seen = defaultdict(list)
    for path in files():
        for name, line in definitions(path):
            seen[name].append(f'{path.relative_to(ROOT)}:{line}')
    twice = {name: where for name, where in seen.items() if len({w.split(':')[0] for w in where}) > 1}
    assert not twice, twice


def test_the_scanner_finds_a_clash(tmp_path):
    a = tmp_path / 'a.h'
    b = tmp_path / 'b.cpp'
    a.write_text('namespace marble::math {\nclass Ball {\n};\n} // namespace marble::math\n')
    b.write_text('namespace marble::math {\nnamespace {\nclass Ball {\n};\n} // namespace\nclass Ball; // a note\n'
                 'struct Ball {\n};\nstruct Other::Ball {\n};\n} // namespace marble::math\n')
    assert list(definitions(a)) == [('marble::math::Ball', 2)]
    # the anonymous one and the declaration are not; a member class is its class's
    assert list(definitions(b)) == [('marble::math::Ball', 7), ('marble::math::Other::Ball', 9)]


def test_the_scanner_reads_code_not_layout(tmp_path):
    c = tmp_path / 'c.cpp'
    c.write_text(
        'namespace marble {\n'
        'namespace {\n'
        'struct Hidden {};\n'
        '}\n'  # the anonymous namespace closed with no comment
        'enum class Kind : int { a, b };\n'
        'const char *s = "} namespace x {";\n'  # braces in a string
        "char brace = '{';\n"
        'int n = 1\'000;\n'  # a digit separator, not a character literal
        '/* } */\n'
        '#define OPEN {\n'
        'template <class T> struct Box { struct Inner {}; };\n'  # a member class is its class's
        'void f() { struct Local {}; }\n'  # a local class is no one's
        '}\n'
        'namespace std {\n'
        'template <> struct hash<marble::A> {};\n'
        'template <> struct hash<marble::B> {};\n'
        '}\n')
    assert list(definitions(c)) == [('marble::Kind', 5), ('marble::Box', 11), ('std::hash<marble::A>', 15),
                                    ('std::hash<marble::B>', 16)]


def test_the_scanner_sees_the_other_spellings(tmp_path):
    d = tmp_path / 'd.cpp'
    d.write_text(
        'struct Options {};\n'  # the global namespace is a namespace too
        'namespace a::inline v1 {\n'
        'struct alignas(16) Aligned {};\n'
        '}\n'
        'namespace [[deprecated]] b {\n'
        "char p = u8'}';\n"  # a prefixed character literal
        "char q = L'{';\n"
        'template <class T> struct Foo<T>::Bar {};\n'
        'template <> struct hash< ::marble::A > {};\n'
        '}\n')
    assert list(definitions(d)) == [('Options', 1), ('a::v1::Aligned', 3), ('b::Foo<T>::Bar', 8),
                                    ('b::hash<marble::A>', 9)]
