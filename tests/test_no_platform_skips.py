"""No test is skipped by platform: every test runs, with the same expectation, on every platform MARBLE builds on (a
test that runs on one platform only is a test the other never runs). A lint over the tests' sources:
- C++ (compiler/unittests, math/tests): no test (TEST, TEST_F, ...) and no GTEST_SKIP inside a preprocessor conditional
  on the platform (its system, its C or C++ library, its architecture, the headers it has), and no test body that one
  empties on some platform (all its code inside such conditionals, one of them with a branch of no code);
- Python (tests, frontend/tests): no skip (pytest.skip, skipif, importorskip, xfail, unittest's skips) whose condition
  reads the platform or whose reason names it.
A conditional that only chooses how a test asks the platform something (DeepNestingTest.cpp's stack size of a thread)
or what it expects, with code on every branch, is no skip. NestedVerifyTest.cpp and CompileEntryTest.cpp once counted
instructions on macOS only, and test_deep_native_compile.py skipped where the system would not limit a process's
address space."""
import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CXX_TESTS = ('compiler/unittests', 'math/tests')
PYTHON_TESTS = ('tests', 'frontend/tests')

# What a preprocessor condition reads of the platform: the system, the C and C++ libraries, the architecture, a header.
PLATFORM_MACRO = re.compile(
    r'\b(__APPLE__|__MACH__|TARGET_OS_\w+|__linux__|__linux|__gnu_linux__|__unix__|__unix|_WIN32|_WIN64|__CYGWIN__|'
    r'__MINGW\w*|__FreeBSD__|__NetBSD__|__OpenBSD__|__ANDROID__|__GLIBC__|__GLIBCXX__|_LIBCPP_VERSION|__x86_64__|'
    r'__i386__|__aarch64__|__arm64__|__arm__|_M_X64|_M_ARM64|__has_include)\b')
TEST_MACRO = re.compile(r'^\s*(TEST|TEST_F|TEST_P|TYPED_TEST|TYPED_TEST_P|INSTANTIATE_TEST_SUITE_P)\s*\(')
DIRECTIVE = re.compile(r'^\s*#\s*(if|ifdef|ifndef|elif|elifdef|elifndef|else|endif)\b(.*)$')
DEFINE = re.compile(r'^\s*#\s*define\s+(\w+)')
# What a Python skip's condition reads of the platform, and the words of a reason that names it.
PLATFORM_CODE = re.compile(r'\bsys\.platform\b|\bplatform\.\w+\(|\bos\.name\b|\bos\.uname\b|\bget_platform\b|'
                           r'[\'"](darwin|linux|win32|cygwin|Darwin|Linux|Windows)[\'"]')
PLATFORM_WORDS = re.compile(r'\b(platform|this system|operating system|macOS|darwin|Linux|Windows|this machine)\b',
                            re.IGNORECASE)
SKIPS = {'skip', 'skipif', 'importorskip', 'xfail', 'skipIf', 'skipUnless'}


RAW_STRING = re.compile(r'(?<![\w])(?:u8|u|U|L)?R"([^()\\\s]{0,16})\(')


def code_only(text: str) -> str:
    """`text` with its comments and the contents of its string and character literals blanked, its lines kept: what
    the preprocessor's directives and the braces of a test's body are read from."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        raw = RAW_STRING.match(text, i) if c in 'uULR' else None
        if text.startswith('//', i):
            i = text.find('\n', i) if '\n' in text[i:] else n
        elif text.startswith('/*', i) or raw:
            close = '*/' if not raw else f'){raw.group(1)}"'
            end = text.find(close, i + 2) + len(close) if text.find(close, i + 2) >= 0 else n
            out.append('""' * bool(raw) + '\n' * text.count('\n', i, end))
            i = end
        elif c == '"' or (c == "'" and not (i and text[i - 1].isalnum())):  # not a digit separator: 2'000
            j = i + 1
            while j < n and text[j] not in (c, '\n'):
                j += 2 if text[j] == '\\' else 1
            out.append(c + c)
            i = j + 1 if j < n and text[j] == c else j
        else:
            out.append(c)
            i += 1
    return ''.join(out)


def cxx_findings(text: str) -> list[str]:
    """Each test and GTEST_SKIP that a platform conditional of `text` holds, and each test body that one empties on
    some platform (all its code inside platform conditionals, one of which has a branch of no code), with its line."""
    groups = []  # the open conditionals: (whether one reads the platform, the code lines of each branch)
    out, body = [], None  # body: the test's line, the conditionals open around it, its braces, code of no platform's
    derived = []  # the macros defined inside a platform conditional, which read the platform in turn

    def reads_platform(condition: str) -> bool:
        return bool(PLATFORM_MACRO.search(condition)) or any(re.search(rf'\b{name}\b', condition) for name in derived)

    for number, line in enumerate(code_only(text).split('\n'), 1):
        if (defined := DEFINE.match(line)) and any(p for p, _ in groups):
            derived.append(defined.group(1))
        if directive := DIRECTIVE.match(line):
            word, condition = directive.groups()
            if word.startswith('if'):
                groups.append([reads_platform(condition), [0]])
            elif word.startswith('el') and groups:
                groups[-1][0] = groups[-1][0] or reads_platform(condition)
                groups[-1][1].append(0)
            elif groups:  # endif
                platform, branches = groups.pop()
                if body and platform and len(groups) >= body['around'] and \
                        not any(p for p, _ in groups[body['around']:]):
                    body['emptied'] = body['emptied'] or 0 in branches or len(branches) == 1
            continue
        code = line.strip()
        if any(p for p, _ in groups) and (TEST_MACRO.match(code) or 'GTEST_SKIP' in code):
            out.append(f'{number}: {code}')
        if body is None and TEST_MACRO.match(code):
            body = {'line': number, 'around': len(groups), 'depth': 0, 'free': False, 'emptied': False}
            code = code.partition('{')[1] + code.partition('{')[2]  # the body's part of the line
        if body is None or not code:
            continue
        for _, branches in groups[body['around']:]:
            branches[-1] += 1
        inside = body['depth'] > 0 or code.startswith('{')
        if inside and code.strip('{}; ') and not any(p for p, _ in groups[body['around']:]):
            body['free'] = True
        body['depth'] += code.count('{') - code.count('}')
        if inside and body['depth'] == 0:
            if not body['free'] and body['emptied']:
                out.append(f"{body['line']}: a test body that a platform conditional empties")
            body = None
    return out


def python_findings(text: str) -> list[str]:
    """Each skip of `text` whose condition reads the platform or whose reason names it, with its line."""
    tree = ast.parse(text)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, 'id', '')
        if name not in SKIPS:
            continue
        reasons = [*node.args, *(k.value for k in node.keywords)]
        conditions = [*node.args[:1], *(k.value for k in node.keywords if k.arg == 'condition')]
        at = node
        while at in parents:  # the conditions of the branches around the call
            parent = parents[at]
            if isinstance(parent, (ast.If, ast.While, ast.IfExp)):
                conditions.append(parent.test)
            at = parent
        if any(PLATFORM_CODE.search(ast.unparse(c)) for c in conditions) or \
                any(PLATFORM_WORDS.search(ast.unparse(r)) for r in reasons):
            out.append(f'{node.lineno}: {ast.unparse(node)[:120]}')
    return out


def sources(folders: tuple, patterns: tuple) -> list[Path]:
    return sorted(path for folder in folders for pattern in patterns for path in (ROOT / folder).rglob(pattern))


@pytest.mark.parametrize('path', sources(CXX_TESTS, ('*.cpp', '*.h')), ids=lambda p: str(p.relative_to(ROOT)))
def test_no_cxx_test_is_skipped_by_platform(path):
    assert not cxx_findings(path.read_text()), cxx_findings(path.read_text())


@pytest.mark.parametrize('path', sources(PYTHON_TESTS, ('*.py',)), ids=lambda p: str(p.relative_to(ROOT)))
def test_no_python_test_is_skipped_by_platform(path):
    assert not python_findings(path.read_text()), python_findings(path.read_text())


# The lint's own cases: each a source and how many findings it has.
CXX_CASES = [
    ('#ifdef __APPLE__\nTEST(A, B) {\n  EXPECT_TRUE(true);\n}\n#endif\n', 1),
    ('#if defined(__linux__) || defined(__APPLE__)\nTEST_F(A, B) {}\n#endif\n', 1),
    ('#ifndef _WIN32\n#else\nTEST(A, B) {}\n#endif\n', 1),
    ('TEST(A, B) {\n#ifdef __APPLE__\n  EXPECT_TRUE(f());\n#endif\n}\n', 1),
    ('TEST(A, B) {\n#if __has_include(<pthread.h>)\n  run();\n#else\n  GTEST_SKIP() << "no threads";\n#endif\n}\n', 1),
    ('#if __has_include(<pthread.h>)\n#define HAS_THREADS 1\n#endif\nvoid run() {\n#if defined(HAS_THREADS)\n  go();\n'
     '#else\n  GTEST_SKIP() << "no threads";\n#endif\n}\n', 1),
    ('TEST(A, B) {\n#ifdef __APPLE__\n  EXPECT_EQ(f(), 1);\n#else\n  EXPECT_EQ(f(), 2);\n#endif\n}\n', 0),
    ('TEST(A, B) {\n  const int x = f();\n#ifdef __APPLE__\n  EXPECT_EQ(x, 1);\n#endif\n}\n', 0),
    ('int size() {\n#ifdef __APPLE__\n  return 1;\n#else\n  return 2;\n#endif\n}\nTEST(A, B) {\n  f();\n}\n', 0),
    ('#ifndef NDEBUG\nTEST(A, B) {}\n#endif\n', 0),
    ('#if defined(MARBLE_TEST_SANITIZED)\nconstexpr int k = 1;\n#endif\nTEST(A, B) { EXPECT_EQ(k, 1); }\n', 0),
    # a directive and braces inside a raw string, a digit separator, a comment: text, not code
    ('TEST(A, B) {\n  const char *t = R"x(\n#ifdef __APPLE__\n{{\n)x";\n  EXPECT_EQ(2\'000, 2000); // {\n}\n'
     '#ifdef __APPLE__\nint k;\n#endif\n', 0),
]
PYTHON_CASES = [
    ("import sys, pytest\n@pytest.mark.skipif(sys.platform == 'darwin', reason='no')\ndef test_a(): pass\n", 1),
    ("import platform, pytest\ndef test_a():\n    if platform.system() == 'Linux':\n        pytest.skip('x')\n", 1),
    ("import pytest\ndef test_a(probe):\n    if probe.returncode:\n"
     "        pytest.skip('this system does not limit it')\n", 1),
    ("import os, pytest\npytestmark = pytest.mark.xfail(os.name == 'nt', reason='paths')\n", 1),
    ("import pytest\ndef test_a(path):\n    if not path.exists():\n        pytest.skip(f'no tool at {path}')\n", 0),
    ("import pytest\ndef test_a():\n    pytest.importorskip('qiskit.qasm3')\n", 0),
    ("import os, pytest\nlong = pytest.mark.skipif(not os.environ.get('MARBLE_LONG'), reason='MARBLE_LONG only')\n", 0),
]


@pytest.mark.parametrize('text, found', CXX_CASES)
def test_the_cxx_lint_finds_a_skip_by_platform(text, found):
    assert len(cxx_findings(text)) == found, cxx_findings(text)


@pytest.mark.parametrize('text, found', PYTHON_CASES)
def test_the_python_lint_finds_a_skip_by_platform(text, found):
    assert len(python_findings(text)) == found, python_findings(text)
