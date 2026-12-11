"""Every test that starts a child process is in a suite GoogleTest counts as a death-test suite (`*DeathTest`, its own
convention): tools/check.sh runs the unit binaries under Apple's leaks with those suites filtered out by GoogleTest's
pattern, since `leaks --atExit` waits forever on a forked child."""

import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEST = re.compile(r'\bTEST(?:_F|_P)?\s*\(\s*(\w+)\s*,\s*(\w+)\s*\)\s*\{')
NON_CODE = re.compile(
    r'//[^\n]*|/\*[\s\S]*?\*/'
    r'|R"(?P<delimiter>[^ ()\\\t\r\n]{0,16})\([\s\S]*?\)(?P=delimiter)"'
    r'''|"(?:\\.|[^"\\])*"|(?<!\w)'(?:\\.|[^'\\])*' ''',
    re.X,
)
DIRECTIVE = re.compile(r'^[ \t]*#.*$', re.M)
MACRO = re.compile(r'[ \t]*#[ \t]*define[ \t]+(\w+)(?:\([^)]*\))?[ \t]+(.*)')
CALL = re.compile(r'\b([A-Za-z_]\w*)\s*\(')
FUNCTION_BODY = re.compile(
    r'\s*(?:(?:const|volatile|noexcept|override|final)\b\s*|&&?\s*)*(?:->[^;{}]+)?\{'
)
NON_FUNCTIONS = {'if', 'for', 'while', 'switch', 'catch', 'requires'}
FORKS = {
    f'{assertion}_{operation}'
    for assertion in ('EXPECT', 'ASSERT')
    for operation in ('DEATH', 'DEATH_IF_SUPPORTED', 'DEBUG_DEATH', 'EXIT')
} | {'fork', 'vfork', 'posix_spawn', 'posix_spawnp'}


def closing_delimiters(text: str):
    openings = {'(': [], '{': []}
    closing = {}
    for match in re.finditer(r'[(){}]', text):
        token = match[0]
        if token in openings:
            openings[token].append(match.start())
        else:
            stack = openings[{')': '(', '}': '{'}[token]]
            if stack:
                closing[stack.pop()] = match.start()
    return closing


def scan_source(text: str):
    """Read test and helper bodies, with comments, literals and directives out of the way."""
    text = NON_CODE.sub(' ', text.replace('\\\n', ''))
    helpers = defaultdict(set)
    for directive in DIRECTIVE.finditer(text):
        if macro := MACRO.fullmatch(directive[0]):
            helpers[macro[1]].update(CALL.findall(macro[2]))
    text = DIRECTIVE.sub('', text)
    closing = closing_delimiters(text)
    tests = {}
    test_openings = set()
    for test in TEST.finditer(text):
        opening = test.end() - 1
        test_openings.add(opening)
        tests[test[1], test[2]] = set(CALL.findall(text[opening:closing[opening]]))
    for call in CALL.finditer(text):
        end = closing.get(call.end() - 1)
        if end is None or call[1] in NON_FUNCTIONS:
            continue
        body = FUNCTION_BODY.match(text, end + 1)
        if body is None:
            continue
        opening = body.end() - 1
        if opening in closing and opening not in test_openings:
            helpers[call[1]].update(CALL.findall(text[opening:closing[opening]]))
    return tests, helpers


def forking_tests_outside_death_suites(sources):
    # Follow calls back from the operations that actually start a child, including through helpers in headers.
    callers = defaultdict(set)
    tests = []
    for path, text in sources:
        file_tests, helpers = scan_source(text)
        tests.extend((path, suite, name, calls) for (suite, name), calls in file_tests.items())
        for helper, calls in helpers.items():
            for called in calls:
                callers[called].add(helper)
    forks = set(FORKS)
    pending = list(forks)
    while pending:
        new_forking_helpers = callers[pending.pop()] - forks
        forks.update(new_forking_helpers)
        pending.extend(new_forking_helpers)
    return [
        f'{path}: {suite}.{name}' for path, suite, name, calls in tests
        if not suite.endswith('DeathTest') and calls & forks
    ]


def test_every_death_test_is_in_a_death_test_suite():
    paths = sorted(
        path for top in ('math', 'compiler', 'bindings') for path in (ROOT / top).rglob('*')
        if path.suffix in ('.cpp', '.h') and 'build' not in path.relative_to(ROOT).parts
    )
    found = forking_tests_outside_death_suites((path.relative_to(ROOT), path.read_text()) for path in paths)
    assert not found, '\n'.join(found)


def test_the_scan_finds_forks_through_assertions_system_calls_and_helpers():
    header = r'''
        template <class Body> void isolate(Body body) { EXPECT_EXIT(body(), status, ""); }
        inline auto wrap() -> void { isolate([] {}); }
        #define RUN_IN_CHILD() \
            wrap()
    '''
    tests = r'''
        TEST(Skyline, Death) { EXPECT_DEATH(f(), ""); }
        TEST_F(Skyline, Exit) { ASSERT_EXIT(f(), status, ""); }
        TEST_P(Skyline, Indirect) { RUN_IN_CHILD(); }
        TEST(Skyline, Direct) { ::fork(); }
        TEST(Skyline, Spawn) { ::posix_spawn(nullptr, path, nullptr, nullptr, args, env); }
        TEST(SkylineDeathTest, Allowed) { wrap(); }
        TEST(Skyline, NoChild) {
            // EXPECT_EXIT(f(), status, "");
            auto example = R"sample(ASSERT_DEATH(wrap(), "{"))sample";
        }
        void unrelated() { EXPECT_DEBUG_DEATH(f(), ""); }
    '''
    assert forking_tests_outside_death_suites([('helpers.h', header), ('tests.cpp', tests)]) == [
        'tests.cpp: Skyline.Death',
        'tests.cpp: Skyline.Exit',
        'tests.cpp: Skyline.Indirect',
        'tests.cpp: Skyline.Direct',
        'tests.cpp: Skyline.Spawn',
    ]
