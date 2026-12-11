"""Compile small rule headers with this build's Clang and standard library.

rule-header-diagnostics.py COMPILE_COMMANDS SCRATCH PART: PART is one of the fixture groups below, each a lit test of
its own so that no test runs every group (each compiles its headers against its own precompiled header).
"""

import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
LEFT = 'Matrix lhs() const { return {}; }'
RIGHT = 'Matrix rhs() const { return {}; }'


def header_compiler(database, *, precompile=None):
    entry = next(entry for entry in json.loads(database.read_text())
                 if entry['file'].endswith('/Normalize/Rules.cpp'))
    command = list(entry['arguments']) if 'arguments' in entry else shlex.split(entry['command'])
    output = command.index('-o')
    del command[output:output + 2]
    command.remove('-c')
    directory = entry['directory']
    original = os.path.normpath(os.path.join(directory, entry['file']))
    source_position = next(index for index, argument in enumerate(command)
                           if os.path.normpath(os.path.join(directory, argument)) == original)
    del command[source_position]
    if precompile is not None:
        header, pch = precompile
        source = ROOT / 'compiler/lib' / header
        subprocess.run([*command, '-fpch-instantiate-templates', '-x', 'c++-header', str(source),
                        '-o', str(pch)], cwd=directory, check=True)
        command += ['-include-pch', str(pch)]

    def compile_header(header, *, instantiate=False, assertion=""):
        source = header.with_suffix('.cpp')
        if instantiate:
            assertion += 'static_assert(marble::normalize::ruleFor<Broken>.name == "example");\n'
        source.write_text(f'#include "{header.name}"\n{assertion}')
        return subprocess.run([*command, '-fsyntax-only', '-fno-color-diagnostics', str(source)],
                              cwd=directory, capture_output=True, text=True, check=False)

    return compile_header


def first_error(result):
    error = re.search(r'^.*?: (?:fatal )?error: (.*)$', result.stderr + result.stdout, re.MULTILINE)
    return error[1] if error else ''


def check_result(label, result, expected):
    output = result.stderr + result.stdout
    if not expected:
        if result.returncode != 0:
            return f'{label}: expected a valid header\n{output}'
        return None
    observed = first_error(result)
    if result.returncode == 0 or not observed.endswith(expected):
        return f'{label}: expected {expected!r}, got {observed!r}\n{output}'
    # The stock compiler may show the source, caret and a few instantiation notes.
    lines = len(output.splitlines())
    if lines > 24 or len(output) > 4000:
        return f'{label}: diagnostic used {lines} lines and {len(output)} characters\n{output}'
    return None


def check_lint_cases(scratch):
    # The CLI finds its checkout beside the script. Use real, small typed lists for these fixtures.
    for name in ('tools/check_rule_declarations.py', 'tools/rule_header_tokens.py',
                 'compiler/lib/Normalize/Declarations/RuleDiagnostics.def'):
        destination = scratch / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, destination)
    lint = [sys.executable, str(scratch / 'tools/check_rule_declarations.py')]
    normalize = scratch / 'compiler/lib/Normalize'
    headers = normalize / 'Rules'
    headers.mkdir(exist_ok=True)
    sample = headers / 'SampleFactor.h'
    (headers / 'OtherCase.h').write_text('struct OtherCase : Rule<"other case"> {};\n')
    declaration = 'struct SampleFactor : Rule<"sample factor"> {};\n'
    registered = 'RuleList<SampleFactor, OtherCase>'
    fixtures = json.loads((ROOT / 'compiler/test/rule-header-lint-cases.json').read_text())
    # Every registered rule needs its Lean proof file, a rule and a theorem proving it (read as text, never elaborated):
    # the fixtures' two rules get minimal ones, so the declaration checks and the proof checks both run on a valid header.
    proofs = scratch / 'proofs' / 'Marble' / 'Rules'
    (proofs / 'Reduction').mkdir(parents=True, exist_ok=True)
    for name in ('SampleFactor', 'OtherCase'):
        (proofs / 'Reduction' / f'{name}.lean').write_text(
            f'namespace Marble.Rules.{name}\nnoncomputable def rule : Rule := placeholder\n'
            f'theorem sound : rule.Sound := placeholder\nend Marble.Rules.{name}\n')
    (proofs / 'All.lean').write_text('noncomputable def provedRules : List Unit := [\n'
                                     '  ⟨_, Rules.SampleFactor.sound⟩,\n  ⟨_, Rules.OtherCase.sound⟩\n]\n')
    failures = []
    valid = [(f'struct SampleFactor : Rule<"sample factor"> {{ {members} }};', registered, '')
             for members in fixtures['valid']]
    for index, (source, registry, sentence) in enumerate(fixtures['invalid'] + valid):
        if index < len(fixtures['invalid']):
            source = (source or '{declaration}').format(declaration=declaration)
        sample.write_text(source)
        (normalize / 'ReductionRules.h').write_text(f'using ReductionRules = {registry or registered};\n')
        expected = f"rule 'sample factor': {sentence}" if sentence else ''
        for mode in (['--header', str(sample)], [str(scratch / 'proofs')]):
            result = subprocess.run(lint + mode, capture_output=True, text=True, check=False)
            if issue := check_result(f'lint fixture {index + 1} ({mode[0]})', result, expected):
                failures.append(issue)
    if failures:
        raise SystemExit('\n'.join(failures))
    return len(fixtures['invalid']) + len(valid)


def declaration_cases(database, scratch):
    cases = []
    for name, result, remainder in [('lhs', 'Matrix', RIGHT), ('rhs', 'Matrix', LEFT),
                                     ('when', 'bool', f'{LEFT} {RIGHT}')]:
        sentence = ('declare bool when() const with no parameters and give helpers required arguments.'
                    if name == 'when' else f'declare {name}() const with no parameters.')
        cases += [(f'{name}-nonconst', f'{result} {name}() {{ return {{}}; }} {remainder}', sentence, False),
                  (f'{name}-parameter', f'{result} {name}(int = 0) const {{ return {{}}; }} {remainder}',
                   sentence, False)]
    cases += [
        ('missing-left', RIGHT, 'add a Matrix or Formula lhs() const.', False),
        ('missing-right', LEFT, 'add a Matrix or Formula rhs() const.', False),
        ('bad-case', f'struct Choice : Case {{ {LEFT} }}; using cases = Cases<Choice>;',
         'case Choice must add a Matrix or Formula rhs() const.', False),
        ('wrong-case-list', f'{LEFT} {RIGHT} using cases = int;', 'use Cases, Any<Cases>, or Each<Cases> for cases.',
         False),
        ('unused-case', f'{LEFT} {RIGHT} struct Unused : Case {{}};', 'select or compose case Unused by name.', True),
        ('data-member', f'{LEFT} {RIGHT} unsigned remembered = 0;', 'declare each data member as a placeholder.', True),
        ('lambda', f'{LEFT} {RIGHT} bool when() const {{ return [] {{ return true; }}(); }}',
         'replace the lambda with a pattern or condition.', True),
        ('unknown-call', f'{LEFT} {RIGHT} bool when() const {{ return permits(); }}',
         'declare permits as a helper or use the declaration language.', True),
        ('valid', f'{LEFT} {RIGHT} bool when() const {{ return true; }}', '', False),
    ]
    scratch.mkdir(parents=True, exist_ok=True)
    compile_header = header_compiler(database, precompile=('Normalize/RuleAdapter.h', scratch / 'RuleAdapter.pch'))
    failures = []
    for label, members, expected, check_source in cases:
        header = scratch / f'{label}.h'
        header.write_text('#include "Normalize/RuleAdapter.h"\n'
                          'using namespace marble::normalize::declaration;\n'
                          f'struct Broken : Rule<"example"> {{\n  {members}\n}};\n')
        if check_source:
            result = subprocess.run([sys.executable, str(ROOT / 'tools/check_rule_declarations.py'),
                                     '--header', str(header)], capture_output=True, text=True, check=False)
        if not check_source or result.returncode == 0:
            result = compile_header(header, instantiate=True)
        if issue := check_result(label, result, f"rule 'example': {expected}" if expected else ''):
            failures.append(issue)
    alternatives = json.loads(database.read_text())
    entry = next(entry for entry in alternatives if entry['file'].endswith('/Normalize/Rules.cpp'))
    if 'command' in entry:
        entry['arguments'] = shlex.split(entry.pop('command'))
    arguments_database = scratch / 'arguments.json'
    arguments_database.write_text(json.dumps([entry]))
    compile_from_arguments = header_compiler(arguments_database)
    result = compile_from_arguments(scratch / 'valid.h', instantiate=True)
    if issue := check_result('arguments database', result, ''):
        failures.append(issue)
    report(failures)
    return sum(bool(case[2]) for case in cases), sum(not case[2] for case in cases) + 1


def borrowed_cases(database, scratch):
    scratch.mkdir(parents=True, exist_ok=True)
    compile_header = header_compiler(database, precompile=('Normalize/RuleAdapter.h', scratch / 'RuleAdapter.pch'))
    failures = []
    borrowed = [
        ('row-shape', 'rows_of(Matrix{})', 'Pass a named matrix to rows_of.'),
        ('column-shape', 'columns_of(Matrix{})',
         'Pass a named matrix to columns_of.'),
        ('index-range', 'Index{}.range()', 'Call range() on a named index.'),
        ('formula-parts', 'reads(Each<Formula>{}, row)',
         'Pass named parts to reads.'),
        ('index-of-parts', 'reads(parts, Index{})',
         'Pass a named index to reads.'),
        ('matrix-parts', 'reads(Each<Matrix>{}, index)',
         'Pass named parts to reads.'),
        ('reads-only-parts', 'reads_only(Each<Formula>{}, index)',
         'Pass named parts to reads_only.'),
        ('reads-only-index', 'reads_only(summands, Index{})',
         'Pass a named index to reads_only.'),
        # A rule reads an operand only through the language's accessors, so reduction knows what it read.
        ('operand-term', 'parts.front().expression()',
         "'expression' is a private member of 'marble::normalize::declaration::Matrix'"),
        # A formula's match and the scope it was made in are the framework's too (FrameworkAccess).
        ('formula-term', 'index.expression()',
         "'expression' is a private member of 'marble::normalize::declaration::Formula'"),
        ('match-scope', 'currentScope', "use of undeclared identifier 'currentScope'"),
    ]
    for label, expression, expected in borrowed:
        header = scratch / f'{label}.h'
        header.write_text('#include "Normalize/RuleAdapter.h"\n'
                          'using namespace marble::normalize::declaration;\n'
                          'struct Broken : Rule<"example"> {\n'
                          '  Index index; Each<Matrix> parts; Each<Formula> summands;\n'
                          f'  {LEFT} {RIGHT}\n'
                          f'  bool when() const {{ (void){expression}; return true; }}\n'
                          '};\n')
        result = compile_header(header)
        if issue := check_result(label, result, expected):
            failures.append(issue)
    report(failures)
    return len(borrowed), 0


def wait_and_shape_checks(database, scratch, half):
    scratch.mkdir(parents=True, exist_ok=True)
    compile_header = header_compiler(database, precompile=('Normalize/RuleAdapter.h', scratch / 'RuleAdapter.pch'))
    failures = []
    checks = [
        ('ambiguous-nullary-when', f'{LEFT} {RIGHT}'
         ' bool when() const { return false; } bool when(int = 0) const { return true; }',
         'declare bool when() const with no parameters and give helpers required arguments.', ''),
        ('ambiguous-defaulted-when', f'{LEFT} {RIGHT}'
         ' bool when(int = 0) const { return false; } bool when(char = 0) const { return true; }',
         'declare bool when() const with no parameters and give helpers required arguments.', ''),
        ('overloaded-when', f'{LEFT} {RIGHT}'
         ' bool when() const { return false; } bool when(int) const { return true; }', '', ''),
        ('const-left', f'Matrix lhs() const & {{ return {{}}; }} {RIGHT}', '', ''),
        ('const-when', f'{LEFT} {RIGHT} bool when() const & {{ return true; }}', '', ''),
        ('reference-side', 'Matrix body; const Matrix &lhs() const { return body; }'
         ' const Matrix &rhs() const { return body; }', '', ''),
        ('first-matrix', f'Matrix body; auto lhs() const {{ return First(body); }} {RIGHT}', '', ''),
        ('overloaded-left', f'{LEFT} {RIGHT} Matrix lhs(int) const {{ return {{}}; }}', '', ''),
        ('overloaded-template-left', f'{LEFT} {RIGHT} template <class Other> Matrix lhs(Other) const {{ return {{}}; }}',
         '', ''),
        ('inherited-sides', 'struct Base : Case { Matrix body;'
         ' const Matrix &lhs() const & noexcept { return body; }'
         ' const Matrix &rhs() const & noexcept { return body; } };'
         ' struct Selected : Base {}; using cases = Cases<Selected>;', '', ''),
        ('empty-cases', 'using cases = Cases<>;', 'name at least one case in Cases.', ''),
        ('placeholder-order', f'Index index; Formula pattern{{reads(index)}}; {LEFT} {RIGHT}', '', ''),
        ('deferred-proof', f'Formula pattern{{proves(index >= 1)}}; Index index; {LEFT} {RIGHT}', '', ''),
        ('where-pattern', f'Index index; Formula pattern{{where(Formula{{}}, depends_on(index))}}; {LEFT} {RIGHT}',
         '', ''),
        ('where-callback', f'Index index; Formula pattern{{where<&decide>(index)}}; {LEFT} {RIGHT}'
         ' static bool decide(const Formula &value) { return !value.empty(); }',
         'pass a pattern or condition in place of the callback.', ''),
        ('bad-compose', f'{LEFT} Matrix rhs() const {{ return rewritten_by<int>(Matrix{{}}); }}',
         'name a rule or case in rewritten_by.', ''),
        ('bad-applies', f'{LEFT} {RIGHT} bool when() const {{ return applies<int>(); }}',
         'name a rule or case in applies.', ''),
        ('bad-explicit-rule', f'{LEFT} Matrix rhs() const {{'
         ' return rewritten_by<int>(Matrix{}, Cases<Dependency>{}); }',
         'name a rule before selecting cases in rewritten_by.', ''),
        ('bad-explicit-applies', f'{LEFT} {RIGHT} bool when() const {{'
         ' return applies<int>(Matrix{}, Cases<Dependency>{}); }',
         'name a rule before selecting cases in applies.', ''),
        ('bad-explicit-case', f'{LEFT} Matrix rhs() const {{'
         ' return rewritten_by<Dependency>(Matrix{}, Cases<int>{}); }',
         'case int must derive from Case.', ''),
        ('bad-wait-target', f'{LEFT} {RIGHT} using waits_for = Or<Dependency, int>;',
         'name a rule in waits_for.', ''),
        ('bad-wait-member', f'{LEFT} {RIGHT} unsigned count;'
         ' using waits_for = WhenFilled<Dependency, &Broken::count>;',
         'name placeholders of this rule in WhenFilled.', ''),
        ('foreign-wait-member', f'{LEFT} {RIGHT} using waits_for = WhenFilled<Dependency, &Dependency::part>;',
         'name placeholders of this rule in WhenFilled.', ''),
        ('empty-wait', f'{LEFT} {RIGHT} using waits_for = WhenFilled<Dependency>;',
         'name at least one placeholder in WhenFilled.', ''),
        ('valid-wait', f'{LEFT} {RIGHT} Index part; using waits_for = WhenFilled<Dependency, &Broken::part>;',
         '', 'static_assert(reductionPositions(marble::RuleList<Dependency, Broken>{})[0] == 0);\n'),
        ('unlisted-wait', f'{LEFT} {RIGHT} using waits_for = Dependency;',
         'add the rule named in waits_for to ReductionRules.',
         'constexpr auto positions = reductionPositions(marble::RuleList<Broken>{});\n'),
        ('case-with-name', f'{LEFT} {RIGHT}', '',
         'struct Lookalike : Case { static constexpr std::string_view name = "lookalike"; };\n'
         'static_assert(!NamedRule<Lookalike>);\n'),
        ('case-list-with-noncase', f'{LEFT} {RIGHT}', '', 'static_assert(!CaseSelection<Cases<int>>);\n'),
    ]
    checks = checks[:len(checks) // 2] if half == 1 else checks[len(checks) // 2:]
    for label, members, expected, assertion in checks:
        header = scratch / f'{label}.h'
        header.write_text('#include "Normalize/RuleAdapter.h"\n'
                          '#include "Normalize/Declarations/RuleOrder.h"\n'
                          'using namespace marble::normalize::declaration;\n'
                          f'struct Dependency : Rule<"dependency"> {{ Index part; {LEFT} {RIGHT} }};\n'
                          f'struct Broken : Rule<"example"> {{ {members} }};\n')
        result = compile_header(header, instantiate=True, assertion=assertion)
        if issue := check_result(label, result, f"rule 'example': {expected}" if expected else ''):
            failures.append(issue)
    report(failures)
    return sum(bool(check[2]) for check in checks), sum(not check[2] for check in checks)


def report(failures):
    if failures:
        raise SystemExit('\n'.join(failures))


PARTS = {
    'declarations': declaration_cases,
    'borrowed': borrowed_cases,
    'checks-1': lambda database, scratch: wait_and_shape_checks(database, scratch, 1),
    'checks-2': lambda database, scratch: wait_and_shape_checks(database, scratch, 2),
}


def main(database, scratch, part):
    if part == 'lint':
        print(f'{check_lint_cases(scratch / "lint")} fixtures checked in both lint modes')
        return
    rejected, accepted = PARTS[part](database, scratch)
    print(f'{rejected} first errors and {accepted} compile passes')


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
