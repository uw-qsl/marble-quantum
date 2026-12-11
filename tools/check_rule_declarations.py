#!/usr/bin/env python3
"""Check rule ownership, Lean proof registrations, and the remaining legacy header syntax."""
import argparse
from pathlib import Path
import re
import sys

from rule_header_tokens import COMMA, arguments, call_sites, delimiter_ends, eager_placeholder_reads, listed_types, references

ROOT = Path(__file__).resolve().parents[1]
COMPILER = ROOT / 'compiler'
NORMALIZE = COMPILER / 'lib' / 'Normalize'
RULES = NORMALIZE / 'Rules'
FINAL_RULE_INCLUDE = '#include "Normalize/Declarations/Rule.h"'
# A rule however its definition is spelled: struct or class, final, an access specifier, a qualified Rule.
FINAL_RULE_NAME = re.compile(
    r'\b(?:struct|class)\s+(\w+)(?:\s+final)?\s*:\s*(?:(?:public|protected|private)\s+)?(?:::\s*)?(?:\w+\s*::\s*)*'
    r'Rule\s*<\s*"([^"]+)"\s*(?=[,>])')
DECLARATION = re.compile(r'\bstruct\s+(\w+)\s*:\s*Rule\s*<\s*"([^"]+)"\s*>')
IMPERATIVE_RULE = re.compile(
    r'^struct\s+(\w+)\s*\{\s*static\s+constexpr\s+std::string_view\s+name\s*=\s*"([^"]+)"',
    re.MULTILINE)
HELPER = re.compile(
    r'^(?:\[\[.*?\]\]\s*)?(?:(?:inline|constexpr|consteval|static)\s+)*'
    r'[\w:][\w:<>,*& ]*\s+([a-z]\w*)\s*\([^;{}]*\)\s*(?:noexcept\s*)?[;{]', re.MULTILINE)
NON_CODE = re.compile(
    r'(?P<comment>/\*.*?\*/|//[^\n]*)'
    r'|(?:u8|u|U|L)?R"(?P<delimiter>[^()\\ \t\r\n]{0,16})\(.*?\)(?P=delimiter)"'
    r'|(?P<string>"(?:[^"\\]|\\.)*")'
    r"|'(?:[^'\\]|\\.)'", re.DOTALL)
RULE_CALLS = ('rewritten_by', 'applies')
WAIT_OPTION = re.compile(r'\bWaitsFor\s*<[^>]*>')
WAITS_FOR = re.compile(r'\busing\s+waits_for\s*=[^;]*;')
RULE_IMPORT = re.compile(r'^\s*using\s+(?:\w+::)+(\w+)\s*;', re.MULTILINE)
INHERITED_CASE = re.compile(r'(?<=\bstruct)\s+\w+\s*:\s*(\w+)::(\w+)\s*(?=\{)')
COMPOSITION = re.compile(r'\b(?:' + '|'.join(RULE_CALLS) + r')\s*<\s*(?:[A-Za-z_]\w*::)*([A-Za-z_]\w*)\s*>\s*(?=\()')
TYPED_LIST = re.compile(r'\busing\s+(\w+)\s*=\s*RuleList\s*<([^;]*)>\s*;')
FLATTENED_LIST = re.compile(
    r'\busing\s+(\w+)\s*=\s*decltype\(declaration::flattenRuleLists\(\s*(\w+)\s*\{\}\)\)\s*;')
CONDITIONAL = re.compile(r'^[ \t]*#[ \t]*(if|ifdef|ifndef|elif|elifdef|elifndef|else|endif)\b', re.MULTILINE)
DIAGNOSTICS = dict(re.findall(r'RULE_DIAGNOSTIC\((\w+), "([^"]+)"\)',
                              (NORMALIZE / 'Declarations' / 'RuleDiagnostics.def').read_text()))
INCLUDE = re.compile(r'^\s*#include\s+"(?:Normalize|Saturate)/Rules/\w+\.h"\s*$', re.MULTILINE)


MACHINERY = (
    (re.compile(r'\b(?:Match|Matches|Scope|currentScope|Redex|Queries|ENode|EGraph|Seeded|TermId|ExprId|FormulaOp|Env)\b'),
     'compiler match state'),
    (re.compile(r'\b(?:FailureOr|LogicalResult)\b'), 'MLIR result'),
    (re.compile(r'\bMARBLE_CHECK(?:_\w+)?\b'), 'failure macro'),
    (re.compile(r'\bmath\s*::'), 'direct exact math'),
    (re.compile(r'\b(?:Build|FormulaBuilder)\b|(?:\.|->)\s*(?:build|queries)\s*\('), 'direct builder'),
    (re.compile(r'(?:\.|->)\s*(?:expression|readRight)\s*\(|\bFrameworkAccess\b'), 'declaration internals'),
    (re.compile(r'\b(?:SmallVector|vector|deque|stack)\s*<[^;\n]*>'),
     'mutable container'),
)

PARTS_WALK = re.compile(
    r'\b(?:for|while|do)\b|(?:\.|->)\s*(?:pop_back(?:_val)?|pop_front(?:_val)?)\s*\('
    r'|\bstd\s*::\s*(?:ranges\s*::\s*)?(?:any_of|all_of|none_of|count_if|contains)\s*\(')

def machinery_in(body, finding):
    for pattern, kind in MACHINERY:
        for position in sorted({match.start() for match in pattern.finditer(body)}):
            yield finding(position, f'replace code that uses {kind} with the declaration language')
    for walk in PARTS_WALK.finditer(body):
        yield finding(walk.start(), DIAGNOSTICS['partsWalk'])
    for name, position, _, template in call_sites(body):
        if name in {'where', 'bind_leading_arguments'} and template is not None:
            yield finding(position, DIAGNOSTICS['callbackPattern'])


PLACEHOLDERS = frozenset("""
    Formula Index Number Matrix Mask Constant Comparison
""".split())
REPEATED_PLACEHOLDER = re.compile(r'(Each|First|Any|Matched)\s*<\s*(\w+)\s*>')
LOCAL_PATTERN = re.compile(
    r'\b(?P<type>auto|\w+\s*<\s*\w+\s*>|\w+)\s*(?:(?:const|volatile)\s+)?[&*]*\s+'
    r'(?P<name>\w+)\s*(?:=\s*(?P<initializer>[^;]+)|(?P<braced>\{[^;]*\}))?\s*;')


def is_placeholder(spelling):
    if spelling in PLACEHOLDERS:
        return True
    repeated = REPEATED_PLACEHOLDER.fullmatch(spelling)
    if not repeated:
        return False
    wrapper, placeholder = repeated.groups()
    return placeholder == 'Formula' if wrapper == 'Any' else placeholder in PLACEHOLDERS - {'Comparison'}


def named_patterns(section, names):
    """Keep the origin of a local proof pattern through local initializers."""
    named = set(names)
    for declaration in LOCAL_PATTERN.finditer(section):
        spelling = declaration['type'].strip()
        initializer = declaration['initializer'] or declaration['braced'] or ''
        if is_placeholder(spelling) or (
                spelling == 'auto' and any(ref[1] in named for ref in references(initializer))):
            named.add(declaration['name'])
            yield declaration.end(), declaration['name']


# Calls in the approved declarations, including the standard range and container operations used there.
DECLARATION_CALLS = frozenset("""
    Any First Each Range Formula Matrix Index Number Term bracket entry_comprehension
    sum_over product_over direct_sum_over kron_over sum product kron
    power phase exp mod parity abs sign identity rows_of columns_of pi im
    range in size contains contains_exactly_one axes axis
    reads reads_only does_not_read proves of_type offset value_at
    diagonal_with_entry parameter_free is_diagonal is_map is_identity
    is_linear empty low high some written matches substitute
    factors_of summands_of subformulas_of
    degree where reduced rewritten_by applies groups_of_axes_sharing_a_term choose distinct inverse_axes
    in_axis_order entry_formula coordinate
    as_written exact_value depends_on depends_on_no_index depends_on_at_least_one_index depends_on_no_index_except
    captured_any_factor can_be_written_as same_range
    is_rational is_even typed_as_value grouped_by_shared_index each_term multiplied_out first_in_fixed_order
    one_of pair if_ exchange kronecker_over each_group reads_only has_fixed_size sign_is_known is_one_to_one images_fill_the_other_side
    is_matrix_of_a_function images_read_input
    is_zero log2 is_bitwise_and_xor_of kronecker
    splits_into_groups_of_axes groups_of_axes_in_order kronecker_product_by_groups_of_axes
    diagonal_weight_factors those_where first_of without_factors base_of_power
    integer_exponent_of_power parts_by_sides_read degree_in enclosing_matrix
    is_a_sum is_a_sum_of_scaled_brackets multiplies_out_into_few_terms is_a_whole_number
    index_image index_images index_map value
    product_of product_factors product_starting_with product_ending_in kronecker_factors scale_factors
    without_scales leftmost identity_padding aligned_kronecker_groups as_one_entry_comprehension
    matches_and_notes has_scales_and_no_sum_factors is_sum_through_scales
    push_back pop_back append_range back front begin end
    bool static_cast std::move std::pair std::optional llvm::ArrayRef llvm::SmallVector
""".split())
TEMPLATE = re.compile(r'^\s*template\s*<[^>]+>\s*')
REQUIRES = re.compile(r'^requires\s*\(')

def method_prefix(declaration):
    declaration = ATTRIBUTES.sub('', declaration)
    template = TEMPLATE.match(declaration)
    if template:
        declaration = declaration[template.end():]
        constraint = REQUIRES.match(declaration)
        if constraint:
            depth = 1
            for index in range(constraint.end(), len(declaration)):
                token = declaration[index]
                depth += (token == '(') - (token == ')')
                if depth == 0:
                    declaration = declaration[index + 1:].lstrip()
                    break
    return declaration

LAMBDA_CAPTURE = re.compile(r'(?<![\w\]\)])\[(?!\[)')
LAMBDA_SUFFIX = re.compile(
    r'\s*(?:<[^;{}]*>\s*)?(?:[({]|\b(?:mutable|constexpr|consteval|static|noexcept|requires)\b)')
ATTRIBUTES = re.compile(r'^\s*(?:\[\[[^\]]*\]\]\s*)*')
ACCESS = re.compile(r'\b(?:public|protected|private)\s*:(?!:)')
CASE = re.compile(r'^\s*struct\s+(\w+)(?:\s*:\s*([\w:]+))?\s*$')
DECLARED_METHOD = re.compile(r'^\s*(?P<result>[\w:\s<>,*&]+)\s+(?P<name>\w+)\s*\(')
STATEMENTS = {'if', 'for', 'while', 'switch', 'return', 'sizeof', 'decltype'}


def outer_members(body, start, end, braces):
    """Read the statements and definitions directly inside one declaration."""
    first = start
    depth = 0
    index = start
    while index < end:
        char = body[index]
        if char in '([':
            depth += 1
        elif char in ')]':
            depth -= 1
        elif char == '{' and index in braces:
            following = braces[index]
            if depth == 0:
                prefix = body[first:index]
                if CASE.fullmatch(prefix) or DECLARED_METHOD.match(method_prefix(prefix)):
                    yield first, prefix, index + 1, following
                    first = following + 1
            index = following
        elif char == ';' and depth == 0:
            if body[first:index].strip():
                yield first, body[first:index], None, None
            first = index + 1
        index += 1


def lambda_positions(body):
    brackets = delimiter_ends(body, '[]')
    for capture in LAMBDA_CAPTURE.finditer(body):
        end = brackets.get(capture.start())
        if end is not None and LAMBDA_SUFFIX.match(body, end + 1):
            yield capture.start()


def rule_definitions(source):
    for match in DECLARATION.finditer(source):
        yield match, source.find('{', match.end())
    for match in IMPERATIVE_RULE.finditer(source):
        yield match, source.index('{', match.start(), match.end())


HEADER_DIRECTIVE = re.compile(r'(?:#[ 	]*pragma[ 	]+once|#[ 	]*include[ 	]+(?:"[^"\n]+"|<[^>\n]+>))[ 	]*$',
                              re.MULTILINE)
RULE_NAMESPACE = re.compile(r'namespace\s+marble::(?:normalize(?:::declaration)?|saturate::exploration)\s*\{')
HEADER_USING = re.compile(r'using\s+(?:(namespace)\s+)?((?:\w+::)+\w+)\s*;')
CODE_TOKEN = re.compile(r'\S')


def outside_declaration(body, source, opening, end, declaration, braces):
    declared = body[opening + 1:end]
    composed = set(COMPOSITION.findall(declared))
    composed.update(match[1] for match in INHERITED_CASE.finditer(declared))
    allowed = {'normalize::declaration::Formula', 'normalize::declaration::Rule', f'declaration::{declaration[1]}'}
    allowed.update(f'normalize::{name}' for name in composed)
    namespaces = set()
    position = 0
    while token := CODE_TOKEN.search(body, position):
        position = token.start()
        if position == declaration.start():
            terminator = CODE_TOKEN.search(body, end + 1)
            position = terminator.end() if terminator and terminator[0] == ';' else end + 1
        elif position in namespaces:
            position += 1
        elif match := RULE_NAMESPACE.match(body, position):
            closing = braces.get(match.end() - 1)
            if closing is None:
                return position
            namespaces.add(closing)
            position = match.end()
        elif match := HEADER_DIRECTIVE.match(source, position):
            position = match.end()
        elif match := HEADER_USING.match(body, position):
            if match[2] not in ({'normalize::declaration', 'marble::normalize::declaration'} if match[1] else allowed):
                return position
            position = match.end()
        else:
            return position
    return None


def declaration_findings(header, source, registered):
    body = code(source)
    braces = delimiter_ends(body)
    visible = NON_CODE.sub(lambda token: blank_token(token[0]) if token['comment'] else token[0], source)

    found = False
    for declaration, opening in rule_definitions(visible):
        if opening < 0 or opening not in braces or not body[declaration.start():opening].lstrip().startswith('struct'):
            continue

        found = True

        def finding(position, message):
            line = body.count('\n', 0, position) + 1
            path = header.relative_to(ROOT) if header.is_relative_to(ROOT) else header
            sentence = message if message.endswith('.') else message + '.'
            return f"{path}:{line}: error: rule '{declaration[2]}': {sentence}"

        if declaration.re == IMPERATIVE_RULE:
            yield finding(declaration.start(), 'derive from Rule<"rule name">')
        elif conditional := CONDITIONAL.search(body):
            yield finding(conditional.start(), 'declare the rule without conditional compilation')
            continue
        elif body[declaration.end():opening].strip():
            yield finding(declaration.start(), f'derive only from Rule<"{declaration[2]}">')
            continue
        yield from machinery_in(body, finding)
        end = braces[opening]
        outside = outside_declaration(body, visible, opening, end, declaration, braces)
        if outside is not None:
            yield finding(outside, 'keep code inside the rule declaration')
        declared = body[opening + 1:end]
        for position in lambda_positions(declared):
            yield finding(opening + 1 + position, 'replace the lambda with a pattern or condition')
        selected = set(re.findall(r'\b\w+\b', ' '.join(re.findall(r'\busing\s+cases\s*=([^;]*)', declared))))
        selected.update(re.findall(r'\b(?:applies|rewritten_by)\s*<\s*(\w+)', declared))
        case_arguments = re.findall(
            r'\b(?:applies|rewritten_by)\s*<\s*[\w:]+\s*>\s*\([^;]*?,\s*Cases\s*<([^>]+)>\s*\{\s*\}',
            declared)
        selected.update(re.findall(r'\b\w+\b', ' '.join(case_arguments)))

        helper_methods = set()
        placeholder_sections = []
        comparisons = set()
        cases = {}
        members = [(opening + 1, end)]
        sections = []
        while members:
            start, stop = members.pop()
            placeholders = {}
            side_signatures = {}
            for position, prefix, inner, close in outer_members(body, start, stop, braces):
                access = ACCESS.search(prefix)
                if access:
                    yield finding(position + access.start(), 'remove the access specifier from the declaration')
                    position += access.end()
                    prefix = prefix[access.end():]
                position += len(prefix) - len(prefix.lstrip())
                prefix = method_prefix(prefix)
                if not prefix:
                    continue
                case = CASE.fullmatch(prefix)
                if case and inner is not None:
                    cases[case[1]] = case[2], position
                    members.append((inner, close))
                    continue
                if re.match(r'using\s+(?:cases|waits_for)\s*=', prefix) and inner is None:
                    continue
                if re.match(r'using\s+transpose\b', prefix):
                    if inner is not None or not re.fullmatch(r'using\s+transpose\s*=\s*(AlsoApply|OnlyAsWritten)', prefix):
                        yield finding(position, DIAGNOSTICS['transposeDeclaration'])
                    continue
                method = DECLARED_METHOD.match(prefix)
                if method:
                    name = method['name']
                    close_parameters = delimiter_ends(prefix, '()').get(method.end() - 1, len(prefix))
                    parameters = prefix[method.end():close_parameters]
                    qualifiers = prefix[close_parameters + 1:]
                    constant = re.match(r'\s*(?:volatile\s+)?const\b', qualifiers) is not None
                    static = 'static' in method['result'].split()
                    if static or constant:
                        helper_methods.add(name)
                    if name in {'lhs', 'rhs', 'when'}:
                        side_signatures.setdefault(name, []).append((position, not static and constant and
                                                                     not parameters.strip()))
                    elif not static and not constant:
                        yield finding(position, 'declare the member helper static or const')
                    if inner is not None:
                        sections.append((inner, body[inner:close]))
                    continue
                placeholder = re.match(r'(?:mutable\s+)?(\w+(?:\s*<[^;{}]*>)?)\s+(\w+)\s*(.*)$', prefix, re.DOTALL)
                if not placeholder or not is_placeholder(placeholder[1]) or placeholder[3].lstrip().startswith('['):
                    yield finding(position, 'declare each data member as a placeholder')
                else:
                    if placeholder[1] == 'Comparison':
                        comparisons.add(placeholder[2])
                    initializer = placeholder[3]
                    initializer_start = position + placeholder.start(3)
                    placeholders[placeholder[2]] = (re.sub(r'\s+', '', placeholder[1]), initializer_start, initializer)
                    if initializer.strip():
                        sections.append((initializer_start, initializer))
            for name, signatures in side_signatures.items():
                if not any(valid for _, valid in signatures):
                    yield finding(signatures[0][0], DIAGNOSTICS[name + 'Signature'])
            placeholder_sections.append(placeholders)

        for placeholders in placeholder_sections:
            types = {name: spelling for name, (spelling, _, _) in placeholders.items()}
            for name, (_, position, initializer) in placeholders.items():
                for read in dict.fromkeys(eager_placeholder_reads(initializer, types)):
                    if placeholders[read][1] > position:
                        yield finding(position, f'declare {read} before {name}, which reads it during initialization')

        for name, (base, position) in cases.items():
            if base != 'Case' and base not in cases and not (base and re.fullmatch(r'\w+::\w+', base)):
                yield finding(position, f'derive case {name} from Case or another case')
            if name not in selected and not any(base == name for base, _ in cases.values()):
                yield finding(position, f'select or compose case {name} by name')

        allowed = DECLARATION_CALLS
        allowed |= helper_methods | comparisons | STATEMENTS | {'lhs', 'rhs', 'when'}
        bases = {base for base, _ in cases.values() if base}
        allowed |= {f'{base}::when' for base in bases}
        allowed |= {f'{case}::{name}' for case in cases for name in helper_methods}
        slots = set().union(*placeholder_sections)
        for start, section in sections:
            typed_calls = set(re.findall(r'\bComparison\s+(\w+)\s*;', section))
            parentheses = delimiter_ends(section, '()')
            delimiters = parentheses | delimiter_ends(section) | delimiter_ends(section, '[]')
            calls = list(call_sites(section))
            delimiters.update(template for _, _, _, template in calls if template)
            locals_before = iter(named_patterns(section, slots))
            next_locals = next(locals_before, None)
            visible_slots = set(slots)
            for name, position, opening, _ in calls:
                while next_locals and next_locals[0] <= position:
                    visible_slots.add(next_locals[1])
                    next_locals = next(locals_before, None)
                if name not in allowed and name not in typed_calls:
                    yield finding(start + position, f'declare {name} as a helper or use the declaration language')
                if name == 'can_be_written_as' and opening in parentheses:
                    operands = list(arguments(section, opening + 1, parentheses[opening], delimiters, COMMA))
                    first, last = operands[-1]
                    if any(ref[1] in visible_slots for ref in references(section[first:last])):
                        yield finding(start + position, DIAGNOSTICS['anonymousProofPattern'])

        if declaration.re == DECLARATION and declaration[1] not in registered:
            yield finding(declaration.start(), f'add {declaration[1]} to ReductionRules or ExplorationRules')

    if not found:
        path = header.relative_to(ROOT) if header.is_relative_to(ROOT) else header
        yield f'{path}:1: error: has no rule declaration. Declare the rule as struct X : Rule<"rule name">.'


def typed_rule_lists():
    return {NORMALIZE / 'ReductionRules.h': 'ReductionRules',
            COMPILER / 'lib' / 'Saturate' / 'ExplorationRules.h': 'ExplorationRules'}


def unconditional_lines(body):
    # The two compiler stages use typed lists that are present in every build.
    depth = 0
    for line in body.splitlines():
        directive = CONDITIONAL.match(line)
        if directive:
            if directive[1] in {'if', 'ifdef', 'ifndef'}:
                depth += 1
            elif directive[1] == 'endif':
                depth -= 1
        if depth == 0 and not directive:
            yield line


def registered_rules():
    registered = set()
    for path, root in typed_rule_lists().items():
        if not path.is_file():
            continue
        body = '\n'.join(unconditional_lines(code(path.read_text())))
        lists = dict(TYPED_LIST.findall(body) + FLATTENED_LIST.findall(body))
        pending = [root]
        seen = set()
        while pending:
            name = pending.pop()
            if name in seen:
                continue
            seen.add(name)
            if name in lists:
                pending.extend(listed_types(lists[name]))
            else:
                registered.add(name)
    return registered


LOCAL_INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"')


def blank_token(token):
    return ''.join('\n' if char == '\n' else ' ' for char in token)


def code(source):
    return NON_CODE.sub(lambda token: blank_token(token[0]), source)


def included_headers(path, source):
    lines = source.splitlines()
    for number, line in enumerate(code(source).splitlines()):
        if not re.match(r'^\s*#\s*include\s*$', line):
            continue
        match = LOCAL_INCLUDE.match(lines[number])
        if match is None:
            continue
        for folder in (path.parent, COMPILER / 'lib', COMPILER / 'include'):
            candidate = (folder / match[1]).resolve()
            if candidate.is_file() and candidate.is_relative_to(COMPILER):
                yield candidate
                break


def used_names(source):
    body = code(source)
    # A same-named definition in another namespace or class is not a call.
    names = (match.span(1) for match in HELPER.finditer(body)
             if match.group(1) not in {'if', 'for', 'while', 'switch', 'requires'})
    for start, end in reversed(list(names)):
        body = body[:start] + ' ' * (end - start) + body[end:]
    return set(re.findall(r'\b[A-Za-z_]\w*\b', body))


def shared_helpers(rule_headers, declarations):
    sources = {path: path.read_text() for folder in rule_headers for path in folder.glob('*.h')}
    used = {path: used_names(source) for path, source in sources.items()}
    implementation_uses = set()
    for path in COMPILER.rglob('*.cpp'):
        if 'unittests' not in path.parts:
            implementation_uses.update(used_names(path.read_text()))
    libraries = set((NORMALIZE / 'Declarations').glob('*Library.h'))
    framework = NORMALIZE / 'Declarations'
    declaration_apis = set(framework.glob('*.h'))
    included = {header for path, _, _ in declarations for header in included_headers(path, sources[path])}
    compiler_interfaces = {
        COMPILER / 'lib' / 'Saturate' / 'ExplorationDeclaration.h',
        COMPILER / 'lib' / 'Saturate' / 'Stencil.h',
    }
    for header in sorted((included | libraries | declaration_apis) - sources.keys() - compiler_interfaces):
        for name in sorted(set(HELPER.findall(code(header.read_text()))) - {'if', 'for', 'while', 'switch', 'requires'}):
            users = [path for path, names in used.items() if name in names]
            if header.parent == framework and name in DECLARATION_CALLS:
                continue
            if header == NORMALIZE / 'RuleAdapter.h' and name in RULE_CALLS:
                continue  # Named rule calls are primitives of the declaration language.
            if header.parent != NORMALIZE / 'Declarations' and name in implementation_uses:
                continue  # Compiler APIs also serve callers outside rule headers.
            if len(users) == 1:
                yield f'{header.relative_to(ROOT)} declares {name}, used by 1 rule headers'
            if not users and header in libraries:
                yield f'{header.relative_to(ROOT)} declares {name}, used by 0 rule headers'


def rule_header_directories():
    return RULES, COMPILER / 'lib' / 'Saturate' / 'Rules'


def rule_header_paths():
    for folder in rule_header_directories():
        yield from sorted(folder.glob('*.h'))


def uses_final_rule_api(source):
    return any(line.strip() == FINAL_RULE_INCLUDE for line in source.splitlines())


def declarations():
    """Each rule a rule header defines: its header, its type and its printed name. A definition is found however it is
    spelled; check() also requires every rule the typed lists register to be found here."""
    for header in rule_header_paths():
        source = NON_CODE.sub(lambda token: token[0] if token['string'] else blank_token(token[0]),
                              header.read_text())
        found = set()
        for match in [*FINAL_RULE_NAME.finditer(source), *(match for match, _ in rule_definitions(source))]:
            if match[1] not in found:
                found.add(match[1])
                yield header, match[1], match[2]


LEAN_NON_CODE = re.compile(r'/-|--[^\n]*|"(?:[^"\\]|\\.)*"')
LEAN_BLOCK_DELIMITER = re.compile(r'/-|-/')
LEAN_COMMAND = re.compile(
    r'^[ \t]*(?:(namespace|section|end)(?:[ \t]+([\w.]+))?[ \t]*$'
    r'|(?:@\[[^\]\n]+\][ \t]*)*(?:(?:protected|noncomputable)[ \t]+)*(theorem|def)[ \t]+(\w+))',
    re.MULTILINE)
LEAN_RULE_TYPE = re.compile(r'\s*:\s*(?:Marble\.)?Rule\s*(?:where\b|(:=))')
# A definition's value that only names another declaration (`Other.rule`, `@Other.rule`, `(Other.rule)`), passes it
# through `id`, `by exact` or a `let`, or updates that declaration's fields (`{ Other.rule with name := "renamed" }`).
LEAN_NAMED = re.compile(r'@?\s*([\w.]+)')
LEAN_THROUGH = re.compile(r'(?:id|by\s+exact)\s+(.*)', re.DOTALL)
LEAN_LET = re.compile(r'let\s+(\w+)\s*(?::\s*(?:Marble\.)?Rule\s*)?:=\s*(.*?)\s*(?:;|\n)\s*\1', re.DOTALL)
LEAN_UPDATE = re.compile(r'\{\s*([\w.]+)\s+with\b(.*)\}', re.DOTALL)
LEAN_ENTRY = re.compile(r'\s*(\w+)((?:\s+\w+)*)\s*:=\s*(.*)', re.DOTALL)
LEAN_NEXT_COMMAND = re.compile(r'\n(?=\S)')
# The fields a rule's value gives; a copy of another rule gives each as that rule's own (`lhs := Other.rule.lhs`).
LEAN_RULE_FIELDS = {'Inst', 'lhs', 'rhs', 'side'}
LEAN_RULE_SOUND = re.compile(
    r'\s*:\s*(?:([\w.]+)\.Sound|(?:_root_\.Marble\.|Marble\.)?Rule\.Sound\s+([\w.]+))\s*:=')
LEAN_REGISTRY = re.compile(r'^noncomputable def provedRules\b[^\n]*:=\s*\[(.*?)^[ \t]*\]',
                           re.MULTILINE | re.DOTALL)
LEAN_REGISTRATION = re.compile(r'^[ \t]*⟨_,[ \t]*(Rules\.\w+\.\w+)⟩[ \t]*,?[ \t]*$', re.MULTILINE)


def lean_code(source):
    """Blank Lean comments and the contents of strings while preserving line boundaries."""
    pieces = []
    end = 0
    while match := LEAN_NON_CODE.search(source, end):
        pieces.append(source[end:match.start()])
        end = match.end()
        if match[0] == '/-':
            depth = 1
            while depth and (delimiter := LEAN_BLOCK_DELIMITER.search(source, end)):
                depth += 1 if delimiter[0] == '/-' else -1
                end = delimiter.end()
            if depth:
                end = len(source)
        if match[0].startswith('"'):
            pieces.append('"' + blank_token(match[0][1:-1]) + '"')  # a string stays a term: `mkRule "x"` is no name
        else:
            pieces.append(blank_token(source[match.start():end]))
    return ''.join(pieces) + source[end:]


def lean_entries(entries):
    """The entries `field args := value` of a structure update's or a `where` block's text, split at commas and line
    breaks outside brackets: (field, args, value), each whitespace-normalized."""
    found, depth, entry = [], 0, []
    for character in entries + ',':
        if character in '([{':
            depth += 1
        elif character in ')]}':
            depth -= 1
        if depth == 0 and character in ',\n':
            if parsed := LEAN_ENTRY.fullmatch(''.join(entry)):
                found.append(tuple(' '.join(part.split()) for part in parsed.groups()))
            entry = []
        else:
            entry.append(character)
    return found


def lean_copied_from(entries):
    """The declaration a rule's entries copy every field of (each `field args := Other.field args`, `name` aside), or
    None when an entry gives a field anything else."""
    sources = set()
    fields = set()
    for field, args, value in entries:
        if field == 'name':
            continue
        copied = re.fullmatch(rf'\(*\s*@?([\w.]+)\.{re.escape(field)}\s*{re.escape(args)}\s*\)*', value)
        if copied is None:
            return None
        sources.add(copied[1])
        fields.add(field)
    return next(iter(sources)) if len(sources) == 1 else None


def lean_closing_bracket(text):
    """The position of the bracket that closes the one `text` opens with; None when it stays open."""
    depth = 0
    for position, character in enumerate(text):
        depth += 1 if character in '([{' else -1 if character in ')]}' else 0
        if depth == 0:
            return position
    return None


def lean_forward_of_value(value):
    """What a `def ... : Rule :=` value only names (see lean_forward), with its wrappers taken off one at a time."""
    while True:
        value = value.strip()
        if value.startswith('(') and lean_closing_bracket(value) == len(value) - 1:
            value = value[1:-1]
        elif through := LEAN_THROUGH.fullmatch(value):
            value = through[1]
        elif bound := LEAN_LET.fullmatch(value):
            value = bound[2]
        else:
            break
    if named := LEAN_NAMED.fullmatch(value):
        return named[1]
    if update := LEAN_UPDATE.fullmatch(value):
        entries = lean_entries(update[2])
        if all(field == 'name' for field, _, _ in entries) or lean_copied_from(entries) == update[1]:
            return update[1]
    return None


def lean_forward(source, value_start, where):
    """What a definition's value only names: the declaration it names alone, passes through `id`, `by exact` or a
    `let`, updates the name of or sets each field of to that declaration's own, or (a `where` block) copies every field
    of; None when the value defines something (a rule built from another rule's parts with a side or the side condition
    changed, or transposed)."""
    first = re.compile(r'\S').search(source, value_start)
    if first is None:
        return None
    following = LEAN_NEXT_COMMAND.search(source, first.end())
    value = source[first.start():following.start() if following else len(source)]
    if where:
        entries = lean_entries(value)
        copied = lean_copied_from(entries)
        return copied if copied and LEAN_RULE_FIELDS <= {field for field, _, _ in entries} else None
    return lean_forward_of_value(value)


def lean_declarations(source):
    """The namespaces a Lean file opens, its rules and its soundness theorems, by full name. A rule (a definition of
    type Rule) comes with the namespace it is written in and what its value only names (lean_forward); a soundness
    theorem (a theorem whose name ends in sound) with its namespace and the rule its Rule.Sound proposition names
    ('' when it proves something else)."""
    scopes = []
    namespaces = set()
    rules = {}
    theorems = {}
    for command in LEAN_COMMAND.finditer(source):
        scope, name, kind, declaration = command.groups()
        if scope in ('namespace', 'section'):
            scopes.append(name if scope == 'namespace' else '')
            namespaces.add('.'.join(filter(None, scopes)))
        elif scope == 'end':
            if scopes:
                scopes.pop()
        else:
            namespace = '.'.join(filter(None, scopes))
            full = f'{namespace}.{declaration}' if namespace else declaration
            rule_type = LEAN_RULE_TYPE.match(source, command.end()) if kind == 'def' else None
            if rule_type:
                rules[full] = (namespace, lean_forward(source, rule_type.end(), where=not rule_type[1]))
            elif kind == 'theorem' and declaration.endswith('sound'):
                target = LEAN_RULE_SOUND.match(source, command.end())
                theorems[full] = (namespace, (target[1] or target[2]) if target else '')
    return namespaces, rules, theorems


def lean_resolve(reference, namespace, known):
    """The full name of the declaration of `known` that `reference`, written in `namespace`, names, as Lean resolves a
    name (the innermost namespace first); None when it names none of them."""
    if reference.startswith('_root_.'):
        name = reference.removeprefix('_root_.')
        return name if name in known else None
    parts = namespace.split('.') if namespace else []
    for end in range(len(parts), -1, -1):
        if (candidate := '.'.join([*parts[:end], reference])) in known:
            return candidate
    return None


def lean_rule_identity(rule, rules):
    """The rule that `rule` is under other names: the rule reached by following each value that only names another
    rule of `rules` (lean_forward). This is a fast first pass over the text, which a contributor meets before the Lean
    audit: it catches the common spellings of an alias. Lean decides, by definitional equality at every transparency
    (Marble.sameRule, run by proofs/scripts/check.sh), and refuses any spelling this pass does not catch."""
    seen = set()
    while rule not in seen:
        seen.add(rule)
        namespace, forward = rules[rule]
        target = lean_resolve(forward, namespace, rules) if forward else None
        if target is None:
            break
        rule = target
    return rule


def lean_soundness_theorems(source, namespace):
    """Whether `namespace` is opened in `source`, and for each theorem in it whose name ends in sound, whether it
    proves Rule.Sound for a rule declared in the namespace."""
    namespaces, rules, theorems = lean_declarations(source)
    proved = {}
    for theorem, (written_in, reference) in theorems.items():
        if written_in == namespace:
            rule = lean_resolve(reference, namespace, rules) if reference else None
            proved[theorem.removeprefix(f'{namespace}.')] = rule is not None and rule.rpartition('.')[0] == namespace
    return namespace in namespaces, proved


def lean_registered_rules(proof_rules, registered):
    """Each registered theorem (full names, in the registry's order) that proves a rule of its own namespace, grouped by
    the rule that rule is under other names (lean_rule_identity): {rule: [(theorem, the rule it proves), ...]}."""
    rules, theorems = {}, {}
    for path in sorted(proof_rules.rglob('*.lean')):
        _, file_rules, file_theorems = lean_declarations(lean_code(path.read_text()))
        rules |= file_rules
        theorems |= file_theorems
    groups = {}
    for theorem in registered:
        namespace, reference = theorems.get(theorem, ('', ''))
        rule = lean_resolve(reference, namespace, rules) if reference else None
        if rule is not None and rule.rpartition('.')[0] == theorem.rpartition('.')[0]:
            groups.setdefault(lean_rule_identity(rule, rules), []).append((theorem, rule))
    return groups


def lean_same_rule_finding(path, theorem, groups):
    """The finding for the registered theorem `theorem` if it proves a rule another registered theorem already proves,
    under the same name or another one: the first registered theorem of a rule that names no other keeps it."""
    for identity, entries in groups.items():
        rules = dict(entries)
        if theorem not in rules or len(entries) == 1:
            continue
        kept, kept_rule = next(((proof, rule) for proof, rule in entries if rule == identity), entries[0])
        if theorem == kept:
            return None
        if rules[theorem] == kept_rule:
            return f'{path}: {kept_rule} is registered twice, by {kept} and {theorem}: register a rule once'
        return (f'{path}: {theorem} proves {rules[theorem]}, which is the registered rule {kept_rule} (proved by '
                f'{kept}) under another name: a new rule changes the sides or the side condition of the rules it '
                'reuses')
    return None


def lean_proof_findings(proofs, rules, reduction_headers):
    proof_rules = proofs / 'Marble' / 'Rules'
    registry = proof_rules / 'All.lean'
    registry_source = lean_code(registry.read_text()) if registry.is_file() else ''
    entries = LEAN_REGISTRY.search(registry_source)
    registrations = LEAN_REGISTRATION.findall(entries[1] if entries else '')
    registered = {}
    for entry in registrations:
        owner, theorem = entry.rsplit('.', 1)
        registered.setdefault(owner, set()).add(theorem)
    groups = lean_registered_rules(proof_rules, [f'Marble.{entry}' for entry in registrations])
    for header, _, printed in rules:
        name = ''.join(word.capitalize() for word in re.findall(r'\w+', printed))
        phase = 'Reduction' if header.parent == reduction_headers else 'Exploration'
        expected = proof_rules / phase / f'{name}.lean'
        path = expected.relative_to(ROOT) if expected.is_relative_to(ROOT) else expected
        if not expected.is_file():
            yield f'{path}: missing Lean proof file'
            continue
        namespace = f'Marble.Rules.{name}'
        found_namespace, theorems = lean_soundness_theorems(lean_code(expected.read_text()), namespace)
        if not found_namespace:
            yield f'{path}: expected namespace {namespace}'
        elif not theorems:
            yield f'{path}: expected a theorem whose name ends in sound'
        else:
            registered_theorems = registered.get(f'Rules.{name}', set())
            for theorem, proves_local_rule in theorems.items():
                if theorem not in registered_theorems:
                    yield f'{path}: not registered: {namespace}.{theorem}'
                elif not proves_local_rule:
                    yield (f'{path}: {namespace}.{theorem} must prove Rule.Sound '
                           f'for a rule declared in {namespace}')
                elif finding := lean_same_rule_finding(path, f'{namespace}.{theorem}', groups):
                    yield finding
            for theorem in sorted(registered_theorems - theorems.keys()):
                yield f'{path}: expected a declaration of the registered theorem {namespace}.{theorem}'


def check(proofs):
    rules = list(declarations())
    typed_lists = typed_rule_lists()
    registered = registered_rules()
    rule_headers = rule_header_directories()
    cases = {name: set(re.findall(r'\bstruct\s+(\w+)\s*:\s*\w+', code(header.read_text()))) - {name}
             for header, name, _ in rules}
    sources = (path for path in COMPILER.rglob('*') if path.suffix in ('.h', '.cpp'))
    for path in sources:
        if path.relative_to(COMPILER).parts[0] in {'test', 'unittests'}:
            continue
        source = path.read_text()
        if path in typed_lists:
            source = TYPED_LIST.sub('', INCLUDE.sub('', source))
        if path.parent in rule_headers:
            uses_final_api = uses_final_rule_api(source)
            source = WAITS_FOR.sub('', INCLUDE.sub('', source))
            if uses_final_api:
                source = WAIT_OPTION.sub('', source)
            composed = set(COMPOSITION.findall(code(source)))

            def inherited(match):
                base, case = match.groups()
                if case in cases.get(base, ()):
                    composed.add(base)
                    return ''
                return match[0]

            source = INHERITED_CASE.sub(inherited, source)
            source = RULE_IMPORT.sub(lambda match: '' if match[1] in composed else match[0], source)
            source = COMPOSITION.sub('', source)
        identifiers = set(re.findall(r'\b\w+\b', code(source)))
        literals = {token['string'] for token in NON_CODE.finditer(source) if token['string']}
        for header, name, printed in rules:
            if path != header and (name in identifiers or f'"{printed}"' in literals):
                yield f'{path.relative_to(ROOT)} names {name} outside its declaration or typed list'

    for header in rule_header_paths():
        source = header.read_text()
        if not uses_final_rule_api(source):
            yield from declaration_findings(header, source, registered)

    yield from shared_helpers(rule_headers, rules)

    # A registered rule no header declares is one finding: at its header, where one has its name, else at the rule.
    registered_declarations = [rule for rule in rules if rule[1] in registered]
    missing = registered - {name for _, name, _ in registered_declarations}
    headers_by_name = {header.stem: header for header in rule_header_paths()}
    for name in sorted(missing):
        if header := headers_by_name.get(name):
            yield f'{header.relative_to(ROOT)}: cannot read the name of registered rule {name}'
        else:
            yield f'{name}: registered in a typed rule list, but no rule header defines it'
    yield from lean_proof_findings(proofs, registered_declarations, RULES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('proofs', type=Path, nargs='?', help='Lean project directory containing Marble/Rules')
    mode.add_argument('--header', type=Path, nargs='*', help='check the named or all legacy rule headers')
    arguments = parser.parse_args()
    if arguments.header is not None:
        registered = registered_rules()
        for header in arguments.header or rule_header_paths():
            source = header.read_text()
            if uses_final_rule_api(source):
                continue
            if error := next(declaration_findings(header, source, registered), None):
                print(error, file=sys.stderr)
                return 1
        return 0
    findings = list(check(arguments.proofs))
    for finding in findings:
        print(finding)
    print(f'{len(findings)} findings in {sum(1 for _ in declarations())} declarations')
    return bool(findings)


if __name__ == '__main__':
    raise SystemExit(main())
