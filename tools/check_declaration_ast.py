#!/usr/bin/env python3
"""Check the author declarations after Clang resolves their C++ types and operators."""
from __future__ import annotations

import argparse
from bisect import bisect_right
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
AUTHOR_INCLUDES = ("Normalize/Declarations/Rule.h", "Construct/Declaration.h",
                   "Construct/RegisterConstructionTerms.h", "Construct/DiagonalEntry.h",
                   "Construct/OffsetTerms.h", "Construct/TransformTerms.h", "Construct/BitProductTerms.h",
                   "Construct/IndexedConstructionTerms.h",
                   "Construct/SeparatedEntryTerms.h",
                   "Construct/EntryLoadTerms.h", "Construct/FixedMatrixTerms.h",
                   "Construct/ComputedRegisterTerms.h",
                   "Construct/BasisCircuitTerms.h",
                   "Construct/SectorCircuitTerms.h", "Construct/PartsWords.h")
CONSTRUCTION_REGISTRY = ROOT / "compiler/lib/Construct/Catalogue.cpp"
EXAMPLES = ROOT / "compiler/test/author-declarations/Examples.h"
# The typed rule lists name every registered rule and include its header.
RULE_LISTS = ("compiler/lib/Normalize/ReductionRules.h", "compiler/lib/Saturate/ExplorationRules.h")
AUTHOR_FOLDERS = ("compiler/lib/Normalize/Rules", "compiler/lib/Saturate/Rules", "compiler/lib/Construct",
                  "tutorials/new_rules", "tutorials/new_constructions")
# The compiler's own libraries include the author API for themselves: a header that reaches it only through them, or
# through another rule's header, is not written against it.
COMPILER_LIBRARIES = ("compiler/include", "compiler/lib/Normalize", "compiler/lib/Saturate", "compiler/lib/Construct")
# The declaration framework itself, which the typed rule lists also include.
FRAMEWORK = ("compiler/include", "compiler/lib/Normalize/Declarations", "compiler/lib/Rules")
LOCAL_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]+"([^"\n]+)"', re.MULTILINE)
# What each base of the author API asks of a declaration, and the validator that asks it.
VALIDATORS = {"marble::declaration::Rule<": "checkRule", "marble::declaration::Construction<": "checkConstruction"}
NATIVE_ARITHMETIC = "write the value as a Formula or an Index"
LONE_EACH = "an Each<Formula> stands inside a sum or a product: write exp(first + rest)"
UNRESTRICTED = "at most one may be without requirements: write Any<Formula> first; Each<Formula> rest;"
UNBOUND = "read of a slot without a left-side capture"
PREPARED_CIRCUIT = "Build the circuit in circuit() from the values in Prepared."
MUTABLE_CONSTRUCTION = "Return data from when() in Prepared and remove the mutable member."
CONSUMED_MEMBER = "Read members in const functions and return a repeatable circuit."
PREPARED_VALUES = "Declare Prepared as a struct with plain value members."
PRIVATE_CONSTRUCTION_NAME = (
    "Use a declaration word for this operation and keep the private name in its implementation."
)
PREPARED_PLAN = "Store the matched values in Prepared and build the circuit from them in circuit()."

# Clang's JSON omits the written qualifiers on expressions such as detail::some_word().
# Tokenize those spellings separately, ignoring quoted text and comments.
CPP_TOKEN = re.compile(r"""//[^\n]*|/\*[\s\S]*?\*/|R"([^\s()\\]*)\([\s\S]*?\)\1"|
                          "(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*'|[a-zA-Z_]\w*|::|[^\s]""",
                       re.VERBOSE)
PRIVATE_NAMESPACE = {"detail", "construct"}
BORROWED_OR_POINTER_TYPE = re.compile(
    r"(?:&|\*\s*(?:const|volatile)?)$|\bstd::(?:\w+::)*(?:shared_ptr|unique_ptr|weak_ptr|reference_wrapper)\s*<"
)
PRIVATE_PREPARED_TYPE = re.compile(r"\b(?:construct|detail)::(?:\w+::)*\w+")

ARITHMETIC = {"+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"}
NATIVE_NUMBER = re.compile(
    r"(?:(?:signed|unsigned|const|volatile) )*(?:bool|char(?:8_t|16_t|32_t)?|wchar_t|short(?: int)?|int|"
    r"long(?: long)?(?: int| double)?|__int128|_BitInt\(\d+\)|_Float16|float|double|__float128)"
)
WRAPPERS = {"CXXDefaultInitExpr", "CXXBindTemporaryExpr", "ExprWithCleanups", "ImplicitCastExpr",
            "MaterializeTemporaryExpr", "ParenExpr"}
CAPTURE = re.compile(r"(Matched|Each|Any)<(Formula|Index|Condition|Matrix|Range)>")
GROUPS = {"operator+", "operator*", "kronecker"}
# Calls over a list (an Each): the list stands for one term at a time, as a sum's or product's term does.
OVER_A_LIST = {"sum_over", "product_over", "kronecker_over"}


def compile_arguments(database):
    """Use the compiler, standard library and include paths of this build."""
    entry = next(entry for entry in json.loads(database.read_text())
                 if entry["file"].endswith("/Normalize/Rules.cpp"))
    directory = Path(entry["directory"])
    command = list(entry["arguments"]) if "arguments" in entry else shlex.split(entry["command"])
    # An output-free syntax check never calls the compiler launcher.
    if Path(command[0]).name == "ccache":
        command.pop(0)
    output = command.index("-o")
    del command[output:output + 2]
    command.remove("-c")
    original = (directory / entry["file"]).resolve()
    command = [argument for argument in command if (directory / argument).resolve() != original]
    return command, directory


def syntax_tree(command, directory, *, source, text=None, scope="marble::"):
    return subprocess.run([*command, "-fsyntax-only", "-fno-color-diagnostics", "-Xclang", "-ast-dump=json",
                           "-Xclang", f"-ast-dump-filter={scope}", "-x", "c++", source],
                          input=text, cwd=directory, capture_output=True, text=True, check=False)


def documents(output):
    decoder = json.JSONDecoder()
    cursor = 0
    whitespace = re.compile(r"\s*")
    while (cursor := whitespace.match(output, cursor).end()) < len(output):
        root, cursor = decoder.raw_decode(output, cursor)
        yield root


def children(node):
    return node.get("inner", ())


def walk(nodes):
    pending = list(reversed(nodes))
    while pending:
        node = pending.pop()
        if node.get("kind") not in {"CXXDefaultArgExpr", "CXXDefaultInitExpr"}:
            yield node
            pending.extend(reversed(children(node)))


def qualified_type(node):
    types = node.get("type", {})
    return types.get("desugaredQualType", types.get("qualType", ""))


def declaration_type(node):
    return qualified_type(node).replace("marble::declaration::", "").removeprefix("const ")


def called_name(node):
    if node.get("kind") not in {"CallExpr", "CXXOperatorCallExpr", "CXXMemberCallExpr"} or not children(node):
        return None
    function = children(node)[0]
    while function.get("kind") in WRAPPERS and children(function):
        function = children(function)[0]
    if function.get("kind") == "MemberExpr":
        return function.get("name")
    return function.get("referencedDecl", {}).get("name")


def structural_term(node):
    """Skip Clang's implicit wrappers around one written term."""
    while children(node):
        if node.get("kind") in WRAPPERS or node.get("kind") == "CXXConstructExpr":
            node = children(node)[0]
        elif (called_name(node) or "").startswith("operator "):
            node = children(children(node)[0])[0]
        else:
            break
    return node


def associative_group(node):
    name = called_name(node)
    sort = declaration_type(node)
    if name == "operator*" and sort == "Matrix" and declaration_type(children(node)[1]) != "Matrix":
        return None  # Scalar multiplication starts a separate pattern.
    if name in GROUPS and sort in {"Formula", "Matrix"}:
        return name, sort
    return None


def group_parts(node, group):
    pending = list(reversed(children(node)[1:]))
    while pending:
        part = structural_term(pending.pop())
        if associative_group(part) == group:
            pending.extend(reversed(children(part)[1:]))
        else:
            yield part


def capture_kind(node):
    return CAPTURE.fullmatch(declaration_type(node))


def referenced_declaration(term):
    """The member or local variable a term names, if it names one."""
    return term.get("referencedMemberDecl") or term.get("referencedDecl", {}).get("id")


def required(field):
    return any(node.get("kind") == "InitListExpr" and children(node) for node in walk(children(field)))


def one_term_per_occurrence(term, lists, fields):
    """In the body of a sum or product over a list, the list stands for one term at a time, and so does an
    Each<Formula> with a requirement of its own: one term that meets it per occurrence. An Each<Formula> without one
    takes the rest of a sum or a product, and there is none for it to take."""
    declaration = referenced_declaration(term)
    field = fields.get(declaration)
    return declaration in lists or (bool(lists) and field is not None and bool(required(field)))


def pattern_groups(member, fields):
    # Check each associative group once. Ordered matrix products get one unrestricted run per gap.
    pending = [(member, None, frozenset())]
    while pending:
        node, enclosing_group, lists = pending.pop()
        term = structural_term(node)
        if group := associative_group(term):
            fallback = None
            for part in group_parts(term, group):
                if called_name(part) == "leftmost" and group in {("operator*", "Matrix"), ("kronecker", "Matrix")}:
                    fallback = None
                capture = capture_kind(part)
                field = fields.get(part.get("referencedMemberDecl"))
                if capture and field is not None:
                    kind, sort = capture.groups()
                    if group == ("operator*", "Matrix") and sort == "Formula":
                        # A scale of a matrix (scale * matrix) is no factor of the matrix product.
                        pending.append((part, group, lists))
                        continue
                    if kind == "Any" and group in {("operator*", "Matrix"), ("kronecker", "Matrix")}:
                        fallback = None
                    if kind in {"Matched", "Each"} and sort in {"Formula", "Matrix"} and not required(field):
                        if fallback is not None and fallback != field["id"]:
                            yield part, UNRESTRICTED
                        fallback = field["id"]
                pending.append((part, group, lists))
            continue
        capture = capture_kind(term)
        if (capture and capture.groups() == ("Each", "Formula") and
                term.get("kind") in {"MemberExpr", "DeclRefExpr"} and enclosing_group is None and
                not one_term_per_occurrence(term, lists, fields)):
            yield term, LONE_EACH
        arguments = [child for child in children(term) if child.get("kind") != "CXXDefaultArgExpr"]
        if called_name(term) in OVER_A_LIST and len(arguments) >= 2:
            # The list sum_over(list, body) runs over is not standing alone, there or in the body.
            over = referenced_declaration(structural_term(arguments[1]))
            pending.append((arguments[1], ("over", "list"), lists))
            pending.extend((child, None, lists if over is None else lists | {over}) for child in arguments[2:])
            continue
        if called_name(term) == "operator*" and declaration_type(term) == "Matrix" and len(arguments) == 3:
            # A scale of a matrix takes the factors of a product: an Each<Formula> there takes some of them, as in
            # sum_over(coefficient, coefficient * base). The matrix it scales is a pattern of its own.
            pending.append((arguments[1], ("scale", "Formula"), lists))
            pending.append((arguments[2], None, lists))
            continue
        pending.extend((child, None, lists) for child in arguments)


def requirement_patterns(field):
    for node in walk(children(field)):
        if called_name(node) in {"matches", "contains_exactly_one", "contains"}:
            arguments = [child for child in children(node)[1:] if child.get("kind") != "CXXDefaultArgExpr"]
            if len(arguments) == 1:
                yield arguments[0]


def returned_pattern(lhs):
    """The statements of lhs() that build what it returns: its return statements, and every statement that declares or
    mentions a local variable they read, until none is added. A statement that builds nothing returned captures
    nothing."""
    body = next(child for child in children(lhs) if child.get("kind") == "CompoundStmt")
    statements = list(children(body))

    def locals_in(statement):
        for node in walk([statement]):
            if node.get("kind") == "VarDecl":
                yield node["id"]
            elif node.get("kind") == "DeclRefExpr" and node.get("referencedDecl", {}).get("kind") == "VarDecl":
                yield node["referencedDecl"]["id"]

    mentions = [set(locals_in(statement)) for statement in statements]
    kept = [any(node.get("kind") == "ReturnStmt" for node in walk([statement])) for statement in statements]
    reached = set().union(*(names for names, keep in zip(mentions, kept) if keep))
    added = True
    while added:
        added = False
        for position, names in enumerate(mentions):
            if not kept[position] and names & reached:
                kept[position] = added = True
                reached |= names
    return [statement for statement, keep in zip(statements, kept) if keep]


def captures_reachable(lhs, fields):
    # A referenced requirement may itself carry a nested pattern, such as matches(bracket(condition)).
    pending = returned_pattern(lhs)
    captured = set()
    while pending:
        for node in walk([pending.pop()]):
            reference = node.get("referencedMemberDecl")
            if reference not in fields or reference in captured:
                continue
            captured.add(reference)
            field = fields[reference]
            if originates_as_placeholder(field):
                pending.extend(requirement_patterns(field))
            else:
                pending.append(field)
    return captured


def copies_a_placeholder(variable):
    """Whether a local is initialized as a copy of a placeholder, as `const auto value = entry;` is: a read of it."""
    initializer = [child for child in children(variable) if child.get("kind") != "CXXDefaultArgExpr"]
    if len(initializer) != 1:
        return False
    term = initializer[0]
    while term.get("kind") in WRAPPERS or (term.get("kind") == "CXXConstructExpr" and len(children(term)) == 1):
        term = children(term)[0]
    return term.get("kind") in {"MemberExpr", "DeclRefExpr"} and bool(capture_kind(term))


def originates_as_placeholder(variable):
    # Each<Formula> can also hold the result of a query, such as factors_of(formula).
    capture = capture_kind(variable)
    if not capture or copies_a_placeholder(variable):
        return False
    if capture[1] != "Each":
        return True
    return not any(called_name(node) and capture_kind(node) for node in walk(children(variable)))


def capture_findings(record):
    members = children(record)
    fields = {field["id"]: field for field in members if field.get("kind") == "FieldDecl"}
    lhs = next((node for node in members if node.get("kind") == "CXXMethodDecl" and node.get("name") == "lhs"
                and any(child.get("kind") == "CompoundStmt" for child in children(node))), None)
    if lhs is None or declaration_type(lhs).split(" (", 1)[0] != "Pattern":
        return
    yield from pattern_groups(lhs, fields)
    captured = captures_reachable(lhs, fields)
    # A placeholder with one_of(...) takes each of its values in turn, without a capture.
    captured |= {reference for reference, field in fields.items()
                 if capture_kind(field) and any(called_name(node) == "one_of" for node in walk(children(field)))}
    slots = {reference for reference, field in fields.items() if originates_as_placeholder(field)}
    readers = [fields[reference] for reference in captured & slots]
    readers.extend(node for node in members if node.get("kind") == "CXXMethodDecl" and node.get("name") in {
        "rhs", "when", "subnormalization", "circuit"})
    # A field that is not a placeholder, such as `const Formula value = entry + 1;`, reads what its initializer reads.
    read_fields = set()
    while readers:
        for node in walk(children(readers.pop())):
            reference = node.get("referencedMemberDecl")
            if reference in slots and reference not in captured:
                yield node, UNBOUND
            if reference in fields and reference not in slots and reference not in read_fields:
                read_fields.add(reference)
                readers.append(fields[reference])
            if node.get("kind") == "VarDecl" and originates_as_placeholder(node):
                yield node, UNBOUND


def declares_construction(record):
    return any(qualified_type(base).startswith("marble::declaration::Construction<")
               for base in record.get("bases", ()))


def moves_from_this(node):
    if called_name(node) != "move" or len(children(node)) != 2:
        return False
    argument = children(node)[1]
    # Only a move applied directly to a field, or through another object stored in the field.
    member = any(part.get("kind") == "MemberExpr" for part in walk([argument]))
    return member and any(part.get("kind") == "CXXThisExpr" for part in walk([argument]))


def lifecycle_findings(record, public_types):
    for member in children(record):
        kind = member.get("kind")
        name = member.get("name")
        if kind == "FieldDecl" and member.get("mutable"):
            yield member, MUTABLE_CONSTRUCTION
        if kind == "CXXMethodDecl" and qualified_type(member).endswith((") const", ") const &", ") const noexcept")):
            for node in walk(children(member)):
                if moves_from_this(node):
                    yield node, CONSUMED_MEMBER
                if (name == "when" and node.get("kind") == "DeclRefExpr"
                        and re.search(r"\bRegisterMatch\b", qualified_type(node))):
                    yield node, PRIVATE_CONSTRUCTION_NAME
        if name != "Prepared":
            continue
        if kind in {"TypeAliasDecl", "TypedefDecl"}:
            yield member, PREPARED_VALUES
        if kind == "CXXRecordDecl" and member.get("definitionData", {}).get("isAggregate"):
            if member.get("bases"):
                yield member, PREPARED_VALUES
            for part in children(member):
                part_kind = part.get("kind")
                if part_kind == "FieldDecl":
                    if part.get("mutable"):
                        yield part, MUTABLE_CONSTRUCTION
                    value_type = qualified_type(part)
                    if declaration_type(part) in {"Circuit", "ReversibleCircuit", "PlacedCircuit"}:
                        yield part, PREPARED_CIRCUIT
                    elif BORROWED_OR_POINTER_TYPE.search(value_type):
                        yield part, PREPARED_VALUES
                    elif any(name not in public_types for name in PRIVATE_PREPARED_TYPE.findall(value_type)):
                        yield part, PREPARED_PLAN
                elif part_kind in {"VarDecl", "CXXMethodDecl", "CXXConstructorDecl", "CXXDestructorDecl"} and not part.get("isImplicit"):
                    yield part, PREPARED_VALUES


def findings(root, public_types):
    for node in walk([root]):
        kind = node.get("kind")
        opcode = node.get("opcode", "")
        if (kind == "BinaryOperator" and opcode in ARITHMETIC or
                kind == "CompoundAssignOperator" and opcode.removesuffix("=") in ARITHMETIC):
            if all(NATIVE_NUMBER.fullmatch(qualified_type(child)) for child in children(node)):
                yield node, NATIVE_ARITHMETIC
        if kind == "CXXRecordDecl" and node.get("completeDefinition"):
            yield from capture_findings(node)
            if declares_construction(node):
                yield from lifecycle_findings(node, public_types)


def resolved_include(path, target):
    for folder in (path.parent, ROOT / "compiler/lib", ROOT / "compiler/include"):
        candidate = (folder / target).resolve()
        if candidate.is_file():
            return candidate
    return None


def includes_author_api(path, seen=None):
    """Whether `path` includes the author API, directly or through a header of its own (a shared include)."""
    seen = set() if seen is None else seen
    seen.add(path)
    for target in LOCAL_INCLUDE.findall(path.read_text()):
        if target in AUTHOR_INCLUDES:
            return True
        included = resolved_include(path, target)
        if (included is not None and included not in seen and included.is_relative_to(ROOT) and
                not any(included.is_relative_to(ROOT / library) for library in COMPILER_LIBRARIES) and
                includes_author_api(included, seen)):
            return True
    return False


def registered_headers():
    """The headers of the registered rules: those the typed rule lists include, other than the framework's own."""
    for name in RULE_LISTS:
        rule_list = ROOT / name
        if rule_list.is_file():
            for target in LOCAL_INCLUDE.findall(rule_list.read_text()):
                header = resolved_include(rule_list, target)
                if header is not None and not any(header.is_relative_to(ROOT / folder) for folder in FRAMEWORK):
                    yield header


def author_headers():
    candidates = [EXAMPLES, *registered_headers()]
    for folder in AUTHOR_FOLDERS:
        candidates.extend(sorted((ROOT / folder).rglob("*.h")))
    seen = set()
    for path in candidates:
        if path not in seen and (path == EXAMPLES or includes_author_api(path)):
            seen.add(path)
            yield path


def resolve_files(root):
    """Give each source location of `root` its file as `_file`. Clang dumps each root on its own and writes a location's
    file only where it differs from the one written before it, so the root's first location names its file."""
    state = {}
    pending = [root]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            if "offset" in value:
                state["file"] = value.get("file", state.get("file"))
                value["_file"] = state["file"]
            pending.extend(reversed([item for key, item in value.items() if key != "includedFrom"]))
        elif isinstance(value, list):
            pending.extend(reversed(value))


def root_file(root):
    location = root.get("loc", {})
    return location.get("expansionLoc", location).get("file")


def private_names(path):
    """Find qualified private names and namespace imports in a construction's source."""
    source = path.read_text()
    tokens = [token for token in CPP_TOKEN.finditer(source)
              if not token.group().startswith(("//", "/*", "R\"", '"', "'"))]
    for index, token in enumerate(tokens):
        if token.group() not in PRIVATE_NAMESPACE:
            continue
        followed_by_scope = index + 1 < len(tokens) and tokens[index + 1].group() == "::"
        namespace_import = index > 0 and tokens[index - 1].group() in {"namespace", "=", "::"}
        if followed_by_scope or namespace_import:
            yield source.count("\n", 0, token.start()) + 1


def position_of(node):
    position = node.get("range", {}).get("begin", {})
    return position.get("expansionLoc", position)


def declarations_to_validate(roots, scope):
    """The rules and constructions of the author API in `roots`: each one's qualified name, its validator and where it is
    declared. A root is the outermost declaration whose qualified name contains `scope` (-ast-dump-filter)."""
    parent = scope[:-2] if scope.endswith("::") else scope.rpartition("::")[0]
    for root in roots:
        pending = [(root, parent)]
        while pending:
            node, outer = pending.pop()
            kind = node.get("kind")
            if kind not in {"NamespaceDecl", "CXXRecordDecl"}:
                continue
            if kind == "CXXRecordDecl" and (node.get("isImplicit") or not node.get("completeDefinition")):
                continue
            name = node.get("name")
            # The names of an unnamed namespace are its parent's.
            qualified = "::".join(filter(None, (outer, name))) if name or kind == "NamespaceDecl" else None
            if qualified is None:
                continue
            for base in node.get("bases", ()):
                written = base.get("type", {})
                spelled = written.get("desugaredQualType", written.get("qualType", ""))
                for prefix, validator in VALIDATORS.items():
                    if spelled.startswith(prefix):
                        yield qualified, validator, node.get("loc", {})
            pending.extend((child, qualified) for child in reversed(children(node)))


def validate_members(command, directory, paths, declarations):
    """Ask each declaration's validator of the author API, as typed registration does, with each one's own line: a rule
    without when(), with a when() of another type or a case that inherits lhs() is refused here."""
    lines = [f"#include {json.dumps(str(path))}" for path in paths]
    for qualified, validator, location in declarations:
        file = location.get("_file")
        if file and "offset" in location:
            line = bisect_right(line_starts(Path(file)), location["offset"])
            lines.append(f"#line {line} {json.dumps(file)}")
        lines.append(f"static_assert(::marble::declaration::detail::{validator}<::{qualified}>());")
    return subprocess.run([*command, "-fsyntax-only", "-fno-color-diagnostics", "-x", "c++", "-"],
                          input="\n".join(lines) + "\n", cwd=directory, capture_output=True, text=True, check=False)


def line_starts(path):
    return [0] + [index + 1 for index, value in enumerate(path.read_bytes()) if value == 10]


def diagnose(result, paths, command=None, directory=None, scope="marble::", *, registered=False):
    """Report the findings of the headers `paths` in their syntax tree `result`; with `command`, also ask the validator
    of every rule and construction they declare."""
    if result.returncode:
        sys.stderr.write(result.stderr)
        return False
    sources = {str(path): line_starts(path) for path in paths}
    observed = set()
    requested = set(sources)
    covered = set()
    roots = []
    declarations = []
    construction_files = set()
    vocabulary_headers = {ROOT / "compiler/lib" / include for include in AUTHOR_INCLUDES}
    public_types = set()
    for root in documents(result.stdout):
        file = root_file(root)
        if file is None:
            continue
        path = Path(file)
        if path in vocabulary_headers:
            # Author API headers can expose plain value types from their implementations.
            public_types.update(node["name"] for node in walk([root]) if node.get("kind") == "UsingDecl")
        if file not in sources and not (registered and path.suffix == ".h" and path.is_relative_to(ROOT)):
            continue
        declared = list(declarations_to_validate([root], scope))
        if file not in sources and not any(validator == "checkConstruction" for _, validator, _ in declared):
            continue
        if file in requested:
            covered.add(file)
        elif file not in sources:
            sources[file] = line_starts(path)
        resolve_files(root)
        roots.append(root)
        declarations.extend(declared)
        if any(validator == "checkConstruction" for _, validator, _ in declared):
            construction_files.add(file)
    missing = requested - covered
    for file in sorted(missing):
        print(f"{file}: error: declaration AST filter did not include this input", file=sys.stderr)
    if missing:
        return False
    for file in construction_files:
        observed.update((file, line, PRIVATE_CONSTRUCTION_NAME) for line in private_names(Path(file)))
    for root in roots:
        for node, message in findings(root, public_types):
            position = position_of(node)
            file = position.get("_file")
            if file in sources and "offset" in position:
                line = bisect_right(sources[file], position["offset"])
                observed.add((file, line, message))
    for file, line, message in sorted(observed):
        print(f"{file}:{line}: error: {message}", file=sys.stderr)
    if command is not None:
        checked = validate_members(command, directory, list(map(Path, sources)), declarations)
        if checked.returncode:
            sys.stderr.write(checked.stderr)
            return False
    return not observed



# The circuit vocabulary (Construct/CircuitWords.h): a construction's circuit() calls only its verbs, the nouns' words
# and the header's own members; its Prepared holds only the nouns and lists of them. Read from the header's text: the
# words are plain names, and a name that is not one of them is the finding (a family's word, a word outside the
# vocabulary, a description built in the header). Headers not yet written in the vocabulary are listed in the ledger;
# a finding outside it, or a ledger row no header has any more, fails.
CIRCUIT_WORDS = ROOT / "compiler/lib/Construct/CircuitWords.h"
CIRCUIT_NOUNS = ROOT / "compiler/lib/Construct/CircuitTerms.h"
FORMULA_WORDS = ROOT / "compiler/lib/Normalize/Declarations/DeclarationFormula.h"
VOCABULARY_LEDGER = ROOT / "tests/ledger/circuit_vocabulary_violations.tsv"
PREPARED_NOUNS = {"Qubits", "Index", "Range", "Formula", "Matrix"}
# Kept in CircuitTerms.h for their present users, outside the vocabulary.
OUTSIDE_VOCABULARY = {"if_", "cx", "parity_into", "multiply_amplitude_by", "apply_phase_of"}
# Names a body may use that are C++ itself or a list's own members.
CPP_NAMES = {"return", "if", "else", "for", "while", "const", "auto", "sizeof", "static_cast", "std", "vector",
             "move", "forward", "size", "empty", "front", "back", "begin", "end", "push_back", "emplace_back",
             "reserve", "operator", "decltype", "true", "false", "this", "nullptr", "TableSteps", "lookup",
             "each_value", "equal_values_grouped", "each_bit"}
CONSTRUCTION_STRUCT = re.compile(r"\bstruct\s+(\w+)\s*:\s*(?:public\s+)?Construction<\{")
DECLARED_WORD = re.compile(r"\[\[nodiscard\]\][^;{(]*?\b([a-z_][a-z0-9_]*)\s*\(")


def declared_words(path, *, skip_detail=True):
    text = path.read_text()
    if skip_detail:
        text = re.sub(r"namespace detail \{[\s\S]*?\n\} // namespace detail", "", text)
    return set(DECLARED_WORD.findall(text))


def vocabulary_words():
    verbs = declared_words(CIRCUIT_WORDS) - OUTSIDE_VOCABULARY
    nouns = (declared_words(CIRCUIT_NOUNS) | declared_words(FORMULA_WORDS)) - OUTSIDE_VOCABULARY - verbs
    return verbs, nouns


def balanced(text, start, opening="{", closing="}"):
    """The text from `start` (an opening brace) to its matching closing brace, braces in comments and strings ignored."""
    depth = 0
    for match in CPP_TOKEN.finditer(text, start):
        token = match.group(0)
        if token == opening:
            depth += 1
        elif token == closing:
            depth -= 1
            if depth == 0:
                return text[start:match.end()]
    return text[start:]


def member_body(text, name):
    """The body of a member function `name(...) const {...}` of the struct text, or None."""
    match = re.search(rf"\b{name}\s*\([^;{{]*\)\s*const\s*\{{", text)
    if not match:
        return None, 0
    return balanced(text, match.end() - 1), text.count("\n", 0, match.start()) + 1


def plain_fields(text, name):
    """The member declarations of `struct name { ... }` in the text (comments dropped), or None where it declares none."""
    match = re.search(rf"\bstruct\s+{name}\s*\{{", text)
    if not match:
        return None
    body = re.sub(r"//[^\n]*", "", balanced(text, match.end() - 1))  # a comment may hold a ';'
    return [field.strip() for field in body[1:-1].split(";") if field.strip()]


def field_type(field):
    """A member declaration's declarator, its type's text and the noun it names (a list's element type), or None."""
    declared = re.sub(r"\s*(=[^=].*|\{.*\})$", "", field, flags=re.S).strip()
    type_text = declared.rsplit(None, 1)[0] if " " in declared else declared
    inner = re.fullmatch(r"(?:const\s+)?(?:std::vector<\s*(\w+)\s*>|(\w+))", type_text)
    return declared, type_text, inner and (inner.group(1) or inner.group(2))


def framework_struct_headers():
    construct = ROOT / "compiler/lib/Construct"
    return sorted(construct.glob("*Terms.h")) + [construct / "MatrixFacts.h"]


def noun_struct(name, header_text, seen=()):
    """Whether a Prepared may hold the struct `name`: declared in the header itself or in one of the framework's term
    headers, its members nouns, lists of nouns or such structs (decided again for each). A framework struct may also
    hold a position in one of its own lists (std::size_t), which its reader states."""
    if name in seen:
        return False
    sources = [(header_text, False)] + [(path.read_text(), True) for path in framework_struct_headers() if path.is_file()]
    for text, framework in sources:
        fields = plain_fields(text, name)
        if fields is None:
            continue
        for field in fields:
            if "(" in field:  # a member function, or a constructor: not a struct of values
                return False
            _, type_text, noun = field_type(field)
            if noun in PREPARED_NOUNS or (framework and type_text == "std::size_t"):
                continue
            if not (noun and noun_struct(noun, header_text, seen + (name,))):
                return False
        return True
    return False


def vocabulary_findings(path, verbs, nouns):
    text = path.read_text()
    rows = []
    for struct in CONSTRUCTION_STRUCT.finditer(text):
        record = balanced(text, text.index("{", struct.end()))
        base_line = text.count("\n", 0, struct.start())
        own = set(re.findall(r"\b([a-z_]\w*)\s*\([^;{]*\)\s*(?:const\s*)?(?:->[^{;]*)?\{", record))
        lhs = re.search(r"\]\]\s*EntryPattern\s+lhs\s*\(", record)
        if lhs:
            rows.append((path.name, "lhs", "EntryPattern", "lhs() returns a family enumerator, not a Pattern",
                         base_line + record.count("\n", 0, lhs.start()) + 1))
        prepared = re.search(r"\bstruct\s+Prepared\s*\{", record)
        if prepared:
            line = base_line + record.count("\n", 0, prepared.start()) + 1
            for field in plain_fields(record, "Prepared"):
                declared, type_text, noun = field_type(field)
                if noun not in PREPARED_NOUNS and not (noun and noun != "Circuit" and noun_struct(noun, text)):
                    kind = ("a Circuit only where selection supplies it" if noun == "Circuit"
                            else "Prepared holds only Qubits, Index, Range, Formula, Matrix, lists of them and structs"
                                 " of them")
                    field_name = declared.rsplit(None, 1)[-1]
                    rows.append((path.name, "Prepared", f"{type_text} {field_name}", kind, line))
        body, line = member_body(record, "circuit")
        if body is None:
            continue
        line += base_line
        local = set(re.findall(r"\b(?:auto|Circuit|ReversibleCircuit|Qubits|Index|Formula|Range)\s+&?\s*(\w+)\s*=",
                               body))
        local |= set(re.findall(r"\(\s*(?:const\s+)?(?:\w+)\s*&?\s*(\w+)\s*\)", body))
        local |= {name for before, name in re.findall(r"(\w+|[>&*])\s+(\w+)\s*(?:=(?!=)|\{)", body)
                  if before != "return"}
        seen = set()
        tokens = [m.group(0) for m in CPP_TOKEN.finditer(body) if not m.group(0).startswith(("//", "/*"))]
        for index, token in enumerate(tokens):
            if index + 1 >= len(tokens) or tokens[index + 1] not in ("(", "<", "{") or not re.fullmatch(r"[A-Za-z_]\w*",
                                                                                                           token):
                if token.startswith('"') and "string" not in seen:
                    seen.add("string")
                    rows.append((path.name, "circuit", token[:40], "a string in circuit(): the description is derived",
                                 line))
                continue
            if tokens[index + 1] in ("<", "{") and token not in OUTSIDE_VOCABULARY and token[0].isupper():
                if token not in {"Circuit", "ReversibleCircuit", "Qubits", "Index", "Formula", "Range",
                                 "Matrix"} and token not in seen:
                    seen.add(token)
                    rows.append((path.name, "circuit", token, "a type outside the nouns in circuit()", line))
                continue
            qualified = index > 0 and tokens[index - 1] == "::"
            member_call = index > 0 and tokens[index - 1] in (".", "->")
            if token in seen or token in CPP_NAMES or token in own or token in local:
                continue
            if token in {"Circuit", "ReversibleCircuit", "Qubits", "Index", "Formula", "Range", "Matrix"}:
                continue
            if token in verbs or token in nouns:
                if not (qualified and tokens[index - 2] in PRIVATE_NAMESPACE):
                    continue
            seen.add(token)
            kind = ("a word outside the vocabulary" if token in OUTSIDE_VOCABULARY
                    else "a member call outside the nouns" if member_call
                    else "a word that is not a verb of CircuitWords.h")
            rows.append((path.name, "circuit", token, kind, line))
    return rows


def construction_headers():
    """The constructions' headers, and the tutorials' (what a contributor copies from is held to the same words)."""
    found = list((ROOT / "compiler/lib/Construct").glob("*.h")) + list((ROOT / "tutorials/new_constructions").glob("*/*.h"))
    return sorted(path for path in found if path != CIRCUIT_WORDS and CONSTRUCTION_STRUCT.search(path.read_text()))


def check_vocabulary(output):
    verbs, nouns = vocabulary_words()
    rows = [row for path in construction_headers() for row in vocabulary_findings(path, verbs, nouns)]
    lines = ["header\tmember\tname\tkind\tline"] + ["\t".join(map(str, row)) for row in rows]
    if output:
        Path(output).write_text("\n".join(lines) + "\n")
    known = set()
    if VOCABULARY_LEDGER.is_file():
        for entry in VOCABULARY_LEDGER.read_text().splitlines()[1:]:
            parts = entry.split("\t")
            if len(parts) >= 3:
                known.add(tuple(parts[:3]))
    found = {row[:3] for row in rows}
    status = 0
    for row in rows:
        if row[:3] not in known:
            print(f"{row[0]}:{row[4]}: {row[1]}: {row[2]}: {row[3]}", file=sys.stderr)
            status = 1
    for entry in sorted(known - found):
        print(f"{VOCABULARY_LEDGER.relative_to(ROOT)}: stale row {entry} (the header no longer has it)", file=sys.stderr)
        status = 1
    return status


# The reading side (CIRCUIT-VOCABULARY.md, rules R1 to R4): a header's when() and its helpers call general readers and
# at most ONE reader of the family's own entry form, and name no internal. A word is general where the general term
# headers declare it or two construction headers call it; a header with more than one word of its own has a row for
# each, and every internal (a compiler namespace, a cast, exact arithmetic) is a row. The rows are the ledger's: a
# finding outside it, or a ledger row no header has any more, fails.
READER_LEDGER = ROOT / "tests/ledger/reader_word_violations.tsv"
GENERAL_READER_HEADERS = ("compiler/lib/Construct/EntryReaders.h", "compiler/lib/Normalize/Declarations/MatrixLanguage.h",
                          "compiler/lib/Normalize/Declarations/Language.h",
                          "compiler/lib/Construct/Declaration.h", "compiler/lib/Construct/ExactTerms.h",
                          "compiler/lib/Construct/PartsWords.h")
INTERNAL_NAME = re.compile(r"\b(math|construct|select|detail|normalize)\s*::\s*(\w+)")
EXACT_CALL = re.compile(r"\bexact\s*\.\s*(\w+)\s*\(")
CALLED_WORD = re.compile(r"\b([a-z_]\w*)\s*\(")
FRIEND_WORD = re.compile(r"^\s*friend\s+[A-Z]\w*\s+([a-z_][a-z0-9_]*)\s*\(", re.MULTILINE)
READING_CPP_NAMES = CPP_NAMES | {"any_of", "all_of", "none_of", "count_if", "find_if", "min", "max", "accept_if",
                                 "emplace", "has_value", "value", "insert", "append_range", "iota", "reverse",
                                 "to_string", "contains", "get", "at", "first", "second", "resize", "assign", "data",
                                 "switch", "case", "break", "continue", "default", "typename", "requires", "noexcept",
                                 "static", "inline", "constexpr", "struct", "using", "namespace", "defined", "popcount",
                                 "bit_width", "countr_zero", "views", "ranges", "reverse_view", "enumerate", "zip",
                                 "is_contained", "find", "erase", "clear", "pop_back", "emplace_back", "abs", "string",
                                 "next", "prev"}


def general_reader_words():
    verbs, nouns = vocabulary_words()
    words = set(verbs) | set(nouns)
    for header in GENERAL_READER_HEADERS:
        path = ROOT / header
        if path.is_file():
            words |= declared_words(path)
            # the pattern language also declares words as friends of its nouns (kronecker, the operators' names)
            words |= set(FRIEND_WORD.findall(path.read_text()))
    return words


def without_comments(text):
    return " ".join(m.group(0) for m in CPP_TOKEN.finditer(text) if not m.group(0).startswith(("//", "/*", '"')))


def reading_parts(path):
    """Each construction of the header with the text its reading side is: the struct without its circuit() body and
    without what selection hands it (FromSelection), and, with the first, the header's functions outside the structs."""
    text = path.read_text()
    structs = [(match, balanced(text, text.index("{", match.end()))) for match in CONSTRUCTION_STRUCT.finditer(text)]
    outside = text
    for _, record in structs:
        outside = outside.replace(record, "")
    parts = []
    for position, (match, record) in enumerate(structs):
        reading = record
        body, _ = member_body(record, "circuit")
        if body:
            reading = reading.replace(body, "")
        selection = re.search(r"\bstruct\s+FromSelection\s*\{", reading)
        if selection:
            reading = reading.replace(balanced(reading, selection.end() - 1), "")
        if position == 0:
            reading += outside
        # lhs() names what is matched (R2), by a pattern or by one word for the entry's shape: that word is no reader
        # of when() (R3), so the count of the family's own readers leaves lhs() out; an internal there is still one (R1).
        counted = reading
        pattern, _ = member_body(record, "lhs")
        if pattern:
            counted = counted.replace(pattern, "")
        parts.append((match.group(1), text.count("\n", 0, match.start()) + 1, without_comments(reading), record,
                      without_comments(counted)))
    return parts


def reader_words_called(reading, record):
    own = set(re.findall(r"\b([a-z_]\w*)\s*\([^;{]*\)\s*(?:const\s*)?(?:->[^{;]*)?\{", record))
    local = set(re.findall(r"\b(?:const\s+)?auto\s+&?\s*(\w+)\s*=", reading))
    # a variable declared with its type: `std::vector<Index> sizes(...)`, `Qubits data{...}`, `unsigned width = ...`
    local |= set(re.findall(r"(?:>|\b[A-Z]\w*|\bunsigned|\bbool|\bint|\bsize_t)\s+&?\s*([a-z_]\w*)\s*[({=;,)]", reading))
    return {word for word in CALLED_WORD.findall(reading)} - own - local - READING_CPP_NAMES


def reader_findings(paths, general):
    called = {}  # word -> the headers whose reading side calls it
    parts = {path: reading_parts(path) for path in paths}
    for path, structs in parts.items():
        for _, _, _, record, counted in structs:
            for word in reader_words_called(counted, record):
                called.setdefault(word, set()).add(path.name)
    rows = []
    for path, structs in parts.items():
        for name, line, reading, record, counted in structs:
            internals = sorted({f"{space}::{word}" for space, word in INTERNAL_NAME.findall(reading)})
            internals += sorted({f"exact.{word}" for word in EXACT_CALL.findall(reading)})
            if re.search(r"\bstatic_cast\s*<", reading):
                internals.append("static_cast")
            for internal in internals:
                rows.append((path.name, name, internal, "an internal in a header (R1)", line))
            family = sorted(word for word in reader_words_called(counted, record)
                            if word not in general and len(called[word]) < 2)
            if len(family) > 1:
                for word in family:
                    rows.append((path.name, name, word,
                                 f"one family reader at most (R3): {len(family)} words of its own", line))
    return rows


def check_readers(output):
    rows = reader_findings(construction_headers(), general_reader_words())
    lines = ["header\tconstruction\tname\tkind\tline"] + ["\t".join(map(str, row)) for row in rows]
    if output:
        Path(output).write_text("\n".join(lines) + "\n")
    known = set()
    if READER_LEDGER.is_file():
        for entry in READER_LEDGER.read_text().splitlines()[1:]:
            parts = entry.split("\t")
            if len(parts) >= 3:
                known.add(tuple(parts[:3]))
    found = {row[:3] for row in rows}
    status = 0
    for row in rows:
        if row[:3] not in known:
            print(f"{row[0]}:{row[4]}: {row[1]}: {row[2]}: {row[3]}", file=sys.stderr)
            status = 1
    for entry in sorted(known - found):
        print(f"{READER_LEDGER.relative_to(ROOT)}: stale row {entry} (the header no longer has it)", file=sys.stderr)
        status = 1
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("headers", type=Path, nargs="*")
    parser.add_argument("--scope", default="marble::")
    parser.add_argument("--vocabulary", nargs="?", const="", metavar="OUT.tsv",
                        help="check construction headers against the circuit vocabulary (no database needed)")
    parser.add_argument("--readers", nargs="?", const="", metavar="OUT.tsv",
                        help="check the reading side of construction headers (no database needed)")
    if "--vocabulary" in sys.argv:
        position = sys.argv.index("--vocabulary")
        following = sys.argv[position + 1] if position + 1 < len(sys.argv) else ""
        return check_vocabulary(following if following and not following.startswith("-") else None)
    if "--readers" in sys.argv:
        position = sys.argv.index("--readers")
        following = sys.argv[position + 1] if position + 1 < len(sys.argv) else ""
        return check_readers(following if following and not following.startswith("-") else None)
    arguments = parser.parse_args()
    paths = [path.resolve() for path in arguments.headers] or list(author_headers())
    command, directory = compile_arguments(arguments.database)
    text = "".join(f"#include {json.dumps(str(path))}\n" for path in paths)
    if not arguments.headers:
        text += f"#include {json.dumps(str(CONSTRUCTION_REGISTRY))}\n"
    result = syntax_tree(command, directory, source="-", text=text, scope=arguments.scope)
    return 0 if diagnose(result, paths, command, directory, arguments.scope, registered=not arguments.headers) else 1


if __name__ == "__main__":
    raise SystemExit(main())
