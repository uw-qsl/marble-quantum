"""Build the example headers and check each author diagnostic with the build's compiler.

diagnostics.py COMPILE_COMMANDS SCRATCH PART: PART is one of PARTS below, each a lit test of its own."""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from check_declaration_ast import (CONSUMED_MEMBER, LONE_EACH, MUTABLE_CONSTRUCTION,  # noqa: E402
                                   NATIVE_ARITHMETIC, PREPARED_VALUES, UNBOUND, UNRESTRICTED,
                                   compile_arguments, diagnose, syntax_tree)

MISSING_CONDITION = "Declare Condition when() const; with no condition it returns true."
INHERITED = "a case writes its own lhs(), rhs() and when(); share logic through a free function"
CONDITION = "a condition is proved by the framework, not tested: return it"
PARENTHESES = "add parentheses: row == (column ^ k), (row & mask) != mask"
RANGE = "a Range is built from an Index: declare the matched value Matched<Index>"
LEFT = "Pattern lhs() const { return Formula(1); }"
RIGHT = "Formula rhs() const { return 1; }"
WHEN = "Condition when() const { return true; }"

INCLUDES = (
    '#include "Normalize/Declarations/Rule.h"\n'
    '#include "Normalize/Declarations/PatternRequirements.h"\n'
    '#include "Construct/Declaration.h"\n'
    '#include "Construct/RegisterCircuit.h"\n'
    '#include "Construct/RegisterConstructionTerms.h"\n'
)
NAMESPACE = "marble::author_test"
CIRCUIT = "Circuit circuit() const { return h(column.qubits()); }"


def rule(members):
    return f'struct Rejected : Rule<"example"> {{ {members} }};'


def with_case(base, derived):
    return (f'struct Parent : Case {{ {base} }}; struct Child : Parent {{ {derived} }}; '
            f'struct Rejected : Rule<"example", Cases<Child>> {{}};')


def construction(members, bases=""):
    return f'struct Rejected : Construction<{{.family = "example", .name = "sample"}}>{bases} {{ {members} }};'


PREPARED = "struct Prepared { Formula normalization; };"
ACCEPTED = "Accepted<Prepared> when() const { return Prepared{1}; }"
NORMALIZATION = "Formula subnormalization(const Prepared &p) const { return p.normalization; }"
PREPARED_CIRCUIT = "Circuit circuit(const Prepared &) const { return h(column.qubits()); }"
SELECTED_INPUT = "struct FromSelection { Formula normalization; };"
SELECTED_WHEN = ("Accepted<Prepared> when(EntryRegisters, const FromSelection &input) const "
                 "{ return Prepared{input.normalization}; }")
CONSTRUCTION_LEFT = "Pattern lhs() const { return identity(); }"


# The normal gate asks each rule's and construction's validator (check_declaration_ast.py), however the header spells
# it: no fixture asserts its own declaration.
gate_failures = [
    ("missing-rule-when", rule(f"{LEFT} {RIGHT}"), MISSING_CONDITION),
    ("missing-case-when", f'struct Child : Case {{ {LEFT} {RIGHT} }}; '
                          'struct Rejected : Rule<"example", Cases<Child>> {};', MISSING_CONDITION),
    ("missing-construction-when", construction(
        f"Pattern lhs() const {{ return identity(); }} Formula subnormalization() const {{ return 1; }} {CIRCUIT}"),
     MISSING_CONDITION),
    ("when-of-another-type", rule(f"{LEFT} {RIGHT} int when() const {{ return 1; }}"), MISSING_CONDITION),
    ("missing-when-in-a-final-public-qualified-rule",
     f'struct Rejected final : public marble::declaration::Rule<"example"> {{ {LEFT} {RIGHT} }};', MISSING_CONDITION),
    ("missing-when-in-a-nested-namespace", f"namespace inner {{ {rule(f'{LEFT} {RIGHT}')} }}", MISSING_CONDITION),
    ("inherited-lhs", with_case(LEFT, f"{RIGHT} {WHEN}"), INHERITED),
    ("inherited-rhs", with_case(RIGHT, f"{LEFT} {WHEN}"), INHERITED),
    ("inherited-when", with_case(WHEN, f"{LEFT} {RIGHT}"), INHERITED),
    ("wait-is-not-rule", f'struct Rejected : Rule<"example", WaitsFor<int>> {{ {LEFT} {RIGHT} {WHEN} }};',
     "name a rule in WaitsFor"),
    ("case-is-not-case", 'struct Rejected : Rule<"example", Cases<int>> {};', "derive each case from Case"),
    ("condition-bool-member", rule(f"{LEFT} {RIGHT} bool when() const {{ return false; }}"), CONDITION),
    ("wrong-lhs-sort", rule(f"int lhs() const {{ return 0; }} {RIGHT} {WHEN}"), "Declare Pattern lhs() const."),
    ("wrong-rhs-sort", rule(f"{LEFT} int rhs() const {{ return 0; }} {WHEN}"), "Declare Matrix or Formula rhs() const."),
    ("wrong-subnormalization-sort", construction(
        f"Pattern lhs() const {{ return identity(); }} {WHEN} int subnormalization() const {{ return 1; }} {CIRCUIT}"),
     "Declare Formula subnormalization() const."),
    ("recorder-signature", construction(
        f"Pattern lhs() const {{ return identity(); }} {WHEN} Formula subnormalization() const {{ return 1; }} "
        "void circuit(Circuit &) const {}"), "Declare Circuit circuit() const and return a circuit term."),
    ("missing-circuit", construction(
        f"Pattern lhs() const {{ return identity(); }} {WHEN} Formula subnormalization() const {{ return 1; }}"),
     "Declare Circuit circuit() const and return a circuit term."),
]

PRIVATE_CONSTRUCTION_NAME = "Use a declaration word for this operation and keep the private name in its implementation."
PREPARED_PLAN = "Store the matched values in Prepared and build the circuit from them in circuit()."

REGISTER_LEFT = "EntryPattern lhs() const { return scaled_coordinate_equalities(); }"
REGISTER_WHEN = "Accepted<Prepared> when(EntryRegisters) const { return {}; }"
REGISTER_NORMALIZATION = "ExactNumber subnormalization(const Prepared &) const { return 1; }"
REGISTER_CIRCUIT = "PlacedCircuit circuit(const Prepared &) const { return alternatives(std::vector<PlacedCircuit>{}); }"

register_shape_failures = [
    ("register-condition-without-preparation",
     construction(f"{REGISTER_LEFT} {PREPARED} Condition when(EntryRegisters) const {{ return true; }} "
                  f"{REGISTER_NORMALIZATION} {PREPARED_CIRCUIT}"),
     "Declare Accepted<Prepared> when(EntryRegisters) const for an exact register reading."),
    ("register-normalization-as-a-machine-number",
     construction(f"{REGISTER_LEFT} {PREPARED} {REGISTER_WHEN} "
                  f"double subnormalization(const Prepared &) const {{ return 1.0; }} {REGISTER_CIRCUIT}"),
     "Declare Formula subnormalization(const Prepared &) const for an exact register reading."),
    ("register-circuit-that-is-no-circuit",
     construction(f"{REGISTER_LEFT} {PREPARED} {REGISTER_WHEN} {REGISTER_NORMALIZATION} "
                  "int circuit(const Prepared &) const { return 0; }"),
     "Declare Circuit circuit(const Prepared &) const for an exact register reading."),
    ("prepared-with-placed-circuit",
     construction(f"{REGISTER_LEFT} struct Prepared {{ PlacedCircuit saved; }}; "
                  f"{REGISTER_WHEN} {REGISTER_NORMALIZATION} "
                  "PlacedCircuit circuit(const Prepared &prepared) const { return prepared.saved; }"),
     "Build the circuit in circuit() from the values in Prepared."),
]

register_vocabulary_failures = [
    ("private-detail-name",
     construction(f"{CONSTRUCTION_LEFT} {WHEN} Formula subnormalization() const {{ return 1; }} "
                  "Circuit circuit() const { return (void)sizeof(marble::declaration::detail::Arena), sequence(); }"),
     PRIVATE_CONSTRUCTION_NAME),
    ("private-construct-name",
     construction(f"{CONSTRUCTION_LEFT} {WHEN} Formula subnormalization() const {{ return 1; }} "
                  f"{CIRCUIT} void helper(construct::MatchContext &) const {{}}"),
     PRIVATE_CONSTRUCTION_NAME),
    ("prepared-with-shared-values",
     construction(f"{CONSTRUCTION_LEFT} struct Prepared {{ std::shared_ptr<const Formula> saved; }}; "
                  "Accepted<Prepared> when() const { return {}; } "
                  "Formula subnormalization(const Prepared &) const { return 1; } "
                  f"{PREPARED_CIRCUIT}"),
     PREPARED_VALUES),
    ("prepared-with-legacy-plan",
     construction(f"{CONSTRUCTION_LEFT} struct Prepared {{ marble::author_sample::SavedCircuit saved; }}; "
                  "Accepted<Prepared> when() const { return {}; } "
                  "Formula subnormalization(const Prepared &) const { return 1; } "
                  f"{PREPARED_CIRCUIT}"),
     PREPARED_PLAN),
]

register_failures = [
    ("selection-input-without-offer",
     construction(f"{SELECTED_INPUT} {PREPARED} {SELECTED_WHEN} {NORMALIZATION} {PREPARED_CIRCUIT}"),
     "Derive from OfferedBySelection when declaring FromSelection."),
    ("selection-offer-with-pattern",
     construction(f"{SELECTED_INPUT} {CONSTRUCTION_LEFT} {PREPARED} {SELECTED_WHEN} {NORMALIZATION} {PREPARED_CIRCUIT}",
                  ", OfferedBySelection"),
     "a construction offered by selection has no lhs(): selection hands it its piece"),
    ("selection-input-ignored",
     construction(f"{SELECTED_INPUT} {PREPARED} {ACCEPTED} {NORMALIZATION} {PREPARED_CIRCUIT}", ", OfferedBySelection"),
     "Take FromSelection in Accepted<Prepared> when(EntryRegisters, const FromSelection &) const."),
    ("selection-offer-without-input",
     construction(f"{PREPARED} {ACCEPTED} {NORMALIZATION} {PREPARED_CIRCUIT}", ", OfferedBySelection"),
     "Declare FromSelection for the input selection hands to when()."),
    ("circuit-without-prepared-argument",
     construction(f"{CONSTRUCTION_LEFT} {PREPARED} {ACCEPTED} {NORMALIZATION} {CIRCUIT}"),
     "Declare Circuit circuit(const Prepared &) const and return a circuit term."),
    ("normalization-without-prepared-argument",
     construction(f"{CONSTRUCTION_LEFT} {PREPARED} {ACCEPTED} "
                  f"Formula subnormalization() const {{ return 1; }} {PREPARED_CIRCUIT}"),
     "Declare Formula subnormalization(const Prepared &) const."),
    ("prepared-with-constructor",
     construction(f"{CONSTRUCTION_LEFT} struct Prepared {{ Prepared() {{}} Formula normalization = 1; }}; "
                  f"Accepted<Prepared> when() const {{ return Prepared{{}}; }} {NORMALIZATION} {PREPARED_CIRCUIT}"),
     PREPARED_VALUES),
    ("prepared-with-borrowed-reference",
     construction(f"{CONSTRUCTION_LEFT} struct Prepared {{ const Formula &normalization; }}; "
                  f"Accepted<Prepared> when() const {{ return {{}}; }} {NORMALIZATION} {PREPARED_CIRCUIT}"),
     PREPARED_VALUES),
    ("entry-reader-without-entry-pattern",
     construction(f"{CONSTRUCTION_LEFT} {PREPARED} Accepted<Prepared> when(EntryRegisters) const {{ return {{}}; }} "
                  f"{NORMALIZATION} {PREPARED_CIRCUIT}"),
     "Declare EntryPattern lhs() const for the exact register reading."),
    ("prepared-with-circuit",
     construction(f"{CONSTRUCTION_LEFT} struct Prepared {{ Circuit saved; }}; "
                  "Accepted<Prepared> when() const { return {}; } "
                  "Formula subnormalization(const Prepared &) const { return 1; } "
                  "Circuit circuit(const Prepared &prepared) const { return prepared.saved; }"),
     "Build the circuit in circuit() from the values in Prepared."),
    ("mutable-preparation",
     construction(f"mutable bool enabled = true; {CONSTRUCTION_LEFT} "
                  f"{PREPARED} {ACCEPTED} {NORMALIZATION} {PREPARED_CIRCUIT}"),
     MUTABLE_CONSTRUCTION),
    ("member-consumed-in-circuit",
     construction(f"const Circuit saved = h(column.qubits()); {CONSTRUCTION_LEFT} {PREPARED} {ACCEPTED} "
                  f"{NORMALIZATION} Circuit circuit(const Prepared &) const {{ return std::move(saved); }}"),
     CONSUMED_MEMBER),
]

register_boundary_failures = [
    ("read-compiler-register-match",
     construction(
         f"{SELECTED_INPUT} {PREPARED} "
         "Accepted<Prepared> when(EntryRegisters registers, const FromSelection &) const { "
         "const auto &reading = marble::declaration::detail::EntryRegistersAccess::reading(registers); "
         "(void)reading; return {}; } "
         f"{REGISTER_NORMALIZATION} {REGISTER_CIRCUIT}", ", OfferedBySelection"),
     PRIVATE_CONSTRUCTION_NAME),
    ("prepared-with-owned-compiler-state", construction(
         f"{CONSTRUCTION_LEFT} struct Prepared {{ Formula normalization; std::shared_ptr<const int> state; }}; "
         "Accepted<Prepared> when() const { return {}; } "
         f"{NORMALIZATION} {PREPARED_CIRCUIT}"),
     PREPARED_VALUES),
]


compiler_failures = [
    ("misspelled-wait", 'struct Rejected : Rule<"example", WaitsFor<Misspelled>> {};', "undeclared identifier 'Misspelled'"),
    ("misspelled-case", 'struct Rejected : Rule<"example", Cases<Misspelled>> {};', "undeclared identifier 'Misspelled'"),
    ("native-option", 'struct Rejected : Rule<"example", true> {};', "must be a type"),
    ("unknown-option", 'struct Rejected : Rule<"example", int> {};', "use Cases<...> and WaitsFor<...> as rule options"),
    ("duplicate-option", 'struct Rejected : Rule<"example", WaitsFor<>, WaitsFor<>> {};', "write each rule option once"),
    ("condition-in-if", "void choose() { if (row == column) {} }", CONDITION),
    ("condition-assigned-to-bool", "void decide() { [[maybe_unused]] bool accepted = row == column; }", CONDITION),
    ("xor-precedence", "Formula bad(Index bit) { return bracket(row == column ^ bit); }", PARENTHESES),
    ("and-precedence", "Condition bad(Index mask) { return row & mask != mask; }", PARENTHESES),
    ("formula-range", "Range bad(Formula extent) { return Range(extent); }", RANGE),
    ("formula-lower-endpoint", "Range bad(Formula lower, Index upper) { return Range(lower, upper); }", RANGE),
    ("formula-range-placeholder", "Range bad(const Matched<Formula> &extent) { return Range(extent); }", RANGE),
    ("direct-placeholder-write", "void bad(Formula term) { term.id_ = {}; }", "'id_' is a private member"),
    ("overlapping-several-term-requirements",
     'constexpr bool acceptsTerm[] = {true, true}; '
     'static_assert(!declaration::detail::requirementOverlap(acceptsTerm), '
     '"make the requirements disjoint");', "make the requirements disjoint"),
    ("float-to-formula", "Formula bad() { return 0.5; }", NATIVE_ARITHMETIC),
    ("raw-term-access", rule(f"Pattern lhs() const {{ return identity(); }} "
                             f"Matrix rhs() const {{ return Access::value<Matrix>(Access::id(Formula(1))); }} {WHEN}"),
     "undeclared identifier 'Access'"),
    ("native-range-loop", "void bad(Range extent) { for (auto at : extent) (void)at; }",
     "no viable 'begin' function available"),
    ("native-qubit-loop", "void bad(Qubits wires) { for (auto wire : wires) (void)wire; }",
     "no viable 'begin' function available"),
    ("repeat-void-body", "Circuit bad() { return repeat(Range(2), [](Index) {}); }", "no matching function for call to 'repeat'"),
    ("repeat-break", "Circuit bad() { return repeat(Range(2), [](Index) { break; return sequence(); }); }",
     "'break' statement not in loop or switch statement"),
    ("repeat-continue", "Circuit bad() { return repeat(Range(2), [](Index) { continue; return sequence(); }); }",
     "'continue' statement not in loop statement"),
    ("discarded-gate", "void bad(Qubit wire) { h(wire); }", "ignoring return value"),
    ("not-invertible", "Circuit bad() { return inverse(postselect(true)); }", "no matching function for call to 'inverse'"),
]

ast_failures = [
    ("unrestricted-sum", rule("Matched<Formula> first; Each<Formula> rest; "
                             f"Pattern lhs() const {{ return first + (Formula(1) + rest); }} {RIGHT} {WHEN}"), UNRESTRICTED),
    ("unrestricted-product", rule("Each<Formula> first; Matched<Formula> second; "
                                 f"Pattern lhs() const {{ return Formula(3) * first * second; }} {RIGHT} {WHEN}"), UNRESTRICTED),
    ("unrestricted-matrix-gap", rule("Each<Matrix> first; Each<Matrix> second; Any<Matrix> middle; "
                                    f"Pattern lhs() const {{ return first * (second * middle); }} "
                                    f"Matrix rhs() const {{ return middle; }} {WHEN}"), UNRESTRICTED),
    ("each-outside-product", rule(f"Each<Formula> terms; Pattern lhs() const {{ return exp(terms); }} {RIGHT} {WHEN}"), LONE_EACH),
    # The list a sum runs over stands for one term at a time, but an Each<Formula> alone in that sum's body does not.
    ("each-outside-product-in-a-list-body", rule(
        f"Each<Formula> shift; Each<Formula> terms; Pattern lhs() const {{ return sum_over(shift, exp(terms)); }} "
        f"{RIGHT} {WHEN}"), LONE_EACH),
    ("unmatched-requirement", rule("Matched<Index> absent; Matched<Formula> entry{reads(absent)}; "
                                  f"Pattern lhs() const {{ return entry; }} {RIGHT} {WHEN}"), UNBOUND),
    ("new-placeholder-in-rhs", rule(
        f"{LEFT} Formula rhs() const {{ Matched<Formula> absent; return absent; }} {WHEN}"), UNBOUND),
    ("unmatched-rhs", rule(f"Matched<Formula> absent; {LEFT} Formula rhs() const {{ return absent; }} {WHEN}"), UNBOUND),
    ("unmatched-condition", rule(f"Matched<Index> absent; {LEFT} {RIGHT} Condition when() const {{ return absent > 0; }}"), UNBOUND),
    ("native-arithmetic", rule(f"{LEFT} Formula rhs() const {{ return Formula(1 + 2); }} {WHEN}"), NATIVE_ARITHMETIC),
    ("native-typed-alias", rule(f"{LEFT} Formula rhs() const {{ using Number = int; const Number value = 6; "
                               f"return Formula(value / 2); }} {WHEN}"), NATIVE_ARITHMETIC),
    *((f"native-compound-{name}", rule(f"{LEFT} Formula rhs() const {{ int value = 6; value {operator} 2; "
                                       f"return value; }} {WHEN}"), NATIVE_ARITHMETIC)
      for name, operator in [("division", "/="), ("shift", ">>="), ("product", "*=")]),
    # Only the returned pattern captures: a discarded expression in lhs() does not.
    ("discarded-left-side-read", rule("Matched<Formula> kept; Matched<Formula> absent; Pattern lhs() const { "
                                      "[[maybe_unused]] const Formula unused = absent + 1; "
                                      f"return entry_comprehension(kept); }} Formula rhs() const {{ return absent; }} "
                                      f"{WHEN}"), UNBOUND),
    # A field's initializer is read where the field is.
    ("unmatched-field-initializer-in-rhs", rule(f"Matched<Formula> missing; const Formula value = missing + 1; {LEFT} "
                                                f"Formula rhs() const {{ return value; }} {WHEN}"), UNBOUND),
    ("unmatched-list-field-initializer", rule(
        f"Matched<Formula> missing; const Each<Formula> values = factors_of(missing); {LEFT} "
        f"Formula rhs() const {{ return product_over(values, values); }} {WHEN}"), UNBOUND),
    ("unmatched-field-initializer-in-condition", rule(
        f"Matched<Formula> missing; const Formula value = missing + 1; {LEFT} {RIGHT} "
        "Condition when() const { return value > 0; }"), UNBOUND),
]

accepted = [
    ("prepared-construction",
     construction(f"{CONSTRUCTION_LEFT} {PREPARED} {ACCEPTED} {NORMALIZATION} {PREPARED_CIRCUIT}")),
    ("selected-construction",
     construction(f"{SELECTED_INPUT} {PREPARED} {SELECTED_WHEN} {NORMALIZATION} {PREPARED_CIRCUIT}",
                  ", OfferedBySelection")),
    ("typed-terms", """
      static_assert(std::same_as<decltype(Index(2) / 3), Index>);
      static_assert(std::same_as<decltype(Formula(2) / 3), Formula>);
      static_assert(std::same_as<decltype(Index(2) * Formula(3)), Formula>);
      static_assert(std::same_as<decltype(Formula(3) * Index(2)), Formula>);
      static_assert(std::same_as<decltype(row >> 1), Index>);
      static_assert(std::same_as<decltype((row & 1) != 0), Condition>);
      static_assert(std::same_as<decltype(row == (column ^ Index(1))), Condition>);
      static_assert(std::same_as<decltype(true && !(row == column) || false), Condition>);
      static_assert(!std::is_convertible_v<Condition, bool>);
      static_assert(std::is_convertible_v<bool, Condition>);
      static_assert(!std::is_constructible_v<Range, Formula>);
      static_assert(std::is_constructible_v<Range, Index>);
      static_assert(std::is_constructible_v<Range, Matched<Index>>);
      static_assert(!std::is_constructible_v<Formula, double>);
      static_assert(std::same_as<decltype(!std::declval<Matched<Condition>>()), Condition>);
      static_assert(std::same_as<decltype(std::declval<Matched<Matrix>>() * std::declval<Any<Matrix>>()), Matrix>);
      constexpr bool acceptsNone[] = {false, false};
      constexpr bool acceptsOne[] = {false, true, false};
      static_assert(!declaration::detail::requirementOverlap(acceptsNone));
      static_assert(!declaration::detail::requirementOverlap(acceptsOne));
      """),
    ("ordered-matrix-gaps", rule("Each<Matrix> before; Any<Matrix> middle; Each<Matrix> after; "
                                 "Pattern lhs() const { return before * (middle * after); } "
                                 f"Matrix rhs() const {{ return before * after; }} {WHEN}")),
    ("typed-range", rule("Matched<Range> extent; Matched<Formula> entry; "
                         "Pattern lhs() const { return diagonal_with_entry(entry, extent); } "
                         f"Matrix rhs() const {{ return diagonal_with_entry(entry, extent); }} {WHEN}")),
    ("different-associative-groups", rule("Each<Formula> before; Each<Formula> after; "
                                         "Pattern lhs() const { return (before + 1) * after; } "
                                         f"Formula rhs() const {{ return before * after; }} {WHEN}")),
    ("own-const-members", with_case("Formula rhs(int) const { return 0; }",
                                    f"{LEFT} {RIGHT} {WHEN}")),
    # A copy of a captured placeholder is a read of it, not a new placeholder.
    *((f"copy-of-captured-{kind.lower()}", rule(f"{kind}<Formula> entry; Pattern lhs() const {{ return Formula(1) + entry; }} "
                                                f"Formula rhs() const {{ const auto value = entry; return value; }} {WHEN}"))
      for kind in ("Matched", "Any", "Each")),
    ("left-side-built-in-steps", rule("Matched<Formula> kept; Pattern lhs() const { const Formula shifted = kept + 1; "
                                      f"return entry_comprehension(shifted); }} Formula rhs() const {{ return kept; }} "
                                      f"{WHEN}")),
    ("final-public-qualified-rule", f'struct Spelled final : public marble::declaration::Rule<"example"> '
                                    f'{{ {LEFT} {RIGHT} {WHEN} }};'),
]


def fixture(path, code, namespace=NAMESPACE, includes=""):
    extra = ""
    if path.stem == "prepared-with-legacy-plan":
        private_types = path.with_name("private-types.h")
        private_types.write_text(
            "namespace marble::author_sample { using SavedCircuit = construct::declaration::RegisterCircuit; }\n"
        )
        extra = f'#include "{private_types.name}"\n'
    path.write_text(f"{INCLUDES}{includes}{extra}namespace {namespace} {{\nusing namespace marble::declaration;\n{code}\n}}\n")
    return path


def gate_rejections(cases, includes=""):
    def check(command, directory, scratch):
        for name, code, expected in cases:
            source = fixture(scratch / f"{name}.cpp", code, includes=includes)
            result = syntax_tree(command, directory, source=str(source), scope=NAMESPACE)
            with redirect_stderr(StringIO()) as output:
                valid = diagnose(result, [source], command, directory, NAMESPACE)
            diagnostic = output.getvalue()
            errors = [line for line in diagnostic.splitlines() if ": error:" in line]
            if result.returncode != 0 or valid or not errors or expected not in errors[0] or str(source) not in diagnostic:
                raise SystemExit(f"{name}: expected {expected!r}\n{diagnostic}")
            print(f"{name}: {expected}")
        return f"{len(cases)} gate rejections"
    return check


def compiler_rejections(command, directory, scratch):
    for name, code, expected in compiler_failures:
        source = fixture(scratch / f"{name}.cpp", code)
        result = subprocess.run([*command, "-fsyntax-only", "-fno-color-diagnostics", str(source)],
                                cwd=directory, capture_output=True, text=True, check=False)
        errors = [line for line in result.stderr.splitlines() if ": error:" in line]
        if result.returncode == 0 or not errors or expected not in errors[0]:
            raise SystemExit(f"{name}: expected {expected!r}\n{result.stderr}")
        print(f"{name}: {expected}")
    return f"{len(compiler_failures)} compiler rejections"


def ast_rejections(command, directory, scratch):
    # Keep the rejection source local to each fixture so the first error identifies the relevant expression.
    for name, code, expected in ast_failures:
        source = fixture(scratch / f"{name}.cpp", code)
        result = syntax_tree(command, directory, source=str(source), scope=NAMESPACE)
        with redirect_stderr(StringIO()) as output:
            valid = diagnose(result, [source])
        if result.returncode != 0 or valid or expected not in output.getvalue():
            raise SystemExit(f"{name}: expected {expected!r}\n{output.getvalue()}")
        print(f"{name}: {expected}")
    return f"{len(ast_failures)} AST rejections"


def acceptances(command, directory, scratch):
    # The compiler still checks the entire translation unit; only its AST output is restricted to the declarations
    # this test reads. Separate namespaces keep the fixtures independent.
    examples = [HERE / "Examples.h"]
    fixtures = [fixture(scratch / f"{name}.cpp", code, f"{NAMESPACE}::{name.replace('-', '_')}")
                for name, code in accepted]
    for sources, scope in ((examples, "marble::header_examples"), (fixtures, NAMESPACE)):
        text = "".join(f'#include "{source}"\n' for source in sources)
        result = syntax_tree(command, directory, source="-", text=text, scope=scope)
        if not diagnose(result, sources, command, directory, scope):
            raise SystemExit(f"{sources}: expected valid declarations")
    # A valid translation unit can yield an empty or partial tree if the filter is wrong.
    text = "".join(f'#include "{source}"\n' for source in fixtures)
    for incomplete_scope in (f"{NAMESPACE}::missing_namespace", f"{NAMESPACE}::{accepted[0][0].replace('-', '_')}"):
        result = syntax_tree(command, directory, source="-", text=text, scope=incomplete_scope)
        if result.returncode or diagnose(result, fixtures):
            raise SystemExit(f"{incomplete_scope}: expected missing AST inputs to be rejected")
    return f"{len(examples) + len(fixtures)} accepted"


# Each part is a lit test of its own (author-declarations-PART.test), so that no test call nears a minute.
PARTS = {
    "register-boundaries": gate_rejections(register_boundary_failures, '#include "Construct/RegisterCircuit.h"\n'),
    "compiler": compiler_rejections,
    "gate-1": gate_rejections(gate_failures[:len(gate_failures) // 2]),
    "gate-2": gate_rejections(gate_failures[len(gate_failures) // 2:]),
    "ast": ast_rejections,
    "register": gate_rejections(register_failures),
    "register-vocabulary": gate_rejections(register_vocabulary_failures),
    "register-shapes": gate_rejections(register_shape_failures),
    "accepted": acceptances,
}


def run(database, scratch, part):
    scratch.mkdir(parents=True, exist_ok=True)
    command, directory = compile_arguments(database)
    pch = scratch / "declarations.pch"
    includes = scratch / "declarations.h"
    includes.write_text(INCLUDES)
    subprocess.run([*command, "-x", "c++-header", str(includes), "-o", str(pch)],
                   cwd=directory, check=True)
    command += ["-include-pch", str(pch)]
    print(f"author declarations, {part}: {PARTS[part](command, directory, scratch)}")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
