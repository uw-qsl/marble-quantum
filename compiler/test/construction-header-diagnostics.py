"""Compile representative constructions with the build's Clang and standard library."""

from pathlib import Path
import runpy
import sys

header_compiler = runpy.run_path(str(Path(__file__).with_name("rule-header-diagnostics.py")))["header_compiler"]
scratch = Path(sys.argv[2])
scratch.mkdir(parents=True, exist_ok=True)
compile_header = header_compiler(
    Path(sys.argv[1]), precompile=("Construct/Declaration.h", scratch / "Declaration.pch"))

members = {
    "lhs": "Pattern lhs() const { return identity(); }",
    "when": "Condition when() const { return true; }",
    "subnormalization": "Formula subnormalization() const { return 1; }",
    "circuit": "Circuit circuit() const { return sequence(); }",
}
proof = "is_power_of_two(row.range().size())"
proof_diagnostic = "a condition is proved by the framework, not tested: return it"
cases = [
    ("valid", "", "", ""),
    ("missing pattern", "lhs", "", "Declare Pattern lhs() const."),
    ("missing guard", "when", "", "Declare Condition when() const; with no condition it returns true."),
    ("missing normalization", "subnormalization", "", "Declare Formula subnormalization() const."),
    ("missing circuit", "circuit", "", "Declare Circuit circuit() const and return a circuit term."),
    ("duplicate", "", "", "two constructions in this list print the same name"),
    ("helper with a required argument", "", "Condition when(int) const { return false; }", ""),
    ("ambiguous guard", "", "Condition when(int = 0) const { return false; }", "Declare Condition when() const;"),
    ("no nullary guard", "when", "Condition when(int = 0) const { return false; }", "Declare Condition when() const;"),
    ("wrong guard result", "when", "int when() const { return 0; }", "Declare Condition when() const;"),
    ("mutable guard", "when", "Condition when() { return true; }", "Declare Condition when() const;"),
    ("native guard", "when", "bool when() const { return true; }", proof_diagnostic),
    ("native guard with helper", "when", "bool when() const { return false; } Condition when(int) const { return true; }",
     proof_diagnostic),
    ("imperative circuit", "circuit", "void circuit(Circuit &) const {}", "Declare Circuit circuit() const"),
    ("proof as a native pattern condition", "lhs",
     f"Pattern lhs() const {{ return {proof} ? identity() : entry_comprehension(0); }}", proof_diagnostic),
    ("proof as a native normalization condition", "subnormalization",
     f"Formula subnormalization() const {{ return {proof} ? 1 : 2; }}", proof_diagnostic),
    ("proof as a native circuit condition", "circuit",
     f"Circuit circuit() const {{ if ({proof}) return x(row.qubits()[0]); return sequence(); }}", proof_diagnostic),
    ("qubit iteration", "", "void read() const { for (Qubit bit : column.qubits()) (void)bit; }",
     "invalid range expression"),
    ("range iteration", "", "void read() const { for (Index bit : Range(3)) (void)bit; }",
     "invalid range expression"),
    ("qubit begin", "", "void read() const { (void)column.qubits().begin(); }", "no member named 'begin'"),
    ("qubit end", "", "void read() const { (void)column.qubits().end(); }", "no member named 'end'"),
    ("early exit in a repeat", "",
     "Circuit extra() const { return repeat(Range(3), [](Index) { break; return sequence(); }); }",
     "'break' statement not in loop or switch statement"),
]
failures = []
for index, (name, replaced, extra, expected) in enumerate(cases):
    header = scratch / f"case-{index}.h"
    body = " ".join(member for key, member in members.items() if key != replaced)
    header.write_text(
        '#include "Construct/Declaration.h"\n'
        'namespace marble::declaration {\n'
        f'struct Example : Construction<{{.family = "example", .name = "sample"}}> {{ {body} {extra} }};\n'
        'struct Other : Example {};\n'
        'static_assert(std::same_as<decltype(bracket(row == column)), Formula>);\n'
        '}\n'
    )
    names = "Example, Other" if name == "duplicate" else "Example"
    result = compile_header(
        header, assertion=f"namespace marble::declaration {{ static_assert(sizeof(ConstructionList<{names}>)); }}")
    if expected:
        if result.returncode == 0 or expected not in result.stderr:
            failures.append(f"{name}: expected {expected!r}, got {result.stderr!r}")
    elif result.returncode != 0:
        failures.append(f"{name}: expected a valid header, got {result.stderr}")
assert not failures, "\n".join(failures)
print(f"construction header diagnostics: {len(cases)} cases checked")
