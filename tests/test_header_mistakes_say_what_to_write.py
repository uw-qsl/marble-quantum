"""A mistake a rule or construction header can make in C++ is a compile error that says what to write, at the build
that compiles the header: here a matrix times a formula (an entry's factors written outside entry_comprehension(...))."""
import subprocess
from pathlib import Path

import pytest

import check_declaration_ast as gate

ROOT = Path(__file__).resolve().parent.parent
RULE = ('#include "Normalize/Declarations/Rule.h"\n'
        'namespace marble::declaration {{\n'
        'struct Example final : Rule<"example"> {{\n'
        '  Matched<Formula> link;\n'
        '  Each<Formula> rest;\n'
        '  [[nodiscard]] Pattern lhs() const {{ return entry_comprehension(link * rest); }}\n'
        '  [[nodiscard]] Matrix rhs() const {{ return {rhs}; }}\n'
        '  [[nodiscard]] Condition when() const {{ return true; }}\n'
        '}};\n'
        '}}\n')


def compiled(text):
    """The header compiled as the build compiles the rules (its compiler, flags and include paths)."""
    database = next((ROOT / 'build' / preset / 'compile_commands.json' for preset in ('dev', 'release')
                     if (ROOT / 'build' / preset / 'compile_commands.json').is_file()), None)
    if database is None:
        pytest.skip('no configured build: its compile commands give the compiler and the include paths')
    command, directory = gate.compile_arguments(database)
    return subprocess.run([*command, '-fsyntax-only', '-fno-color-diagnostics', '-x', 'c++', '-'], input=text,
                          cwd=directory, capture_output=True, text=True, check=False)


@pytest.mark.parametrize('rhs', ['entry_comprehension(link) * rest', 'entry_comprehension(link) * link',
                                 'entry_comprehension(link) * Formula(2)'])
def test_a_matrix_times_a_formula_says_to_multiply_inside_the_entry(rhs):
    result = compiled(RULE.format(rhs=rhs))
    assert result.returncode != 0
    assert "Multiply an entry's factors inside entry_comprehension(...)" in result.stderr, result.stderr[-2000:]


@pytest.mark.parametrize('rhs', ['entry_comprehension(link * rest)', 'Formula(2) * entry_comprehension(link * rest)'])
def test_the_ways_to_write_it_compile(rhs):
    result = compiled(RULE.format(rhs=rhs))
    assert result.returncode == 0, result.stderr[-2000:]
