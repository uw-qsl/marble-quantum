"""An Index by its form is one rule in the front end and the compiler. A conditional whose two values are Indices is an
Index, and so is a bracket (0 or 1), wherever it stands: under every index operation (mod, div, + - *, negation, the bit
operations, a power with a literal exponent or base, parity), on either side of `==`, and under an operation over
another. The compiler stores a bracket and a conditional as numbers (FormulaOps.def sorts a formula by its form), so its
verifier reads the same rule from the operations' rows (compiler/lib/Dialect/Marble/EqualityOperands.cpp), and the front
end bridges a power's operands, whose sort is the power's meaning, by `(e) div 1` (types/operators.py).

Generated: every leaf under every operation, alone, over `x mod N` and under `mod N`, on each side of `==`. Each is
accepted by the front end and by the compiler's verifier, compiles, and every claim of the compilation is held to the
matrix built by tests/oracle_matrices.py at N = 1, 2, 3, 5. A conditional with a Value among its values is refused by
both, where the operation's sort follows its operands (+ - * negation mod)."""
import re

import pytest

import marble_quantum as marble
import oracle_matrices as O
from marble_quantum._native import compiler
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import core_mlir

CONDITIONALS = ['(if j < 2 then j + 1 else j + 2)', '(if i == j then 0 else j)', '(if i < j then 2 * j else N - 1)',
                '(if j == N - 1 then 1 else 3)', '(if i < j then (if j < 2 then 1 else 2) else j)']
LEAVES = CONDITIONALS + ['[j < 2]']
OPERATIONS = ['{x} mod N', '(N + 1) mod ({x} + 1)', '{x} div 2', '(2 * N) div ({x} + 1)', '{x} + 1', 'N - {x}',
              '2 * {x}', '-{x}', '{x} xor 1', '{x} & 1', '{x} >> 1', '1 << {x}', '{x} ^ 2', '2 ^ {x}', 'parity({x})']


def operand(leaf: str, operation: str, depth: str) -> str:
    """The leaf under the operation: alone, over `leaf mod N`, or the result under `mod N`."""
    if depth == 'over mod':
        return operation.format(x=f'({leaf} mod N)')
    one = operation.format(x=leaf)
    return f'({one}) mod N' if depth == 'under mod' else one


def entries():
    out = []
    for a, leaf in enumerate(LEAVES):
        for b, operation in enumerate(OPERATIONS):
            for c, depth in enumerate(('alone', 'over mod', 'under mod')):
                e = operand(leaf, operation, depth)
                out.append(f'[i == {e}]' if (a + b + c) % 2 == 0 else f'[{e} == i]')
    return out


def source(body: str) -> str:
    return f'param N\n[| {body} | i, j : Range N |]\n'


CASES = entries() + [
    # witnesses
    '[i == (if i < N then j + 1 else j + 2) mod N]', '2 * [i == (if j < 2 then j + 1 else j) mod N]']


@pytest.mark.parametrize('body', CASES)
def test_an_index_by_its_form_is_one_in_the_front_end_and_the_compiler(body):
    program = marble.check_source(source(body))
    compiler.verify(core_mlir.program(program))
    assert O.check(source(body), O.sizes_of('Range N'), lambda p: O.matrix(body, p['N'], p['N'], **p)) == []


def test_a_power_of_two_size_holds_too():
    src = 'param n >= 1\n[| [i == (if i < 2^n then j + 1 else j + 2) mod 2^n] | i, j : Range (2^n) |]\n'
    body = '[i == (if i < 2^n then j + 1 else j + 2) mod 2^n]'
    assert O.check(src, [{'n': n} for n in (1, 2, 3)], lambda p: O.matrix(body, 2 ** p['n'], 2 ** p['n'], **p)) == []


VALUED = ['(if j < 2 then 1/2 else j)', '(if i == j then j else 1.5)']
SORT_FOLLOWS = ['{x}', '{x} + 1', 'N - {x}', '2 * {x}', '-{x}', '{x} mod N', '(N + 1) mod ({x} + 1)']


def ir(body: str) -> str:
    written = re.sub(r'\b([ij])\b', r'$\1', body)
    return f'''marble.program "N >= 1" {{
  %0 = marble.comp "i", "j" (#marble.scalar<"{written}">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}}'''


@pytest.mark.parametrize('side', ['left', 'right'])
@pytest.mark.parametrize('form', SORT_FOLLOWS)
@pytest.mark.parametrize('value', VALUED)
def test_a_conditional_with_a_value_is_refused_by_both(value, form, side):
    e = form.format(x=value)
    body = f'[{e} == i]' if side == 'left' else f'[i == {e}]'
    with pytest.raises(MarbleError):
        marble.check_source(source(body))
    with pytest.raises(compiler.CompilerError, match=f'the {side} operand of `==` must be a scalar Index'):
        compiler.verify(ir(body))
