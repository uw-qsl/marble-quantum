"""Source and handwritten IR must agree about the operands of equality."""
import csv
import re
from pathlib import Path

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import core_mlir


def source(body):
    return f'param N >= 2\n[| [{body}] | i, j : Range N |]'


def ir(body):
    return f'''marble.program "N >= 2" {{
  %0 = marble.comp "i", "j" (#marble.scalar<"[{body}]">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}}'''


with (Path(__file__).with_name('ledger') / 'equality_operands.tsv').open() as cases:
    VALUE_OPERANDS = tuple(csv.DictReader(cases, delimiter='\t'))


@pytest.mark.parametrize('operand, divisor', [(row['operand'], row['multiplier']) for row in VALUE_OPERANDS])
@pytest.mark.parametrize('side', ['left', 'right'])
def test_invalid_equality_has_the_same_located_remedy(operand, divisor, side):
    def equality(value, index):
        return f'{value} == {index}' if side == 'left' else f'{index} == {value}'

    written = re.sub(r'\b([ijk])\b', r'$\1', operand)
    with pytest.raises(compiler.CompilerError) as lowered:
        compiler.verify(ir(equality(written, '$i >> 1')))
    with pytest.raises(MarbleError) as surface:
        marble.check_source(source(equality(operand, 'i >> 1')))
    expected = (f'the {side} operand of `==` must be a scalar Index, but it is a Value; '
                'a Value never becomes an Index or a Bool (the promotion rule)')
    if divisor != '-':
        expected += f'; to compare exactly, multiply both sides by {divisor}'
    assert surface.value.message == expected
    assert expected in str(lowered.value)


@pytest.mark.parametrize('operand', [
    '0', '-1', '1', '3 div 2', '[i == j]', '1 + [i < j]', '2^(i - j)',
    '(if i < j then i else 1)', '(sum k : Range N. [k < i])', '(prod k : Range N. [k < i])',
])
def test_equality_keeps_indices_and_integers_by_form(operand):
    for condition in (f'i == {operand}', f'{operand} == i'):
        compiler.verify(core_mlir.program(marble.check_source(source(condition))))
