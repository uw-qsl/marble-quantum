"""Source nesting through the CLI, including the MLIR handed to the compiler."""

import subprocess
import sys

import pytest

from native_override import FRONT_END, FRONT_END_ENV


DEPTH = 100_000
SHAPES = ('parentheses', 'formula', 'matrix', 'definitions')
HEADER = 'param N >= 2\n'
MATRIX = '[| [i <= j] | i, j : Range N |]'


def nested_source(shape, depth):
    if shape == 'parentheses':
        return HEADER + '[| ' + '(' * depth + 'i' + ')' * depth + ' | i, j : Range N |]\n'
    if shape == 'formula':
        return HEADER + '[| ' + '1 + 2 * (' * depth + 'i' + ')' * depth + ' | i, j : Range N |]\n'
    header = HEADER + f'def U = {MATRIX}\n'
    if shape == 'matrix':
        return header + 'U @ (U + ' * depth + 'U' + ')' * depth + '\n'
    definitions = ''.join(f'def T{k} = U @ (U + T{k - 1})\n' for k in range(1, depth + 1))
    return header + 'def T0 = U\n' + definitions + f'T{depth}\n'


def run_cli(source, verb, out, *, depth=DEPTH, at_boundary=False):
    args = [verb, str(source)]
    if verb == 'compile':
        args.extend(('-p', 'N=2', '--no-lower', '-o', str(out)))
    command = FRONT_END
    if at_boundary:
        # Inspect the actual compile call. RECURSION2 exercises the native passes.
        command = [sys.executable, '-c', r'''
import re
import runpy
import sys

import native_override
from marble_quantum._native import compiler

depth = int(sys.argv.pop(1))

def compile_at_boundary(text, targets, *args, **kwargs):
    assert targets == {'N': ['2']}
    assert text.count(' = marble.matmul ') == depth
    assert text.count(' = marble.add ') == depth
    assert f'marble.return %{2 * depth} :' in text
    operations = re.findall(r'^ +(%[0-9]+) = marble\.(add|matmul) (%[0-9]+), (%[0-9]+) :', text, re.MULTILINE)
    expected = []
    for k in range(1, depth + 1):
        expected.append((f'%{2 * k - 1}', 'add', '%0', f'%{2 * k - 2}'))
        expected.append((f'%{2 * k}', 'matmul', '%0', f'%{2 * k - 1}'))
    assert operations == expected
    compiler.verify(text)
    print('verified compiler input')
    raise SystemExit(0)

compiler.compile = compile_at_boundary
runpy.run_module('marble_quantum', run_name='__main__', alter_sys=True)
''', str(depth)]
    return subprocess.run(command + args, capture_output=True, text=True, env=FRONT_END_ENV)


@pytest.mark.parametrize('shape', SHAPES)
@pytest.mark.parametrize('verb', ('check', 'compile'))
def test_deep_source(tmp_path, shape, verb):
    source = tmp_path / f'{shape}.mb'
    source.write_text(nested_source(shape, DEPTH))
    at_boundary = verb == 'compile' and shape in ('matrix', 'definitions')
    result = run_cli(source, verb, tmp_path, at_boundary=at_boundary)
    assert 'Traceback' not in result.stderr, result.stderr[-4000:]
    if shape == 'formula' and verb == 'compile':
        assert result.returncode == 1, result
        assert 'error[too-large]' in result.stderr
        assert '[out of a resource: text_size:' in result.stderr
    else:
        assert result.returncode == 0, result
        if at_boundary:
            assert result.stdout.strip() == 'verified compiler input'
        elif verb == 'compile':
            assert (tmp_path / 'report.json').is_file()
        else:
            assert result.stdout.startswith('type:')
            if shape == 'formula':
                assert '[out of a resource: text_size:' in result.stderr


def test_deep_matrix_check_with_flat_native_operands(tmp_path):
    source = tmp_path / 'products.mb'
    source.write_text(HEADER + f'def U = {MATRIX}\n' + 'U @ (' * DEPTH + 'U' + ')' * DEPTH + '\n')
    result = run_cli(source, 'check', tmp_path)
    assert result.returncode == 0, (result.returncode, result.stderr[-4000:])
    assert result.stdout.startswith('type:')


def test_nested_formula_can_still_reach_the_formula_depth_limit(tmp_path):
    source = tmp_path / 'formula-depth.mb'
    source.write_text(nested_source('formula', 500))
    result = run_cli(source, 'compile', tmp_path)
    assert result.returncode == 1, result
    assert 'error[too-large]' in result.stderr
    assert 'formula-depth: used 401, allowed 400' in result.stderr
