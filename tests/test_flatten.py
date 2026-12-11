import re
import subprocess

import pytest

from boundary import MARBLE_OPT, needs_opt, needs_statistics


VARIADIC_OPERATIONS = ('add', 'matmul', 'kron')


def program(operations, result):
    # Unit shapes let all three operations use the same types at every depth.
    return '\n'.join((
        '!m = !marble.matrix<[], []>',
        'module {',
        '  marble.program "" {',
        *operations,
        f'    marble.return {result} : !m',
        '  }',
        '}',
    ))


def comp(result, constant):
    return f'    {result} = marble.comp "i", "j" (#marble.scalar<"{constant}">) : !m'


def variadic(result, operation, *operands):
    types = ', '.join('!m' for _ in operands)
    return f'    {result} = marble.{operation} {", ".join(operands)} : ({types}) -> !m'


def run_opt(text, *flags):
    return subprocess.run([str(MARBLE_OPT), *flags, '-'], input=text, capture_output=True, text=True)


@pytest.mark.parametrize('operation', VARIADIC_OPERATIONS)
@needs_opt
@needs_statistics
def test_flatten_work_doubles_with_depth(operation):
    measurements = []
    for depth in (32, 64, 128, 256, 512, 1024):
        leaves = [comp('%first', 2), comp('%left', 3), comp('%right', 5)]
        operations = leaves.copy()
        previous = '%first'
        for level in range(depth):
            result = f'%term{level}'
            # A dead use keeps the input valid until dead terms are erased.
            operations.append(variadic(result, operation, '%left', previous, '%right'))
            if level < depth - 1:
                operations.append(variadic(f'%dead{level}', 'add', result, '%first'))
            previous = result
        run = run_opt(program(operations, previous), '--marble-unfold',
                      '--mlir-pass-statistics', '--mlir-pass-statistics-display=list')
        assert run.returncode == 0, run.stderr
        expected = program([*leaves, variadic('%flat', operation, *(
            ['%left'] * depth + ['%first'] + ['%right'] * depth))], '%flat')
        flat = run_opt(expected)
        assert flat.returncode == 0, flat.stderr
        assert run.stdout == flat.stdout

        counts = {name: int(count) for count, name in re.findall(
            r'\(S\)\s+(\d+) (flatten-operations-visited|flatten-operands-placed)', run.stderr)}
        assert set(counts) == {'flatten-operations-visited', 'flatten-operands-placed'}, run.stderr
        measurements.append(counts)
    print(operation, measurements)
    for smaller, larger in zip(measurements[3:], measurements[4:]):
        for name in smaller:
            assert 1.8 * smaller[name] <= larger[name] <= 2.2 * smaller[name], (name, measurements)


@pytest.mark.parametrize('operation', VARIADIC_OPERATIONS)
@pytest.mark.parametrize('dead_user', (False, True))
@needs_opt
def test_unshare_handles_unused_terms(operation, dead_user):
    leaves = [comp('%a', 2), comp('%b', 3), comp('%unused', 5)]
    operations = [*leaves, variadic('%shared', operation, '%a', '%b')]
    if dead_user:
        operations.append(variadic('%dead', operation, '%shared', '%unused'))
        operations.append(variadic('%result', operation, '%shared', '%a'))
    else:
        operations.append(variadic('%result', operation, '%shared', '%shared'))

    run = run_opt(program(operations, '%result'), '--marble-test-unshare')
    assert run.returncode == 0, run.stderr
    flattened = re.findall(rf'marble\.{operation} ([^:]+):', run.stdout)
    assert len(flattened) == 1, run.stdout
    assert len(flattened[0].split(',')) == (3 if dead_user else 4), run.stdout
    assert 'marble.scalar<"5">' not in run.stdout


@pytest.mark.parametrize('operation', VARIADIC_OPERATIONS)
@needs_opt
def test_unshare_checks_the_budget_at_each_copy(operation):
    depth = 7
    operations = [comp('%0', 2)]
    for level in range(1, depth + 1):
        operations.append(variadic(f'%{level}', operation, f'%{level - 1}', f'%{level - 1}'))
    source = program(operations, f'%{depth}')
    tree_size = (1 << (depth + 1)) - 1
    for budget in (len(operations) - 1, len(operations), 2 * len(operations), tree_size - 1):
        run = run_opt(source, '--marble-test-unshare', f'--budget=unfolded_program_size={budget}')
        assert run.returncode == 1, run.stderr
        assert f'unfolded_program_size: used {budget + 1}, allowed {budget}' in run.stderr
    run = run_opt(source, '--marble-test-unshare', f'--budget=unfolded_program_size={tree_size}')
    assert run.returncode == 0, run.stderr
    assert run.stdout.count(f' = marble.{operation} ') == 1
    assert run.stdout.count(' = marble.comp ') == 1 << depth


@needs_opt
def test_unshare_counts_terms_inside_cloned_binders():
    source = program([
        '    %sum = marble.sum "k" : !marble.shape<["2"]> {',
        comp('%body', '$k'),
        '      marble.yield %body : !m',
        '    } : !m',
        variadic('%result', 'add', '%sum', '%sum'),
    ], '%result')
    # Three original terms and two in the binder copy. The yield is part of the binder, with no result of its own.
    for budget in (3, 4):
        run = run_opt(source, '--marble-test-unshare', f'--budget=unfolded_program_size={budget}')
        assert run.returncode == 1, run.stderr
        assert f'unfolded_program_size: used 5, allowed {budget}' in run.stderr
    run = run_opt(source, '--marble-test-unshare', '--budget=unfolded_program_size=5')
    assert run.returncode == 0, run.stderr
    assert run.stdout.count(' = marble.sum ') == 2


# Adversarial cases of the one-pass flattening. A dead user of another kind keeps a
# same-kind operand valid in the input; flattening erases the dead user first, and the operand is then single-use.

def flattened(operations, result, expected_operations, expected_result):
    run = run_opt(program(operations, result), '--marble-unfold')
    assert run.returncode == 0, run.stderr
    expected = run_opt(program(expected_operations, expected_result))
    assert expected.returncode == 0, expected.stderr
    assert run.stdout == expected.stdout


@needs_opt
def test_operands_keep_their_order_through_nests_on_both_sides():
    names = ['%p', '%q', '%r', '%s', '%t', '%u']
    leaves = [comp(name, k + 2) for k, name in enumerate(names)]
    flattened([*leaves,
               variadic('%inner', 'add', '%r', '%s'), variadic('%dead1', 'matmul', '%inner', '%p'),
               variadic('%middle', 'add', '%q', '%inner', '%t'), variadic('%dead2', 'matmul', '%middle', '%p'),
               variadic('%outer', 'add', '%p', '%middle', '%u')], '%outer',
              [*leaves, variadic('%flat', 'add', *names)], '%flat')


@needs_opt
def test_only_operands_of_the_same_kind_merge():
    names = ['%a', '%b', '%c', '%d', '%e', '%f', '%g']
    leaves = [comp(name, k + 2) for k, name in enumerate(names)]
    kept = [variadic('%sum', 'add', '%a', '%b'), variadic('%product', 'matmul', '%sum', '%c')]
    flattened([*leaves, *kept,
               variadic('%x', 'add', '%f', '%g'), variadic('%dead', 'kron', '%x', '%f'),
               variadic('%o', 'add', '%product', '%d', '%x'), variadic('%top', 'matmul', '%o', '%e')], '%top',
              [*leaves, *kept, variadic('%o', 'add', '%product', '%d', '%f', '%g'),
               variadic('%top', 'matmul', '%o', '%e')], '%top')


def flatten_counts(text):
    run = run_opt(text, '--marble-unfold', '--mlir-pass-statistics', '--mlir-pass-statistics-display=list')
    assert run.returncode == 0, run.stderr
    counts = {name: int(count) for count, name in re.findall(
        r'\(S\)\s+(\d+) (flatten-operations-visited|flatten-operands-placed)', run.stderr)}
    assert set(counts) == {'flatten-operations-visited', 'flatten-operands-placed'}, run.stderr
    return run.stdout, counts


def grows_linearly(measurements):
    """By the upper half of the ladder (the work bounds' rule): each doubling of the size about doubles the count."""
    upper = measurements[len(measurements) // 2 - 1:]
    for smaller, larger in zip(upper, upper[1:]):
        for name in smaller:
            assert 1.8 * smaller[name] <= larger[name] <= 2.2 * smaller[name], (name, measurements)


@needs_opt
@needs_statistics
def test_a_long_dead_chain_is_erased_with_one_visit_an_operation():
    # sums and products in turn, so that the input is flattened as written; nothing reads the chain
    measurements = []
    for length in (256, 512, 1024, 2048, 4096):
        operations = [comp('%leaf', 2), comp('%result', 3), variadic('%dead0', 'add', '%leaf', '%leaf')]
        operations += [variadic(f'%dead{k}', ('add', 'matmul')[k % 2], f'%dead{k - 1}', '%leaf')
                       for k in range(1, length)]
        out, counts = flatten_counts(program(operations, '%result'))
        assert 'marble.add' not in out and 'marble.matmul' not in out and 'marble.comp' in out
        assert counts['flatten-operations-visited'] <= length + 4, counts
        measurements.append({'flatten-operations-visited': counts['flatten-operations-visited']})
    grows_linearly(measurements)


@needs_opt
@needs_statistics
def test_a_wide_fan_out_of_merges_costs_its_operands_once():
    measurements = []
    for width in (64, 128, 256, 512, 1024):
        leaves = [comp('%l1', 2), comp('%l2', 3), comp('%l3', 5)]
        operations = leaves.copy()
        for k in range(width):
            operations.append(variadic(f'%c{k}', 'add', '%l1', '%l2', '%l3'))
            operations.append(variadic(f'%d{k}', 'matmul', f'%c{k}', '%l1'))
        operations.append(variadic('%root', 'add', *(f'%c{k}' for k in range(width))))
        out, counts = flatten_counts(program(operations, '%root'))
        expected = run_opt(program([*leaves, variadic('%flat', 'add', *(['%l1', '%l2', '%l3'] * width))], '%flat'))
        assert out == expected.stdout
        assert counts['flatten-operands-placed'] == 3 * width, counts
        measurements.append(counts)
    grows_linearly(measurements)
