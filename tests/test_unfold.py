"""--marble-unfold: it leaves no † or ᵀ and the denotation as it was, builds each value's
swap once in each block that reads it, and counts what it builds before building it, never more than the expanded
tree."""
import marble_quantum as marble
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir, core_mlir_read
from boundary import expanded_tree, needs_opt, operations, opt, printable, printed, same_denotation, unfolded


@needs_opt
def test_unfolding_keeps_the_denotation():
    """--marble-unfold pushes every adjoint and transpose to the comprehensions, and the denotation stays."""
    for (name, _), normal, (_, _, prog, _) in zip(printed()[0], unfolded(), printable()[0]):
        assert 'marble.adjoint' not in normal and 'marble.transpose' not in normal, name
        same_denotation(prog, core_mlir_read.read(normal, name), name)


def chained(k: int, step: str, result: str) -> str:
    """X0 a comprehension, X_i = step(X_(i-1)), and `result` of X_k: a value used twice at each level."""
    lines = ['param N >= 1', 'def X0 = [| i + 2 * j | i, j : Range N |]']
    lines += [f'def X{i} = {step.format(f"X{i - 1}")}' for i in range(1, k + 1)]
    return '\n'.join(lines + [result.format(f'X{k}')]) + '\n'


@needs_opt
def test_unfolding_is_linear_in_the_program():
    """Each value's swap is built once, where pushing each swap where it stood made 2^k operations."""
    counts = []
    for k in (8, 9, 10):
        text = core_mlir.program(marble.check_source(chained(k, '{0} + 2 * {0}', 'transpose({0})')))
        unfolded_text = opt([('chain', text)], '--marble-unfold')[0]
        assert 'marble.transpose' not in unfolded_text
        counts.append(operations(unfolded_text))
    assert counts[2] - counts[1] == counts[1] - counts[0] <= 3, counts


def test_swaps_that_cancel_along_a_chain():
    """A chain of swaps whose kinds cancel partway, Aᵀ†† and A†ᵀ†ᵀ, must not keep a swap that
    the pass erases while it is still used (LLVM ERROR: operation destroyed but still has uses)."""
    for result in ("transpose(A)''", "transpose(transpose(A)')'", "(transpose(A)' + A)'"):
        source = f'param N >= 1\ndef A = [| i + im * j | i : Range N, j : Range 2 |]\n{result}\n'
        prog = marble.check_source(source, '<swaps>')
        normal = compiler.unfold(core_mlir.program(prog))
        assert 'marble.adjoint' not in normal and 'marble.transpose' not in normal, result
        same_denotation(prog, core_mlir_read.read(normal, '<swaps>'), result)


def nested_sums(k: int) -> str:
    """(Σ k1. Σ k2. ... A)', k deep: each sum's swap is a sum of its body's."""
    ks = ' + '.join(f'k{i}' for i in range(k))
    return ('param N >= 1\n(' + ''.join(f'sum k{i} : Range 2. ' for i in range(k))
            + f'[| i + {ks} + im * j | i, j : Range N |])\'\n')


def builds_exactly(text: str, operations_built: int) -> None:
    """Unfold accepts `text` within a budget of the operations it builds, and refuses it within one less."""
    compiler.unfold(text, math.Budget(unfolded_program_size=operations_built))
    try:
        compiler.unfold(text, math.Budget(unfolded_program_size=operations_built - 1))
    except compiler.CompilerError as e:
        assert 'more than the budget of expanded trees' in str(e), e
    else:
        raise AssertionError(f'unfolded within {operations_built - 1}')


def test_unfolding_nested_sums_is_fast():
    """A sum's swap must not clone its whole body with the inner sums' swaps, or the copies
    double at each level. Rebuilt from what the result reads, the swapped sums are all
    the program holds: 22 sums and the comprehension, all unfold builds."""
    counts = []
    for k in (8, 9, 10):
        normal = compiler.unfold(core_mlir.program(marble.check_source(nested_sums(k), '<nested sums>')))
        assert 'marble.adjoint' not in normal
        counts.append(operations(normal))
    assert counts[2] - counts[1] == counts[1] - counts[0], counts
    builds_exactly(core_mlir.program(marble.check_source(nested_sums(22), '<nested sums>')), 22 + 1)
    prog = marble.check_source(nested_sums(3), '<nested sums>')
    same_denotation(prog, core_mlir_read.read(compiler.unfold(core_mlir.program(prog)), '<nested sums>'), 'nested')


def nested_dialect(k: int) -> str:
    """k nested sums in the dialect, a comprehension at the bottom, under one adjoint."""
    t = '!marble.matrix<["N"], ["N"]>'
    lines = ['marble.program "N >= 1" {']
    for i in range(k):
        lines.append('  ' * (i + 1) + f'%s{i} = marble.sum "k{i}" : !marble.shape<["2"]> {{')
    lines.append('  ' * (k + 1) + f'%c = marble.comp "x", "y" (#marble.scalar<"$x + im * $y">) : {t}')
    inner = '%c'
    for i in reversed(range(k)):
        lines += ['  ' * (i + 2) + f'marble.yield {inner} : {t}', '  ' * (i + 1) + f'}} : {t}']
        inner = f'%s{i}'
    lines += [f'  %a = marble.adjoint %s0 : {t} -> {t}', f'  marble.return %a : {t}', '}']
    return '\n'.join(lines) + '\n'


def test_a_swapped_binder_is_built_once():
    """A swapped sum must not copy the swapped sums inside it (O(k^2) operations for k nested, which the greedy
    driver then walks). Each is built once: 500 sums and the comprehension."""
    normal = compiler.unfold(nested_dialect(500))
    assert 'marble.adjoint' not in normal and normal.count('marble.sum') == 500
    builds_exactly(nested_dialect(500), 500 + 1)


def swapped_sums(d: int, swaps: tuple[str, ...]) -> str:
    """swap(Σ k0. swap(Σ k1. ... swap(Σ k_(d-1). A))), the swaps taken in turn from `swaps`: each sum's body a swap
    of the next sum, so each sum is read swapped only, the even ones as their swaps' swaps."""
    ks = ' + '.join(f'k{i}' for i in range(d))
    body = f'[| i + {ks} + im * j | i : Range N, j : Range 2 |]'
    for i in reversed(range(d)):
        body = swaps[i % len(swaps)].format(f'sum k{i} : Range 2. {body}')
    return core_mlir.program(marble.check_source(f'param N >= 1\n{body}\n', '<swapped sums>'))


TURNS = (('transpose({})',), ('({})\'',), ('transpose({})', '({})\''), ('({})\'', '({})\'', 'transpose({})'))


def test_swapped_sums_in_turn_build_each_sum_once():
    """Each swapped sum must not copy the plain one beside it, with the swaps built for the swaps inside it (Fibonacci(d)
    operations for a tree of 2 d + 1). Rebuilt from what the result reads: d sums and the comprehension, the least budget
    accepted, for transposes, adjoints and the two in turn."""
    for swaps in TURNS:
        for d in (1, 2, 8, 16, 26, 40):
            builds_exactly(swapped_sums(d, swaps), d + 1)


def test_swapped_sums_in_turn_keep_the_denotation():
    """Swapped sums, few enough to evaluate: each sum's swap reads the next sum swapped back or not."""
    for swaps in TURNS:
        for d in (1, 2, 3, 4):
            text = swapped_sums(d, swaps)
            normal = compiler.unfold(text)
            assert 'marble.adjoint' not in normal and 'marble.transpose' not in normal, (swaps, d)
            same_denotation(core_mlir_read.read(text, '<swapped sums>'), core_mlir_read.read(normal, '<swapped sums>'), str(d))


@needs_opt
def test_no_program_within_its_expanded_tree_is_refused():
    """The unfolded program holds each term of the expanded tree at most once (a swap none), so a budget
    of the tree is always enough, for every program of the corpus and the fuzzer's."""
    assert expanded_tree(core_mlir.program(marble.check_source(nested_sums(5), '<nested>'))) == 5 + 2
    assert expanded_tree(swapped_sums(3, TURNS[0])) == 2 * 3 + 1
    texts = [text for _, text in printed()[0]] + [swapped_sums(d, swaps) for swaps in TURNS for d in (8, 26)]
    for text in texts:
        compiler.unfold(text, math.Budget(unfolded_program_size=max(1, expanded_tree(text))))


def test_unfolding_past_the_budget_of_expanded_trees_is_refused():
    """A binder read both as itself and swapped copies both at each level around it,
    2^k for k levels. Unfold counts what it would build against the budget of expanded trees and refuses past it, at
    the deepest such binder, never truncating."""
    def both(d: int) -> str:
        ks = ' + '.join(f'k{i}' for i in range(d))
        src = ('param N >= 1\ndef h(e) = e + transpose(e)\n' + ''.join(f'h(sum k{i} : Range 2. ' for i in range(d))
               + f'[| i + {ks} + im * j | i, j : Range N |]' + ')' * d + '\n')
        return core_mlir.program(marble.check_source(src, '<both>'))
    text = both(4)
    assert 'marble.transpose' not in compiler.unfold(text)
    try:
        compiler.unfold(text, math.Budget(unfolded_program_size=20))  # its tree is 76
    except compiler.CompilerError as e:
        message = str(e)
    else:
        raise AssertionError('unfolded past the budget')
    assert "'marble.sum' op is read in 2 of its forms (itself, transposed, conjugated, adjoint) under 3 binders" \
        in message, message
    assert 'more than the budget of expanded trees, 20' in message
