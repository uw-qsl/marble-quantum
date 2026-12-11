"""Normalization's properties on every program of the corpus (tests/programs) and the fuzzer's:
the normal form, read back, has the program's denotation at the three smallest sizes of its domain (sound); normalizing
a normal form gives it again (idempotent); two processes give the same text (deterministic). In the dev and asan
builds every rule application is checked against the termination order (Order.h), with --marble-normalize's
enforce-termination-order (the order is a development advisory, by default a miss is only counted), and every term
reached is forked by the fork check, so a program here that breaks either fails as error.internal."""
import csv
import functools
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import core_mlir, core_mlir_read
from boundary import (MARBLE_OPT, ROOT, expanded_tree, needs_opt, needs_statistics, opt, printable, printed,
                      same_denotation, tree_key)

# The fork check on in every build (it is by default in the builds with assertions), so that the corpus's normal forms
# are its checked ones once, and test_the_fork_check_passes_on_the_corpus needs one more run only; a miss of the
# termination order an error (in the builds with assertions; without them the option does nothing).
ENFORCED = 'enforce-termination-order=true'
NORMALIZE = ('--marble-unfold', f'--marble-normalize=fork-check=true {ENFORCED}')
# The random strategies' seeds the check runs; the final verification of a round runs eight.
RANDOM_SEEDS = int(os.environ.get('MARBLE_RANDOM_SEEDS', '2'))


@functools.cache
def normalized() -> list[str]:
    """marble-opt's normal form of each program printed, in one process, the fork check on."""
    return opt(printed()[0], *NORMALIZE)


@needs_opt
def test_a_normal_form_has_the_programs_denotation():
    """Without a cut yet: at the three smallest sizes of the program's domain (an extracted factor names no
    comprehension variable, and sizes the front end did not read)."""
    compared = 0
    for (name, _), normal, (_, _, prog, _) in zip(printed()[0], normalized(), printable()[0]):
        compared += same_denotation(prog, core_mlir_read.read(normal, name), name, wider=True)
    assert compared >= 2 * len(normalized()), compared  # most programs at the three sizes


@pytest.mark.catches('view-stops-at-shared')
@needs_opt
def test_no_rule_applies_to_a_normal_form():
    """--marble-verify-normal finds no rule of the table that applies to a term of any normal form."""
    texts = [(name, normal) for (name, _), normal in zip(printed()[0], normalized())]
    assert len(opt(texts, '--marble-verify-normal')) == len(texts)


@needs_opt
def test_every_comprehension_of_a_normal_form_is_a_piece():
    """A diagonal, a map or its mirror, or one that reads its row and column only through bare axes; each that
    is not is explained by the side condition that kept index-map extraction from it (--marble-pieces errors for one
    that is not)."""
    texts = [(name, normal) for (name, _), normal in zip(printed()[0], normalized())]
    assert len(opt(texts, '--marble-pieces')) == len(texts)


@needs_opt
def test_the_pieces_remarks_of_the_corpus_are_floors_not_within_a_period():
    """--marble-pieces remarks on a part whose range has no size for a width. No xor is left (a xor b is in
    [0, hi_a + hi_b]) and the floors within one period are gone (v div N for v below N is 0): the three that stay are
    quotients that are not within a period."""
    remarks = []
    for (name, _), normal in zip(printed()[0], normalized()):
        run = subprocess.run([str(MARBLE_OPT), '--marble-pieces', '-'], input=normal, capture_output=True, text=True)
        assert run.returncode == 0, (name, run.stderr[-500:])
        remarks += [(name, line.split('remark: ', 1)[1]) for line in run.stderr.splitlines() if 'remark: ' in line]
    assert not [r for r in remarks if ' xor ' in r[1]], remarks
    assert sorted((name, re.search(r'range of (.*?), whose', text).group(1)) for name, text in remarks) == [
        ('fuzz-regressions/e6df479c5fba/original.mb', '$v3 div N'),  # v3 ranges over Range (N + 1): 1 at v3 = N
        ('normalize/V21.mb', '$i div 2'),                              # not within a period of 2
        ('normalize/V21.mb', '$i div 2')], remarks


@needs_opt
def test_sharing_is_invisible():
    """Sharing is invisible: each program normalized as printed and with its sharing expanded into
    a tree (--marble-test-unshare) gives normal forms equal as flattened trees; a program whose tree is over the budget
    of expanded trees is listed, not expanded."""
    from marble_quantum._native import math
    budget = math.Budget().unfolded_program_size
    within = [(i, name, text) for i, (name, text) in enumerate(printed()[0]) if expanded_tree(text) <= budget]
    over = len(printed()[0]) - len(within)
    unshared = opt([(name, text) for _, name, text in within], '--marble-test-unshare', *NORMALIZE)
    shared = normalized()
    assert over < len(within)  # the sharing tests' squares, 2^40 at their deepest, are over it
    for (i, name, _), tree in zip(within, unshared):
        assert tree_key(tree) == tree_key(shared[i]), name


@needs_opt
def test_no_normal_form_multiplies_by_one():
    """The factors view keeps a factor that reads as 1, closed, for constant extraction to take out; built
    into a body as a factor (⟦($k1 + $j) * 1⟧ of V03, the scale -1 * 2 * 1 of V22) it is a factor no rule takes out."""
    for (name, _), normal in zip(printed()[0], normalized()):
        for body in re.findall(r'#marble\.scalar<"([^"]*)">', normal):
            assert not (body.startswith('1 * ') or ' * 1 * ' in body or body.endswith(' * 1')), (name, body)


@needs_opt
def test_a_factor_that_reads_as_one_changes_nothing():
    """[i < N] is 1 on Range N, so the program normalizes as it does without it."""
    body = '(sum k : Range N. (i + k) * (k + j))'
    with_one = opt([('with', text_of(f'param N\n[| [i < N] * {body} | i, j : Range N |]\n'))], *NORMALIZE)[0]
    without = opt([('without', text_of(f'param N\n[| {body} | i, j : Range N |]\n'))], *NORMALIZE)[0]
    assert with_one.count(' = marble.') == without.count(' = marble.') == 10


@pytest.mark.parametrize('body', ['i - (-1) * j', '(-1) * (-1) * (i + j)', '(i + j) * 1', '1 * (i + j) * [i < N]'])
@needs_opt
def test_a_sign_or_a_one_folds_away(body):
    """Entry sum takes a subtraction's −1 out with its operand, so i − (−1)·j must normalize as i + j does, not as
    ⟦i⟧ + (−1)·((−1)·⟦j⟧); and a factor written 1 must not be kept whole. Each normalizes as i + j does."""
    def normal(source):
        return opt([(source, text_of(f'param N\n[| {source} | i, j : Range N |]\n'))], *NORMALIZE)[0]
    assert normal(body) == normal('i + j')  # the whole text: the formulas are its aliases


@needs_opt
def test_normalizing_a_normal_form_gives_it_again():
    """Idempotent, byte for byte."""
    texts = [(name, normal) for (name, _), normal in zip(printed()[0], normalized())]
    assert opt(texts, f'--marble-normalize={ENFORCED}') == normalized()


@needs_opt
def test_two_processes_give_the_same_normal_forms():
    """Summands keep the order the rules make them in, never an order of ids or addresses; the second
    process takes the programs in reverse, so that what a process made before cannot decide a normal form (fault
    `summand-order-by-address`, where allocation repeats from run to run)."""
    assert opt(printed()[0][::-1], *NORMALIZE)[::-1] == normalized()


def text_of(source: str) -> str:
    return core_mlir.program(marble.check_source(source, '<normalize>'))


def at_cut(least: int) -> dict[str, str]:
    """Each program with parameters normalized at the cut of every parameter to `least` (--marble-cut), by name;
    the programs of one set of parameters in one process."""
    groups: dict[tuple, list] = {}
    for name, text in printed()[0]:
        domain = re.search(r'marble\.program "([^"]*)"', text).group(1)  # the minima, then constraints on expressions
        params = tuple(m.group(1) for item in domain.split(',') if (m := re.fullmatch(r'\s*(\w+) >= \d+\s*', item)))
        if params:
            groups.setdefault(params, []).append((name, text))
    out = {}
    for params, texts in groups.items():
        cut = ', '.join(f'{p} >= {least}' for p in params)
        out.update(zip((name for name, _ in texts), opt(texts, f'--marble-cut=cut="{cut}"', *NORMALIZE)))
    return out


@needs_opt
def test_a_normal_form_is_the_same_at_any_cut():
    """The same programs at cuts N >= 8 and N >= 2^100 give the same normal forms but for their domains (no
    rule enumerates a shape or evaluates at a size). Corpus L38's size d^L + d^(L - 1) - d must not be refused
    at 2^100: the verifier's witness search must not evaluate the powers past the bits budget."""
    def strip(text):
        return re.sub(r'marble\.program "[^"]*"', 'marble.program', text)
    small, big = at_cut(8), at_cut(2 ** 100)
    assert len(small) > 200
    assert {name: strip(t) for name, t in small.items()} == {name: strip(t) for name, t in big.items()}


@needs_opt
def test_the_inner_sum_product_off_lifts_the_sum():
    """Sum lifting's condition must read the inner-sum product's match only when that rule is on: with it off,
    a mixed sum stays in the comprehension."""
    text = text_of('param N >= 1\n[| sum k : Range N. (i + k) * (k + j) | i, j : Range N |]\n')
    on = opt([('on', text)], *NORMALIZE)[0]
    off = opt([('off', text)], '--marble-unfold', f'--marble-normalize=inner-sum-product=false {ENFORCED}')[0]
    assert 'marble.sum' not in on and 'marble.sum' in off
    prog = marble.check_source('param N >= 1\n[| sum k : Range N. (i + k) * (k + j) | i, j : Range N |]\n', '<off>')
    same_denotation(prog, core_mlir_read.read(off, '<off>'), 'off')


@needs_opt
def test_a_size_of_many_negative_terms_is_one_subtraction():
    """A formula nests no subtraction per negative term, so its 400 levels are not passed: index-map extraction
    writes the range of i^e as (N - 1)^e + 1, and e >= 796 must still normalize."""
    for e in (400, 800):
        out = opt([('power', text_of(f'param N >= 2\n[| phase(i^{e} * j, N) | i, j : Range N |]\n'))], *NORMALIZE)[0]
        assert 'marble.program' in out


def squares(k: int) -> str:
    """sq nested k deep around A ⊗ ⟦i + j⟧: entry sum makes the kron a sum of two, and matrix distribution, always, its
    2^k-th power a sum of 2^(2^k) products."""
    return text_of('param N >= 1\ndef sq(M) = M @ M\ndef K = [| [i <= j] | i, j : Range N |] kron [| i + j | i, j : Range 2 |]\n'
                   + 'sq(' * k + 'K' + ')' * k + '\n')


@needs_opt
def test_the_shared_meter_refuses_a_large_normal_form_without_truncating_it():
    out = opt([('two', squares(2))], *NORMALIZE)[0]
    assert out.count(' = marble.kron') == 16  # 2^(2^2) products, each a kron of the two sides' squares
    from marble_quantum._native import compiler, math
    with pytest.raises(compiler.CompilerError, match=r'normalization.*compilation_steps'):
        compiler.normalize(squares(4), {}, math.Budget(compilation_steps=1000))


def product_of(length: int) -> str:
    """Σ k over A_1 @ ... @ A_L @ K_k @ B_1 @ ... @ B_L, only K_k reading k."""
    defs = 'param N >= 1\n' + ''.join(f'def A{t} = [| [i <= j + {t}] | i, j : Range N |]\n' for t in range(2 * length))
    ops = [f'A{t}' for t in range(length)] + ['[| [i + k == j] | i, j : Range N |]']
    return text_of(defs + 'sum k : Range 2. ' + ' @ '.join(ops + [f'A{t}' for t in range(length, 2 * length)]) + '\n')


def work(text: str) -> dict[str, int]:
    """--marble-normalize's statistics on the program: the terms it made, and the operands of every term it built."""
    res = subprocess.run([str(MARBLE_OPT), '--marble-unfold', f'--marble-normalize={ENFORCED}',
                          '--mlir-pass-statistics', '--mlir-pass-statistics-display=list', '-'], input=text,
                         capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stderr[-2000:]
    return {m.group(2): int(m.group(1)) for m in re.finditer(r'\(S\)\s+(\d+) (terms|operands)', res.stderr)}


@needs_opt
@needs_statistics
def test_sum_narrowing_takes_each_end_at_once():
    """Sum narrowing takes each end at once, so a chain of 2L + 1 builds a linear number of operands (8 per
    chain operand), not about L^2."""
    for length in (1, 2, 50, 300):
        counts = work(product_of(length))
        assert counts['operands'] <= 8 * (2 * length + 1) + 8, (length, counts)
        assert counts['terms'] <= 2 * (2 * length + 1) + 8, (length, counts)


def powers(k: int) -> str:
    """sq nested k deep around a map, corpus V18: its normal form is the chain of squares itself, each shared."""
    return text_of('param n >= 1\ndef H = [| [i == (j + 1) mod 2^n] | i, j : Qubits n |]\ndef sq(M) = M @ M\n'
                   + 'sq(' * k + 'H' + ')' * k + '\n')


@needs_opt
def test_a_shared_square_stays_shared():
    """The sharing answers: a normal form is a graph, its operations and their operands linear in the program
    (a chain flattened through a shared operand, compiler fault flatten-shared, is one product of 2^k maps)."""
    for k in (1, 4, 8, 12):
        out = opt([(f'powers {k}', powers(k))], *NORMALIZE)[0]
        operands = sum(len(re.findall(r'%\d+', line.split(':')[0].split('=', 1)[1]))
                       for line in out.splitlines() if ' = marble.' in line)
        assert out.count(' = marble.matmul') == k and operands == 2 * k, (k, operands)


def shared_product_beside_identity(depth):
    products = '\n'.join(
        f'    %{level} = marble.matmul %{level - 1}, %{level - 1} : (!m, !m) -> !m'
        for level in range(1, depth + 1)
    )
    return f"""!m = !marble.matrix<["N"], ["N"]>
module {{
  marble.program "N >= 2" {{
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m
    %identity = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m
{products}
    %product = marble.matmul %{depth}, %identity : (!m, !m) -> !m
    %result = marble.add %product, %{depth} : (!m, !m) -> !m
    marble.return %result : !m
  }}
}}
"""


@needs_opt
def test_identity_removal_keeps_shared_products_as_operands():
    for depth in (3, 10, 20, 40, 100):
        source = shared_product_beside_identity(depth)
        name = f'shared product at depth {depth}'
        for passes in (NORMALIZE, ('--marble-unfold', '--marble-apply-rule=rule="identity removal"')):
            out = opt([(name, source)], *passes)[0]
            products = re.findall(r'marble.matmul ([^:]+):', out)
            assert len(products) == depth, (name, out)
            assert all(len(operands.split(',')) == 2 for operands in products), (name, out)
            assert re.search(r'marble.add (%[0-9]+), \1 :', out), (name, out)


# The termination gaps, strict expected failures: one order orients interchange
# inside a chain of three and index-map extraction against the exponential split, so both
# normalize in every build, the order checked on every application where there are assertions.
GAPS = {
    'interchange inside a chain of three': 'param N >= 1\ndef K = [| [i <= j] | i, j : Range N |] kron '
                                           '[| [i < j] | i, j : Range N |]\nK @ K @ K\n',
    'index-map extraction unlinks an exponent': 'param n >= 2\n[| [i == j] * (sum p : Range (n - 1). '
                                                '(-1)^(bit(j, p) + bit(j, i + 0))) | i, j : Qubits n |]\n',
}


@needs_opt
@pytest.mark.parametrize('name', GAPS)
def test_task_2s_termination_gaps_normalize(name):
    out = opt([(name, text_of(GAPS[name]))], *NORMALIZE)[0]
    if name.startswith('interchange'):  # (U @ U @ U) ⊗ (L @ L @ L), a worked example
        assert out.count('marble.kron') == 1 and out.count('marble.matmul') == 2, out


# The programs outside the corpus that the repository ships: the evaluation's, the tutorials', the paper's.
SHIPPED = ('eval/programs', 'tutorials')


@needs_opt
def test_the_shipped_programs_normalize_in_the_order():
    """Every program of the evaluation, of the tutorials and of the paper that the front end prints
    normalizes with the fork check on and the termination order enforced, in one process: the order is checked on the
    reduction of the programs the paper reports, not of the corpus alone. A program that needs a table given at
    compile time (the front end's table-size refusal) is left out."""
    texts = []
    for folder in SHIPPED:
        for path in sorted((ROOT / folder).rglob('*.mb')):
            try:
                texts.append((str(path.relative_to(ROOT)), core_mlir.program(marble.check_file(path))))
            except MarbleError as err:
                if err.code != 'table-size':
                    raise
    assert len(texts) >= 50
    assert len(opt(texts, *NORMALIZE)) == len(texts)


def corpus_with(*options: str) -> list[str]:
    """The corpus normalized with --marble-normalize's `options`, a miss of the termination order an error, in one
    process."""
    return opt(printed()[0], '--marble-unfold', f'--marble-normalize={" ".join((*options, ENFORCED))}')


@needs_opt
@pytest.mark.strategies
@pytest.mark.parametrize('seed', range(1, RANDOM_SEEDS + 1))
def test_random_strategies_reach_the_strategys_normal_form(seed):
    """The rules applied in a seeded random order, of rule and of position, reach a normal form ≈ to the
    strategy's on every program of the corpus; the driver compares the two and refuses a difference as
    error.internal. The fork check is off here: it is its own test."""
    assert len(corpus_with(f'random-seed={seed}', 'fork-check=false')) == len(printed()[0])


@needs_opt
@pytest.mark.strategies
def test_the_fork_check_passes_on_the_corpus():
    """At every term the strategy reaches, every other rule application taken too gives a normal form ≈
    to the term's, in any build (on by default in the builds with assertions). The check runs after the normal form is
    made, so the text is the same with it off: its forks' fresh names must not number the normal form's (a dev build
    prints other names than a release one)."""
    assert corpus_with('fork-check=false') == normalized()


def test_the_orders_polynomial_lemmas_hold():
    """Every matrix rule decreases the order's polynomial interpretation at every value of at
    least 3, by absolute positiveness (tools/order_check.py)."""
    res = subprocess.run([sys.executable, str(ROOT / 'tools' / 'order_check.py')], capture_output=True, text=True)
    assert res.returncode == 0 and res.stdout.endswith('all shown\n'), res.stdout


@needs_opt
@pytest.mark.parametrize('mode', ['default', 'inner-sum-off'])
def test_overlap_work_is_at_most_the_work_before_dependency_order(mode):
    """The reviewed overlaps still fit the original counters, plus the new term-construction work."""
    with Path(__file__).with_name('rule_overlap_work.tsv').open() as ledger:
        examples = [row for row in csv.DictReader(ledger, delimiter='\t') if row['mode'] == mode]
    assert examples
    inputs = [text_of(example['source'].replace(r'\n', '\n')) for example in examples]
    options = 'fork-check=true'
    if mode == 'inner-sum-off':
        options += ' inner-sum-product=false'
    result = subprocess.run([str(MARBLE_OPT), '--split-input-file', '--marble-unfold',
                             f'--marble-normalize={options}', '--mlir-pass-statistics'],
                            input='\n// -----\n'.join(inputs), text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stderr[-4000:]
    reports = result.stderr.split('... Pass statistics report ...')[1:]
    assert len(reports) == len(examples)
    for example, report in zip(examples, reports, strict=True):
        counters = {key: int(count) for count, key in re.findall(r'\(S\)\s+(\d+) ([\w-]+)\s+-', report)}
        for key in ('operands', 'order-steps', 'terms'):
            assert counters[key] <= int(example[key]), (example['source'], key, counters[key], example[key])
        # Allow the new work on terms and operands: two copies, up to four axes,
        # and the visits for building, flattening, hashing and checking equality.
        term_ops = 10 * (counters['operands'] + counters['terms'])
        math_limit = int(example['math-steps']) + (term_ops + 1023) // 1024
        assert counters['math-steps'] <= math_limit + 1, (example['source'], counters['math-steps'], math_limit)
