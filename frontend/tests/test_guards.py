"""Subsets become guards, and guard keys identify exactly the denominators each guard protects."""
import itertools

import marble_quantum as marble
from marble_quantum.analysis.guards import factors, guarded_keys, index_keys
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import core as C
from marble_quantum.types import rtypes as R
from helpers import PROGRAMS, body, chk, corpus_path

i, j, k = C.Var('i'), C.Var('j'), C.Var('k')
zero, two = C.IntLit(0), C.IntLit(2)


def keyed(c, d) -> bool:
    return bool(set(guarded_keys(c)) & set(index_keys(d)))


def test_guard_keys_find_exactly_the_hand_checked_denominators():
    diff, rdiff = C.IBin('-', i, j), C.IBin('-', j, i)
    denominators = {
        'i': i, 'j': j, 'k': k, 'i-j': diff, 'j-i': rdiff, '(i-j)^2': C.IPow(diff, two),
        '(i^2)^2': C.IPow(C.IPow(i, two), two), 'i+j': C.IBin('+', i, j),
        'i^n': C.IPow(i, C.Var('n')), 'i^0': C.IPow(i, zero), 'i^-1': C.IPow(i, C.IntLit(-1)),
        'i^1': C.IPow(i, C.IntLit(1)), 'i-0': C.IBin('-', i, zero), '0-i': C.IBin('-', zero, i),
    }
    nonzero_i = {'i', '(i^2)^2', 'i^1', 'i-0', '0-i'}
    unequal_pair = {'i-j', 'j-i', '(i-j)^2'}
    cases = [
        (C.Not(C.Eq(i, zero)), nonzero_i),
        (C.Not(C.Eq(zero, i)), nonzero_i),
        (C.Lt(i, zero), nonzero_i),
        (C.Lt(zero, i), nonzero_i),
        (C.Not(C.Eq(i, j)), unequal_pair),
        (C.Lt(j, i), unequal_pair),
        (C.And(C.Lt(zero, k), C.Not(C.Eq(i, j))), {'k'} | unequal_pair),
        (C.And(C.Eq(i, zero), C.And(C.Lt(zero, i), C.Lt(j, i))), nonzero_i | unequal_pair),
        (C.Eq(i, zero), set()),
        (C.Le(i, zero), set()),
        (C.Not(C.Lt(i, j)), set()),
        (C.Or(C.Lt(i, zero), C.Lt(j, zero)), set()),
    ]
    for condition, expected in cases:
        assert {name for name, d in denominators.items() if keyed(condition, d)} == expected, condition


def directly_guards(condition, denominator):
    """Independent test predicate for syntactic guard implication."""
    pending = [condition]
    while pending:
        condition = pending.pop()
        if isinstance(condition, C.And):
            pending.extend((condition.right, condition.left))
            continue
        if isinstance(condition, C.Not) and isinstance(condition.operand, C.Eq):
            condition = condition.operand
        elif not isinstance(condition, C.Lt):
            continue
        left, right = condition.left, condition.right
        expression = denominator
        while True:
            if (left == expression and right == zero) or (right == expression and left == zero):
                return True
            if isinstance(expression, C.IBin) and expression.op == '-':
                if (expression.left, expression.right) in ((left, right), (right, left)):
                    return True
            if not isinstance(expression, C.IPow) or not isinstance(expression.exp, C.IntLit) or expression.exp.value <= 0:
                break
            expression = expression.base
    return False


def test_guard_keys_agree_with_the_direct_predicate_on_the_corpus():
    """Every condition against every converted Index denominator of each program that checks."""
    checked = 0
    for path in sorted(PROGRAMS.rglob('*.mb')):
        try:
            prog = marble.check_file(path)
        except MarbleError:
            continue
        nodes = list(C.walk(prog.result))
        conditions = [n for n in nodes if isinstance(n, (C.Eq, C.Lt, C.Not, C.And))]
        operands = [f.operand for n in nodes if isinstance(n, C.VBin) and n.op == '/'
                    for f in factors(n.right) if isinstance(f, C.Conv)]
        for c, d in itertools.product(conditions, operands):
            assert keyed(c, d) == directly_guards(c, d), (path, c, d)
            checked += 1
    assert checked > 0


# ---------------------------------------------------------------- subsets into guards

def test_subset_becomes_guard():
    prog = marble.check_file(corpus_path('L20'))
    r = prog.result
    assert isinstance(r, C.Comp)
    assert isinstance(r.row_type, R.Range) and isinstance(r.col_type, R.Range)
    assert isinstance(r.body, C.VBin) and isinstance(r.body.left, C.Bracket)
    row_guard = r.body.left.cond
    assert row_guard == C.Eq(C.Parity(C.Var('i')), C.IntLit(0))
    col_guard = r.body.right.left.cond
    assert col_guard == C.Eq(C.Parity(C.Var('j')), C.IntLit(0))


def test_subset_guards_for_binders():
    prog = chk('param n\nsum c : {x : Range n | x < 2}. [| 1 | i, j : Range 2 |]\n')
    assert isinstance(prog.result, C.MSum) and isinstance(prog.result.body, C.Scale)
    b = body('[| sum k : {x : Range 4 | x < 2}. 1 | i, j : Range 2 |]\n')
    assert isinstance(b, C.VSum) and isinstance(b.body, C.VBin) and isinstance(b.body.left, C.Bracket)
    b = body('[| prod k : {x : Range 4 | x < 2}. 0.5 | i, j : Range 2 |]\n')
    assert isinstance(b, C.VProd) and isinstance(b.body, C.If)
    prog = chk('dsum t : {x : Range 3 | not x == 1}. [| 1 | i, j : Range 2 |]\n')
    assert isinstance(prog.result, C.DSum) and isinstance(prog.result.body, C.Scale)


def test_subset_inside_a_product():
    r = chk('[| 1 | i, j : {x : Range 2 | x == 0} * Range 3 |]\n').result
    assert R.types_equal(r.row_type, marble.type_from_text('Range 2 * Range 3'))
    guard = r.body.left.cond
    assert guard == C.Eq(C.Proj(C.Var('i'), 1), C.IntLit(0))


def test_subset_keeps_the_matrix_size():
    prog = marble.check_file(corpus_path('L20'))
    assert R.types_equal(prog.result_type.out, marble.type_from_text('Qubits n'))


def test_no_subset_survives():
    prog = marble.check_file(corpus_path('L20'))
    for n in C.walk(prog.result):
        for _, t in C.bound_vars(n):
            assert not R.has_subset(t)
