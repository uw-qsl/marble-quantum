"""A library used at two types is two instances, unless the two are one type: two uses share an instance only if their
type arguments hold the same values of one base type (marble.types.written_types decides it as far as their text
does: names of variables, the sides of an equation, the order, grouping and repetition of guards joined by `and` or by
`or`). The libraries
are tests/fault_cases/restricted.mb (the identity and the all-ones matrix on the values of a type T, 0 outside a
subset) and forwarded.mb (the same, through a use of restricted inside a library).

Each case uses a library at two types, under two qualifiers, and adds, multiplies or takes the Kronecker product of
the two uses' matrices, and then:

- its denotation, and every member of its frontier with every circuit written (tests/frontier_soundness.py), is the
  matrix derived here from the values each type holds;
- expansion made one instance of each library for one type, two for two (counted on the expander);
- the same uses without qualifiers bring each name in once for one type, and are refused for two (a name declared
  twice);
- comparing the two types takes work linear in their size: the lines the comparison runs (written_types.py and what
  it calls in the type checker, subsets.py, syntax/core.py and syntax/tree.py) are counted for types of sizes doubling,
  and each step's count at most doubles the step before (a quadratic term would quadruple it), for a guard that is a
  shared term of growing depth, joins that share their prefixes under the other join (and its dual), guards joined in
  either order, nested subsets in either order, nested subsets each guarded by a join that shares its prefix with the
  others, and sums nested around a constant.

Pairs of guards joined by `and` and `or` are also generated: one regrouped, reordered and repeated as the other (one
type), and the same with one comparison changed so that the values differ (two types).

A definition is instantiated once per list of arguments, compared as written: two arguments that reach a guard or a size
are two bodies."""
from __future__ import annotations

import itertools
import random
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pytest

import frontier_soundness as F  # first: MARBLE_NATIVE, via native_override
import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError, Sources
from marble_quantum.expand.defs import Expander
from marble_quantum.syntax.parser import parse_program
from marble_quantum.types import written_types

LIBRARIES = (F.ROOT / 'tests' / 'fault_cases',)
W_ENTRIES = (1, 0, 0, 1)  # the table w of every case
HEADER = f'param n, m\ntable w : Range 4 -> Index = {W_ENTRIES}\n'
SIZES = {'n': 1, 'm': 3}  # every case is checked here: x < n holds {0}, x < m holds {0, 1, 2}


@dataclass(frozen=True)
class TypeArgument:
    """A type argument as written, the extents of its base type's axes, and which values of the base it holds (a
    value is an int on one axis, a tuple on several)."""
    text: str
    extents: tuple[int, ...]
    holds: Callable[[object], bool] = lambda value: True

    def values(self) -> list:
        tuples = list(itertools.product(*(range(e) for e in self.extents)))
        return [v[0] for v in tuples] if len(self.extents) == 1 else tuples

    def mask(self) -> np.ndarray:
        return np.array([1.0 if self.holds(v) else 0.0 for v in self.values()])


ZERO_OF_2 = TypeArgument('{x : Range 2 | x == 0}', (2,), lambda v: v == 0)
ONE_OF_2 = TypeArgument('{x : Range 2 | x == 1}', (2,), lambda v: v == 1)
LOW_OF_4 = TypeArgument('{x : Range 4 | x < 2}', (4,), lambda v: v < 2)
HIGH_OF_4 = TypeArgument('{x : Range 4 | x >= 2}', (4,), lambda v: v >= 2)
BELOW_N = TypeArgument('{x : Range 4 | x < n}', (4,), lambda v: v < SIZES['n'])
BELOW_M = TypeArgument('{x : Range 4 | x < m}', (4,), lambda v: v < SIZES['m'])
BELOW_N_PLUS_1 = TypeArgument('{x : Range 4 | x < n + 1}', (4,), lambda v: v < SIZES['n'] + 1)
FIRST_ZERO = TypeArgument('{x : Range 2 | x == 0} * Range 2', (2, 2), lambda v: v[0] == 0)
SECOND_ZERO = TypeArgument('Range 2 * {x : Range 2 | x == 0}', (2, 2), lambda v: v[1] == 0)
ZERO_ONE = TypeArgument('{x : Range 2 | x == 0} * {y : Range 2 | y == 1}', (2, 2), lambda v: v == (0, 1))
ONE_ZERO = TypeArgument('{x : Range 2 | x == 1} * {y : Range 2 | y == 0}', (2, 2), lambda v: v == (1, 0))
FIRST_PROJECTED_ZERO = TypeArgument('{z : Range 2 * Range 2 | z.1 == 0}', (2, 2), lambda v: v[0] == 0)
SECOND_PROJECTED_ZERO = TypeArgument('{z : Range 2 * Range 2 | z.2 == 0}', (2, 2), lambda v: v[1] == 0)
W_IS_ONE = TypeArgument('{x : Range 4 | w[x] == 1}', (4,), lambda v: W_ENTRIES[v] == 1)
W_IS_ZERO = TypeArgument('{x : Range 4 | w[x] == 0}', (4,), lambda v: W_ENTRIES[v] == 0)
BETWEEN_0_AND_3 = TypeArgument('{y : {x : Range 4 | x < 3} | y > 0}', (4,), lambda v: 0 < v < 3)
EVERY_VALUE_OF_2 = TypeArgument('Range 2', (2,))

# Two types, each pair with what it is: 'two' types (two instances), or 'one' type written two ways (one instance).
PAIRS = {
    'a guard': (ZERO_OF_2, ONE_OF_2, 'two'),
    'a guard and its complement': (LOW_OF_4, HIGH_OF_4, 'two'),
    'a parameter in a guard': (BELOW_N, BELOW_M, 'two'),
    'a parameter plus one in a guard': (BELOW_N, BELOW_N_PLUS_1, 'two'),
    'the factor a guard is on': (FIRST_ZERO, SECOND_ZERO, 'two'),
    'two guards swapped between factors': (ZERO_ONE, ONE_ZERO, 'two'),
    'the component a guard reads': (FIRST_PROJECTED_ZERO, SECOND_PROJECTED_ZERO, 'two'),
    'a guard that looks up a table': (W_IS_ONE, W_IS_ZERO, 'two'),
    'a bound': (EVERY_VALUE_OF_2, TypeArgument('Range 3', (3,)), 'two'),
    'the bound under a guard': (TypeArgument('{x : Range 3 | x < 2}', (3,), lambda v: v < 2), LOW_OF_4, 'two'),
    'the inner of two nested guards': (TypeArgument('{y : {x : Range 4 | x == 0} | y < 3}', (4,), lambda v: v == 0),
                                       TypeArgument('{y : {x : Range 4 | x == 1} | y < 3}', (4,), lambda v: v == 1),
                                       'two'),
    'a variable a sum binds, named as the guard\'s': (
        TypeArgument('{x : Range 2 | (sum y : Range 2. x) == 0}', (2,), lambda v: 2 * v == 0),
        TypeArgument('{y : Range 2 | (sum x : Range 2. x) == 1}', (2,), lambda v: True), 'two'),
    'a subset and its base': (ZERO_OF_2, EVERY_VALUE_OF_2, 'two'),
    'a range as qubits': (TypeArgument('Range 4', (4,)), TypeArgument('Qubits 2', (4,)), 'one'),
    "a guard's variable renamed": (ZERO_OF_2, TypeArgument('{y : Range 2 | y == 0}', (2,), lambda v: v == 0), 'one'),
    'the base as qubits': (ZERO_OF_2, TypeArgument('{x : Qubits 1 | x == 0}', (2,), lambda v: v == 0), 'one'),
    'the bound as a product': (LOW_OF_4, TypeArgument('{x : Range (2 * 2) | x < 2}', (4,), lambda v: v < 2), 'one'),
    'a variable a sum binds, renamed': (
        TypeArgument('{x : Range 2 | x == (sum k : Range 2. k)}', (2,), lambda v: v == 1),
        TypeArgument('{x : Range 2 | x == (sum l : Range 2. l)}', (2,), lambda v: v == 1), 'one'),
    "the guard's variable renamed inside a nested subset": (
        TypeArgument('{x : Range 2 | (sum k : {z : Range 2 | z == x}. 1) == 1}', (2,)),
        TypeArgument('{y : Range 2 | (sum k : {z : Range 2 | z == y}. 1) == 1}', (2,)), 'one'),
    "an equation's sides swapped": (ZERO_OF_2, TypeArgument('{x : Range 2 | 0 == x}', (2,), lambda v: v == 0), 'one'),
    'two nested guards in either order': (BETWEEN_0_AND_3, TypeArgument('{y : {x : Range 4 | x > 0} | y < 3}', (4,),
                                                                        lambda v: 0 < v < 3), 'one'),
    'two nested guards and one guard of both': (BETWEEN_0_AND_3, TypeArgument('{x : Range 4 | x < 3 and 0 < x}', (4,),
                                                                              lambda v: 0 < v < 3), 'one'),
    'a guard that always holds': (TypeArgument('{x : Range 2 | x == x}', (2,)), EVERY_VALUE_OF_2, 'one'),
    'a guard on a factor and on the product': (FIRST_ZERO, FIRST_PROJECTED_ZERO, 'one'),
    'a table read under a renamed variable': (
        W_IS_ONE, TypeArgument('{y : Range 4 | w[y] == 1}', (4,), lambda v: W_ENTRIES[v] == 1), 'one'),
    'the bound under a table guard as a product': (
        W_IS_ONE, TypeArgument('{x : Range (2 * 2) | w[x] == 1}', (4,), lambda v: W_ENTRIES[v] == 1), 'one'),
    'one bound, written by arithmetic (not shown to be one type)': (
        LOW_OF_4, TypeArgument('{x : Range 4 | x <= 1}', (4,), lambda v: v <= 1), 'two'),
    'a join repeated under the other join': (
        TypeArgument('{x : Range 4 | ((x < 3 and 0 < x) or (x < 3 and 0 < x)) and x < 2}', (4,), lambda v: 0 < v < 2),
        TypeArgument('{x : Range 4 | x < 3 and 0 < x and x < 2}', (4,), lambda v: 0 < v < 2), 'one'),
    'a join repeated under the other join, and and or exchanged': (
        TypeArgument('{x : Range 4 | ((x == 0 or x == 1) and (x == 0 or x == 1)) or x == 2}', (4,), lambda v: v < 3),
        TypeArgument('{x : Range 4 | x == 0 or x == 1 or x == 2}', (4,), lambda v: v < 3), 'one'),
}
OPERATORS = {'+': lambda a, b: a + b, '@': lambda a, b: a @ b, 'kron': np.kron}
MATRICES = {'Identity': lambda mask: np.diag(mask), 'Ones': lambda mask: np.outer(mask, mask)}
# The comparisons of x in Range 4 that the generated guards join, each with which values it holds.
COMPARISONS = {'x < 3': lambda v: v < 3, '0 < x': lambda v: 0 < v, 'x < 2': lambda v: v < 2, 'x == 0': lambda v: v == 0,
               'x == 3': lambda v: v == 3}
GENERATED = 6           # pairs of each kind generated
DOUBLING = (8, 16, 32, 64)  # the sizes of the types whose comparison's work is counted


def drawn_guard(rng: random.Random, depth: int, top: bool = False):
    """A guard: a comparison, or two to three guards joined by `and` or `or` (always at the top), as (operation,
    parts) or a text."""
    if depth == 0 or (not top and rng.random() < 0.3):
        return rng.choice(sorted(COMPARISONS))
    return rng.choice(('and', 'or')), [drawn_guard(rng, depth - 1) for _ in range(rng.randint(2, 3))]


def regrouped(guard, rng: random.Random):
    """The same guard by the order, grouping and repetition of what `and` and `or` join: its joins flattened,
    shuffled, a part sometimes repeated, regrouped in pairs, and a part sometimes repeated under the other join
    (`(g or g)` within an `and`)."""
    if isinstance(guard, str):
        if rng.random() < 0.3:
            return rng.choice(('and', 'or')), [guard, guard]
        return guard
    operation, parts = guard
    flat = []
    for part in parts:
        flat.extend(part[1] if not isinstance(part, str) and part[0] == operation else [part])
    flat = [regrouped(part, rng) for part in flat]
    if rng.random() < 0.5:
        flat.append(rng.choice(flat))
    rng.shuffle(flat)
    while len(flat) > 2:
        k = rng.randrange(len(flat) - 1)
        flat[k:k + 2] = [(operation, flat[k:k + 2])]
    out = (operation, flat)
    if rng.random() < 0.3:
        out = ('or' if operation == 'and' else 'and'), [out, out]
    return out


def guard_text(guard) -> str:
    if isinstance(guard, str):
        return guard
    return '(' + f' {guard[0]} '.join(guard_text(part) for part in guard[1]) + ')'


def guard_holds(guard, value: int) -> bool:
    if isinstance(guard, str):
        return COMPARISONS[guard](value)
    holds = [guard_holds(part, value) for part in guard[1]]
    return all(holds) if guard[0] == 'and' else any(holds)


def changed(guard, rng: random.Random):
    """The guard with one comparison replaced by another."""
    if isinstance(guard, str):
        return rng.choice([c for c in sorted(COMPARISONS) if c != guard])
    k = rng.randrange(len(guard[1]))
    return guard[0], [changed(part, rng) if i == k else part for i, part in enumerate(guard[1])]


def generated_pairs() -> dict:
    """GENERATED pairs of one type (a guard and the same regrouped) and GENERATED of two (with a comparison changed
    so that the values differ), of guards that hold some value but not every one."""
    rng, out, made = random.Random(20261117), {}, Counter()
    while min(made['one'], made['two']) < GENERATED:
        guard = drawn_guard(rng, 3, top=True)
        values = {v for v in range(4) if guard_holds(guard, v)}
        if not 0 < len(values) < 4:
            continue
        other = regrouped(guard, rng)
        kind = 'one'
        if made['one'] >= GENERATED:
            other, kind = changed(other, rng), 'two'
            if {v for v in range(4) if guard_holds(other, v)} in (values, set(), set(range(4))):
                continue
        if made[kind] >= GENERATED:
            continue
        made[kind] += 1
        first, second = (TypeArgument(f'{{x : Range 4 | {guard_text(g)}}}', (4,),
                                      lambda v, g=g: guard_holds(g, v)) for g in (guard, other))
        out[f'generated {kind} {made[kind]}'] = (first, second, kind)
    return out


PAIRS.update(generated_pairs())


def cases():
    for pair, (first, second, kind) in PAIRS.items():
        same_base = first.extents == second.extents
        for op in OPERATORS:
            if op != 'kron' and not same_base:
                continue
            for matrix in MATRICES:
                for library in ('restricted', 'forwarded') if op == '+' else ('restricted',):
                    yield pytest.param(first, second, kind, op, matrix, library,
                                       id=f'{pair}, {matrix} {op} {matrix}, {library}')


def program(first: TypeArgument, second: TypeArgument, op: str, matrix: str, library: str) -> str:
    return (f'{HEADER}use {library}({first.text}) as first\nuse {library}({second.text}) as second\n'
            f'first.{matrix} {op} second.{matrix}\n')


def by_hand(first: TypeArgument, second: TypeArgument, op: str, matrix: str) -> np.ndarray:
    return OPERATORS[op](MATRICES[matrix](first.mask()), MATRICES[matrix](second.mask())).astype(complex)


def instances(text: str) -> Counter:
    """How many instances expansion made of each library, by the library's name."""
    sources = Sources()
    sources.add('<program>', text)
    expander = Expander(sources, None, LIBRARIES)
    program = parse_program(text, '<program>')
    expander.note_names(program.names_written)
    expander.run(program, '<program>')
    return Counter(Path(key).stem for key, _, _ in expander.instances)


def assert_every_result_is(text: str, want: np.ndarray, point: dict) -> None:
    """The denotation, every member of the frontier and every circuit written is `want`, at `point` and the sizes the
    program gives."""
    prog = marble.check_source(text, lib_dirs=LIBRARIES)
    observed = F.check_at(prog, {**prog.given_values(), **point}, {}, want)
    assert observed.status == 'compiled' and observed.compared, (observed.status, observed.message)
    assert not observed.findings, '\n'.join(f'{f.kind}: {f.member}: {f.detail}' for f in observed.findings)
    assert not observed.unchecked, '\n'.join(f'{u.what}: {u.why}' for u in observed.unchecked)


@pytest.mark.parametrize('first, second, kind, op, matrix, library', list(cases()))
def test_a_library_at_two_types_gives_each_use_the_matrix_of_its_type(first, second, kind, op, matrix, library):
    text = program(first, second, op, matrix, library)
    assert_every_result_is(text, by_hand(first, second, op, matrix), SIZES)
    per_type = 1 if kind == 'one' else 2
    assert instances(text) == Counter({library: per_type, 'restricted': per_type})


@pytest.mark.parametrize('pair', list(PAIRS))
def test_a_library_at_two_types_without_qualifiers_brings_its_names_in_once_per_type(pair):
    first, second, kind = PAIRS[pair]
    text = f'{HEADER}use restricted({first.text})\nuse restricted({second.text})\nIdentity\n'
    if kind == 'one':
        assert instances(text) == Counter({'restricted': 1})
        assert_every_result_is(text, np.diag(first.mask()).astype(complex), SIZES)
    else:
        with pytest.raises(MarbleError) as refused:
            instances(text)
        assert refused.value.message == ('`Identity` is declared twice: this `use` brings it in again, from library '
                                         '`restricted` at type arguments not shown to be one type with the first '
                                         'use\'s')
        assert any('use restricted(...) as q' in note and 'write the two type arguments alike' in note
                   for note in refused.value.notes), refused.value.notes


# The files of the comparison's path: the comparison, the type checker that reads the types alone, the guards of
# subsets, and the core terms and their traversals.
COMPARISON_PATH = tuple(str(Path(written_types.__file__).parent / name)
                        for name in ('written_types.py', 'check.py', 'leaves.py', 'operators.py', 'binders.py',
                                     'subsets.py', 'rtypes.py')) + \
    tuple(str(Path(written_types.__file__).parent.parent / 'syntax' / name) for name in ('core.py', 'tree.py'))


def lines_run(work) -> int:
    """The lines of COMPARISON_PATH that `work()` runs, each time it runs one: the comparison's work, counted where it
    is done (a loop over a set's members counts each member)."""
    count = 0

    def in_path(frame, event, arg):
        return counted if frame.f_code.co_filename in COMPARISON_PATH else None

    def counted(frame, event, arg):
        nonlocal count
        count += event == 'line'
        return counted
    sys.settrace(in_path)
    try:
        work()
    finally:
        sys.settrace(None)
    return count


def doubled(depth: int) -> str:
    """x added to itself through `depth` uses of `twice`: one term of depth `depth`, each level used twice."""
    return 'twice(' * depth + 'x' + ')' * depth


def guards_joined(count: int, reverse: bool) -> str:
    """`count` guards joined by `and`, in order or reversed."""
    guards = [f'not x == {k}' for k in range(count)]
    return ' and '.join(reversed(guards) if reverse else guards)


def prefixes(count: int, inner: str, outer: str) -> str:
    """Definitions p1 ... p<count>, each the one before joined by `inner` with one more comparison, and `joined`, all
    of them joined by `outer`: joins that share their prefixes."""
    lines = ['def p0(v) = v == 0'] + [f'def p{k}(v) = p{k - 1}(v) {inner} v == {k}' for k in range(1, count + 1)]
    return '\n'.join(lines + ['def joined(v) = ' + f' {outer} '.join(f'p{k}(v)' for k in range(1, count + 1))]) + '\n'


def nested(count: int, reverse: bool) -> str:
    """Subsets nested `count` deep, each with a guard of its own, in order or reversed."""
    order = list(range(count))
    text = 'Range 4'
    for k in reversed(order) if reverse else order:
        text = f'{{y{k} : {text} | not y{k} == {k}}}'
    return text


def guarded_by_prefixes(count: int, variable: str) -> str:
    """Subsets nested `count` deep, the k-th guarded by p<k>, the joins of prefixes()'s shape on a parameter."""
    text = 'Range 2'
    for k in range(1, count + 1):
        text = f'{{{variable} : {text} | p{k}}}'
    return text


def sums_around_zero(count: int, variable: str) -> str:
    """A subset whose guard compares with 0 the constant 0 summed `count` times over Range 1, the sums' variables named
    by `variable`."""
    text = '0'
    for k in range(count):
        text = f'(sum {variable}{k} : Range 1. {text})'
    return f'{{x : Range 2 | {text} == 0}}'


def pair_of_size(family: str, size: int) -> tuple[str, str, str]:
    """(definitions, the first type, the second type) of a family at a size: two types that are one type."""
    if family == 'a shared guard written alike':
        return 'def twice(v) = v + v\n', f'{{x : Range 2 | {doubled(size)} == 0}}', \
            f'{{x : Range 2 | {doubled(size)} == 0}}'
    if family == "a shared guard, its equation's sides swapped":
        return 'def twice(v) = v + v\n', f'{{x : Range 2 | {doubled(size)} == 0}}', \
            f'{{x : Range 2 | 0 == {doubled(size)}}}'
    if family == 'guards joined in either order':
        return '', f'{{x : Range 2 | {guards_joined(size, False)}}}', f'{{x : Range 2 | {guards_joined(size, True)}}}'
    if family == 'joins of and sharing their prefixes, joined by or':
        return prefixes(size, 'and', 'or'), '{x : Range 2 | joined(x)}', '{y : Range 2 | joined(y)}'
    if family == 'joins of or sharing their prefixes, joined by and':
        return prefixes(size, 'or', 'and'), '{x : Range 2 | joined(x)}', '{y : Range 2 | joined(y)}'
    if family == 'nested subsets guarded by joins sharing their prefixes':
        definitions = 'param n\ndef p0 = n == 0\n' + ''.join(f'def p{k} = p{k - 1} and not n == {k}\n'
                                                            for k in range(1, size + 1))
        return definitions, guarded_by_prefixes(size, 'x'), guarded_by_prefixes(size, 'y')
    if family == 'sums nested around a constant':
        return '', sums_around_zero(size, 'a'), sums_around_zero(size, 'b')
    return '', nested(size, False), nested(size, True)


FAMILIES = ('a shared guard written alike', "a shared guard, its equation's sides swapped",
            'guards joined in either order', 'joins of and sharing their prefixes, joined by or',
            'joins of or sharing their prefixes, joined by and', 'nested subsets in either order',
            'nested subsets guarded by joins sharing their prefixes', 'sums nested around a constant')


@pytest.mark.parametrize('family', FAMILIES)
def test_comparing_two_types_takes_work_linear_in_their_size(family, monkeypatch):
    """Two uses of a library, under qualifiers, at two types that are one type, of sizes doubling: one instance each
    time, and the lines the comparison runs grow by at most twice as much at each doubling as at the one before, which
    a linear count meets and any quadratic term breaks."""
    work = []
    compare = written_types.are_one_type

    def counted(a, b, tables):
        verdict = []
        work.append(lines_run(lambda: verdict.append(compare(a, b, tables))))
        return verdict[0]
    definitions, first, second = pair_of_size(family, 2)  # the caches of a first run, not counted
    instances(f'{definitions}use restricted({first}) as first\nuse restricted({second}) as second\nfirst.Identity\n')
    monkeypatch.setattr(written_types, 'are_one_type', counted)
    for size in DOUBLING:
        definitions, first, second = pair_of_size(family, size)
        text = f'{definitions}use restricted({first}) as first\nuse restricted({second}) as second\n' \
               'first.Identity + second.Identity\n'
        assert instances(text) == Counter({'restricted': 1}), size
    steps = [b - a for a, b in zip(work, work[1:])]
    assert len(work) == len(DOUBLING) and all(later <= 2 * earlier for earlier, later in zip(steps, steps[1:])), \
        (dict(zip(DOUBLING, work)), steps)


def test_a_definition_at_two_arguments_that_reach_a_guard_is_two_bodies():
    text = 'def Ones(c) = [| 1 | i, j : {x : Range 4 | x < c} |]\nOnes(1) + Ones(3)\n'
    low, high = (np.array([1.0 if v < c else 0.0 for v in range(4)]) for c in (1, 3))
    assert_every_result_is(text, (np.outer(low, low) + np.outer(high, high)).astype(complex), {})


def test_a_definition_at_two_arguments_that_reach_a_size_is_two_parameters():
    text = 'def Ones(N) = [| 1 | i, j : Range N |]\nOnes(2) kron Ones(3)\n'
    assert_every_result_is(text, np.ones((6, 6), dtype=complex), {})
