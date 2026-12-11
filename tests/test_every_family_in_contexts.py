"""Every construction family, compiled in every context nobody compiles by hand, failing on any disagreement between a
circuit and its count. A new construction's author adds one program to the FAMILIES table.

Every construction family, compiled in every context nobody had compiled it in.

A construction has a symbolic COUNT of its circuit and a WRITER of it, and the compiler checks at lowering that the
written circuit agrees with the count (an `error.internal`: "The circuit disagrees with the exact count ...", "keeps N
qubits where its lemma counts M"). Five groups each found such disagreements one at a time, always in a context
nobody had compiled: under one or two outer controls, written backwards, on a padded size, with a fresh qubit beside
it. This suite compiles one or two small representative programs of every family (FAMILIES, taken from the route
cases, the coupling and assembly families and the evaluation) in every such context (CONTEXTS), at three or four
sizes (the least, and one where a register is padded, i.e. not a power of two, where the program allows it), with
lowering on and every frontier point written:

  * the compile ends with no internal fault (the outcome is a result or an ordinary refusal), and the circuits
    written agree in T, R, qubits and gates with the report (the compiler's own check; read again here from the
    files);
  * where the context has an exact relation to the matrix alone, it holds: c * M scales the least subnormalization
    by |c| and leaves T, R and qubits at that point unchanged; M' has M's least subnormalization and least T + R.

Each program must REACH its family: the family's name is in a frontier point's realization when the program is
compiled alone (test_each_program_reaches_its_family); a program that does not is replaced. A context the source
language cannot express for a program (a rectangular matrix beside a diagonal of "the same shape") is skipped, with
the reason in `skipped_reason`, never silently. A family with no program that reaches it is listed in UNREACHED.

Every failure here is a finding about the compiler as it is: nothing is skipped or marked to hide one."""
import functools
import json
import re

import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.compiler_errors import is_compiler_fault
from marble_quantum.syntax import core_mlir
from qasm_count import count as qasm_count

try:
    from qasm_count import layout_counts
except ImportError:  # a build whose tests predate it: T and R only are read again from the files
    layout_counts = None

# ---- the programs: (family, name, the needles the realization must contain, declarations, the matrix's expression,
# its rows' and columns' index types (columns None: the same), the sizes, the consts)
# The expression is the matrix M, on its own index names; every context is built from this text alone.
QUBITS = 'Qubits n'
RANGE = 'Range n'


def program(family, name, needles, head, expr, rows, cols, sizes, consts=None):
    return dict(family=family, name=name, needles=needles, head=head, expr=expr, rows=rows, cols=cols or rows,
                sizes=sizes, consts=consts or {})


def at(*values, key='n'):
    return [{key: v} for v in values]


TIGHT = ('param n >= 1\ntable K : Range 2 * Range 2 -> Value = (1,-1,-1,1)\n'
         'def G = [| [i == j.1 + j.2] | i : Range (n + 1), j : Range n * Range 2 |]\n'
         'def D = [| [i.1 == j.1] * K[i.2,j.2] | i,j : Range n * Range 2 |]\n')
PHASES = ('param n >= 2\ntable K : Range 2 * Range 2 -> Value = (1,-1,-1,1)\n'
          'def G = [| [i == (j.1 + j.2) mod n] | i : Range n, j : Range n * Range 2 |]\n'
          'def D = [| [i.1 == j.1] * (if i.1 < 2 then 3 else 1) * K[i.2,j.2] | i,j : Range n * Range 2 |]\n')
CARLEMAN = ('const omega\ntype Q = Range 9\ntable cx : Q -> Index = (1, 0, -1, 0, 1, -1, -1, 1, 0)\n'
            'table cy : Q -> Index = (0, 1, 0, -1, 1, 1, -1, -1, 0)\n'
            'table w  : Q -> Value = (1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36, 4/9)\n'
            'def dot(a, b) = cx[a] * cx[b] + cy[a] * cy[b]\n'
            'def A(a, b) = (1 - omega) * [a == b] + omega * w[a] * (1 + 3 * dot(a, b))\n'
            'def B(a, b, c) = omega * w[a] * (9 * dot(a, b) * dot(a, c) - 3 * dot(b, c))\n')
CARLEMAN_M = ('[| [x.1 == 9 and y.1 == 9] * A(x.2, y.2)\n'
              '   + [x.1 == 9 and y.1 < 9] * B(x.2, y.1, y.2)\n'
              '   + [x.1 < 9 and y.1 < 9] * A(x.1, y.1) * A(x.2, y.2)\n'
              '   | x, y : Range 10 * Q |]')
BLOCKS = ('type D = Range 4\ndef E(r, s) = [| [p == r and q == s] | p, q : Range 2 |]\n'
          'def A = [| [a == b] * sqrt(1 + a) | a, b : D |]\n'
          'def B = [| [a == (b + 1) mod 4] * phase(1, 3) | a, b : D |]\n')
PAULI = 'param n >= 2\nuse pauli(Qubits n)\n'
HUBBARD = ('param L\nconst t, u\ntype Fock = Qubits (2 * L * L)\n'
           'table dx : Range 4 -> Index = (1, -1, 0, 0)\ntable dy : Range 4 -> Index = (0, 0, 1, -1)\n'
           'use pauli(Fock)\ndef mode(s, x, y) = s * L * L + x * L + y\n')

FAMILIES = [
    program('Walsh–Hadamard', 'walsh', ['Walsh–Hadamard⟨'], 'param n >= 1\n',
            '[| (-1)^parity(i & j) | i : Qubits n, j : Qubits n |]', QUBITS, None, at(1, 2, 3, 5)),
    program('anchored', 'pauli hopping', ['anchored⟨'], PAULI,
            'sum t : Range n. (X(t) @ X((t + 1) mod n) + Z(t))', QUBITS, None, at(2, 3, 4, 5)),
    program('characters', 'phase(i j, 2^n)', ['characters⟨'], 'param n >= 1\n',
            '[| phase(i * j, 2^n) | i : Qubits n, j : Qubits n |]', QUBITS, None, at(1, 2, 3, 4)),
    program('tight gather', 'gather of a block diagonal', ['tight gather⟨'], TIGHT, '(G @ D @ G\')',
            'Range (n + 1)', None, at(1, 2, 3, 5)),
    program('classes', 'gather of a block diagonal', ['classes⟨'], TIGHT, '(G @ D @ G\')',
            'Range (n + 1)', None, at(1, 2, 3, 5)),
    program('compression', 'phases of a block diagonal', ['compression⟨'], PHASES, '(G @ D @ G\')',
            'Range n', None, at(2, 3, 5, 6)),
    program('dense', 'a const dense block', ['dense⟨'], 'const c\n',
            '[| [i == j] * c + [i != j] * (1 - c) | i, j : Range 3 |]', 'Range 3', None, [{}], {'c': '-1/2'}),
    program('dense', 'a column pair with a zero column', ['dense⟨'], '',
            '[| ([i == 0] + [i == 1]) * [j == 0] + 0 * ([i == 4] + [i == 5]) * [j == 1] | i, j : Range 8 |]',
            'Range 8', None, [{}]),
    program('diagonal identity', 'identity on Range n', ['diagonal⟨identity⟩|diagonal⟨constant⟩'], 'param n >= 1\n',
            '[| [i == j] | i : Range n, j : Range n |]', RANGE, None, at(1, 2, 3, 5, 6)),
    program('diagonal interval', 'interval below n - 1', ['diagonal⟨interval⟩'], 'param n >= 2\n',
            '[| [i == j] * [i < n - 1] | i : Range n, j : Range n |]', RANGE, None, at(2, 3, 5, 6)),
    program('diagonal comparator', 'rank one beside a comparator', ['diagonal⟨comparator⟩'], 'param n >= 1\n',
            '[| (i + 1) * (j + 1) | i : Range n, j : Range n |]', RANGE, None, at(1, 2, 3, 5)),
    program('diagonal table', 'signed table', ['diagonal⟨table⟩'], 'table w : Range 4 -> Value = (-3, 1, 1/3, 2)\n',
            '[| [i == j] * w[i] | i, j : Range 4 |]', 'Range 4', None, [{}]),
    program('diagonal predicate', 'an or of intervals', ['diagonal⟨predicate⟩'], 'param n >= 3\n',
            '[| [i == j] * [i < n - 1 or i == 1] | i : Range n, j : Range n |]', RANGE, None, at(3, 4, 5, 6)),
    program('diagonal phase', 'phase(i, n)', ['diagonal⟨phase⟩'], 'param n >= 1\n',
            '[| [i == j] * phase(i, n) | i : Range n, j : Range n |]', RANGE, None, at(1, 2, 3, 5)),
    program('diagonal phase polynomial', 'phase(i^2, 8)', ['diagonal⟨phase polynomial⟩'], 'param n >= 1\n',
            '[| [i == j] * phase(i * i, 8) | i : Range n, j : Range n |]', RANGE, None, at(1, 2, 3, 5)),
    program('diagonal bit product', '(1/2)^i', ['diagonal⟨bit product⟩'], 'param n >= 1\n',
            '[| [i == j] * (1/2)^i | i : Range n, j : Range n |]', RANGE, None, at(1, 2, 3, 5)),
    program('diagonal Walsh sum', 'square of a bit sum', ['diagonal⟨Walsh sum⟩'], 'param n >= 1\n',
            '[| [i == j] * ((sum k : Range n. bit(i, k))^2 + 1) | i : Qubits n, j : Qubits n |]', QUBITS, None,
            at(1, 2, 3, 4)),
    program('diagonal interval product', 'two intervals at one cut', ['diagonal⟨interval product⟩'],
            'param b >= 3\n',
            '[| [i == j] * ([j < 4] + 2 * [j >= 4]) * ([j < 4] + 3 * [j >= 4]) | i : Qubits b, j : Qubits b |]',
            'Qubits b', None, at(3, 4, 5, key='b')),
    program('diagonalization', 'Fock torus', ['diagonalization⟨'], 'param L >= 2\ntype Fock = Qubits (L * L)\n'
            'use pauli(Fock)\n', 'sum x,y : Range L. (x + 1) * 0.5 * Z(x * L + y)', 'Fock', None,
            at(2, 3, key='L')),
    program('stars', 'Hubbard torus', ['stars⟨'], HUBBARD,
            '(sum s : Range 2, x, y : Range L, d : Range 4.\n'
            '   (t / 2 * im) * gamma0(mode(s, x, y)) @ gamma1(mode(s, (x + dx[d]) mod L, (y + dy[d]) mod L)))\n'
            '+ (sum x, y : Range L. (u / 4) * Z(mode(0, x, y)) @ Z(mode(1, x, y)))', 'Fock', None,
            at(2, 3, 4, 8, key='L'), {'t': '1', 'u': '4'}),
    program('entry loader', 'rank one of two ranges', ['entry loader⟨'], 'param n >= 1\n',
            '[| (i + 1) * (j + 1) | i : Range n, j : Range n |]', RANGE, None, at(1, 2, 3, 5)),
    program('exclusive shifts', 'a residue permutation', ['exclusive shifts⟨'], 'param n >= 1\n',
            '[| [j mod 2 == 0] * [i == (j + 1) mod 2^n] + [j mod 2 == 1] * [i == (j - 1) mod 2^n] | '
            'i,j : Qubits n |]', QUBITS, None, at(1, 2, 3, 4)),
    program('fourier', 'phase(i j, n)', ['fourier⟨'], 'param n >= 1\n',
            '[| phase(i * j, n) | i : Range n, j : Range n |]', RANGE, None, at(1, 2, 3, 5)),
    program('fused sum', 'orthogonal columns', ['fused sum⟨orthogonal⟩'], '',
            '[| ([i == 0] + im * [i == 1] / 2) * [j == 0] + ([i == 2] + im * [i == 3] / 2) * [j == 1] | '
            'i, j : Range 4 |]', 'Range 4', None, [{}]),
    program('gather', 'a gather by a sum of indices', ['gather⟨'], 'param n >= 3\n',
            '[| [i == j.1+j.2] | i : Range (n+2), j : Range n * Range 3 |]', 'Range (n + 2)', 'Range n * Range 3',
            at(3, 4, 5, 6)),
    program('map with fibres', 'a map onto two values', ['map with fibres⟨'], 'param n >= 1\n',
            '[| [i == j mod 2] | i : Range 2, j : Qubits n |]', 'Range 2', 'Qubits n', at(1, 2, 3, 4)),
    program('map', 'a cyclic shift', ['map⟨'], 'param n >= 1\n',
            '[| [i == (j + 1) mod (2^n)] | i : Qubits n, j : Qubits n |]', QUBITS, None, at(1, 2, 3, 4)),
    program('per-value loader', 'a diagonal read per value', ['per-value loader⟨'], 'param n >= 1\n',
            '[| [i == j] * (1/2)^i | i : Range n, j : Range n |]', RANGE, None, at(1, 2, 3, 5)),
    program('phases', 'phases of a block diagonal', ['phases⟨'], PHASES, '(G @ D @ G\')', 'Range n', None,
            at(2, 3, 5, 6)),
    program('product over bits', 'a product over bits', ['product over bits⟨'], 'param n >= 1\n',
            '[| prod k : Range n. (if bit(i, k) == bit(j, k) then 2 else 1) | i : Qubits n, j : Qubits n |]',
            QUBITS, None, at(1, 2, 3, 4)),
    program('rank one', 'uniform beside the identity', ['rank one⟨'], 'param n >= 1\n',
            '([| (-1)^parity(i & j) | i : Qubits n, j : Qubits n |]) + (im/3) * [| 1 | u : Qubits n, v : Qubits n |]',
            QUBITS, None, at(1, 2, 3, 4)),
    program('symbol', 'a circulant', ['symbol⟨'], 'param n >= 2\n',
            '[| -5/2 * [i == j] + 4/3 * ([i == (j + 1) mod 2^n] + [i == (j - 1) mod 2^n]) '
            '- 1/12 * ([i == (j + 2) mod 2^n] + [i == (j - 2) mod 2^n]) | i,j : Qubits n |]', QUBITS, None,
            at(2, 3, 4)),
    program('blocks', 'irrational and phase blocks', ['blocks⟨'], BLOCKS,
            'E(0, 0) kron A + E(1, 0) kron B + E(1, 1) kron A', 'Range 2 * D', None, [{}]),
    program('coupled', 'Carleman D2Q9, permuted moments', ['coupled⟨'], CARLEMAN, CARLEMAN_M, 'Range 10 * Q', None,
            [{}], {'omega': '1/2'}),
    program('Σ', 'a weighted sum of cyclic shifts', ['Σ⟨'], 'param n >= 1\n',
            'sum t : Range n. (1/2)^t * [| [i == (j + t) mod n] | i : Range n, j : Range n |]', RANGE, None,
            at(1, 2, 3, 5)),
    program('⊕', 'a direct sum of identities', ['⊕'], 'param n >= 1\n',
            'dsum t : Range 3. (t + 1) * [| [i == j] | i,j : Range n |]', 'Range 3 * Range n', None,
            at(1, 2, 3, 5)),
]
# A family of the constructions' headers that no program of the repository reaches in a frontier point (found by
# scanning the route cases, the corpus, the evaluation and the coupling families); a program found for it
# is added to FAMILIES and removed here.
UNREACHED = ('diagonal⟨register⟩', 'fused sum⟨core⟩')


# ---- the contexts: a function from M's text (and the program's index types) to a new program's expression.
# A context returns None where the source language cannot express it for this program; `skipped_reason` says why.

def square(rows, cols):
    return rows == cols


def diag(rows, k):
    return f'[| {k} * [i == j] | i, j : {rows} |]'


def ones(rows, cols):
    return f'[| 1 | i : {rows}, j : {cols} |]'


TWO = '[| [i == j] | i, j : Range 2 |]'


def e_block(r, s):
    return f'[| [p == {r}] * [q == {s}] | p, q : Range 2 |]'


def skipped_reason(name, rows, cols):
    if name in ('plus a diagonal', 'plus three diagonals') and not square(rows, cols):
        return 'a rectangular matrix has no diagonal of its shape to add'
    return None


CONTEXTS = {
    'alone': lambda m, r, c: m,
    'times 3/2': lambda m, r, c: f'(3/2) * {m}',
    'times sqrt 2': lambda m, r, c: f'sqrt(2) * {m}',
    'negated': lambda m, r, c: f'(-1) * {m}',
    'plus a diagonal': lambda m, r, c: f'{m} + {diag(r, 2)}',
    'plus three diagonals': lambda m, r, c: f'{m} + {diag(r, 2)} + {diag(r, 3)} + {diag(r, 5)}',
    'conjugate transpose': lambda m, r, c: f"{m}'",
    'identity kron M': lambda m, r, c: f'({TWO}) kron {m}',
    'M kron identity': lambda m, r, c: f'{m} kron ({TWO})',
    'diagonal @ M': lambda m, r, c: f'{diag(r, 2)} @ {m}',
    'M @ diagonal': lambda m, r, c: f'{m} @ {diag(c, 3)}',
    'block diagonal': lambda m, r, c: f'({e_block(0, 0)}) kron {m} + ({e_block(1, 1)}) kron {ones(r, c)}',
}
SCALES = {'times 3/2': 1.5, 'times sqrt 2': 2 ** 0.5, 'negated': 1.0}


def source_of(case, context):
    m = case['expr'].strip()
    if '\n' in m or ' ' in m:
        m = f'({m})'
    return case['head'] + CONTEXTS[context](m, case['rows'], case['cols']) + '\n'


# ---- the compile, and what is read from it

def compile_source(source, size, consts):
    """(the parsed report, its files, the failure text): the compile with lowering on and every frontier point written.
    The failure text is None for a result, and the diagnostics of an ordinary refusal are returned as 'refused: ...'."""
    core = core_mlir.program(marble.check_source(source))
    raw, files, diagnostics, failed = compiler.compile(core, {k: [str(v)] for k, v in size.items()}, dict(consts),
                                                       False, False, True)
    if failed:
        return None, {}, diagnostics
    return json.loads(raw), dict(files), None


@functools.lru_cache(maxsize=None)
def compiled(source, size, consts):
    return compile_source(source, dict(size), dict(consts))


def key(size):
    return tuple(sorted(size.items()))


def first_line(text):
    lines = [line for line in str(text).strip().splitlines() if line.strip()]
    return lines[0][:300] if lines else ''


def number(field):
    try:
        return int(field['at'][0]) if isinstance(field, dict) else int(field)
    except (TypeError, ValueError):
        return None


def costs_of(point):
    return number(point['t']), number(point['r']), number(point['qubits'])


def check_no_fault(source, size, consts):
    try:
        report, files, failure = compiled(source, key(size), key(consts))
    except Exception as error:  # the front end's refusal or a fault the compile raised
        text = str(error)
        if is_compiler_fault(text):
            pytest.fail(f'{first_line(text)}\n--- program ---\n{source}', pytrace=False)
        pytest.fail(f'the program does not check or compile: {first_line(text)}\n--- program ---\n{source}',
                    pytrace=False)
    if failure is not None:
        if is_compiler_fault(failure):
            pytest.fail(f'{first_line(failure)}\n--- program ---\n{source}', pytrace=False)
        return None, {}  # an ordinary refusal
    for refusal in report.get('refusals', []):
        if is_compiler_fault(json.dumps(refusal, ensure_ascii=False)):
            pytest.fail(f'a fault reported as a refusal: {first_line(json.dumps(refusal, ensure_ascii=False))}',
                        pytrace=False)
    return report, files


def check_written_files(report, files):
    """Every written circuit agrees with the report (T, R, qubits, gates after the passes)."""
    for circuit in report['circuits']:
        if circuit.get('refusal') or circuit.get('notWritten') or circuit['file'] not in files:
            continue
        text = files[circuit['file']]
        t, r = qasm_count(text)
        written = {'t': t, 'r': r}
        if layout_counts is not None:
            gates, qubits, _ = layout_counts(text)
            written.update(qubits=qubits, gates=gates)
        after = circuit['afterPasses']
        for field, value in written.items():
            assert after[field] == value, (f"{circuit['headline']}: the report says {field} {after[field]}, the "
                                           f"file written has {value}")


def grid(only=None):
    out = []
    for case in FAMILIES:
        if only is not None and not only(case):
            continue
        for context in CONTEXTS:
            for size in case['sizes']:
                out.append(pytest.param(case, context, size, id=f"{case['family']}|{case['name']}|{context}|"
                                        f"{','.join(f'{k}={v}' for k, v in size.items()) or 'fixed'}"))
    return out


def alpha_of(point):
    try:
        return float(point['alpha']['decimal'][0])
    except ValueError:
        return None  # 'unknown'


def least_alpha_point(report):
    """The frontier point of least subnormalization (ties: least T + R, then qubits), at the one size compiled; None
    where a point's subnormalization or cost is not a number."""
    points = []
    for point in report['frontier']:
        t, r, q = costs_of(point)
        if alpha_of(point) is None or None in (t, r, q):
            return None
        points.append((alpha_of(point), t + r, q, point))
    return min(points, key=lambda p: p[:3])[3]


def least_cost(report):
    values = [costs_of(p) for p in report['frontier']]
    return None if any(None in v[:2] for v in values) else min(v[0] + v[1] for v in values)


@pytest.mark.parametrize('case, context, size', grid())
def test_a_family_in_a_context_has_no_internal_fault(case, context, size):
    why = skipped_reason(context, case['rows'], case['cols'])
    if why:
        pytest.skip(why)
    source = source_of(case, context)
    report, files = check_no_fault(source, size, case['consts'])
    if report is not None:
        check_written_files(report, files)


# Each a strict expected failure so that a fix shows here: 16 cases.
TRANSPOSE_ALPHA = ('exclusive shifts|a residue permutation|conjugate transpose|n=1',
                   'exclusive shifts|a residue permutation|conjugate transpose|n=2',
                   'exclusive shifts|a residue permutation|conjugate transpose|n=3',
                   'exclusive shifts|a residue permutation|conjugate transpose|n=4',
                   'stars|Hubbard torus|conjugate transpose|L=2', 'stars|Hubbard torus|conjugate transpose|L=8')
TRANSPOSE_COST = ('stars|Hubbard torus|conjugate transpose|L=3', 'fourier|phase(i j, n)|conjugate transpose|n=3',
                  'fourier|phase(i j, n)|conjugate transpose|n=5',
                  'gather|a gather by a sum of indices|conjugate transpose|n=3',
                  'gather|a gather by a sum of indices|conjugate transpose|n=5',
                  'gather|a gather by a sum of indices|conjugate transpose|n=6',
                  'coupled|Carleman D2Q9, permuted moments|conjugate transpose|fixed')
COUPLED_SCALE = ('coupled|Carleman D2Q9, permuted moments|times 3/2|fixed',
                 'coupled|Carleman D2Q9, permuted moments|times sqrt 2|fixed',
                 'coupled|Carleman D2Q9, permuted moments|negated|fixed')


def relation_case(param):
    for ids, reason in ((TRANSPOSE_ALPHA, 'the conjugate transpose is not offered what the matrix is offered: its '
                                          'least subnormalization differs'),
                        (TRANSPOSE_COST, 'the conjugate transpose is not offered what the matrix is offered: its '
                                         'least T+R differs'),
                        (COUPLED_SCALE, 'a scale beside a coupled node does not scale its subnormalization')):
        if param.id in ids:
            return pytest.param(*param.values, id=param.id, marks=pytest.mark.xfail(
                strict=True, raises=AssertionError, reason=reason))
    return param


@pytest.mark.parametrize('case, context, size', [relation_case(p) for p in grid() if p.values[1] in SCALES or p.values[1] == 'conjugate transpose'])
def test_a_context_with_an_exact_relation_to_the_matrix_alone_keeps_it(case, context, size):
    source = source_of(case, context)
    report, _ = check_no_fault(source, size, case['consts'])
    base, _ = check_no_fault(source_of(case, 'alone'), size, case['consts'])
    if report is None or base is None:
        pytest.skip('one of the two is an ordinary refusal here: nothing to compare')
    want, got = least_alpha_point(base), least_alpha_point(report)
    if want is None or got is None:
        pytest.skip('the least subnormalization or a cost is not a number here (unknown)')
    if context == 'conjugate transpose':
        assert alpha_of(got) == pytest.approx(alpha_of(want), rel=1e-7), (
            f'the conjugate transpose changed the least subnormalization: {alpha_of(want)} alone, '
            f'{alpha_of(got)} transposed')
        assert least_cost(report) == least_cost(base), (
            f'the conjugate transpose changed the least T + R: {least_cost(base)} alone, {least_cost(report)} transposed')
    else:
        assert alpha_of(got) == pytest.approx(SCALES[context] * alpha_of(want), rel=1e-7), (
            f'the scale did not scale alpha: {alpha_of(want)} alone, {alpha_of(got)} {context}')
        assert costs_of(got) == costs_of(want), (
            f'T, R, qubits at the least-alpha point changed: {costs_of(want)} alone, {costs_of(got)} {context}')


@pytest.mark.parametrize('case', [pytest.param(c, id=f"{c['family']}|{c['name']}") for c in FAMILIES])
def test_each_program_reaches_its_family(case):
    seen = []
    for size in case['sizes']:
        try:
            report, _, failure = compiled(source_of(case, 'alone'), key(size), key(case['consts']))
        except Exception as error:
            pytest.fail(f'does not compile at {size}: {first_line(error)}', pytrace=False)
        if report is None:
            seen.append(f'{size}: {first_line(failure)}')
            continue
        if any(all(any(n in point['realization'] for n in needle.split('|')) for needle in case['needles'])
               for point in report['frontier']):
            return
        seen.append(f"{size}: {report['frontier'][0]['realization'][:100]}")
    pytest.fail(f"no frontier point has {case['needles']}: " + '; '.join(seen), pytrace=False)


def test_the_contexts_cover_what_the_suite_promises():
    assert len(CONTEXTS) == 12
    assert {c['family'] for c in FAMILIES} >= {'Walsh–Hadamard', 'anchored', 'dense', 'coupled', 'blocks'}
    assert all(c['sizes'] for c in FAMILIES)


FAULT = ('<marble>:9:5: error: error.internal: MARBLE found a compiler fault during checking circuit counts. '
         'The circuit disagrees with the exact count: T 4, R 0, qubits 3, gates 5 written; T 8 counted')


def test_a_compiler_fault_fails_a_case(monkeypatch):
    """The check itself: a fault in the compile's text, or a fault the compile raised, is a failure that shows its
    message; an ordinary refusal is not."""
    case = FAMILIES[0]
    monkeypatch.setitem(globals(), 'compiled', lambda *_: (None, {}, FAULT))
    with pytest.raises(pytest.fail.Exception, match='error.internal'):
        check_no_fault(source_of(case, 'alone'), case['sizes'][0], case['consts'])

    def raises(*_):
        raise RuntimeError(FAULT)
    monkeypatch.setitem(globals(), 'compiled', raises)
    with pytest.raises(pytest.fail.Exception, match='error.internal'):
        check_no_fault(source_of(case, 'alone'), case['sizes'][0], case['consts'])
    monkeypatch.setitem(globals(), 'compiled',
                        lambda *_: (None, {}, '<marble>:1:1: error: refused: out of a resource budget'))
    assert check_no_fault(source_of(case, 'alone'), case['sizes'][0], case['consts']) == (None, {})
