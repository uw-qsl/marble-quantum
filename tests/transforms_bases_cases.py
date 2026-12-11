"""The generated programs of the transforms-bases group's constructions (characters, Z_N, circulant symbol, dense,
fused core, fused sum, compression): each family's programs at a few sizes, so that the circuits written through the
vocabulary's verbs (CircuitWords.h, StepFormsTransformsBases.cpp) can be held to the circuits the earlier writers made.
`snapshot_of` records, for each program, every circuit the compiler writes (its counts and a digest of its counted and
its unitary file) and every field of each frontier point (realization, α, counts and qubits as formulas and at the
sizes, the certificate's bounds: one digest each, formulas by their values at the sizes, a formula printed without
values read as a formula). The base tree's records are in
programs/transforms-bases/base.json (tools: capture_transforms_bases.py); the test compares them value for value."""
import hashlib
import json
import re

import sympy
from sympy.parsing.sympy_parser import parse_expr

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import shared_text
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir


def cases():
    """(family, name, program text, parameters at which it is compiled)."""
    out = []
    # characters: phase(a x y, 2^n) on Qubits n, the twist's factors of two and signs
    for a in (1, -1, 3, 6, 12):
        out.append(('characters', f'qft a={a}', f'param n >= 1\n[| phase({a} * i * j, 2^n) | i, j : Qubits n |]',
                    [{'n': n} for n in (1, 2, 3, 5)]))
    # the first K columns / rows of the transform (the narrower side's postselected padding)
    out.append(('characters', 'qft narrow columns',
                'param n >= 2\n[| phase(i * j, 2^n) | i : Range (2^n), j : Range (2^n - 1) |]', [{'n': n} for n in (2, 3, 4)]))
    out.append(('characters', 'qft narrow rows',
                'param n >= 2\n[| phase(i * j, 2^n) | i : Range (2^n - 1), j : Range (2^n) |]', [{'n': n} for n in (2, 3, 4)]))
    # Z_N: any other modulus, units, sharing a factor of two, the adjoint
    for a in (1, -1, 2, 5):
        out.append(('fourier', f'z_n a={a}', f'param N >= 2\n[| phase({a} * i * j, N) | i, j : Range N |]',
                    [{'N': n} for n in (3, 5, 6, 7, 12)]))
    # Z_N's narrower sides (the first K columns or rows), at moduli odd, even and a power of two at the size
    for name, text in (('z_n narrow columns', '[| phase(i * j, N) | i : Range N, j : Range (N - 1) |]'),
                       ('z_n narrow rows', '[| phase(-(i * j), N) | i : Range (N - 1), j : Range N |]'),
                       ('z_n narrower rows', '[| phase(i * j, N) | i : Range (N - 2), j : Range N |]')):
        out.append(('fourier', name, f'param N >= 3\n{text}', [{'N': n} for n in (3, 4, 5, 6, 7, 8)]))
    # the circulant symbol: a periodic stencil on Range 2^n
    for name, body in (('three-point', '2 * [i == j] - [i == (j + 1) mod 2^n] - [i == (j + 2^n - 1) mod 2^n]'),
                       ('shifted', '[i == (j + 3) mod 2^n] + 2 * [i == (j + 1) mod 2^n]'),
                       ('five-point', '6 * [i == j] - 4 * [i == (j + 1) mod 2^n] + [i == (j + 2) mod 2^n]'
                                      ' - 4 * [i == (j + 2^n - 1) mod 2^n] + [i == (j + 2^n - 2) mod 2^n]')):
        out.append(('symbol', name, f'param n >= 2\n[| {body} | i, j : Range (2^n) |]', [{'n': n} for n in (2, 3, 4)]))
    # stencils whose symbol resolves: the lowest power of the shift zero or not, one to three terms, and a fixed size
    for name, body in (('one and two', '[i == (j + 1) mod 2^n] + 2 * [i == (j + 2) mod 2^n]'),
                       ('identity and shift', '[i == j] + [i == (j + 1) mod 2^n]'),
                       ('three shifts', '[i == j] + [i == (j + 1) mod 2^n] + [i == (j + 3) mod 2^n]'),
                       ('doubled identity', '2 * [i == j] + [i == (j + 1) mod 2^n]'),
                       ('far shift', '[i == (j + 1) mod 2^n] + 3 * [i == (j + 4) mod 2^n]')):
        out.append(('symbol', name, f'param n >= 2\n[| {body} | i, j : Range (2^n) |]', [{'n': n} for n in (2, 3, 4)]))
    for size, body in ((8, '[i == (j + 1) mod 8] + 2 * [i == (j + 3) mod 8]'),
                       (16, '[i == (j + 1) mod 16] + 2 * [i == (j + 3) mod 16] + [i == (j + 5) mod 16]')):
        out.append(('symbol', f'fixed {size}', f'[| {body} | i, j : Range {size} |]', [{}]))
    # dense: small blocks of fixed rationals (rectangular, padded, and one that needs the complex phases)
    for name, shape, entry in (('square 3', '3, 3', '(3 * i + j + 1) / 7'), ('wide', '2, 5', '(i + 2 * j + 1) / 5'),
                               ('tall', '5, 2', '(2 * i + j + 1) / 5'), ('padded 6', '6, 6', '(i * j + i + 2) / 9')):
        rows, cols = shape.split(', ')
        out.append(('dense', name, f'[| {entry} | i : Range {rows}, j : Range {cols} |]', [{}]))
    # fused sums of rank-one summands (fused core / fused sum), by the number of summands
    for m in (2, 3, 4):
        text = ' + '.join(f'[| {k + 1} * [i < {k % 7 + 1}] * (j + {k}) | i, j : Range 8 |]' for k in range(1, m + 1))
        out.append(('fused', f'{m} summands', text + '\n', [{}]))
    out.append(('fused', '5 summands',
                ' + '.join(f'[| {k + 1} * [i < {k % 7 + 1}] * (j + {k}) | i, j : Range 8 |]' for k in range(1, 6)) + '\n',
                [{}]))
    for r in (5, 7):
        out.append(('fused', f'dense ij {r}', f'[| (i * j + 1) / 7 | i : Range {r}, j : Range {r} |]', [{}]))
    # orthogonal sums: blocks on disjoint rows and columns, by their sizes and number
    for a, b in ((2, 3), (3, 2), (1, 4), (2, 2)):
        out.append(('orthogonal', f'two blocks {a} and {b}',
                    f'[| 2 * [i < {a}] * [j < {a}] | i, j : Range 8 |] + [| 3 * [i >= {8 - b}] * [j >= {8 - b}] | i, j : Range 8 |]\n',
                    [{}]))
    out.append(('orthogonal', 'three blocks',
                '[| 2 * [i < 2] * [j < 2] | i, j : Range 8 |] + [| 3 * [i >= 2] * [i < 5] * [j >= 2] * [j < 5] | i, j : Range 8 |]'
                ' + [| 5 * [i >= 5] * [j >= 5] | i, j : Range 8 |]\n', [{}]))
    out.append(('fused', 'orthogonal',
                '[| 2 * [i < 3] * [j < 3] | i, j : Range 8 |] + [| 3 * [i >= 5] * [j >= 5] | i, j : Range 8 |]\n', [{}]))
    # compression: blocks on orthogonal sectors and a scalar beside them, with and without padding
    for rows in (4, 5, 6):
        out.append(('compression', f'blocks range {rows}',
                    f'[| [i < 2] * [j < 2] * (i + j + 1) + [i >= 2] * [j >= 2] * (i + 2 * j + 1) | i, j : Range {rows} |]\n'
                    f' + [| 1 | i, j : Range {rows} |]\n', [{}]))
    # compression: a dense matrix whose rows and columns fall into few classes, at sizes of both parities and past a power
    # of two
    for r in (5, 7, 8, 10):
        out.append(('compression', f'padded {r}', f'[| (i * j + i + 2) / 9 | i : Range {r}, j : Range {r} |]', [{}]))
    for r in (6, 8):
        out.append(('compression', f'product {r}', f'[| (i * j + 1) / 7 | i : Range {r}, j : Range {r} |]', [{}]))
    return out


# The fields of a frontier point that print a count formula with no values beside it.
PRINTED_FORMULAS = ('tPlusRUpperBound',)


def as_formula(text):
    """A printed formula read as a formula (sympy, the tests' oracle): the terms of a sum and the factors of a product in
    one order, every name a symbol and every call a function of its arguments; a text that does not read as a formula
    stays text."""
    written = shared_text.as_tree(text).replace('^', '**')
    names = {}
    for match in re.finditer(r'[A-Za-z_][A-Za-z0-9_]*', written):
        call = written[match.end():match.end() + 1] == '('
        names[match.group()] = sympy.Function(match.group()) if call else sympy.Symbol(match.group())
    try:
        return sympy.srepr(parse_expr(written, local_dict=names))
    except (SyntaxError, TypeError, ValueError, AttributeError, sympy.SympifyError):
        return text


def snapshot_of(text, params, frontier='⟨'):
    """Every circuit written for the program at the parameters: its report's fields and its files' digests."""
    core = core_mlir.program(marble.check_source(text))
    targets = {key: [str(point[key]) for point in params] for key in (params[0] if params else {})}
    raw, files, diagnostics, failed = compiler.compile(core, targets, {}, frontier=frontier)
    if failed:
        return {'failed': str(diagnostics)[:300]}
    report, texts = json.loads(raw), dict(files)
    digest = lambda name: hashlib.sha256(texts[name].encode()).hexdigest() if name else None
    circuits = []
    for entry in report['circuits']:
        if entry.get('refusal'):
            circuits.append({'headline': entry['headline'], 'target': entry['target'], 'refusal': entry['refusal']})
            continue
        circuits.append({'headline': entry['headline'], 'target': entry['target'], 'counts': entry['afterPasses'],
                         'counted': digest(entry.get('file')), 'unitary': digest(entry.get('unitaryFile'))})
    # every field of each frontier point (its α, counts and qubits at the sizes, the certificate's bounds, its parts and
    # verdicts) as one digest, beside its realization and α to read; a formula is held by its values at the sizes (the
    # printed formula is a form: the same terms may be summed in another order), and a count formula printed with no
    # values beside it (a fallback's T + R bound) is read as a formula
    by_value = lambda x: ({k: as_formula(v) if k in PRINTED_FORMULAS else by_value(v)
                           for k, v in x.items() if k != 'expression'} if isinstance(x, dict)
                          else [by_value(v) for v in x] if isinstance(x, list) else x)
    point = lambda m: hashlib.sha256(json.dumps(by_value(m), sort_keys=True).encode()).hexdigest()
    members = [{'realization': m['realization'], 'alpha': m['alpha'].get('at'), 'point': point(m)}
               for m in report['frontier']]
    return {'circuits': circuits, 'frontier': members}


def snapshot():
    return {f'{family} / {name}': snapshot_of(text, params) for family, name, text, params in cases()}
