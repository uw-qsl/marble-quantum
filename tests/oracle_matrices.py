"""What the oracle families (tests/test_oracle_*.py) share: an entry written in MARBLE read by Python's own numbers, the
matrix built from it with numpy, and every claim of a compilation held to that matrix.

The expected values share no code with the compiler or the front end. An entry is translated token by token into a
Python expression and evaluated over this file's numbers, which write out MARBLE's conventions (the language reference,
5.1 and 5.3): s / 0 = 0, e div 0 = 0, e mod 0 = e, a shift by a negative amount goes the other way, sqrt, log and a
fractional power are the principal ones (chosen by the exact value: a double's rounding of 0 and a negative zero pick
no branch), 0^(-k) = 0 and 0^t = 0. σ₁ is numpy's 2-norm of the matrix so built, and a written circuit is read by
tests/qasm_sparse.py, the spec reader at any width.

check() holds a program, at each of its sizes, to:
  - each frontier member: α a real number at least σ₁, lo and every other lower bound reported at most σ₁, hi at
    least σ₁, a tight claim's constant times σ₁ at least α where it holds (Unsound); α printed at the size
    (Unpriced);
  - each written circuit: α times its block is the matrix, and 0 on padding (Unsound);
  - the front end's denotation (marble.evaluate_with_doubles) is this matrix, else the two oracles disagree (Disagree);
and then to integration.check, which holds every claim of the report against the front end's denotation (counts,
layout, and the sizes compiled together). One compilation of a size serves both."""
from __future__ import annotations

import cmath
import contextlib
import itertools
import json
import math
import re
from fractions import Fraction

import numpy as np

import corpus_compile as C
import integration
import marble_quantum as marble
import qasm_sparse
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

SLACK = 1e-9                 # α, lo and hi are printed to ten significant digits
AGREE = 1e-9                 # the front end's doubles against this file's
READ_WORK = 2 ** 26          # the sparse reader's estimated work (live entries times columns times statements)
READ_GATES = 20_000          # the most statements a file read by the sparse reader has
QUBITS_SIZES = (0, 1, 2, 3)  # n for Qubits n: the boundary 0 and 1, then 2 and 3
RANGE_SIZES = (1, 2, 3, 5)   # N for Range N: the boundary 1, 2 and 3, and 5, which is no power of 2 (padding)
ROUNDING = 1e-12             # a part of a value this small beside its modulus is a double's rounding of 0
UNKNOWN_DOUBLES = 1e-9       # a circuit's error in doubles where the report prints it unknown, relative to max(1, α)


class Unsound(AssertionError):
    """A claim false of the matrix: α below σ₁ or not a real number, a lower bound above σ₁, hi below it, a
    tight claim that does not hold, a written circuit that is not the matrix."""


class Unpriced(AssertionError):
    """α printed "unknown" at a size where the member applies: no wrong value, a value not given."""


class Disagree(AssertionError):
    """The front end's denotation is not this file's matrix: one of the two oracles is wrong."""


def clean(z: complex) -> complex:
    """z with a part that is 0 up to a double's rounding made 0, before a branch cut is chosen: the values here are
    exact numbers (small integers, roots, phases at rational turns), so phase(2, 4)^2 is -1 and its root is im, though
    the doubles give -1 - 1e-16·im; and a negative zero chooses no branch (conj(-3) is -3)."""
    scale = abs(z)
    return complex(0.0 if abs(z.real) <= ROUNDING * scale else z.real + 0.0,
                   0.0 if abs(z.imag) <= ROUNDING * scale else z.imag + 0.0)


def log(z: complex) -> complex:
    return 0j if z == 0 else cmath.log(clean(z))


def power(base, exponent):
    """s ^ e: an integer exponent multiplies (1/s^(-k) for k < 0, 1/0 = 0; an Index base and a natural exponent stay
    an Index, and so do the bases 1 and -1); any other exponent is the principal power, 0 at s = 0."""
    if isinstance(exponent, complex) and exponent.imag == 0 and exponent.real.is_integer():
        exponent = int(exponent.real)
    if isinstance(exponent, int):
        if isinstance(base, int) and (exponent >= 0 or base in (1, -1)):
            return base ** exponent if exponent >= 0 else (1 if exponent % 2 == 0 else base)
        if exponent >= 0:
            return complex(base) ** exponent
        whole = complex(base) ** -exponent
        return 0j if whole == 0 else 1 / whole
    if complex(base) == 0:
        return 0j
    return cmath.exp(complex(exponent) * log(complex(base)))


def index(x) -> int:
    if not isinstance(x, int):
        raise TypeError(f'an Index operation on the Value {x}')
    return x


def shift_right(e: int, k: int) -> int:
    return e >> k if k >= 0 else e << -k


class Number:
    """A MARBLE number: an Index (a Python int) or a Value (a Python complex)."""
    __slots__ = ('v',)
    __hash__ = None

    def __init__(self, v):
        self.v = v

    def __add__(self, other):
        return Number(self.v + other.v)

    def __sub__(self, other):
        return Number(self.v - other.v)

    def __mul__(self, other):
        return Number(self.v * other.v)

    def __truediv__(self, other):
        return Number(0j if complex(other.v) == 0 else complex(self.v) / complex(other.v))

    def __floordiv__(self, other):  # div
        d = index(other.v)
        return Number(0 if d == 0 else index(self.v) // d)

    def __mod__(self, other):
        d = index(other.v)
        return Number(index(self.v) if d == 0 else index(self.v) % d)

    def __pow__(self, other):
        return Number(power(self.v, other.v))

    def __neg__(self):
        return Number(-self.v)

    def __xor__(self, other):
        return Number(index(self.v) ^ index(other.v))

    def __and__(self, other):
        return Number(index(self.v) & index(other.v))

    def __rshift__(self, other):
        return Number(shift_right(index(self.v), index(other.v)))

    def __lshift__(self, other):
        return Number(shift_right(index(self.v), -index(other.v)))

    def __eq__(self, other):
        return index(self.v) == index(other.v)

    def __ne__(self, other):
        return index(self.v) != index(other.v)

    def __lt__(self, other):
        return index(self.v) < index(other.v)

    def __le__(self, other):
        return index(self.v) <= index(other.v)

    def __gt__(self, other):
        return index(self.v) > index(other.v)

    def __ge__(self, other):
        return index(self.v) >= index(other.v)


def phase(e: Number, m: Number) -> Number:
    if index(m.v) == 0:
        return Number(1 + 0j)
    return Number(cmath.exp(2j * math.pi * (index(e.v) % index(m.v)) / index(m.v)))


SCOPE = {
    '__builtins__': {},
    'L': lambda k: Number(k),
    'D': lambda text: Number(complex(Fraction(text))),
    'B': lambda holds: Number(1 if holds else 0),
    'IM': Number(1j),
    'PI': Number(complex(math.pi)),
    'SQRT': lambda x: Number(cmath.sqrt(clean(complex(x.v)))),
    'EXP': lambda x: Number(cmath.exp(complex(x.v))),
    'LOG': lambda x: Number(log(complex(x.v))),
    'CONJ': lambda x: Number(complex(x.v).conjugate()),
    'PHASE': phase,
    'BIT': lambda e, k: Number(shift_right(index(e.v), index(k.v)) & 1),
    'PARITY': lambda e: Number(bin(abs(index(e.v))).count('1') % 2),
    'IF': lambda holds, then, otherwise: then if holds else otherwise,
}
WORDS = {'xor': '^', 'div': '//', 'mod': '%', 'and': 'and', 'or': 'or', 'not': 'not', 'im': 'IM', 'pi': 'PI',
         'sqrt': 'SQRT', 'exp': 'EXP', 'log': 'LOG', 'conj': 'CONJ', 'phase': 'PHASE', 'bit': 'BIT', 'parity': 'PARITY'}
UNREAD = {'sum', 'prod', 'dsum', 'kron', 'transpose'}
TOKEN = re.compile(r'\s*(?:(?P<decimal>\d+\.\d+(?:e-?\d+)?|\d+e-?\d+)|(?P<integer>\d+)|(?P<name>[A-Za-z]\w*)'
                   r'|(?P<op>==|!=|<=|>=|<<|>>|[-+*/^()\[\],&<>]))')


def python(entry: str) -> str:
    """The entry as a Python expression over this file's numbers. MARBLE's precedence is Python's, operator for
    operator (^ is **, xor is ^, div is //, mod is %), so a token-by-token translation keeps the grouping. An
    `if b then x else y`, whose else-branch extends as far right as it can, is IF((b), (x), (y)), closed where its
    enclosing group closes, at a comma of that group or at the end."""
    out, at, depth, ifs = [], 0, 0, []

    def close_ifs():
        nonlocal depth
        while ifs and ifs[-1] + 2 == depth:
            out.append('))')
            depth -= 2
            ifs.pop()
    while at < len(entry):
        m = TOKEN.match(entry, at)
        if m is None or m.end() == at:
            if entry[at:].strip() == '':
                break
            raise ValueError(f'not read by this file: {entry[at:at + 20]!r}')
        at = m.end()
        word, op = m['name'], m['op']
        if m['decimal']:
            out.append(f"D('{m['decimal']}')")
        elif m['integer']:
            out.append(f"L({m['integer']})")
        elif word == 'if':
            ifs.append(depth)
            depth += 2
            out.append('IF((')
        elif word in ('then', 'else'):
            if not ifs or ifs[-1] + 2 != depth:
                raise ValueError(f'a {word} outside an if: {entry!r}')
            out.append('), (')
        elif word:
            if word in UNREAD:
                raise ValueError(f'not read by this file: {word}')
            out.append(WORDS.get(word, word))
        elif op in (')', ']', ','):
            close_ifs()
            out.append(')' if op == ']' else op)
            depth -= op != ','
        else:
            out.append({'^': '**', '[': 'B('}.get(op, op))
            depth += op in ('(', '[')
    close_ifs()
    return ' '.join(out)


def matrix(entry: str, rows: int, columns: int, **sizes: int) -> np.ndarray:
    """The rows × columns matrix of the entry (reading i, j and the sizes), in the order of values."""
    code = compile(python(entry), entry, 'eval')
    names = {name: Number(v) for name, v in sizes.items()}
    out = np.zeros((rows, columns), dtype=complex)
    for i, j in itertools.product(range(rows), range(columns)):
        out[i, j] = complex(eval(code, SCOPE, {**names, 'i': Number(i), 'j': Number(j)}).v)  # noqa: S307 (own text)
    return out


def sigma1(m: np.ndarray) -> float:
    return float(np.linalg.norm(m, 2)) if m.size else 0.0


def real(text: str):
    """A printed decimal as a number; None where it is not one real number (unknown, or with an imaginary part)."""
    try:
        return float(text)
    except ValueError:
        return None


def holds_at(thresholds: dict, point: dict) -> bool:
    return all(point[p] >= int(least) for p, least in (thresholds or {}).items())


def held(report: dict, s: float, point: dict, target: int = 0) -> None:
    """Every frontier member's claims at the report's target against σ₁ = s (the size `point`)."""
    if not report['frontier']:
        raise Unsound(f'{point}: no frontier')
    unpriced = []
    for member in report['frontier']:
        if (member.get('excludedAtSize') or [None] * (target + 1))[target]:
            continue
        where = f'{point}: σ₁ = {s:.10g}: {member["realization"][:90]}'
        printed = member['alpha']['decimal'][target]
        alpha = real(printed)
        if printed == 'unknown':
            unpriced.append(where)
        elif alpha is None or not alpha >= s * (1 - SLACK) - SLACK:
            raise Unsound(f'{where}: α = {printed}')
        lows = [('lo', member['lo']['decimal'][target])]
        others = (member['lo'].get('also') or [[]] * (target + 1))[target]
        lows += [(f'lo by {also["rule"]}', also['decimal']) for also in others]
        for name, text in lows:
            if text != 'unknown' and not (real(text) is not None and real(text) <= s * (1 + SLACK) + SLACK):
                raise Unsound(f'{where}: {name} = {text}')
        high = member['hi']['decimal'][target]
        if high != 'unknown' and not (real(high) is not None and real(high) >= s * (1 - SLACK) - SLACK):
            raise Unsound(f'{where}: hi = {high}')
        tight = member['verdicts']['tight']
        if tight['verdict'][target] == 'yes' and holds_at(tight['from'][target], point) and alpha is not None:
            constant = float(Fraction(tight['constant'][target]))
            if not alpha <= constant * s * (1 + SLACK) + SLACK:
                raise Unsound(f'{where}: tight within {tight["constant"][target]}, but α = {printed}')
    if unpriced:
        raise Unpriced('; '.join(unpriced))


def codes(extents: tuple[int, ...]) -> np.ndarray:
    """The register codes of a shape's values, in the order of values (the first component in the highest bits)."""
    return C.codes(list(itertools.product(*[range(e) for e in extents])), extents)


BRANCHING = re.compile(r'(?:(?:ctrl|negctrl)(?:\(\d+\))? @ )*(?:h|rx|ry)(?:\(.*\))? (?:[^()]*, )?([^\s()]+);')


def live_bound(text: str) -> int:
    """An upper bound on the amplitudes live in one column as the sparse reader reads the file: 2 to the number of
    qubits a gate that branches (h, rx, ry) acts on; every other gate of the subset permutes or multiplies by a
    phase."""
    return 2 ** len({m[1] for m in map(BRANCHING.fullmatch, qasm_sparse.Program(text).body) if m})


def circuits_are(report: dict, files: dict, want: np.ndarray, rows: np.ndarray, columns: np.ndarray, point) -> int:
    """Each written circuit read by the sparse spec reader: α times its block is `want` at the codes, 0 elsewhere.
    The number read; a circuit past READ_GATES or READ_WORK is not read."""
    read = 0
    for circuit in report['circuits']:
        if circuit['file'] is None:
            continue
        text = files[circuit['unitaryFile']]
        if circuit['gates'] > READ_GATES or live_bound(text) * len(columns) * circuit['gates'] > READ_WORK:
            continue
        alpha, slack = integration.alpha_exact(report, circuit)  # the alpha written (writtenInstead's, if any)
        if not math.isfinite(alpha):
            continue
        block = qasm_sparse.block(text)
        full = np.zeros(block.shape, dtype=complex)
        full[np.ix_(rows, columns)] = want
        doubles = real(circuit['delta']['doubles'])  # unknown: the angles' rounding alone (integration raises)
        tolerance = (doubles if doubles is not None else UNKNOWN_DOUBLES * max(1.0, alpha)) + slack * alpha
        tolerance += integration.ROUNDING_UNITS * integration.EPS * max(1.0, alpha) * (circuit['gates'] + 2)
        err = np.abs(alpha * block - full)
        if err.max(initial=0.0) > tolerance:
            r, c = np.unravel_index(np.argmax(err), err.shape)
            raise Unsound(f'{point}: the circuit of {circuit["headline"]} is not its matrix: α·block = '
                          f'{alpha * block[r, c]:.6g} at ({r}, {c}), the matrix {full[r, c]:.6g} (α = {alpha})')
        read += 1
    return read


def check(source: str, sizes: list[dict], want, refuses: str | None = None) -> list[str]:
    """`source` at each size against want(size), its matrix in the order of values: see the module's docstring.
    Returns the refusals (allowed where they contain `refuses`). One compilation of a size serves this file's checks
    and integration.check's."""
    prog = marble.check_source(source)
    refused = []
    with compilations_kept():
        for point in sizes:
            m = want(point)
            try:
                report, files = integration.compile_point(prog, {p: [str(v)] for p, v in point.items()}, {})
            except compiler.CompilerError as err:
                if C.is_compiler_fault(str(err)):
                    raise integration.Violation(f'{point}: internal error: {str(err)[:600]}') from err
                if refuses is None or refuses not in str(err):
                    raise
                refused.append(f'{point}: {C.refusal(str(err))}')
                continue
            held(report, sigma1(m), point)
            circuits_are(report, files, m, codes(C.extents(prog.result_type.out, point)),
                         codes(C.extents(prog.result_type.inp, point)), point)
            den = marble.evaluate_with_doubles(prog, point, {})
            if den.matrix.shape != m.shape or not np.allclose(den.matrix, m, rtol=AGREE, atol=AGREE):
                raise Disagree(f'{point}: the front end\'s denotation is not this file\'s matrix')
        return refused + integration.check(source, sizes, refuses=refuses).refused


@contextlib.contextmanager
def compilations_kept():
    """integration.compile_point remembered while the block runs: the same program, targets, values and lowering are
    compiled once."""
    compile_point, kept = integration.compile_point, {}

    def remembered(prog, targets, values, lower=True):
        key = (core_mlir.program(prog), json.dumps(targets, sort_keys=True), json.dumps(values, sort_keys=True), lower)
        if key not in kept:
            kept[key] = compile_point(prog, targets, values, lower)
        return kept[key]
    integration.compile_point = remembered
    try:
        yield
    finally:
        integration.compile_point = compile_point


def sizes_of(register: str) -> list[dict]:
    """The sizes a program on `Qubits n` or `Range N` is checked at."""
    return [{'n': n} for n in QUBITS_SIZES] if register == 'Qubits n' else [{'N': n} for n in RANGE_SIZES]


def dimension(register: str, point: dict) -> int:
    return 2 ** point['n'] if register == 'Qubits n' else point['N']
