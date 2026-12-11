"""The unitary file on sparse states (test-only): its structure read by the spec reader
(qasm_sim.Program), and either each written angle read by the spec reader's rules, in doubles (a file too wide for a
dense state), or each replaced by the exact form the report keys to it, evaluated in mpmath at `DIGITS` digits. It
shares no code with the compiler: `value` reads marble_math's text form (+ - * / ^, sqrt, arccos, arctan, cos, sin, exp, log, abs, arg, conj, max,
w, tz, popcount, positive, fourier_success, angle_list, walsh_angle, pi, I) by its precedence."""
import cmath
import functools
import math
import re

import mpmath

from qasm_sim import Program, QasmError, angle

DIGITS = 50  # the check's digits: exactly, or at 50 digits
# The working precisions tried, in digits: a result is taken where two in a row agree to DIGITS + 5 digits (an angle's
# exact form can cancel tens of digits, as 2·arccos of a value 10^−24 below 1 does).
PRECISIONS = (80, 160, 320, 640)

TOKEN = re.compile(r'\s*(?:(?P<int>\d+)|(?P<ref>#\d+)|(?P<name>[A-Za-z_]\w*)|(?P<op>[-+*/^(),]))')

INTEGER = {  # marble_math's functions of an integer count
    'w': lambda m: 0 if m <= 1 else (int(m) - 1).bit_length(),
    'tz': lambda m: (int(m) & -int(m)).bit_length() - 1 if m else 0,
    'popcount': lambda m: bin(int(m)).count('1'),
    'positive': lambda e: 1 if e >= 1 else 0,
}


def fourier_success(k):
    """The Z_N transform's estimator's success probability at the odd part K (marble_math's `fourier_success(K)`,
    defined there by its enclosure): the sum it is, over the M = 2^w(K) outcomes' residuals r, of sin²(πr/K) /
    (M² sin²(πr/(KM))), divided by K, at the working precision (once for each: every attempt's rotation reads it)."""
    return _fourier_success(k, mpmath.mp.prec)


@functools.cache
def _fourier_success(k, prec):
    m = 1 << (k - 1).bit_length()
    total = mpmath.mpf(1)
    for r in range(1 - m // 2, m // 2 + 1):
        if r:
            total += mpmath.sinpi(mpmath.mpf(r) / k) ** 2 / (m * m * mpmath.sinpi(mpmath.mpf(r) / (k * m)) ** 2)
    return total / k


REAL_OF_INTEGER = {'fourier_success': fourier_success}  # marble_math's defined values of an integer


def walsh_angle(angles, m):
    """marble_math's `walsh_angle(L, m)` with L = `angle_list(θ_0, ..., θ_{n−1})`, n a power of 2: the m-th Walsh angle
    W[m] = (1/n)·Σ_j (−1)^popcount(j & m)·θ_j, m in natural order (a multiplexed rotation applies W[gray(i)], gray(i) =
    i XOR (i >> 1), at its i-th rotation; the report names each written angle by its m), as the direct sum."""
    n = len(angles)
    if n == 0 or n & (n - 1) or not 0 <= m < n:
        raise QasmError(f'walsh_angle of index {m} over {n} angles')
    return sum((-1 if bin(j & m).count('1') % 2 else 1) * theta for j, theta in enumerate(angles)) / n
FUNCTIONS = {'sqrt': mpmath.sqrt, 'arccos': mpmath.acos, 'arctan': mpmath.atan, 'cos': mpmath.cos, 'sin': mpmath.sin, 'exp': mpmath.exp,
             'log': mpmath.log, 'abs': lambda z: mpmath.mpf(abs(z)), 'arg': mpmath.arg, 'conj': mpmath.conj}


def value(text, definitions=None, memo=None):
    """marble_math's text of a closed value, at the working precision (mpmath.mp.dps), an mpc; `#k` read from
    `definitions` (the report's `expressions`: name -> text), each evaluated once (`memo`)."""
    out = evaluate(text, definitions, memo)
    if isinstance(out, tuple):
        raise QasmError(f'a list of angles, not a value: {text[:80]!r}')
    return mpmath.mpc(out)


def evaluate(text, definitions=None, memo=None):
    """`value`'s reading: an mpc, or a tuple of them for an `angle_list(...)` (which only `walsh_angle` reads)."""
    definitions = definitions or {}
    memo = {} if memo is None else memo
    tokens = []
    at = 0
    while at < len(text):
        m = TOKEN.match(text, at)
        if m is None or m.end() == at:
            if text[at:].strip() == '':
                break
            raise QasmError(f'not marble_math text at {text[at:at + 20]!r}')
        tokens.append(next((k, v) for k, v in m.groupdict().items() if v is not None))
        at = m.end()
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else (None, None)

    def take(expected=None):
        nonlocal pos
        token = peek()
        if expected is not None and token != expected:
            raise QasmError(f'expected {expected[1]!r} in {text[:80]!r}')
        pos += 1
        return token

    def args():
        out = [expression()]
        while peek() == ('op', ','):
            take()
            out.append(expression())
        take(('op', ')'))
        return out

    def operand():
        kind, v = take()
        if kind == 'int':
            return mpmath.mpf(int(v))
        if kind == 'ref':
            if v not in memo:
                if v not in definitions:
                    raise QasmError(f'{v} is not defined')
                memo[v] = evaluate(definitions[v], definitions, memo)
            return memo[v]
        if kind == 'name':
            if peek() == ('op', '('):
                take()
                a = args()
                if v == 'max':
                    return max(mpmath.re(x) for x in a)
                if v == 'angle_list':
                    return tuple(mpmath.re(x) for x in a)
                if v == 'walsh_angle':
                    angles, m = a
                    if not isinstance(angles, tuple):
                        raise QasmError(f'walsh_angle of a value, not an angle_list: {text[:80]!r}')
                    return walsh_angle(angles, int(mpmath.nint(mpmath.re(m))))
                if v in INTEGER:
                    (n,) = a
                    return mpmath.mpf(INTEGER[v](int(mpmath.nint(mpmath.re(n)))))
                if v in REAL_OF_INTEGER:
                    (n,) = a
                    return REAL_OF_INTEGER[v](int(mpmath.nint(mpmath.re(n))))
                if v not in FUNCTIONS:
                    raise QasmError(f'a function marble_math does not print: {v}')
                (x,) = a
                return FUNCTIONS[v](x)
            if v == 'pi':
                return +mpmath.pi
            if v == 'I':
                return mpmath.mpc(0, 1)
            raise QasmError(f'a name in a closed value: {v}')
        if (kind, v) == ('op', '('):
            out = expression()
            take(('op', ')'))
            return out
        raise QasmError(f'unexpected {v!r} in {text[:80]!r}')

    def power():
        base = operand()
        if peek() == ('op', '^'):
            take()
            return base ** unary()
        return base

    def unary():
        if peek() == ('op', '-'):
            take()
            return -unary()
        return power()

    def term():
        out = unary()
        while peek() in (('op', '*'), ('op', '/')):
            op = take()[1]
            right = unary()
            out = out * right if op == '*' else out / right
        return out

    def expression():
        out = term()
        while peek() in (('op', '+'), ('op', '-')):
            op = take()[1]
            right = term()
            out = out + right if op == '+' else out - right
        return out

    out = expression()
    if pos != len(tokens):
        raise QasmError(f'trailing text in {text[:80]!r}')
    return out


class Doubles:
    """The sparse simulation in doubles (the spec reader's angles, qasm_sim.angle): Python's complex arithmetic."""
    sqrt, cos, sin = staticmethod(cmath.sqrt), staticmethod(math.cos), staticmethod(math.sin)
    exp = staticmethod(cmath.exp)
    i = 1j

    @staticmethod
    def expjpi(r):
        return cmath.exp(1j * math.pi * r)


class Digits:
    """The sparse simulation at the working precision (mpmath)."""
    sqrt, cos, sin, exp, expjpi = (staticmethod(f) for f in (mpmath.sqrt, mpmath.cos, mpmath.sin, mpmath.exp,
                                                             mpmath.expjpi))
    i = mpmath.mpc(0, 1)


def _gate(name, theta, m):
    """A 2 × 2 gate's entries ((u00, u01), (u10, u11)) in the numbers `m` (Doubles or Digits); theta or None."""
    i = m.i
    if name == 'x':
        return ((0, 1), (1, 0))
    if name == 'z':
        return ((1, 0), (0, -1))
    if name == 'h':
        h = 1 / m.sqrt(2)
        return ((h, h), (h, -h))
    if name in ('s', 'sdg', 't', 'tdg'):
        return ((1, 0), (0, m.expjpi({'s': 0.5, 'sdg': -0.5, 't': 0.25, 'tdg': -0.25}[name])))
    c, s = m.cos(theta / 2), m.sin(theta / 2)
    if name == 'rx':
        return ((c, -i * s), (-i * s, c))
    if name == 'ry':
        return ((c, -s), (s, c))
    if name == 'rz':
        return ((m.exp(-i * theta / 2), 0), (0, m.exp(i * theta / 2)))
    if name == 'p':
        return ((1, 0), (0, m.exp(i * theta)))
    raise QasmError(f'a gate outside the subset: {name}')


ANGLED = re.compile(r'((?:(?:ctrl|negctrl)(?:\(\d+\))? @ )*)(\w+)(?:\((.*)\))? ?(.*);')


def angled_lines(text):
    """The statements of a file that write an angle, in order: (statement, the literal written)."""
    out = []
    for statement in Program(text).body:
        m = ANGLED.fullmatch(statement)
        if m and m[3] is not None:
            out.append((statement, m[3]))
    return out


def block(text, angles=None, numbers=Digits, support=None):
    """The unitary file's block B[r][c] (r over the output qubits, c over `data`, every other qubit 0), on sparse states:
    each written angle replaced, in order, by angles[k] (an mpf; numbers=Digits), or, where angles is None, read by the
    spec reader's rules (qasm_sim.angle; numbers=Doubles). QasmError where a state holds more than `support`
    amplitudes."""
    if angles is None:
        angles = [angle(w) for _, w in angled_lines(text)]
    program = Program(text)
    if any(s.startswith(('m = measure', 'if (')) for s in program.body):
        raise QasmError('a measurement: not a unitary file')
    data = [program.qubits[f'data[{k}]'] for k in range(sum(q.startswith('data[') for q in program.qubits))]
    outputs = [program.qubits[q] for q in program.output]
    rest_mask = sum(1 << p for q, p in program.qubits.items() if q not in program.output)
    gates = list(_compiled(program, angles, numbers))
    out = [[0] * (1 << len(data)) for _ in range(1 << len(outputs))]
    for c in range(1 << len(data)):
        state = {sum(((c >> k) & 1) << p for k, p in enumerate(data)): 1}
        for g in gates:
            state = g(state)
            if support is not None and len(state) > support:
                raise QasmError(f'a state of more than {support} amplitudes')
        for key, amplitude in state.items():
            if key & rest_mask:
                continue
            out[sum(((key >> p) & 1) << k for k, p in enumerate(outputs))][c] += amplitude
    return out


def _compiled(program, angles, numbers):
    """Each statement as a function of a sparse state ({basis index: amplitude})."""
    k = 0
    for statement in program.body:
        m = ANGLED.fullmatch(statement)
        if m is None:
            raise QasmError(f'a statement outside the subset: {statement}')
        modifiers, name, written, operands = m[1], m[2], m[3], [o for o in m[4].split(', ') if o]
        theta = None
        if written is not None:
            if k >= len(angles):
                raise QasmError('more written angles than the report keys')
            theta = angles[k]
            k += 1
        positions = [program.qubits[o] for o in operands]
        controls = []
        for kind, count in re.findall(r'(ctrl|negctrl)(?:\((\d+)\))? @ ', modifiers):
            controls += [kind == 'ctrl'] * int(count or 1)
        if name == 'cz':
            controls, name = [True], 'z'
        mask = sum(1 << p for p in positions[:len(controls)])
        want = sum(1 << p for want, p in zip(controls, positions) if want)
        targets = positions[len(controls):]
        yield _apply(name, theta, mask, want, targets, numbers)
    if k != len(angles):
        raise QasmError(f'{len(angles)} angles keyed, {k} written')


def _apply(name, theta, mask, want, targets, m):
    """The statement on a sparse state. A gate that only moves basis states (x, swap, under any controls) moves their
    keys and computes nothing; a diagonal one multiplies an amplitude by its entry where the entry is not exactly 1; only
    a gate that mixes two basis states adds products, and drops the amplitudes that cancel. The numbers are those of
    the general rule out[j] = Σ u[j][i]·a[i], since 0 + a and 1·a are a exactly."""
    if name == 'gphase':
        phase = m.exp(m.i * theta)
        return lambda state: {i: (a * phase if i & mask == want else a) for i, a in state.items()}
    if name == 'swap':
        a, b = targets
        both = (1 << a) | (1 << b)
        return lambda state: {(i ^ both if i & mask == want and ((i >> a) & 1) != ((i >> b) & 1) else i): amp
                              for i, amp in state.items()}
    (t,) = targets
    bit = 1 << t
    if name == 'x':
        return lambda state: {(i ^ bit if i & mask == want else i): a for i, a in state.items()}
    u = _gate(name, theta, m)
    if not u[0][1] and not u[1][0]:
        return _diagonal(u[0][0], u[1][1], mask, want, bit)

    def single(state):
        out = {}
        for i, amp in state.items():
            if i & mask != want:
                out[i] = amp  # no other amplitude lands here: the gate keeps its controls' bits
                continue
            low, high = i & ~bit, i | bit
            column = (i >> t) & 1
            for row, j in ((0, low), (1, high)):
                entry = u[row][column]
                if entry:
                    product = entry * amp
                    out[j] = out[j] + product if j in out else product
        return {i: a for i, a in out.items() if a}
    return single


def _diagonal(low, high, mask, want, bit):
    """A diagonal gate (entries `low` on the target's 0, `high` on its 1) under its controls, on a sparse state."""
    def scaled(i, amplitude):
        if i & mask != want:
            return amplitude
        entry = high if i & bit else low
        return amplitude if type(entry) is int and entry == 1 else entry * amplitude

    return lambda state: {i: a for i, a in ((i, scaled(i, a)) for i, a in state.items()) if a}


def settled(compute):
    """compute() (a value or nested lists of values) at the first of PRECISIONS that agrees with the one before it to
    DIGITS + 5 digits, as mpc; QasmError where none does."""
    def flat(v):
        return [x for part in v for x in flat(part)] if isinstance(v, (list, tuple)) else [mpmath.mpc(v)]
    before = None
    for digits in PRECISIONS:
        with mpmath.workdps(digits):
            now = compute()
            if before is not None:
                a, b = flat(before), flat(now)
                scale = max([mpmath.mpf(1)] + [abs(x) for x in b])
                if all(abs(x - y) <= scale * mpmath.mpf(10) ** -(DIGITS + 5) for x, y in zip(a, b)):
                    return now
            before = now
    raise QasmError(f'not settled at {PRECISIONS[-1]} digits')


def headline_of(report, circuit):
    """The frontier result a circuit is the headline of (a result marked both, or by the circuit's own headline)."""
    return next(r for r in report['frontier'] if r['headline'] in (circuit['headline'], 'both'))


def alpha_of(report, circuit=None):
    """A circuit's α (the first circuit's by default) at its target, at the working precision, from its exact text."""
    circuit = circuit or report['circuits'][0]
    member = headline_of(report, circuit)
    target = circuit['target']
    if member.get('excludedAtSize') and member['excludedAtSize'][target]:
        raise AssertionError(f"written circuit at an excluded size: {member['excludedAtSize'][target]}")
    return mpmath.re(value(member['alpha']['at'][target]))
